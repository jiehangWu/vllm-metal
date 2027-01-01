# Fork Changes (`jiehangWu/vllm-metal`)

Fork of [vllm-project/vllm-metal](https://github.com/vllm-project/vllm-metal) rebased onto `5e8cf05` (`v0.36.0.dev20270101030533`), focused on memory efficiency, long-context capacity, and throughput for serving **Meta Muse-Glimmer-1.5-30B** (3-bit MLX, `12.19 GB` text-only) with its **NVFP4 DFlash-2** block-diffusion drafter (`1.87 GB`, `k=15`) on a **24 GB Apple Silicon Mac** (`17.8 GB` Metal wired limit).

---

## Landed Changes

### 1. Stream NVFP4 Draft Finiteness Check to Avoid Metal OOM
- **Commit:** `e7b1fc6`
- **Files:** `vllm_metal/v1/spec_decode/block/checkpoint.py`
- **Problem:** `load_nvfp4_draft_weights()` retained raw weight dicts while `_evaluate_finite()` materialized a list comprehension of all dequantized NVFP4 modules simultaneously in unified memory, causing a ~7–14 GB load-time spike and `kIOGPUCommandBufferCallbackErrorOutOfMemory` on 24 GB Macs.
- **Change:** Free `stored` and `weights` dicts as soon as they are consumed, stream `_evaluate_finite()` one quantized module at a time (`del deq` each iteration), and call `mx.clear_cache()` once finished.
- **Outcome:** `Muse-Glimmer-1.5-30B` + `NVFP4 DFlash-2` boots cleanly with `0 MiB` swap and ~3 GB free RAM.

### 2. Zero Physical Block `0` (`null_block`) in Lazy KV Allocation
- **Commit:** `9ed436f`
- **Files:** `vllm_metal/attention/caches/storage.py`, `tests/attention/test_lazy_kv_allocation.py`
- **Problem:** Sliding-window tiled (`pagedattention_tiled.metal`) and NAX (`pagedattention_nax.metal`) attention kernels round the first active KV tile down to `floor(min_window_pos / TILE_KV)`. When `block_size < TILE_KV` (e.g., `block_size=16`, `TILE_KV=32`) and `SlidingWindowManager` evicts pre-window blocks to `null_block` (physical block `0`) or returns a prefix-cache hit with leading `0`s, the kernel loads `V` from block `0` before masking scores to `-inf`. Under `allocate_kv_cache_lazily()` (`torch.empty`), uninitialized `NaN`/`Inf` bytes in block `0` poison the output via IEEE `0.0 * NaN = NaN`.
- **Change:** Zero only physical block `0` per unique physical region inside `KVCacheStorage._bind()` and `KVCacheStorage.reallocate()`, keeping blocks `1..N-1` lazily uninitialized.
- **Outcome:** Eliminates silent `NaN` corruption across SWA eviction and prefix-cache hits at negligible cost (~832 KiB / 0.06% of a `1.30 GiB` pool).

### 3. Enable Grouped `SWA=2048` KV Cache for Block Drafters (`DFlash` / `DFlash-2` / `DSpark`)
- **Commit:** `e777fcc`
- **Files:**
  - `vllm_metal/v1/cache_policy.py`
  - `vllm_metal/v1/model_runner.py`
  - `vllm_metal/v1/spec_decode/block/proposer.py`
  - `vllm_metal/v1/spec_decode/block/paged.py`
  - `tests/stub_runner.py`, `tests/test_per_layer_kv_cache.py`, `tests/test_dflash2.py`
- **Problem:**
  1. `ModelCachePolicy._uses_grouped_attention()` disabled sliding-window KV grouping whenever `speculative_config is not None`, forcing all 39 `SWA=2048` target layers into unbounded `FullAttentionManager`.
  2. `ModelCachePolicy.get_kv_cache_layer_configs()` hardcoded `FullAttentionManager` for all draft layers instead of honoring `context_windows` (`SWA=2048` on all 5 DFlash-2 layers).
  3. Because target groups only tracked target scheduler group indices (`(0, 1, 2, 3)`), a separate drafter-only group (`4`) was missing from `RequestState.block_ids`.
- **Change:**
  - Allow `method in ("dflash", "dspark")` in `_uses_grouped_attention()`.
  - Add `BlockDraftProposer.kv_layer_configs()` emitting `SlidingWindowManager(sliding_window=window, extra_retained_tokens=1 if block_anchored_window else 0)` with `is_draft=True` (allowing upstream `_is_windowed_draft_bucket` to keep `group_size=13` with zero target-layer padding).
  - Add `MetalModelRunner.register_drafter_scheduler_groups()` to append drafter-only scheduler groups to `state.block_ids` without shifting target `ctx.kv_groups` indices.
  - Support translated kernel block sizes in `BlockDraftPagedCache.compile_block()`.
- **Outcome (same `1.30 GiB` KV pool on `Muse-Glimmer-1.5-30B` + `NVFP4 DFlash-2`):**
  - Metal KV regions: **57 → 13** (−77%), 5 scheduler groups `(64, 64, 64, 64, 16)`.
  - KV token capacity: **18,928 → 82,070 tokens (4.34×)**, raising `max_model_len` from `16,384` → `65,536` (`1.25×` concurrency) and resolving output-token clamping on long conversations.
  - Active KV usage at 8.35k context: ~50% → **21.9%**.
  - Warm 8k decode: `30.1 → 34.6 tok/s` (+15.0%, mean accept `5.98`, `96.9%` prefix hit).
  - Code-edit decode: `51.7 → 59.1 tok/s` (+14.3%, mean accept `7.42`).

### 4. Skip Duplicate Target Forward in `profile_run()` for Block Drafters
- **Commit:** `3838228`
- **Files:** `vllm_metal/v1/model_runner.py`, `tests/test_v1_model_runner_generate.py`
- **Problem:** When `self._aux_capture` and `self._drafter` were both present, `profile_run()` executed a full target dummy forward, discarded its outputs, and immediately executed a second identical captured target forward inside `BlockDraftProposer.profile_warmup()`, keeping profiling buffers resident during the subsequent KV commit probe.
- **Change:** Skip the redundant first `_dummy_forward_outputs()` pass when `self._aux_capture is not None and self._drafter is not None`, and call `mx.clear_cache()` right after `mx.set_cache_limit(overhead)`.
- **Outcome:** Engine init drops **`3.57 s → 1.99 s` (−44%)**, and free RAM observed during the KV commit probe increases **`2.1 → 3.0 GiB` (+0.9 GiB)** with `0 MiB` swap.

---

## Benchmark Summary (Apple M6, 24 GB Unified Memory)

Model: `netprojects/Muse-Glimmer-1.5-30B-LayerFit-MLX-3bit` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`k=15`, `kv_cache_memory_bytes=1.30 GiB`, `max_num_batched_tokens=512`, `0 MiB` swap).

| Configuration | KV Regions | KV Tokens (`1.30 GiB`) | Engine Init | Cold 7.9k E2E | Warm 8.1k Decode | Code-Edit Decode | Guardrail |
|---|---:|---:|---:|---:|---:|---:|:-:|
| Target only (no DFlash-2, `0.50 GiB` KV) | 13 | 22,988 | — | 39.66 s | 12.0 tok/s | 12.4 tok/s | 3/4 |
| + DFlash-2 baseline (`e7b1fc6`) | 57 | 18,928 | 3.57 s | 28.53 s | 30.1 tok/s | 51.7 tok/s | 3/4 |
| + SWA=2048 grouped KV (`9ed436f` + `e777fcc`) | **13** | **82,070** | 3.57 s | **27.37 s** | **34.6 tok/s** | **59.1 tok/s** | **4/4** |
| + `profile_run` dedup (`3838228`) | **13** | **82,070** | **1.99 s** | — | — | — | — |

---

## Planned Follow-Ups
- **Fix #3:** Raise `--max-num-batched-tokens` (`512 → 1024 / 2048`) to cut 8k cold prefill chunks from 16 → 8/4 (target 30–50% faster Cold TTFT) and verify NAX dispatch.
- **Fix #4:** Register `MuseGlimmer` SwiGLU MLPs in `CompiledMLPBlocks` for `1 + k` verify shapes and tune `MLX_MAX_OPS_PER_BUFFER`.
- **Fix #5:** Sweep static `k ∈ {7, 9, 11, 13, 15}` and add per-request EMA adaptive draft width (`k ∈ {6, 10, 15}`).
- **Fix #6:** Audit and trim synchronous host/GPU barriers in the verify → capture → propose loop.
- **Fix #7 (Optional):** Target-only `TurboQuant` (`q8_0/q3_0`) on the 13 full-attention layers while keeping the 5 fixed SWA draft layers in BF16.
