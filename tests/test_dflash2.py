# SPDX-License-Identifier: Apache-2.0
"""Tests for DFlash2 paged BlockDraftSpec, anchor-first layout, and proposer gates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx.utils import tree_flatten
from mlx_vlm.models.inkling2.config import TextConfig
from mlx_vlm.models.inkling2.language import LanguageModel
from safetensors.numpy import save_file
from vllm.models.inkling2.configs import Inkling2LoopMMConfig

from tests.test_inkling2_dspark import (
    _keep_target_fp32,
    _tiny_raw_config,
    bind_to_inkling2_groups,
    propose_after_prefixes,
)
from vllm_metal.v1.spec_decode import SpeculativeDecodeController
from vllm_metal.v1.spec_decode.block.dflash2 import (
    DFlash2DraftModel,
    dflash2_spec,
    load_dflash2,
    parse_dflash2_config,
)
from vllm_metal.v1.spec_decode.block.proposer import BlockDraftProposer


def _tiny_speculators_dflash2_raw(
    *, sample_from_anchor: bool = True, sliding_window: int = 16
) -> dict:
    return {
        "architectures": ["DFlash2DraftModel"],
        "speculators_model_type": "dflash2",
        "aux_hidden_state_layer_ids": [0, 5, 7, 8],
        "block_size": 6,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "draft_vocab_size": 96,
        "mask_token_id": 80,
        "sample_from_anchor": sample_from_anchor,
        "selector_rank": 16,
        "selector_top_k": 8,
        "sliding_window_non_causal": True,
        "speculators_config": {
            "algorithm": "dflash2",
            "default_proposal_method": "greedy",
            "proposal_methods": [{"proposal_type": "greedy", "speculative_tokens": 6}],
            "verifier": {
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "name_or_path": "tiny-inkling2",
            },
        },
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": 96,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "sliding_window": sliding_window,
            "use_sliding_window": True,
            "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        },
    }


def _save_dflash2_checkpoint(
    tmp_path: Path, raw: dict, target_raw: dict, *, seed: int = 11
) -> DFlash2DraftModel:
    mx.random.seed(seed)
    meta = parse_dflash2_config(raw, target_config=target_raw)
    draft = DFlash2DraftModel(meta.config)
    tensors = {}
    for name, val in tree_flatten(draft.parameters()):
        arr = (
            np.random.default_rng(seed + len(tensors)).standard_normal(val.shape) * 0.08
        ).astype(np.float16)
        key = name.removesuffix(".weight") if "codebook.weight" in name else name
        tensors[key] = arr
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return load_dflash2(tmp_path, target_config=target_raw)


def _reference_dflash2_proposals(
    draft: DFlash2DraftModel,
    anchor: int,
    packed_hidden: mx.array,
    *,
    num_draft_tokens: int,
    sample_from_anchor: bool,
    proposal_vocab_size: int,
) -> np.ndarray:
    """Unpaged reference over mlx-vlm's DFlash2 layers + candidate selector."""
    cache = draft.make_cache()
    extra = 0 if sample_from_anchor else 1
    mask_count = num_draft_tokens + extra - 1
    anchor_arr = mx.array([[anchor]], dtype=mx.int32)
    inputs = (
        anchor_arr
        if mask_count == 0
        else mx.concatenate(
            [
                anchor_arr,
                mx.full(
                    (1, mask_count), int(draft.config.mask_token_id), dtype=mx.int32
                ),
            ],
            axis=1,
        )
    )
    hidden = draft._hidden(inputs, packed_hidden, cache)[
        :, extra : extra + num_draft_tokens
    ]
    logits = draft._logits(hidden)[..., :proposal_vocab_size]
    out = draft.candidate_selector.select(
        hidden,
        logits,
        mx.array([anchor], dtype=mx.int32),
        lambda s: mx.argmax(s, axis=-1),
    )
    mx.eval(out)
    return np.array(out)[0]


def _tiny_inkling2_target() -> tuple[dict, nn.Module]:
    target_raw = _tiny_raw_config()
    target = LanguageModel(TextConfig.from_dict(target_raw["text_config"]))
    mx.random.seed(19)
    # Boost padded vocabulary rows (80..95, including mask_token_id=80) in lm_head
    # so any failure to mask unary proposals to unpadded_vocab_size=80 is caught.
    weights = []
    for name, val in tree_flatten(target.parameters()):
        tensor = (mx.random.normal(val.shape) * 0.08).astype(
            mx.float32 if _keep_target_fp32(name) else mx.float16
        )
        if name == "lm_head.weight":
            pad_boost = mx.concatenate(
                [mx.zeros((80, val.shape[1])), mx.ones((16, val.shape[1])) * 5.0],
                axis=0,
            ).astype(tensor.dtype)
            tensor = tensor + pad_boost
        weights.append((name, tensor))
    target.load_weights(weights)
    target.eval()
    mx.eval(target.parameters())
    return target_raw, target


def _tiny_native_dflash2_raw(*, sliding_window: int = 16) -> dict:
    """The native (mlx-vlm) checkpoint layout, as in incoai/Inkling-2-Mini-DFlash2."""
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 96,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "is_causal": False,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": sliding_window,
        "use_sliding_window": True,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        "dflash_config": {
            "block_size": 6,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 80,
            "selector_rank": 16,
            "selector_top_k": 8,
            "selector_softcap_mode": "after_correction",
            "final_logit_softcapping": 30.0,
            "target_layer_ids": [1, 4, 7, 8],
        },
    }


def _assert_paged_matches_mlx_vlm(
    spec, draft, target_raw, *, lengths, widths, sample_from_anchor
):
    features_by_req = [
        [
            (mx.random.normal((1, length, 128)) * 0.2).astype(mx.float16)
            for _ in range(4)
        ]
        for length in lengths
    ]
    anchors = [13, 41, 22][: len(lengths)]
    for width in widths:
        expected = [
            _reference_dflash2_proposals(
                draft,
                anchor,
                mx.concatenate(feats, axis=-1),
                num_draft_tokens=width,
                sample_from_anchor=sample_from_anchor,
                proposal_vocab_size=80,
            )
            for anchor, feats in zip(anchors, features_by_req, strict=True)
        ]
        proposer = BlockDraftProposer(
            spec, num_draft_tokens=width, controller=SpeculativeDecodeController()
        )
        num_groups = bind_to_inkling2_groups(proposer, target_raw, torch.float16)
        proposed = propose_after_prefixes(
            proposer, num_groups, features_by_req, anchors, width
        )
        assert proposed is not None
        assert all(max(tokens) < 80 for tokens in proposed.draft_token_ids)
        for got, want in zip(proposed.draft_token_ids, expected, strict=True):
            np.testing.assert_array_equal(got, want)


def test_parser_accepts_vllm_serialized_inkling2_target():
    """vLLM serializes the target as inkling2_model with an unpadded vocab_size."""
    target = Inkling2LoopMMConfig(**_tiny_raw_config()).to_dict()
    assert target["text_config"]["model_type"] == "inkling2_model"
    assert target["text_config"]["vocab_size"] == 80
    meta = parse_dflash2_config(_tiny_speculators_dflash2_raw(), target_config=target)
    assert meta.proposal_vocab_size == 80
    assert max(meta.capture_layer_ids) == 8  # a loop visit past num_hidden_layers=4


def test_paged_dflash2_uses_per_query_sliding_window(tmp_path: Path):
    """DFlash2 disables block-anchored windows and ignores prefix rows older than W - 1."""
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(
        tmp_path, _tiny_native_dflash2_raw(sliding_window=8), target_raw
    )
    spec = dflash2_spec(draft, target_model=target)

    mx.random.seed(31)
    feats = [
        (mx.random.normal((1, 12, 128)) * 0.25).astype(mx.float16) for _ in range(4)
    ]
    perturbed = [
        mx.concatenate(
            [(mx.random.normal((1, 5, 128)) * 5.0).astype(mx.float16), f[:, 5:, :]],
            axis=1,
        )
        for f in feats
    ]
    proposer = BlockDraftProposer(
        spec, num_draft_tokens=5, controller=SpeculativeDecodeController()
    )
    num_groups = bind_to_inkling2_groups(proposer, target_raw, torch.float16)
    proposed = propose_after_prefixes(
        proposer, num_groups, [feats, perturbed], [13, 13], 5
    )
    assert proposed is not None
    np.testing.assert_array_equal(
        proposed.draft_token_ids[0], proposed.draft_token_ids[1]
    )


@pytest.mark.parametrize(
    ("raw", "sample_from_anchor", "widths"),
    [
        (_tiny_speculators_dflash2_raw(sample_from_anchor=True), True, (6, 5, 1)),
        (_tiny_speculators_dflash2_raw(sample_from_anchor=False), False, (5, 2)),
        (_tiny_native_dflash2_raw(), False, (5, 2)),
    ],
    ids=["speculators_anchor_first", "speculators_mask_only", "native_mask_only"],
)
def test_paged_dflash2_matches_unpaged_mlx_vlm_on_inkling2(
    tmp_path: Path, raw: dict, sample_from_anchor: bool, widths: tuple[int, ...]
):
    """Below the sliding window, paged drafts match mlx-vlm for each layout."""
    target_raw, target = _tiny_inkling2_target()
    draft = _save_dflash2_checkpoint(tmp_path, raw, target_raw)
    spec = dflash2_spec(draft, target_model=target)
    _assert_paged_matches_mlx_vlm(
        spec,
        draft,
        target_raw,
        lengths=(7, 5),
        widths=widths,
        sample_from_anchor=sample_from_anchor,
    )


@pytest.mark.parametrize("sample_from_anchor", [True, False])
def test_draft_block_fits_the_lookahead_vllm_reserves(
    tmp_path: Path, sample_from_anchor: bool
):
    """vLLM reserves K slots for anchor-first blocks and K + 1 for mask-only."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

    target_raw, target = _tiny_inkling2_target()
    raw = _tiny_speculators_dflash2_raw(sample_from_anchor=sample_from_anchor)
    draft = _save_dflash2_checkpoint(tmp_path, raw, target_raw)
    head = dflash2_spec(draft, target_model=target).head
    fake_spec = SimpleNamespace(
        num_speculative_tokens=5,
        prefill_context_kv_only=False,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                dflash_config={"sample_from_anchor": sample_from_anchor}
            )
        ),
    )
    reserved = DFlash2SpeculatorConfig(fake_spec).num_lookahead_tokens
    assert head.block_width(5) == reserved


def test_draft_projects_through_a_gguf_target_head(tmp_path: Path):
    """A bias-free GGUF head keeps its blocks outside MLX's parameters; mlx-vlm
    still binds it as the draft's head, not the tied embeddings."""
    from tests.test_gguf_wrappers import _RecordingTensor
    from vllm_metal.gguf.wrappers import GGUFLinear

    target_raw, target = _tiny_inkling2_target()
    target.lm_head = GGUFLinear(_RecordingTensor(out_features=96, in_features=128))
    draft = _save_dflash2_checkpoint(tmp_path, _tiny_native_dflash2_raw(), target_raw)

    dflash2_spec(draft, target_model=target)

    assert draft.lm_head is target.lm_head


def test_modelopt_nvfp4_draft_loads_and_drafts(tmp_path: Path):
    """Meta's NVFP4 assistant packs its linears as ModelOpt W4A16 NVFP4 beside a
    one-file index; each linear scales its output by its tensor scale. A NaN
    block scale is refused although the packed bytes are integers."""
    from safetensors.torch import save_file as save_torch

    target_raw, target = _tiny_inkling2_target()
    raw = {
        **_tiny_native_dflash2_raw(),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        },
    }
    draft = DFlash2DraftModel(
        parse_dflash2_config(raw, target_config=target_raw).config
    )
    tensors, dequantized = {}, {}
    for name, module in draft.named_modules():
        if isinstance(module, nn.Linear) and not name.startswith("candidate_selector"):
            q, scales = mx.quantize(
                module.weight / 0.5, group_size=16, bits=4, mode="nvfp4"
            )
            dequantized[name] = (
                mx.dequantize(q, scales, group_size=16, bits=4, mode="nvfp4") * 0.5
            )
            tensors[f"{name}.weight"] = torch.from_numpy(np.array(q).view(np.uint8))
            tensors[f"{name}.weight_scale"] = torch.from_numpy(np.array(scales)).view(
                torch.float8_e4m3fn
            )
            tensors[f"{name}.weight_scale_2"] = torch.tensor(0.5)
    for name, value in tree_flatten(draft.parameters()):
        if name.removesuffix(".weight") not in dequantized:
            key = name.removesuffix(".weight") if "codebook.weight" in name else name
            tensors[key] = torch.from_numpy(np.array(value.astype(mx.float16)))
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    save_torch(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )

    draft = load_dflash2(tmp_path, target_config=target_raw)

    x = mx.random.normal((3, 4 * 128)).astype(mx.float16)
    np.testing.assert_allclose(
        np.array(draft.fc(x)), np.array(x @ dequantized["fc"].T), atol=2e-2, rtol=2e-2
    )
    _assert_paged_matches_mlx_vlm(
        dflash2_spec(draft, target_model=target),
        draft,
        target_raw,
        lengths=(7, 5),
        widths=(5,),
        sample_from_anchor=False,
    )

    tensors["fc.weight_scale"].view(torch.uint8)[0, 0] = 0x7F  # E4M3 NaN
    save_torch(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="non-finite"):
        load_dflash2(tmp_path, target_config=target_raw)


def test_dflash2_swa_eviction_and_prefix_hit_match_full_attention(tmp_path: Path):
    """DFlash2 with SlidingWindowManager matches full-attention paged DFlash2
    past window eviction and across a prefix-cache hit with leading null blocks."""
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
    from vllm.v1.request import Request

    from tests.stub_runner import _grouping_config
    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import PrefillRequest, RequestState
    from vllm_metal.v1.spec_decode.proposer import ProposeContext

    target_raw, target = _tiny_inkling2_target()
    # Window=16 with block_size=8 and prompt length 44 crosses multiple SWA
    # evictions (blocks 0..2 evicted to null_block=0).
    draft = _save_dflash2_checkpoint(
        tmp_path, _tiny_native_dflash2_raw(sliding_window=16), target_raw
    )
    spec = dflash2_spec(draft, target_model=target)
    width = 5

    def build_proposer(*, allow_sliding_window: bool):
        proposer = BlockDraftProposer(
            spec,
            num_draft_tokens=width,
            controller=SpeculativeDecodeController(),
            enable_prefix_caching=True,
        )
        target_spec = AttentionSpec(
            block_size=8, num_kv_heads=1, head_size=128, dtype=torch.float16
        )
        layer_configs: dict[str, KVCacheLayerConfig] = {
            "layers.0.self_attn": (
                SlidingWindowManager.layer_config(target_spec, sliding_window=16)
                if allow_sliding_window
                else FullAttentionManager.layer_config(target_spec)
            ),
            "layers.1.self_attn": FullAttentionManager.layer_config(target_spec),
        }
        layer_configs.update(
            proposer.kv_layer_configs(8, allow_sliding_window=allow_sliding_window)
        )
        grouping = _grouping_config(8, 128)
        kv_cfg = get_kv_cache_config_from_groups(
            grouping, get_kv_cache_groups(grouping, layer_configs), num_blocks=64
        )
        kv_cfg.kv_cache_layout = "LBNHC"
        storage = KVCacheStorage(kv_cfg)
        for tensor in storage.tensors.values():
            assert not tensor[0].any()
            tensor[1:].fill_(float("nan"))
        draft_groups = tuple(
            dict.fromkeys(
                idx
                for name in proposer.layer_names
                for idx, group in enumerate(kv_cfg.kv_cache_groups)
                if name in group.layer_names
            )
        )
        proposer.bind_cache(storage, group_index=draft_groups, max_model_len=64)
        manager = KVCacheManager(
            kv_cfg,
            max_model_len=64,
            scheduler_block_size=8,
            hash_block_size=8,
            enable_caching=True,
            num_hash_lookahead_tokens=0,
        )
        return proposer, manager, draft_groups

    init_none_hash(sha256)
    swa_proposer, swa_manager, swa_draft_groups = build_proposer(
        allow_sliding_window=True
    )
    full_proposer, full_manager, _ = build_proposer(allow_sliding_window=False)

    mx.random.seed(71)
    feats = [
        (mx.random.normal((1, 44, 128)) * 0.25).astype(mx.float16) for _ in range(4)
    ]
    tail = [
        (mx.random.normal((1, 4, 128)) * 0.25).astype(mx.float16) for _ in range(4)
    ]
    full_r2 = [
        mx.concatenate([f[:, :40, :], t], axis=1)
        for f, t in zip(feats, tail, strict=True)
    ]
    anchor = 19

    def make_req(req_id: str, tokens: list[int]) -> Request:
        return Request(
            req_id,
            tokens,
            SamplingParams(temperature=0.0, max_tokens=16),
            None,
            block_hasher=get_request_block_hasher(8, sha256, num_hash_lookahead_tokens=0),
        )

    def run_single_shot(proposer, manager, req_id: str, tokens: list[int], req_feats):
        req = make_req(req_id, tokens)
        assert (
            manager.allocate_slots(req, len(tokens), num_lookahead_tokens=width + 1)
            is not None
        )
        block_ids = [list(g) for g in manager.get_blocks(req_id).get_block_ids()]
        state = RequestState(
            token_ids=[*tokens, anchor],
            prompt_len=len(tokens),
            sampling_params=req.sampling_params,
            block_ids=block_ids,
        )
        proposed = proposer.propose(
            ProposeContext(
                target_hidden_states=None,
                target_aux_hidden_states=tuple(f[0] for f in req_feats),
                decode_reqs=[],
                decode_segments=[],
                decode_token_ids=[],
                prefill_reqs=[
                    PrefillRequest(
                        req_id=req_id,
                        token_ids=list(tokens),
                        sampling_params=req.sampling_params,
                        block_ids=block_ids,
                        generator=None,
                        prompt_len=len(tokens),
                        start_pos=0,
                        full_prompt_token_ids=None,
                    )
                ],
                prefill_token_ids=[anchor],
                prefill_result_modes=["final"],
                request_states={req_id: state},
                cu_seqlens=[0, len(tokens)],
                num_decode_segments=0,
                num_speculative_tokens=width,
                finished_req_ids=set(),
            )
        )
        manager.free(req)
        proposer.release_requests({req_id})
        assert proposed is not None
        return proposed.draft_token_ids[0]

    expected_r1 = run_single_shot(
        full_proposer, full_manager, "ref1", list(range(1, 45)), feats
    )
    expected_r2 = run_single_shot(
        full_proposer,
        full_manager,
        "ref2",
        list(range(1, 41)) + [70, 71, 72, 73],
        full_r2,
    )

    # Request 1 on SWA: chunked prefill of 44 tokens in chunks of 16, 16, 12 so
    # remove_skipped_blocks evicts earlier SWA blocks mid-prefill.
    req1 = make_req("r1", list(range(1, 45)))
    pos = 0
    for chunk in (16, 16, 12):
        assert (
            swa_manager.allocate_slots(req1, chunk, num_lookahead_tokens=width + 1)
            is not None
        )
        final = pos + chunk == 44
        block_ids = [list(g) for g in swa_manager.get_blocks("r1").get_block_ids()]
        state = RequestState(
            token_ids=list(req1.prompt_token_ids[: pos + chunk])
            + ([anchor] if final else []),
            prompt_len=44,
            sampling_params=req1.sampling_params,
            block_ids=block_ids,
        )
        ctx = ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=tuple(f[0, pos : pos + chunk] for f in feats),
            decode_reqs=[],
            decode_segments=[],
            decode_token_ids=[],
            prefill_reqs=[
                PrefillRequest(
                    req_id="r1",
                    token_ids=list(req1.prompt_token_ids[pos : pos + chunk]),
                    sampling_params=req1.sampling_params,
                    block_ids=block_ids,
                    generator=None,
                    prompt_len=44 if final else None,
                    start_pos=pos,
                    full_prompt_token_ids=None,
                )
            ],
            prefill_token_ids=[anchor],
            prefill_result_modes=["final" if final else "intermediate"],
            request_states={"r1": state},
            cu_seqlens=[0, chunk],
            num_decode_segments=0,
            num_speculative_tokens=width,
            finished_req_ids=set(),
        )
        proposed = swa_proposer.propose(ctx)
        if final:
            assert proposed is not None
            # Confirm earlier blocks were evicted to null_block=0 in the SWA group.
            assert block_ids[swa_draft_groups[0]][0] == 0
            np.testing.assert_array_equal(proposed.draft_token_ids[0], expected_r1)
        else:
            assert proposed is None
        pos += chunk
        req1.num_computed_tokens = pos
    swa_manager.free(req1)
    swa_proposer.release_requests({"r1"})

    # Request 2 on SWA: shares the first 40 tokens (prefix hit with leading
    # null_block=0 entries in the SWA draft group) + 4 fresh tail tokens.
    req2 = make_req("r2", list(range(1, 41)) + [70, 71, 72, 73])
    cached, hit, _ = swa_manager.get_computed_blocks(req2)
    assert hit == 40
    assert (
        swa_manager.allocate_slots(
            req2,
            4,
            num_new_computed_tokens=hit,
            new_computed_blocks=cached,
            num_lookahead_tokens=width + 1,
        )
        is not None
    )
    block_ids_r2 = [list(g) for g in swa_manager.get_blocks("r2").get_block_ids()]
    assert block_ids_r2[swa_draft_groups[0]][0] == 0
    state_r2 = RequestState(
        token_ids=[*req2.prompt_token_ids, anchor],
        prompt_len=44,
        sampling_params=req2.sampling_params,
        block_ids=block_ids_r2,
    )
    proposed_r2 = swa_proposer.propose(
        ProposeContext(
            target_hidden_states=None,
            target_aux_hidden_states=tuple(t[0] for t in tail),
            decode_reqs=[],
            decode_segments=[],
            decode_token_ids=[],
            prefill_reqs=[
                PrefillRequest(
                    req_id="r2",
                    token_ids=[70, 71, 72, 73],
                    sampling_params=req2.sampling_params,
                    block_ids=block_ids_r2,
                    generator=None,
                    prompt_len=44,
                    start_pos=hit,
                    full_prompt_token_ids=None,
                )
            ],
            prefill_token_ids=[anchor],
            prefill_result_modes=["final"],
            request_states={"r2": state_r2},
            cu_seqlens=[0, 4],
            num_decode_segments=0,
            num_speculative_tokens=width,
            finished_req_ids=set(),
        )
    )
    assert proposed_r2 is not None
    np.testing.assert_array_equal(proposed_r2.draft_token_ids[0], expected_r2)
