# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit & parity tests for the in-tree vLLM ManifoldKV backend and ops."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.ops.manifold import (
    MANIFOLD_PRESETS,
    build_rht_matrix,
    get_manifold_preset,
    manifold_dequant_kv,
    manifold_dequant_slots,
    manifold_paged_decode_attention,
    manifold_store,
    pack_bits,
    slot_size,
    unpack_bits,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def test_registry_and_kv_quant_mode():
    assert set(MANIFOLD_PRESETS.keys()) == {"manifold_2b2b", "manifold_5b5b_fp16"}
    for name in MANIFOLD_PRESETS:
        assert STR_DTYPE_TO_TORCH_DTYPE[name] is torch.uint8
        mode = get_kv_quant_mode(name)
        assert mode.is_manifold
        assert mode != KVQuantMode.NONE
    assert AttentionBackendEnum.MANIFOLD_KV.value.endswith("ManifoldAttentionBackend")
    assert not hasattr(AttentionBackendEnum, "MANIFOLD_MLA")


def test_rht_orthonormality_and_dc_spreading():
    dev = _device()
    for d in (64, 128, 256):
        R = build_rht_matrix(d, dev)
        eye = torch.eye(d, device=dev, dtype=torch.float32)
        assert (R @ R.T - eye).abs().max().item() < 1e-5
        assert (R.T @ R - eye).abs().max().item() < 1e-5
        ones = torch.ones((1, d), device=dev, dtype=torch.float32)
        rot = ones @ R
        assert rot.abs().max().item() < 0.5 * math.sqrt(d)


@pytest.mark.parametrize("bits", [2, 5])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_bit_pack_unpack_roundtrip(bits: int, head_dim: int):
    dev = _device()
    torch.manual_seed(bits * 100 + head_dim)
    codes = torch.randint(0, 1 << bits, (4, 8, head_dim), device=dev, dtype=torch.long)
    packed = pack_bits(codes, bits)
    assert packed.shape == (4, 8, (head_dim * bits) // 8)
    unpacked = unpack_bits(packed, bits, head_dim)
    assert torch.equal(codes, unpacked)


@pytest.mark.parametrize("preset_name", ["manifold_2b2b", "manifold_5b5b_fp16"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_triton_vs_pytorch_store_parity_and_padding_slots(preset_name: str, head_dim: int):
    """Fused Triton store must match CPU reference and preserve -1 padding slots."""
    dev = _device()
    torch.manual_seed(17)
    preset = get_manifold_preset(preset_name)
    N, Hk = 24, 4
    ss = slot_size(head_dim, preset)
    R = build_rht_matrix(head_dim, dev)

    k = torch.randn((N, Hk, head_dim), device=dev, dtype=torch.float16) * 2.0
    v = torch.randn((N, Hk, head_dim), device=dev, dtype=torch.float16) * 2.0
    slots = torch.arange(N, device=dev, dtype=torch.int64)
    slots[3] = -1
    slots[11] = -1

    cache_triton = torch.full((2, 16, Hk, ss), 0xA5, device=dev, dtype=torch.uint8)
    cache_cpu = torch.full((2, 16, Hk, ss), 0xA5, device="cpu", dtype=torch.uint8)

    manifold_store(k, v, cache_triton, slots, R, preset)
    manifold_store(k.cpu(), v.cpu(), cache_cpu, slots.cpu(), R.cpu(), preset)

    assert (cache_triton.view(-1, Hk, ss)[3] == 0xA5).all()
    assert (cache_triton.view(-1, Hk, ss)[11] == 0xA5).all()
    assert (cache_cpu.view(-1, Hk, ss)[3] == 0xA5).all()

    valid = torch.tensor([i for i in range(N) if i not in (3, 11)], device=dev, dtype=torch.long)
    k_t, v_t = manifold_dequant_slots(cache_triton.view(-1, Hk, ss)[valid], head_dim, R, preset)
    k_r, v_r = manifold_dequant_slots(cache_cpu.to(dev).view(-1, Hk, ss)[valid], head_dim, R, preset)
    assert (k_t - k_r).abs().max().item() < 2e-2, f"{preset_name} K store mismatch"
    assert (v_t - v_r).abs().max().item() < 2e-2, f"{preset_name} V store mismatch"


@pytest.mark.parametrize(
    "preset_name,head_dim",
    [
        ("manifold_2b2b", 128),
        ("manifold_2b2b", 256),
        ("manifold_5b5b_fp16", 128),
        ("manifold_5b5b_fp16", 256),
    ],
)
def test_store_dequant_and_paged_decode_parity_and_exact_error(preset_name: str, head_dim: int):
    """Verify fused paged decode matches dequant SDPA AND stays bounded vs unquantized K/V."""
    dev = _device()
    torch.manual_seed(42)
    preset = get_manifold_preset(preset_name)
    B, Hq, Hk = 2, 8, 2
    block_size = 16
    seq_lens = torch.tensor([37, 25], device=dev, dtype=torch.int32)
    num_blocks = 12
    ss = slot_size(head_dim, preset)
    kv_cache = torch.zeros((num_blocks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    R = build_rht_matrix(head_dim, dev)

    block_table = torch.tensor([[2, 5, 0, 9], [1, 7, 3, 4]], device=dev, dtype=torch.int32)
    k_raw_list, v_raw_list = [], []
    for b in range(B):
        L = int(seq_lens[b].item())
        k = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.float16)
        v = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.float16)
        k_raw_list.append(k)
        v_raw_list.append(v)
        slots = [
            int(block_table[b, pos // block_size].item()) * block_size + (pos % block_size)
            for pos in range(L)
        ]
        manifold_store(k, v, kv_cache, torch.tensor(slots, device=dev, dtype=torch.int64), R, preset)

    query = torch.randn((B, Hq, head_dim), device=dev, dtype=torch.float16)
    scale = 1.0 / math.sqrt(head_dim)
    sinks = torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5

    out_fused = manifold_paged_decode_attention(
        query, kv_cache, block_table, seq_lens, R, preset, scale, sinks=sinks
    )

    ks, vs = manifold_dequant_kv(
        kv_cache, block_table, seq_lens, head_dim, R, preset, out_dtype=torch.float32
    )
    g = Hq // Hk
    for b in range(B):
        kh = ks[b].transpose(0, 1).repeat_interleave(g, dim=0)
        vh = vs[b].transpose(0, 1).repeat_interleave(g, dim=0)
        logits = torch.bmm(query[b].float().unsqueeze(1), kh.transpose(1, 2)).squeeze(1) * scale
        probs = torch.softmax(torch.cat([logits, sinks.view(Hq, 1)], dim=-1), dim=-1)[:, :-1]
        ref_b = torch.bmm(probs.unsqueeze(1), vh).squeeze(1).to(query.dtype)
        max_diff = (out_fused[b].float() - ref_b.float()).abs().max().item()
        assert max_diff < 2e-2, f"{preset_name} D={head_dim} max_diff={max_diff}"

        kh_exact = k_raw_list[b].float().transpose(0, 1).repeat_interleave(g, dim=0)
        vh_exact = v_raw_list[b].float().transpose(0, 1).repeat_interleave(g, dim=0)
        logits_ex = torch.bmm(query[b].float().unsqueeze(1), kh_exact.transpose(1, 2)).squeeze(1) * scale
        probs_ex = torch.softmax(torch.cat([logits_ex, sinks.view(Hq, 1)], dim=-1), dim=-1)[:, :-1]
        exact_b = torch.bmm(probs_ex.unsqueeze(1), vh_exact).squeeze(1)
        rel_err = (out_fused[b].float() - exact_b).pow(2).mean().item() / exact_b.pow(2).mean().item()
        max_rel = 0.015 if preset.k_bits == 5 else 0.30
        assert rel_err < max_rel, f"{preset_name} D={head_dim} exact rel_err={rel_err}"


@pytest.mark.parametrize("sliding_window,use_sinks", [(None, False), (16, False), (None, True), (16, True)])
def test_streaming_prefill_mixed_continuation_swa_sinks(sliding_window: int | None, use_sinks: bool):
    """Verify P0-1 mixed prefill + P0-3 streaming tiled attention with SWA and sinks."""
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl

    dev = _device()
    torch.manual_seed(99)
    Hq, Hk, D, block_size = 8, 2, 128, 16
    sinks = torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5 if use_sinks else None
    impl = ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=1.0 / math.sqrt(D),
        num_kv_heads=Hk,
        sliding_window=sliding_window,
        kv_cache_dtype="manifold_5b5b_fp16",
        sinks=sinks,
    )
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, dev)
    ss = slot_size(D, "manifold_5b5b_fp16")
    kv_cache = torch.zeros((6, block_size, Hk, ss), device=dev, dtype=torch.uint8)

    # Req 1 has 24 cached prefix tokens across blocks 2 & 3 (slots 32..55)
    k_prefix = torch.randn((24, Hk, D), device=dev, dtype=torch.float16)
    v_prefix = torch.randn((24, Hk, D), device=dev, dtype=torch.float16)
    impl._store_kv(k_prefix, v_prefix, kv_cache, torch.arange(32, 56, device=dev, dtype=torch.int64), layer)

    # Req 0: 32 first-chunk tokens (blocks 0 & 1); Req 1: 8 continuation tokens (slots 56..63)
    q0 = torch.randn((32, Hq, D), device=dev, dtype=torch.float16)
    k0 = torch.randn((32, Hk, D), device=dev, dtype=torch.float16)
    v0 = torch.randn((32, Hk, D), device=dev, dtype=torch.float16)
    q1 = torch.randn((8, Hq, D), device=dev, dtype=torch.float16)
    k1 = torch.randn((8, Hk, D), device=dev, dtype=torch.float16)
    v1 = torch.randn((8, Hk, D), device=dev, dtype=torch.float16)

    q_all = torch.cat([q0, q1], dim=0)
    k_all = torch.cat([k0, k1], dim=0)
    v_all = torch.cat([v0, v1], dim=0)
    cur_slots = torch.cat(
        [
            torch.arange(0, 32, device=dev, dtype=torch.int64),
            torch.arange(56, 64, device=dev, dtype=torch.int64),
        ]
    )
    impl._store_kv(k_all, v_all, kv_cache, cur_slots, layer)

    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 32, 40], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 32, 40], dtype=torch.int32),
        seq_lens=torch.tensor([32, 32], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([32, 32], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32),
        max_query_len=32,
        max_seq_len=32,
    )

    out = impl._prefill_attention(
        q_all, k_all, v_all, kv_cache, meta, layer._tq_Pi, layer._tq_centroids, layer._tq_PiT, layer
    )

    k1_full = torch.cat([k_prefix, k1], dim=0).float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    v1_full = torch.cat([v_prefix, v1], dim=0).float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits = torch.bmm(q1.float().transpose(0, 1), k1_full.transpose(1, 2)) * impl.scale
    q_pos = torch.arange(24, 32, device=dev)[:, None]
    k_pos = torch.arange(32, device=dev)[None, :]
    mask = k_pos <= q_pos
    if sliding_window is not None:
        mask = mask & (k_pos >= (q_pos - sliding_window + 1))
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    if sinks is not None:
        probs = torch.softmax(torch.cat([logits, sinks.view(Hq, 1, 1).expand(Hq, 8, 1)], dim=-1), dim=-1)[..., :-1]
    else:
        probs = torch.softmax(logits, dim=-1)
    ref1 = torch.bmm(probs, v1_full).transpose(0, 1)
    rel_err = (out[32:40].float() - ref1).pow(2).mean().item() / ref1.pow(2).mean().item()
    assert rel_err < 0.02, f"sw={sliding_window} sinks={use_sinks} rel_err={rel_err}"


def test_unsupported_features_raise():
    from vllm.v1.attention.backends.manifold_attn import (
        ManifoldAttentionBackend,
        ManifoldAttentionImpl,
    )

    assert ManifoldAttentionBackend.supports_head_size(128)
    assert ManifoldAttentionBackend.supports_head_size(256)
    assert not ManifoldAttentionBackend.supports_head_size(192)

    with pytest.raises(NotImplementedError):
        ManifoldAttentionImpl(8, 128, 0.1, logits_soft_cap=30.0)
    with pytest.raises(NotImplementedError):
        ManifoldAttentionImpl(8, 128, 0.1, alibi_slopes=[0.1] * 8)
    with pytest.raises(ValueError):
        ManifoldAttentionImpl(8, 192, 0.1)


def test_customize_spec_page_size():
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionBackend

    for name in MANIFOLD_PRESETS:
        spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=4,
            head_size=256,
            dtype=torch.uint8,
            kv_quant_mode=get_kv_quant_mode(name),
        )
        cust = ManifoldAttentionBackend.customize_spec(spec)
        assert cust.state_content_bytes == slot_size(256, name)
        if name == "manifold_2b2b":
            assert cust.state_content_bytes == 132
        if name == "manifold_5b5b_fp16":
            assert cust.state_content_bytes == 324
