# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit & parity tests for the in-tree vLLM ManifoldKV backend and ops."""
from __future__ import annotations

import math

import pytest
import torch

from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.ops.manifold import (
    MANIFOLD_PRESETS,
    get_manifold_preset,
    manifold_dequant_kv,
    manifold_mla_dequant,
    manifold_mla_store,
    manifold_paged_decode_attention,
    manifold_store,
    mla_slot_size,
    pack_bits,
    slot_size,
    unpack_bits,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
)


def _hadamard(d: int, device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(d)).to(device)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def test_registry_and_kv_quant_mode():
    for name in MANIFOLD_PRESETS:
        assert STR_DTYPE_TO_TORCH_DTYPE[name] is torch.uint8
        mode = get_kv_quant_mode(name)
        assert mode.is_manifold
        assert mode != KVQuantMode.NONE
    assert AttentionBackendEnum.MANIFOLD_KV.value.endswith("ManifoldAttentionBackend")


@pytest.mark.parametrize("bits", [2, 3, 4, 5])
@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_bit_pack_unpack_roundtrip(bits: int, head_dim: int):
    dev = _device()
    torch.manual_seed(bits * 100 + head_dim)
    codes = torch.randint(0, 1 << bits, (4, 8, head_dim), device=dev, dtype=torch.long)
    packed = pack_bits(codes, bits)
    assert packed.shape == (4, 8, (head_dim * bits) // 8)
    unpacked = unpack_bits(packed, bits, head_dim)
    assert torch.equal(codes, unpacked)


@pytest.mark.parametrize(
    "preset_name,head_dim",
    [
        ("manifold_2b2b", 128),
        ("manifold_2b2b", 256),
        ("manifold_3b2b", 128),
        ("manifold_4b4b", 128),
        ("manifold_5b4b_fp16", 256),
        ("manifold_5b5b_fp16", 128),
        ("manifold_5b5b_fp16", 256),
    ],
)
def test_store_dequant_and_paged_decode_parity(preset_name: str, head_dim: int):
    """Verify fused paged decode (Triton on CUDA / PyTorch on XPU) matches exact dequant SDPA."""
    dev = _device()
    torch.manual_seed(42)
    preset = get_manifold_preset(preset_name)
    B, Hq, Hk = 2, 8, 2
    block_size = 16
    seq_lens = torch.tensor([37, 25], device=dev, dtype=torch.int32)
    max_blks = 4
    num_blocks = 12
    ss = slot_size(head_dim, preset)
    kv_cache = torch.zeros((num_blocks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    H = _hadamard(head_dim, dev)

    block_table = torch.tensor([[2, 5, 0, 9], [1, 7, 3, 4]], device=dev, dtype=torch.int32)
    # Scatter-store tokens for both sequences
    for b in range(B):
        L = int(seq_lens[b].item())
        k = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.float16)
        v = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.float16)
        slots = []
        for pos in range(L):
            blk = int(block_table[b, pos // block_size].item())
            slots.append(blk * block_size + (pos % block_size))
        slot_mapping = torch.tensor(slots, device=dev, dtype=torch.int64)
        manifold_store(k, v, kv_cache, slot_mapping, H, preset)

    query = torch.randn((B, Hq, head_dim), device=dev, dtype=torch.float16)
    scale = 1.0 / math.sqrt(head_dim)
    sinks = torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5

    # Run fused paged decode (uses Triton on CUDA for 2b2b & 5b5b_fp16)
    out_fused = manifold_paged_decode_attention(
        query, kv_cache, block_table, seq_lens, H, preset, scale, sinks=sinks
    )

    # Independent reference via explicit dequantize + PyTorch attention
    ks, vs = manifold_dequant_kv(kv_cache, block_table, seq_lens, head_dim, H, preset, out_dtype=torch.float32)
    g = Hq // Hk
    for b in range(B):
        kh = ks[b].transpose(0, 1).repeat_interleave(g, dim=0)
        vh = vs[b].transpose(0, 1).repeat_interleave(g, dim=0)
        logits = torch.bmm(query[b].float().unsqueeze(1), kh.transpose(1, 2)).squeeze(1) * scale
        probs = torch.softmax(torch.cat([logits, sinks.view(Hq, 1)], dim=-1), dim=-1)[:, :-1]
        ref_b = torch.bmm(probs.unsqueeze(1), vh).squeeze(1).to(query.dtype)
        max_diff = (out_fused[b].float() - ref_b.float()).abs().max().item()
        assert max_diff < 2e-2, f"{preset_name} D={head_dim} max_diff={max_diff}"


@pytest.mark.parametrize("bits,fp16_scales", [(2, False), (5, True)])
def test_mla_store_dequant_hy4_geometry(bits: int, fp16_scales: bool):
    """Verify Hy4-flash MLA latent geometry (kv_lora_rank=512 + k_pe=64)."""
    dev = _device()
    torch.manual_seed(77)
    N, D_lat, D_pe = 32, 512, 64
    block_size = 16
    ss = mla_slot_size(D_lat, D_pe, bits=bits, fp16_scales=fp16_scales)
    mla_cache = torch.zeros((4, block_size, ss), device=dev, dtype=torch.uint8)
    H = _hadamard(D_lat, dev)
    c_kv = torch.randn((N, D_lat), device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn((N, D_pe), device=dev, dtype=torch.bfloat16)
    slot_mapping = torch.arange(N, device=dev, dtype=torch.int64)

    manifold_mla_store(c_kv, k_pe, mla_cache, slot_mapping, H, bits=bits, fp16_scales=fp16_scales)
    c_hat, kpe_hat = manifold_mla_dequant(
        mla_cache.view(-1, ss)[:N], H, kv_lora_rank=D_lat, k_pe_dim=D_pe, bits=bits, fp16_scales=fp16_scales
    )
    assert torch.equal(k_pe, kpe_hat)
    rel_mse = (c_kv.float() - c_hat.float()).pow(2).mean().item() / c_kv.float().pow(2).mean().item()
    assert rel_mse < (0.15 if bits == 2 else 0.005), f"MLA {bits}b rel_mse={rel_mse}"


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
        # 2b2b must be > 7x smaller than FP16 (4*256*2 = 1024 B/head)
        if name == "manifold_2b2b":
            assert cust.state_content_bytes <= 140
        if name == "manifold_5b5b_fp16":
            assert cust.state_content_bytes <= 336


def test_manifold_mla_backend_decode():
    """Verify ManifoldMLABackend shape + ManifoldMLAImpl absorbed decode on Hy4-flash geometry."""
    from vllm.v1.attention.backends.mla.manifold_mla import (
        ManifoldMLABackend,
        ManifoldMLAImpl,
    )

    dev = _device()
    torch.manual_seed(123)
    B, Hq, D_lat, D_pe, L, block_size = 2, 16, 512, 64, 40, 16
    shape = ManifoldMLABackend.get_kv_cache_shape(8, block_size, 1, D_lat + D_pe, "manifold_5b5b_fp16")
    mla_cache = torch.zeros(shape, device=dev, dtype=torch.uint8)
    impl = ManifoldMLAImpl(
        num_heads=Hq, head_size=D_lat + D_pe, scale=1.0 / math.sqrt(D_lat + D_pe),
        kv_cache_dtype="manifold_5b5b_fp16",
    )
    bt = torch.tensor([[0, 2, 5], [1, 3, 6]], device=dev, dtype=torch.int32)
    sl = torch.tensor([L, L - 7], device=dev, dtype=torch.int32)
    c_refs, pe_refs = [], []
    for b in range(B):
        Lb = int(sl[b].item())
        c = torch.randn((Lb, D_lat), device=dev, dtype=torch.bfloat16)
        pe = torch.randn((Lb, D_pe), device=dev, dtype=torch.bfloat16)
        c_refs.append(c)
        pe_refs.append(pe)
        slots = [int(bt[b, p // block_size].item()) * block_size + (p % block_size) for p in range(Lb)]
        impl.store_latent(c, pe, mla_cache, torch.tensor(slots, device=dev, dtype=torch.int64))

    q_nope = torch.randn((B, Hq, D_lat), device=dev, dtype=torch.bfloat16)
    q_pe = torch.randn((B, Hq, D_pe), device=dev, dtype=torch.bfloat16)
    out = impl.decode_mla(q_nope, q_pe, mla_cache, bt, sl)
    assert out.shape == (B, Hq, D_lat)
    # Check relative error vs exact BF16 absorbed MLA decode
    for b in range(B):
        logits = (torch.matmul(q_nope[b].float(), c_refs[b].float().T) + torch.matmul(q_pe[b].float(), pe_refs[b].float().T)) * impl.scale
        ref_b = torch.matmul(torch.softmax(logits, dim=-1), c_refs[b].float())
        rel_mse = (out[b].float() - ref_b).pow(2).mean().item() / ref_b.pow(2).mean().item()
        assert rel_mse < 0.01, f"MLA 5b decode rel_mse={rel_mse}"

