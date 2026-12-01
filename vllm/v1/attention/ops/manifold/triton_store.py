# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV paged store and dequantization ops (CUDA, XPU, and CPU)."""
from __future__ import annotations

import torch

from vllm.v1.attention.ops.manifold.format import (
    F8,
    F8_MAX,
    LM_DELTA,
    ManifoldPreset,
    get_lloyd_max_codebook,
    pack_bits,
    slot_offsets,
    slot_size,
    unpack_bits,
)


def _to_scale_bytes(t: torch.Tensor, fp16_scales: bool) -> torch.Tensor:
    """Convert float32 tensor ``[...]`` to uint8 bytes ``[..., sc_bytes]``."""
    if fp16_scales:
        q = t.clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
        return q.view(torch.uint8).reshape(*t.shape, 2)
    q = t.clamp(-F8_MAX, F8_MAX).to(F8).contiguous()
    return q.view(torch.uint8).reshape(*t.shape, 1)


def _from_scale_bytes(b: torch.Tensor, fp16_scales: bool) -> torch.Tensor:
    """Convert uint8 bytes ``[..., sc_bytes]`` back to float32 tensor ``[...]``."""
    if fp16_scales:
        return b.contiguous().view(torch.float16).squeeze(-1).float()
    return b.contiguous().view(F8).squeeze(-1).float()


def _quantize_rotated_tensor(
    x_rot: torch.Tensor,  # (N, Hk, D) float32
    bits: int,
    fp16_scales: bool,
    scale_mode: str,  # "rms" (keys) or "unbiased" (values)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lloyd-Max quantize Hadamard-rotated vectors with exact per-token (mu, sc).

    Returns ``(packed_codes[N, Hk, D*b//8], mu_bytes[N, Hk, sb], sc_bytes[N, Hk, sb])``.
    """
    cb, thr = get_lloyd_max_codebook(bits, x_rot.device)
    mu = x_rot.mean(dim=-1, keepdim=True)
    xc = x_rot - mu
    std = xc.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
    z = xc / std
    codes = torch.bucketize(z.contiguous(), thr)
    q_z = cb[codes]

    if scale_mode == "rms":
        # Energy-matched (RMS) scale: preserves ||k||_2 with 0 extra norm bytes
        q_rms = q_z.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
        sc = std / q_rms
    elif scale_mode == "unbiased":
        # Unbiased value scale: s_unbiased = s_OLS / (1 - delta_b)
        num = (xc * q_z).mean(dim=-1, keepdim=True)
        den = q_z.pow(2).mean(dim=-1, keepdim=True).add(1e-12)
        sc = (num / den) / (1.0 - LM_DELTA[bits])
    else:
        sc = std

    packed = pack_bits(codes, bits)
    mu_b = _to_scale_bytes(mu.squeeze(-1), fp16_scales)
    sc_b = _to_scale_bytes(sc.squeeze(-1), fp16_scales)
    return packed, mu_b, sc_b


def manifold_store(
    key: torch.Tensor,  # (N, Hk, D)
    value: torch.Tensor,  # (N, Hk, D)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    slot_mapping: torch.Tensor,  # (N,) int64/int32, -1 for padding
    H_mat: torch.Tensor,  # (D, D) orthonormal Hadamard
    preset: ManifoldPreset,
) -> None:
    """Rotate K & V by H_D, Lloyd-Max quantize, and scatter-store into paged kv_cache."""
    valid_mask = slot_mapping >= 0
    if not bool(valid_mask.all()):
        idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        key = key[idx]
        value = value[idx]
        slot_mapping = slot_mapping[idx]

    N, Hk, D = key.shape
    ss = kv_cache.shape[-1]
    expected_ss = slot_size(D, preset)
    if ss < expected_ss:
        raise ValueError(f"kv_cache slot_size={ss} < expected {expected_ss} for {preset.name}")

    H = H_mat.to(device=key.device, dtype=torch.float32)
    k_rot = torch.matmul(key.float(), H)
    v_rot = torch.matmul(value.float(), H)

    k_codes, k_mu_b, k_sc_b = _quantize_rotated_tensor(
        k_rot, preset.k_bits, preset.fp16_scales, scale_mode="rms"
    )
    v_codes, v_mu_b, v_sc_b = _quantize_rotated_tensor(
        v_rot,
        preset.v_bits,
        preset.fp16_scales,
        scale_mode=("unbiased" if preset.v_unbiased else "rms"),
    )

    slots = torch.zeros((N, Hk, ss), device=key.device, dtype=torch.uint8)
    offs = slot_offsets(D, preset)
    slots[:, :, offs["k_codes"][0] : offs["k_codes"][1]] = k_codes
    slots[:, :, offs["k_mu"][0] : offs["k_mu"][1]] = k_mu_b
    slots[:, :, offs["k_sc"][0] : offs["k_sc"][1]] = k_sc_b
    slots[:, :, offs["v_codes"][0] : offs["v_codes"][1]] = v_codes
    slots[:, :, offs["v_mu"][0] : offs["v_mu"][1]] = v_mu_b
    slots[:, :, offs["v_sc"][0] : offs["v_sc"][1]] = v_sc_b

    flat_cache = kv_cache.view(-1, Hk, ss)
    flat_cache.index_copy_(0, slot_mapping.long(), slots)


def manifold_dequant_slots(
    slots: torch.Tensor,  # (..., Hk, slot_size) uint8
    head_dim: int,
    H_mat: torch.Tensor,  # (D, D)
    preset: ManifoldPreset,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize packed ManifoldKV slots back to ``(K, V)`` of shape ``(..., Hk, D)``."""
    offs = slot_offsets(head_dim, preset)
    cb_k, _ = get_lloyd_max_codebook(preset.k_bits, slots.device)
    cb_v, _ = get_lloyd_max_codebook(preset.v_bits, slots.device)

    k_c = unpack_bits(slots[..., offs["k_codes"][0] : offs["k_codes"][1]], preset.k_bits, head_dim)
    k_mu = _from_scale_bytes(slots[..., offs["k_mu"][0] : offs["k_mu"][1]], preset.fp16_scales)
    k_sc = _from_scale_bytes(slots[..., offs["k_sc"][0] : offs["k_sc"][1]], preset.fp16_scales)

    v_c = unpack_bits(slots[..., offs["v_codes"][0] : offs["v_codes"][1]], preset.v_bits, head_dim)
    v_mu = _from_scale_bytes(slots[..., offs["v_mu"][0] : offs["v_mu"][1]], preset.fp16_scales)
    v_sc = _from_scale_bytes(slots[..., offs["v_sc"][0] : offs["v_sc"][1]], preset.fp16_scales)

    k_rot = cb_k[k_c] * k_sc.unsqueeze(-1) + k_mu.unsqueeze(-1)
    v_rot = cb_v[v_c] * v_sc.unsqueeze(-1) + v_mu.unsqueeze(-1)

    H = H_mat.to(device=slots.device, dtype=torch.float32)
    k = torch.matmul(k_rot, H).to(out_dtype)
    v = torch.matmul(v_rot, H).to(out_dtype)
    return k, v


def manifold_dequant_kv(
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table: torch.Tensor,  # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,  # (B,) int32
    head_dim: int,
    H_mat: torch.Tensor,
    preset: ManifoldPreset,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Gather & dequantize per-sequence ``(K_b, V_b)`` tensors of shape ``(seq_len_b, Hk, D)``."""
    block_size = kv_cache.shape[1]
    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for b in range(seq_lens.shape[0]):
        L = int(seq_lens[b].item())
        if L == 0:
            Hk = kv_cache.shape[2]
            ks.append(torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype))
            vs.append(torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype))
            continue
        n_blk = (L + block_size - 1) // block_size
        blks = block_table[b, :n_blk].long()
        # (n_blk * block_size, Hk, ss) -> slice [:L]
        raw = kv_cache[blks].reshape(n_blk * block_size, kv_cache.shape[2], kv_cache.shape[3])[:L]
        kb, vb = manifold_dequant_slots(raw, head_dim, H_mat, preset, out_dtype=out_dtype)
        ks.append(kb)
        vs.append(vb)
    return ks, vs


def manifold_mla_store(
    c_kv: torch.Tensor,  # (N, kv_lora_rank) e.g. (N, 512)
    k_pe: torch.Tensor,  # (N, k_pe_dim) e.g. (N, 64)
    mla_cache: torch.Tensor,  # (num_blocks, block_size, slot_size) uint8
    slot_mapping: torch.Tensor,  # (N,)
    H_mat: torch.Tensor,  # (kv_lora_rank, kv_lora_rank)
    bits: int = 5,
    fp16_scales: bool = True,
) -> None:
    """Pack MLA latent ``c_kv`` (Hadamard + Lloyd-Max) + exact BF16 ``k_pe`` into paged cache."""
    valid_mask = slot_mapping >= 0
    if not bool(valid_mask.all()):
        idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        c_kv = c_kv[idx]
        k_pe = k_pe[idx]
        slot_mapping = slot_mapping[idx]

    N, D_lat = c_kv.shape
    D_pe = k_pe.shape[-1]
    ss = mla_cache.shape[-1]
    H = H_mat.to(device=c_kv.device, dtype=torch.float32)
    c_rot = torch.matmul(c_kv.float(), H).unsqueeze(1)  # (N, 1, D_lat)
    c_codes, c_mu_b, c_sc_b = _quantize_rotated_tensor(
        c_rot, bits, fp16_scales, scale_mode="rms"
    )
    c_cb = (D_lat * bits) // 8
    sb = 2 if fp16_scales else 1
    kpe_b = k_pe.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(N, D_pe * 2)

    slots = torch.zeros((N, ss), device=c_kv.device, dtype=torch.uint8)
    slots[:, :c_cb] = c_codes[:, 0, :]
    slots[:, c_cb : c_cb + sb] = c_mu_b[:, 0, :]
    slots[:, c_cb + sb : c_cb + 2 * sb] = c_sc_b[:, 0, :]
    slots[:, c_cb + 2 * sb : c_cb + 2 * sb + D_pe * 2] = kpe_b

    mla_cache.view(-1, ss).index_copy_(0, slot_mapping.long(), slots)


def manifold_mla_dequant(
    slots: torch.Tensor,  # (..., slot_size) uint8
    H_mat: torch.Tensor,  # (kv_lora_rank, kv_lora_rank)
    kv_lora_rank: int = 512,
    k_pe_dim: int = 64,
    bits: int = 5,
    fp16_scales: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize packed MLA slots back to ``(c_kv[..., kv_lora_rank], k_pe[..., k_pe_dim])``."""
    c_cb = (kv_lora_rank * bits) // 8
    sb = 2 if fp16_scales else 1
    cb, _ = get_lloyd_max_codebook(bits, slots.device)
    codes = unpack_bits(slots[..., :c_cb], bits, kv_lora_rank)
    mu = _from_scale_bytes(slots[..., c_cb : c_cb + sb], fp16_scales)
    sc = _from_scale_bytes(slots[..., c_cb + sb : c_cb + 2 * sb], fp16_scales)
    c_rot = cb[codes] * sc.unsqueeze(-1) + mu.unsqueeze(-1)
    H = H_mat.to(device=slots.device, dtype=torch.float32)
    c_kv = torch.matmul(c_rot, H).to(out_dtype)
    k_pe = (
        slots[..., c_cb + 2 * sb : c_cb + 2 * sb + k_pe_dim * 2]
        .contiguous()
        .view(torch.bfloat16)
        .to(out_dtype)
    )
    return c_kv, k_pe
