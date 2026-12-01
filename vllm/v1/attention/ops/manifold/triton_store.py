# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV paged store and dequantization ops (fused Triton for 2b & 5b on CUDA/XPU)."""
from __future__ import annotations

import torch

from vllm.v1.attention.ops.manifold.format import (
    LM_DELTA,
    ManifoldPreset,
    get_lloyd_max_codebook,
    pack_bits,
    slot_offsets,
    slot_size,
    unpack_bits,
)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _manifold_store_2b_kernel(
        k_rot_ptr,  # (N, Hk, D) fp32
        v_rot_ptr,  # (N, Hk, D) fp32
        kv_cache_ptr,  # (total_slots, Hk, slot_size) uint8
        slot_mapping_ptr,  # (N,) int64/int32
        cb_ptr,  # (4,) fp32
        thr_ptr,  # (3,) fp32
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        INV_ONE_MINUS_DELTA: tl.constexpr,
    ):
        """Fused graph-safe 2-bit Lloyd-Max quantize + pack + scatter store (zero host sync)."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)

        c0 = tl.load(cb_ptr + 0)
        c1 = tl.load(cb_ptr + 1)
        c2 = tl.load(cb_ptr + 2)
        c3 = tl.load(cb_ptr + 3)
        t0 = tl.load(thr_ptr + 0)
        t1 = tl.load(thr_ptr + 1)
        t2 = tl.load(thr_ptr + 2)

        slot_base = kv_cache_ptr + slot * stride_cs + pid_h * stride_ch

        # --- Keys (RMS-matched scale, 0 extra norm bytes) ---
        kb = k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh
        x0 = tl.load(kb + offs_p * 4 + 0)
        x1 = tl.load(kb + offs_p * 4 + 1)
        x2 = tl.load(kb + offs_p * 4 + 2)
        x3 = tl.load(kb + offs_p * 4 + 3)
        mu = tl.sum(x0 + x1 + x2 + x3, axis=0) / HEAD_DIM
        x0 -= mu
        x1 -= mu
        x2 -= mu
        x3 -= mu
        std = tl.sqrt(tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0) / HEAD_DIM + 1e-12)
        inv_std = 1.0 / std
        z0 = x0 * inv_std
        z1 = x1 * inv_std
        z2 = x2 * inv_std
        z3 = x3 * inv_std
        q0 = (z0 >= t0).to(tl.uint32) + (z0 >= t1).to(tl.uint32) + (z0 >= t2).to(tl.uint32)
        q1 = (z1 >= t0).to(tl.uint32) + (z1 >= t1).to(tl.uint32) + (z1 >= t2).to(tl.uint32)
        q2 = (z2 >= t0).to(tl.uint32) + (z2 >= t1).to(tl.uint32) + (z2 >= t2).to(tl.uint32)
        q3 = (z3 >= t0).to(tl.uint32) + (z3 >= t1).to(tl.uint32) + (z3 >= t2).to(tl.uint32)
        qv0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
        qv1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
        qv2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
        qv3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
        q_rms = tl.sqrt(tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=0) / HEAD_DIM + 1e-12)
        k_sc = tl.minimum(tl.maximum(std / q_rms, -65504.0), 65504.0)
        k_mu = tl.minimum(tl.maximum(mu, -65504.0), 65504.0)
        packed_k = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8)
        tl.store(slot_base + K_OFF + offs_p, packed_k)
        tl.store((slot_base + KMU_OFF).to(tl.pointer_type(tl.float16)), k_mu.to(tl.float16))
        tl.store((slot_base + KSC_OFF).to(tl.pointer_type(tl.float16)), k_sc.to(tl.float16))

        # --- Values (unbiased scale s_OLS / (1 - delta_2)) ---
        vb = v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh
        y0 = tl.load(vb + offs_p * 4 + 0)
        y1 = tl.load(vb + offs_p * 4 + 1)
        y2 = tl.load(vb + offs_p * 4 + 2)
        y3 = tl.load(vb + offs_p * 4 + 3)
        vmu = tl.sum(y0 + y1 + y2 + y3, axis=0) / HEAD_DIM
        y0 -= vmu
        y1 -= vmu
        y2 -= vmu
        y3 -= vmu
        vstd = tl.sqrt(tl.sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3, axis=0) / HEAD_DIM + 1e-12)
        inv_vstd = 1.0 / vstd
        vz0 = y0 * inv_vstd
        vz1 = y1 * inv_vstd
        vz2 = y2 * inv_vstd
        vz3 = y3 * inv_vstd
        vq0 = (vz0 >= t0).to(tl.uint32) + (vz0 >= t1).to(tl.uint32) + (vz0 >= t2).to(tl.uint32)
        vq1 = (vz1 >= t0).to(tl.uint32) + (vz1 >= t1).to(tl.uint32) + (vz1 >= t2).to(tl.uint32)
        vq2 = (vz2 >= t0).to(tl.uint32) + (vz2 >= t1).to(tl.uint32) + (vz2 >= t2).to(tl.uint32)
        vq3 = (vz3 >= t0).to(tl.uint32) + (vz3 >= t1).to(tl.uint32) + (vz3 >= t2).to(tl.uint32)
        vv0 = tl.where(vq0 == 0, c0, tl.where(vq0 == 1, c1, tl.where(vq0 == 2, c2, c3)))
        vv1 = tl.where(vq1 == 0, c0, tl.where(vq1 == 1, c1, tl.where(vq1 == 2, c2, c3)))
        vv2 = tl.where(vq2 == 0, c0, tl.where(vq2 == 1, c1, tl.where(vq2 == 2, c2, c3)))
        vv3 = tl.where(vq3 == 0, c0, tl.where(vq3 == 1, c1, tl.where(vq3 == 2, c2, c3)))
        num = tl.sum(y0 * vv0 + y1 * vv1 + y2 * vv2 + y3 * vv3, axis=0)
        den = tl.sum(vv0 * vv0 + vv1 * vv1 + vv2 * vv2 + vv3 * vv3, axis=0) + 1e-12
        v_sc = tl.minimum(tl.maximum((num / den) * INV_ONE_MINUS_DELTA, -65504.0), 65504.0)
        v_mu = tl.minimum(tl.maximum(vmu, -65504.0), 65504.0)
        packed_v = (vq0 | (vq1 << 2) | (vq2 << 4) | (vq3 << 6)).to(tl.uint8)
        tl.store(slot_base + V_OFF + offs_p, packed_v)
        tl.store((slot_base + VMU_OFF).to(tl.pointer_type(tl.float16)), v_mu.to(tl.float16))
        tl.store((slot_base + VSC_OFF).to(tl.pointer_type(tl.float16)), v_sc.to(tl.float16))

    @triton.jit
    def _bsearch_5b(z, thr_ptr):
        """5-step branchless binary search over 31 sorted thresholds -> [0..31]."""
        lo = tl.zeros_like(z).to(tl.int32)
        t15 = tl.load(thr_ptr + 15)
        lo = tl.where(z >= t15, lo + 16, lo)
        idx = tl.minimum(lo + 7, 30)
        lo = tl.where(z >= tl.load(thr_ptr + idx), lo + 8, lo)
        idx = tl.minimum(lo + 3, 30)
        lo = tl.where(z >= tl.load(thr_ptr + idx), lo + 4, lo)
        idx = tl.minimum(lo + 1, 30)
        lo = tl.where(z >= tl.load(thr_ptr + idx), lo + 2, lo)
        idx = tl.minimum(lo, 30)
        lo = tl.where((lo < 31) & (z >= tl.load(thr_ptr + idx)), lo + 1, lo)
        return lo

    @triton.jit
    def _manifold_store_5b_kernel(
        k_rot_ptr,  # (N, Hk, D) fp32
        v_rot_ptr,  # (N, Hk, D) fp32
        kv_cache_ptr,  # (total_slots, Hk, slot_size) uint8
        slot_mapping_ptr,  # (N,) int64/int32
        cb_ptr,  # (32,) fp32
        thr_ptr,  # (31,) fp32
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        INV_ONE_MINUS_DELTA: tl.constexpr,
    ):
        """Fused graph-safe 5-bit FP16-scale quantize + pack + scatter store (zero host sync)."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return

        N_GRP: tl.constexpr = HEAD_DIM // 8
        g = tl.arange(0, N_GRP)
        slot_base = kv_cache_ptr + slot * stride_cs + pid_h * stride_ch

        # --- Keys ---
        kb = k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh
        x0 = tl.load(kb + g * 8 + 0)
        x1 = tl.load(kb + g * 8 + 1)
        x2 = tl.load(kb + g * 8 + 2)
        x3 = tl.load(kb + g * 8 + 3)
        x4 = tl.load(kb + g * 8 + 4)
        x5 = tl.load(kb + g * 8 + 5)
        x6 = tl.load(kb + g * 8 + 6)
        x7 = tl.load(kb + g * 8 + 7)
        mu = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0) / HEAD_DIM
        x0 -= mu; x1 -= mu; x2 -= mu; x3 -= mu
        x4 -= mu; x5 -= mu; x6 -= mu; x7 -= mu
        std = tl.sqrt(
            tl.sum(x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 + x5*x5 + x6*x6 + x7*x7, axis=0) / HEAD_DIM
            + 1e-12
        )
        inv_std = 1.0 / std
        q0 = _bsearch_5b(x0 * inv_std, thr_ptr)
        q1 = _bsearch_5b(x1 * inv_std, thr_ptr)
        q2 = _bsearch_5b(x2 * inv_std, thr_ptr)
        q3 = _bsearch_5b(x3 * inv_std, thr_ptr)
        q4 = _bsearch_5b(x4 * inv_std, thr_ptr)
        q5 = _bsearch_5b(x5 * inv_std, thr_ptr)
        q6 = _bsearch_5b(x6 * inv_std, thr_ptr)
        q7 = _bsearch_5b(x7 * inv_std, thr_ptr)
        qv0 = tl.load(cb_ptr + q0); qv1 = tl.load(cb_ptr + q1)
        qv2 = tl.load(cb_ptr + q2); qv3 = tl.load(cb_ptr + q3)
        qv4 = tl.load(cb_ptr + q4); qv5 = tl.load(cb_ptr + q5)
        qv6 = tl.load(cb_ptr + q6); qv7 = tl.load(cb_ptr + q7)
        q_rms = tl.sqrt(
            tl.sum(qv0*qv0 + qv1*qv1 + qv2*qv2 + qv3*qv3 + qv4*qv4 + qv5*qv5 + qv6*qv6 + qv7*qv7, axis=0) / HEAD_DIM
            + 1e-12
        )
        k_sc = tl.minimum(tl.maximum(std / q_rms, -65504.0), 65504.0)
        k_mu = tl.minimum(tl.maximum(mu, -65504.0), 65504.0)
        kw = (
            q0.to(tl.int64)
            | (q1.to(tl.int64) << 5)
            | (q2.to(tl.int64) << 10)
            | (q3.to(tl.int64) << 15)
            | (q4.to(tl.int64) << 20)
            | (q5.to(tl.int64) << 25)
            | (q6.to(tl.int64) << 30)
            | (q7.to(tl.int64) << 35)
        )
        tl.store(slot_base + K_OFF + g * 5 + 0, (kw & 0xFF).to(tl.uint8))
        tl.store(slot_base + K_OFF + g * 5 + 1, ((kw >> 8) & 0xFF).to(tl.uint8))
        tl.store(slot_base + K_OFF + g * 5 + 2, ((kw >> 16) & 0xFF).to(tl.uint8))
        tl.store(slot_base + K_OFF + g * 5 + 3, ((kw >> 24) & 0xFF).to(tl.uint8))
        tl.store(slot_base + K_OFF + g * 5 + 4, ((kw >> 32) & 0xFF).to(tl.uint8))
        tl.store((slot_base + KMU_OFF).to(tl.pointer_type(tl.float16)), k_mu.to(tl.float16))
        tl.store((slot_base + KSC_OFF).to(tl.pointer_type(tl.float16)), k_sc.to(tl.float16))

        # --- Values (unbiased scale s_OLS / (1 - delta_5)) ---
        vb = v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh
        y0 = tl.load(vb + g * 8 + 0)
        y1 = tl.load(vb + g * 8 + 1)
        y2 = tl.load(vb + g * 8 + 2)
        y3 = tl.load(vb + g * 8 + 3)
        y4 = tl.load(vb + g * 8 + 4)
        y5 = tl.load(vb + g * 8 + 5)
        y6 = tl.load(vb + g * 8 + 6)
        y7 = tl.load(vb + g * 8 + 7)
        vmu = tl.sum(y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7, axis=0) / HEAD_DIM
        y0 -= vmu; y1 -= vmu; y2 -= vmu; y3 -= vmu
        y4 -= vmu; y5 -= vmu; y6 -= vmu; y7 -= vmu
        vstd = tl.sqrt(
            tl.sum(y0*y0 + y1*y1 + y2*y2 + y3*y3 + y4*y4 + y5*y5 + y6*y6 + y7*y7, axis=0) / HEAD_DIM
            + 1e-12
        )
        inv_vstd = 1.0 / vstd
        vq0 = _bsearch_5b(y0 * inv_vstd, thr_ptr)
        vq1 = _bsearch_5b(y1 * inv_vstd, thr_ptr)
        vq2 = _bsearch_5b(y2 * inv_vstd, thr_ptr)
        vq3 = _bsearch_5b(y3 * inv_vstd, thr_ptr)
        vq4 = _bsearch_5b(y4 * inv_vstd, thr_ptr)
        vq5 = _bsearch_5b(y5 * inv_vstd, thr_ptr)
        vq6 = _bsearch_5b(y6 * inv_vstd, thr_ptr)
        vq7 = _bsearch_5b(y7 * inv_vstd, thr_ptr)
        vv0 = tl.load(cb_ptr + vq0); vv1 = tl.load(cb_ptr + vq1)
        vv2 = tl.load(cb_ptr + vq2); vv3 = tl.load(cb_ptr + vq3)
        vv4 = tl.load(cb_ptr + vq4); vv5 = tl.load(cb_ptr + vq5)
        vv6 = tl.load(cb_ptr + vq6); vv7 = tl.load(cb_ptr + vq7)
        num = tl.sum(y0*vv0 + y1*vv1 + y2*vv2 + y3*vv3 + y4*vv4 + y5*vv5 + y6*vv6 + y7*vv7, axis=0)
        den = tl.sum(vv0*vv0 + vv1*vv1 + vv2*vv2 + vv3*vv3 + vv4*vv4 + vv5*vv5 + vv6*vv6 + vv7*vv7, axis=0) + 1e-12
        v_sc = tl.minimum(tl.maximum((num / den) * INV_ONE_MINUS_DELTA, -65504.0), 65504.0)
        v_mu = tl.minimum(tl.maximum(vmu, -65504.0), 65504.0)
        vw = (
            vq0.to(tl.int64)
            | (vq1.to(tl.int64) << 5)
            | (vq2.to(tl.int64) << 10)
            | (vq3.to(tl.int64) << 15)
            | (vq4.to(tl.int64) << 20)
            | (vq5.to(tl.int64) << 25)
            | (vq6.to(tl.int64) << 30)
            | (vq7.to(tl.int64) << 35)
        )
        tl.store(slot_base + V_OFF + g * 5 + 0, (vw & 0xFF).to(tl.uint8))
        tl.store(slot_base + V_OFF + g * 5 + 1, ((vw >> 8) & 0xFF).to(tl.uint8))
        tl.store(slot_base + V_OFF + g * 5 + 2, ((vw >> 16) & 0xFF).to(tl.uint8))
        tl.store(slot_base + V_OFF + g * 5 + 3, ((vw >> 24) & 0xFF).to(tl.uint8))
        tl.store(slot_base + V_OFF + g * 5 + 4, ((vw >> 32) & 0xFF).to(tl.uint8))
        tl.store((slot_base + VMU_OFF).to(tl.pointer_type(tl.float16)), v_mu.to(tl.float16))
        tl.store((slot_base + VSC_OFF).to(tl.pointer_type(tl.float16)), v_sc.to(tl.float16))


def _to_fp16_bytes(t: torch.Tensor) -> torch.Tensor:
    q = t.clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
    return q.view(torch.uint8).reshape(*t.shape, 2)


def _from_fp16_bytes(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).squeeze(-1).float()


def _quantize_rotated_tensor(
    x_rot: torch.Tensor,  # (N, Hk, D) float32
    bits: int,
    scale_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cb, thr = get_lloyd_max_codebook(bits, x_rot.device)
    mu = x_rot.mean(dim=-1, keepdim=True)
    xc = x_rot - mu
    std = xc.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
    z = xc / std
    codes = torch.bucketize(z.contiguous(), thr)
    q_z = cb[codes]
    if scale_mode == "rms":
        q_rms = q_z.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
        sc = std / q_rms
    elif scale_mode == "unbiased":
        num = (xc * q_z).mean(dim=-1, keepdim=True)
        den = q_z.pow(2).mean(dim=-1, keepdim=True).add(1e-12)
        sc = (num / den) / (1.0 - LM_DELTA[bits])
    else:
        sc = std
    return pack_bits(codes, bits), _to_fp16_bytes(mu.squeeze(-1)), _to_fp16_bytes(sc.squeeze(-1))


def manifold_store(
    key: torch.Tensor,  # (N, Hk, D)
    value: torch.Tensor,  # (N, Hk, D)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    slot_mapping: torch.Tensor,  # (N,) int64/int32, -1 for padding
    R_mat: torch.Tensor,  # (D, D) orthonormal RHT matrix (x @ R_mat)
    preset: ManifoldPreset,
) -> None:
    """Rotate K & V by RHT, Lloyd-Max quantize, and scatter-store into paged kv_cache."""
    N, Hk, D = key.shape
    if N == 0:
        return
    ss = kv_cache.shape[-1]
    expected_ss = slot_size(D, preset)
    if ss < expected_ss:
        raise ValueError(f"kv_cache slot_size={ss} < expected {expected_ss} for {preset.name}")
    assert kv_cache.is_contiguous(), "kv_cache must be contiguous"

    R = R_mat.to(device=key.device, dtype=torch.float32)
    k_rot = torch.matmul(key.float(), R).contiguous()
    v_rot = torch.matmul(value.float(), R).contiguous()
    flat_cache = kv_cache.view(-1, Hk, ss)

    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0 and preset.k_bits == preset.v_bits:
        cb, thr = get_lloyd_max_codebook(preset.k_bits, key.device)
        offs = slot_offsets(D, preset)
        kernel = _manifold_store_2b_kernel if preset.k_bits == 2 else _manifold_store_5b_kernel
        kernel[(N, Hk)](
            k_rot,
            v_rot,
            flat_cache,
            slot_mapping.contiguous(),
            cb,
            thr,
            k_rot.stride(0),
            k_rot.stride(1),
            v_rot.stride(0),
            v_rot.stride(1),
            flat_cache.stride(0),
            flat_cache.stride(1),
            K_OFF=offs["k_codes"][0],
            KMU_OFF=offs["k_mu"][0],
            KSC_OFF=offs["k_sc"][0],
            V_OFF=offs["v_codes"][0],
            VMU_OFF=offs["v_mu"][0],
            VSC_OFF=offs["v_sc"][0],
            HEAD_DIM=D,
            INV_ONE_MINUS_DELTA=(1.0 / (1.0 - LM_DELTA[preset.v_bits])) if preset.v_unbiased else 1.0,
        )
        return

    # CPU reference fallback
    k_codes, k_mu_b, k_sc_b = _quantize_rotated_tensor(k_rot, preset.k_bits, scale_mode="rms")
    v_codes, v_mu_b, v_sc_b = _quantize_rotated_tensor(
        v_rot, preset.v_bits, scale_mode=("unbiased" if preset.v_unbiased else "rms")
    )
    slots = torch.zeros((N, Hk, ss), device=key.device, dtype=torch.uint8)
    offs = slot_offsets(D, preset)
    slots[:, :, offs["k_codes"][0] : offs["k_codes"][1]] = k_codes
    slots[:, :, offs["k_mu"][0] : offs["k_mu"][1]] = k_mu_b
    slots[:, :, offs["k_sc"][0] : offs["k_sc"][1]] = k_sc_b
    slots[:, :, offs["v_codes"][0] : offs["v_codes"][1]] = v_codes
    slots[:, :, offs["v_mu"][0] : offs["v_mu"][1]] = v_mu_b
    slots[:, :, offs["v_sc"][0] : offs["v_sc"][1]] = v_sc_b

    valid_idx = (slot_mapping >= 0).nonzero(as_tuple=False).squeeze(-1)
    if valid_idx.numel() > 0:
        flat_cache.index_copy_(0, slot_mapping[valid_idx].long(), slots[valid_idx])


def manifold_dequant_slots(
    slots: torch.Tensor,  # (..., Hk, slot_size) uint8
    head_dim: int,
    R_mat: torch.Tensor,  # (D, D) forward RHT matrix; inverse is R_mat.T
    preset: ManifoldPreset,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize packed ManifoldKV slots back to ``(K, V)`` of shape ``(..., Hk, D)``."""
    offs = slot_offsets(head_dim, preset)
    cb_k, _ = get_lloyd_max_codebook(preset.k_bits, slots.device)
    cb_v, _ = get_lloyd_max_codebook(preset.v_bits, slots.device)

    k_c = unpack_bits(slots[..., offs["k_codes"][0] : offs["k_codes"][1]], preset.k_bits, head_dim)
    k_mu = _from_fp16_bytes(slots[..., offs["k_mu"][0] : offs["k_mu"][1]])
    k_sc = _from_fp16_bytes(slots[..., offs["k_sc"][0] : offs["k_sc"][1]])

    v_c = unpack_bits(slots[..., offs["v_codes"][0] : offs["v_codes"][1]], preset.v_bits, head_dim)
    v_mu = _from_fp16_bytes(slots[..., offs["v_mu"][0] : offs["v_mu"][1]])
    v_sc = _from_fp16_bytes(slots[..., offs["v_sc"][0] : offs["v_sc"][1]])

    k_rot = cb_k[k_c] * k_sc.unsqueeze(-1) + k_mu.unsqueeze(-1)
    v_rot = cb_v[v_c] * v_sc.unsqueeze(-1) + v_mu.unsqueeze(-1)

    R_T = R_mat.to(device=slots.device, dtype=torch.float32).T.contiguous()
    k = torch.matmul(k_rot, R_T).to(out_dtype)
    v = torch.matmul(v_rot, R_T).to(out_dtype)
    return k, v


def manifold_dequant_kv(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
    R_mat: torch.Tensor,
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
        raw = kv_cache[blks].reshape(n_blk * block_size, kv_cache.shape[2], kv_cache.shape[3])[:L]
        kb, vb = manifold_dequant_slots(raw, head_dim, R_mat, preset, out_dtype=out_dtype)
        ks.append(kb)
        vs.append(vb)
    return ks, vs


def manifold_mla_store(
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    mla_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    R_mat: torch.Tensor,
    bits: int = 5,
    fp16_scales: bool = True,
) -> None:
    """Pack MLA latent ``c_kv`` (RHT + Lloyd-Max) + exact BF16 ``k_pe`` into paged cache."""
    N, D_lat = c_kv.shape
    if N == 0:
        return
    D_pe = k_pe.shape[-1]
    ss = mla_cache.shape[-1]
    R = R_mat.to(device=c_kv.device, dtype=torch.float32)
    c_rot = torch.matmul(c_kv.float(), R).unsqueeze(1)
    c_codes, c_mu_b, c_sc_b = _quantize_rotated_tensor(c_rot, bits, scale_mode="rms")
    c_cb = (D_lat * bits) // 8
    kpe_b = k_pe.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(N, D_pe * 2)

    slots = torch.zeros((N, ss), device=c_kv.device, dtype=torch.uint8)
    slots[:, :c_cb] = c_codes[:, 0, :]
    slots[:, c_cb : c_cb + 2] = c_mu_b[:, 0, :]
    slots[:, c_cb + 2 : c_cb + 4] = c_sc_b[:, 0, :]
    slots[:, c_cb + 4 : c_cb + 4 + D_pe * 2] = kpe_b

    valid_idx = (slot_mapping >= 0).nonzero(as_tuple=False).squeeze(-1)
    if valid_idx.numel() > 0:
        mla_cache.view(-1, ss).index_copy_(0, slot_mapping[valid_idx].long(), slots[valid_idx])


def manifold_mla_dequant(
    slots: torch.Tensor,
    R_mat: torch.Tensor,
    kv_lora_rank: int = 512,
    k_pe_dim: int = 64,
    bits: int = 5,
    fp16_scales: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize packed MLA slots back to ``(c_kv[..., kv_lora_rank], k_pe[..., k_pe_dim])``."""
    c_cb = (kv_lora_rank * bits) // 8
    cb, _ = get_lloyd_max_codebook(bits, slots.device)
    codes = unpack_bits(slots[..., :c_cb], bits, kv_lora_rank)
    mu = _from_fp16_bytes(slots[..., c_cb : c_cb + 2])
    sc = _from_fp16_bytes(slots[..., c_cb + 2 : c_cb + 4])
    c_rot = cb[codes] * sc.unsqueeze(-1) + mu.unsqueeze(-1)
    R_T = R_mat.to(device=slots.device, dtype=torch.float32).T.contiguous()
    c_kv = torch.matmul(c_rot, R_T).to(out_dtype)
    k_pe = (
        slots[..., c_cb + 4 : c_cb + 4 + k_pe_dim * 2]
        .contiguous()
        .view(torch.bfloat16)
        .to(out_dtype)
    )
    return c_kv, k_pe
