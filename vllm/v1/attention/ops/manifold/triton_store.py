# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV paged store and dequantization ops (fused Triton for 2b & 5b on CUDA/XPU)."""
from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.v1.attention.ops.manifold.format import (
    LM_DELTA,
    ManifoldPreset,
    get_lloyd_max_5b_pos,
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

logger = init_logger(__name__)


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
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
    ):
        """Fused graph-safe 2-bit ManifoldKV-v2 Lloyd-Max quantize + pack + scatter store."""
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

        # --- Keys (ManifoldKV-v2 Bussgang unbiased scale s_OLS / (1 - delta_2)) ---
        kb = k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh
        x0 = tl.load(kb + offs_p * 4 + 0)
        x1 = tl.load(kb + offs_p * 4 + 1)
        x2 = tl.load(kb + offs_p * 4 + 2)
        x3 = tl.load(kb + offs_p * 4 + 3)
        rms = tl.sqrt(tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0) / HEAD_DIM + 1e-12)
        inv_rms = 1.0 / rms
        z0 = x0 * inv_rms
        z1 = x1 * inv_rms
        z2 = x2 * inv_rms
        z3 = x3 * inv_rms
        q0 = (z0 >= t0).to(tl.uint32) + (z0 >= t1).to(tl.uint32) + (z0 >= t2).to(tl.uint32)
        q1 = (z1 >= t0).to(tl.uint32) + (z1 >= t1).to(tl.uint32) + (z1 >= t2).to(tl.uint32)
        q2 = (z2 >= t0).to(tl.uint32) + (z2 >= t1).to(tl.uint32) + (z2 >= t2).to(tl.uint32)
        q3 = (z3 >= t0).to(tl.uint32) + (z3 >= t1).to(tl.uint32) + (z3 >= t2).to(tl.uint32)
        qv0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
        qv1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
        qv2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
        qv3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
        k_num = tl.sum(x0 * qv0 + x1 * qv1 + x2 * qv2 + x3 * qv3, axis=0)
        k_den = tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=0) + 1e-12
        k_sc = tl.minimum(tl.maximum((k_num / k_den) * INV_ONE_MINUS_DELTA_K, -65504.0), 65504.0)
        packed_k = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8)
        tl.store(slot_base + K_OFF + offs_p, packed_k)
        tl.store((slot_base + KSC_OFF).to(tl.pointer_type(tl.float16)), k_sc.to(tl.float16))

        # --- Values (ManifoldKV-v2 Bussgang unbiased scale s_OLS / (1 - delta_2)) ---
        vb = v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh
        y0 = tl.load(vb + offs_p * 4 + 0)
        y1 = tl.load(vb + offs_p * 4 + 1)
        y2 = tl.load(vb + offs_p * 4 + 2)
        y3 = tl.load(vb + offs_p * 4 + 3)
        vrms = tl.sqrt(tl.sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3, axis=0) / HEAD_DIM + 1e-12)
        inv_vrms = 1.0 / vrms
        vz0 = y0 * inv_vrms
        vz1 = y1 * inv_vrms
        vz2 = y2 * inv_vrms
        vz3 = y3 * inv_vrms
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
        v_sc = tl.minimum(tl.maximum((num / den) * INV_ONE_MINUS_DELTA_V, -65504.0), 65504.0)
        packed_v = (vq0 | (vq1 << 2) | (vq2 << 4) | (vq3 << 6)).to(tl.uint8)
        tl.store(slot_base + V_OFF + offs_p, packed_v)
        tl.store((slot_base + VSC_OFF).to(tl.pointer_type(tl.float16)), v_sc.to(tl.float16))

    @triton.jit
    def _bsearch_4b(z, thr_ptr):
        """4-step branchless binary search over 15 sorted thresholds -> [0..15]."""
        lo = tl.zeros_like(z).to(tl.int32)
        lo = tl.where(z >= tl.load(thr_ptr + 7), lo + 8, lo)
        lo = tl.where(z >= tl.load(thr_ptr + tl.minimum(lo + 3, 14)), lo + 4, lo)
        lo = tl.where(z >= tl.load(thr_ptr + tl.minimum(lo + 1, 14)), lo + 2, lo)
        lo = tl.where((lo < 15) & (z >= tl.load(thr_ptr + tl.minimum(lo, 14))), lo + 1, lo)
        return lo

    @triton.jit
    def _manifold_store_4b_kernel(
        k_rot_ptr,  # (N, Hk, D) fp32
        v_rot_ptr,  # (N, Hk, D) fp32
        kv_cache_ptr,  # (total_slots, Hk, slot_size) uint8
        slot_mapping_ptr,  # (N,) int64/int32
        cb_ptr,  # (16,) fp32
        thr_ptr,  # (15,) fp32
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
    ):
        """Fused graph-safe 4-bit ManifoldKV-v2 nibble-packed quantize + scatter store."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return

        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)
        slot_base = kv_cache_ptr + slot * stride_cs + pid_h * stride_ch

        # --- Keys (Bussgang unbiased scale) ---
        kb = k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh
        x0 = tl.load(kb + offs_p * 2 + 0)
        x1 = tl.load(kb + offs_p * 2 + 1)
        rms = tl.sqrt(tl.sum(x0 * x0 + x1 * x1, axis=0) / HEAD_DIM + 1e-12)
        inv_rms = 1.0 / rms
        q0 = _bsearch_4b(x0 * inv_rms, thr_ptr)
        q1 = _bsearch_4b(x1 * inv_rms, thr_ptr)
        qv0 = tl.load(cb_ptr + q0)
        qv1 = tl.load(cb_ptr + q1)
        k_num = tl.sum(x0 * qv0 + x1 * qv1, axis=0)
        k_den = tl.sum(qv0 * qv0 + qv1 * qv1, axis=0) + 1e-12
        k_sc = tl.minimum(tl.maximum((k_num / k_den) * INV_ONE_MINUS_DELTA_K, -65504.0), 65504.0)
        packed_k = (q0 | (q1 << 4)).to(tl.uint8)
        tl.store(slot_base + K_OFF + offs_p, packed_k)
        tl.store((slot_base + KSC_OFF).to(tl.pointer_type(tl.float16)), k_sc.to(tl.float16))

        # --- Values (Bussgang unbiased scale) ---
        vb = v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh
        y0 = tl.load(vb + offs_p * 2 + 0)
        y1 = tl.load(vb + offs_p * 2 + 1)
        vrms = tl.sqrt(tl.sum(y0 * y0 + y1 * y1, axis=0) / HEAD_DIM + 1e-12)
        inv_vrms = 1.0 / vrms
        vq0 = _bsearch_4b(y0 * inv_vrms, thr_ptr)
        vq1 = _bsearch_4b(y1 * inv_vrms, thr_ptr)
        vv0 = tl.load(cb_ptr + vq0)
        vv1 = tl.load(cb_ptr + vq1)
        num = tl.sum(y0 * vv0 + y1 * vv1, axis=0)
        den = tl.sum(vv0 * vv0 + vv1 * vv1, axis=0) + 1e-12
        v_sc = tl.minimum(tl.maximum((num / den) * INV_ONE_MINUS_DELTA_V, -65504.0), 65504.0)
        packed_v = (vq0 | (vq1 << 4)).to(tl.uint8)
        tl.store(slot_base + V_OFF + offs_p, packed_v)
        tl.store((slot_base + VSC_OFF).to(tl.pointer_type(tl.float16)), v_sc.to(tl.float16))

    @triton.jit
    def _manifold_store_5b_kernel(
        k_rot_ptr,  # (N, Hk, D) fp32
        v_rot_ptr,  # (N, Hk, D) fp32
        kv_cache_ptr,  # (total_slots, Hk, slot_size) uint8
        slot_mapping_ptr,  # (N,) int64/int32
        cb_pos_ptr,  # (16,) fp32 positive magnitudes
        thr_pos_ptr,  # (15,) fp32 positive thresholds
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        INV_ONE_MINUS_DELTA_K: tl.constexpr,
        INV_ONE_MINUS_DELTA_V: tl.constexpr,
    ):
        """Fused graph-safe 4+1 sign-magnitude bit-sliced 5-bit store (0 extra bytes)."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return

        N_GRP: tl.constexpr = HEAD_DIM // 8
        HALF_D: tl.constexpr = HEAD_DIM // 2
        g = tl.arange(0, N_GRP)
        slot_base = kv_cache_ptr + slot * stride_cs + pid_h * stride_ch

        # --- Keys (4+1 sign-magnitude: D//2 mag4 bytes + D//8 sgn1 bytes) ---
        kb = k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh
        x0 = tl.load(kb + g * 8 + 0)
        x1 = tl.load(kb + g * 8 + 1)
        x2 = tl.load(kb + g * 8 + 2)
        x3 = tl.load(kb + g * 8 + 3)
        x4 = tl.load(kb + g * 8 + 4)
        x5 = tl.load(kb + g * 8 + 5)
        x6 = tl.load(kb + g * 8 + 6)
        x7 = tl.load(kb + g * 8 + 7)
        rms = tl.sqrt(
            tl.sum(x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 + x5*x5 + x6*x6 + x7*x7, axis=0) / HEAD_DIM
            + 1e-12
        )
        inv_rms = 1.0 / rms
        s0 = (x0 < 0.0).to(tl.uint32); m0 = _bsearch_4b(tl.abs(x0) * inv_rms, thr_pos_ptr)
        s1 = (x1 < 0.0).to(tl.uint32); m1 = _bsearch_4b(tl.abs(x1) * inv_rms, thr_pos_ptr)
        s2 = (x2 < 0.0).to(tl.uint32); m2 = _bsearch_4b(tl.abs(x2) * inv_rms, thr_pos_ptr)
        s3 = (x3 < 0.0).to(tl.uint32); m3 = _bsearch_4b(tl.abs(x3) * inv_rms, thr_pos_ptr)
        s4 = (x4 < 0.0).to(tl.uint32); m4 = _bsearch_4b(tl.abs(x4) * inv_rms, thr_pos_ptr)
        s5 = (x5 < 0.0).to(tl.uint32); m5 = _bsearch_4b(tl.abs(x5) * inv_rms, thr_pos_ptr)
        s6 = (x6 < 0.0).to(tl.uint32); m6 = _bsearch_4b(tl.abs(x6) * inv_rms, thr_pos_ptr)
        s7 = (x7 < 0.0).to(tl.uint32); m7 = _bsearch_4b(tl.abs(x7) * inv_rms, thr_pos_ptr)
        qv0 = tl.where(s0 != 0, -tl.load(cb_pos_ptr + m0), tl.load(cb_pos_ptr + m0))
        qv1 = tl.where(s1 != 0, -tl.load(cb_pos_ptr + m1), tl.load(cb_pos_ptr + m1))
        qv2 = tl.where(s2 != 0, -tl.load(cb_pos_ptr + m2), tl.load(cb_pos_ptr + m2))
        qv3 = tl.where(s3 != 0, -tl.load(cb_pos_ptr + m3), tl.load(cb_pos_ptr + m3))
        qv4 = tl.where(s4 != 0, -tl.load(cb_pos_ptr + m4), tl.load(cb_pos_ptr + m4))
        qv5 = tl.where(s5 != 0, -tl.load(cb_pos_ptr + m5), tl.load(cb_pos_ptr + m5))
        qv6 = tl.where(s6 != 0, -tl.load(cb_pos_ptr + m6), tl.load(cb_pos_ptr + m6))
        qv7 = tl.where(s7 != 0, -tl.load(cb_pos_ptr + m7), tl.load(cb_pos_ptr + m7))
        k_num = tl.sum(x0*qv0 + x1*qv1 + x2*qv2 + x3*qv3 + x4*qv4 + x5*qv5 + x6*qv6 + x7*qv7, axis=0)
        k_den = tl.sum(qv0*qv0 + qv1*qv1 + qv2*qv2 + qv3*qv3 + qv4*qv4 + qv5*qv5 + qv6*qv6 + qv7*qv7, axis=0) + 1e-12
        k_sc = tl.minimum(tl.maximum((k_num / k_den) * INV_ONE_MINUS_DELTA_K, -65504.0), 65504.0)
        tl.store(slot_base + K_OFF + g * 4 + 0, (m0 | (m1 << 4)).to(tl.uint8))
        tl.store(slot_base + K_OFF + g * 4 + 1, (m2 | (m3 << 4)).to(tl.uint8))
        tl.store(slot_base + K_OFF + g * 4 + 2, (m4 | (m5 << 4)).to(tl.uint8))
        tl.store(slot_base + K_OFF + g * 4 + 3, (m6 | (m7 << 4)).to(tl.uint8))
        k_sgn = (s0 | (s1 << 1) | (s2 << 2) | (s3 << 3) | (s4 << 4) | (s5 << 5) | (s6 << 6) | (s7 << 7)).to(tl.uint8)
        tl.store(slot_base + K_OFF + HALF_D + g, k_sgn)
        tl.store((slot_base + KSC_OFF).to(tl.pointer_type(tl.float16)), k_sc.to(tl.float16))

        # --- Values (4+1 sign-magnitude) ---
        vb = v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh
        y0 = tl.load(vb + g * 8 + 0)
        y1 = tl.load(vb + g * 8 + 1)
        y2 = tl.load(vb + g * 8 + 2)
        y3 = tl.load(vb + g * 8 + 3)
        y4 = tl.load(vb + g * 8 + 4)
        y5 = tl.load(vb + g * 8 + 5)
        y6 = tl.load(vb + g * 8 + 6)
        y7 = tl.load(vb + g * 8 + 7)
        vrms = tl.sqrt(
            tl.sum(y0*y0 + y1*y1 + y2*y2 + y3*y3 + y4*y4 + y5*y5 + y6*y6 + y7*y7, axis=0) / HEAD_DIM
            + 1e-12
        )
        inv_vrms = 1.0 / vrms
        vs0 = (y0 < 0.0).to(tl.uint32); vm0 = _bsearch_4b(tl.abs(y0) * inv_vrms, thr_pos_ptr)
        vs1 = (y1 < 0.0).to(tl.uint32); vm1 = _bsearch_4b(tl.abs(y1) * inv_vrms, thr_pos_ptr)
        vs2 = (y2 < 0.0).to(tl.uint32); vm2 = _bsearch_4b(tl.abs(y2) * inv_vrms, thr_pos_ptr)
        vs3 = (y3 < 0.0).to(tl.uint32); vm3 = _bsearch_4b(tl.abs(y3) * inv_vrms, thr_pos_ptr)
        vs4 = (y4 < 0.0).to(tl.uint32); vm4 = _bsearch_4b(tl.abs(y4) * inv_vrms, thr_pos_ptr)
        vs5 = (y5 < 0.0).to(tl.uint32); vm5 = _bsearch_4b(tl.abs(y5) * inv_vrms, thr_pos_ptr)
        vs6 = (y6 < 0.0).to(tl.uint32); vm6 = _bsearch_4b(tl.abs(y6) * inv_vrms, thr_pos_ptr)
        vs7 = (y7 < 0.0).to(tl.uint32); vm7 = _bsearch_4b(tl.abs(y7) * inv_vrms, thr_pos_ptr)
        vv0 = tl.where(vs0 != 0, -tl.load(cb_pos_ptr + vm0), tl.load(cb_pos_ptr + vm0))
        vv1 = tl.where(vs1 != 0, -tl.load(cb_pos_ptr + vm1), tl.load(cb_pos_ptr + vm1))
        vv2 = tl.where(vs2 != 0, -tl.load(cb_pos_ptr + vm2), tl.load(cb_pos_ptr + vm2))
        vv3 = tl.where(vs3 != 0, -tl.load(cb_pos_ptr + vm3), tl.load(cb_pos_ptr + vm3))
        vv4 = tl.where(vs4 != 0, -tl.load(cb_pos_ptr + vm4), tl.load(cb_pos_ptr + vm4))
        vv5 = tl.where(vs5 != 0, -tl.load(cb_pos_ptr + vm5), tl.load(cb_pos_ptr + vm5))
        vv6 = tl.where(vs6 != 0, -tl.load(cb_pos_ptr + vm6), tl.load(cb_pos_ptr + vm6))
        vv7 = tl.where(vs7 != 0, -tl.load(cb_pos_ptr + vm7), tl.load(cb_pos_ptr + vm7))
        num = tl.sum(y0*vv0 + y1*vv1 + y2*vv2 + y3*vv3 + y4*vv4 + y5*vv5 + y6*vv6 + y7*vv7, axis=0)
        den = tl.sum(vv0*vv0 + vv1*vv1 + vv2*vv2 + vv3*vv3 + vv4*vv4 + vv5*vv5 + vv6*vv6 + vv7*vv7, axis=0) + 1e-12
        v_sc = tl.minimum(tl.maximum((num / den) * INV_ONE_MINUS_DELTA_V, -65504.0), 65504.0)
        tl.store(slot_base + V_OFF + g * 4 + 0, (vm0 | (vm1 << 4)).to(tl.uint8))
        tl.store(slot_base + V_OFF + g * 4 + 1, (vm2 | (vm3 << 4)).to(tl.uint8))
        tl.store(slot_base + V_OFF + g * 4 + 2, (vm4 | (vm5 << 4)).to(tl.uint8))
        tl.store(slot_base + V_OFF + g * 4 + 3, (vm6 | (vm7 << 4)).to(tl.uint8))
        v_sgn = (vs0 | (vs1 << 1) | (vs2 << 2) | (vs3 << 3) | (vs4 << 4) | (vs5 << 5) | (vs6 << 6) | (vs7 << 7)).to(tl.uint8)
        tl.store(slot_base + V_OFF + HALF_D + g, v_sgn)
        tl.store((slot_base + VSC_OFF).to(tl.pointer_type(tl.float16)), v_sc.to(tl.float16))

    @triton.jit
    def _manifold_unpack_paged_2b_kernel(
        kv_cache_ptr,  # (num_blocks, block_size, Hk, slot_size) uint8
        block_table_ptr,  # (max_num_blocks,) int32
        cb_k_ptr,  # (4,) fp32
        cb_v_ptr,  # (4,) fp32
        k_out_ptr,  # (kv_len, Hk, D) bf16
        v_out_ptr,  # (kv_len, Hk, D) bf16
        kv_len,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_ot,
        stride_oh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """Fused single-launch paged 2b unpack -> rotated BF16 scratch (zero R^T matmul)."""
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos0 = pid_t * TILE_T
        offs_t = tl.arange(0, TILE_T)
        pos = pos0 + offs_t
        valid = pos < kv_len

        blk_idx = pos // BLOCK_SIZE
        blk_off = pos - blk_idx * BLOCK_SIZE
        phys_blk = tl.load(block_table_ptr + blk_idx, mask=valid, other=0).to(tl.int64)
        tile_base = kv_cache_ptr + phys_blk[:, None] * stride_cb + blk_off[:, None] * stride_ct + pid_h * stride_ch
        sc_base = kv_cache_ptr + phys_blk * stride_cb + blk_off * stride_ct + pid_h * stride_ch

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)

        c0 = tl.load(cb_k_ptr + 0); c1 = tl.load(cb_k_ptr + 1)
        c2 = tl.load(cb_k_ptr + 2); c3 = tl.load(cb_k_ptr + 3)
        kb = tl.load(tile_base + K_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.uint32)
        k_sc = tl.load((sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)), mask=valid, other=0.0).to(tl.float32)[:, None]
        ko = k_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        for i in tl.static_range(4):
            ci = (kb >> (i * 2)) & 3
            vi = tl.where(ci == 0, c0, tl.where(ci == 1, c1, tl.where(ci == 2, c2, c3))) * k_sc
            tl.store(ko + offs_p[None, :] * 4 + i, vi.to(tl.bfloat16), mask=valid[:, None])

        vc0 = tl.load(cb_v_ptr + 0); vc1 = tl.load(cb_v_ptr + 1)
        vc2 = tl.load(cb_v_ptr + 2); vc3 = tl.load(cb_v_ptr + 3)
        vb = tl.load(tile_base + V_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.uint32)
        v_sc = tl.load((sc_base + VSC_OFF).to(tl.pointer_type(tl.float16)), mask=valid, other=0.0).to(tl.float32)[:, None]
        vo = v_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        for i in tl.static_range(4):
            ci = (vb >> (i * 2)) & 3
            vi = tl.where(ci == 0, vc0, tl.where(ci == 1, vc1, tl.where(ci == 2, vc2, vc3))) * v_sc
            tl.store(vo + offs_p[None, :] * 4 + i, vi.to(tl.bfloat16), mask=valid[:, None])

    @triton.jit
    def _manifold_unpack_paged_4b_kernel(
        kv_cache_ptr,
        block_table_ptr,
        cb_k_ptr,  # (16,) fp32
        cb_v_ptr,  # (16,) fp32
        k_out_ptr,
        v_out_ptr,
        kv_len,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_ot,
        stride_oh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """Fused single-launch paged 4b unpack -> rotated BF16 scratch."""
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos0 = pid_t * TILE_T
        offs_t = tl.arange(0, TILE_T)
        pos = pos0 + offs_t
        valid = pos < kv_len

        blk_idx = pos // BLOCK_SIZE
        blk_off = pos - blk_idx * BLOCK_SIZE
        phys_blk = tl.load(block_table_ptr + blk_idx, mask=valid, other=0).to(tl.int64)
        tile_base = kv_cache_ptr + phys_blk[:, None] * stride_cb + blk_off[:, None] * stride_ct + pid_h * stride_ch
        sc_base = kv_cache_ptr + phys_blk * stride_cb + blk_off * stride_ct + pid_h * stride_ch

        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)

        kb = tl.load(tile_base + K_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
        k_sc = tl.load((sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)), mask=valid, other=0.0).to(tl.float32)[:, None]
        ko = k_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        tl.store(ko + offs_p[None, :] * 2 + 0, (tl.load(cb_k_ptr + (kb & 0x0F)) * k_sc).to(tl.bfloat16), mask=valid[:, None])
        tl.store(ko + offs_p[None, :] * 2 + 1, (tl.load(cb_k_ptr + ((kb >> 4) & 0x0F)) * k_sc).to(tl.bfloat16), mask=valid[:, None])

        vb = tl.load(tile_base + V_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
        v_sc = tl.load((sc_base + VSC_OFF).to(tl.pointer_type(tl.float16)), mask=valid, other=0.0).to(tl.float32)[:, None]
        vo = v_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        tl.store(vo + offs_p[None, :] * 2 + 0, (tl.load(cb_v_ptr + (vb & 0x0F)) * v_sc).to(tl.bfloat16), mask=valid[:, None])
        tl.store(vo + offs_p[None, :] * 2 + 1, (tl.load(cb_v_ptr + ((vb >> 4) & 0x0F)) * v_sc).to(tl.bfloat16), mask=valid[:, None])

    @triton.jit
    def _manifold_unpack_paged_5b_kernel(
        kv_cache_ptr,
        block_table_ptr,
        cb_pos_ptr,  # (16,) fp32 positive magnitudes
        k_out_ptr,
        v_out_ptr,
        kv_len,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_ot,
        stride_oh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """Fused single-launch paged 4+1 bit-sliced 5b unpack -> rotated BF16 scratch."""
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos0 = pid_t * TILE_T
        offs_t = tl.arange(0, TILE_T)
        pos = pos0 + offs_t
        valid = pos < kv_len

        blk_idx = pos // BLOCK_SIZE
        blk_off = pos - blk_idx * BLOCK_SIZE
        phys_blk = tl.load(block_table_ptr + blk_idx, mask=valid, other=0).to(tl.int64)
        tile_base = kv_cache_ptr + phys_blk[:, None] * stride_cb + blk_off[:, None] * stride_ct + pid_h * stride_ch
        sc_base = kv_cache_ptr + phys_blk * stride_cb + blk_off * stride_ct + pid_h * stride_ch

        HALF_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, HALF_D)
        sgn_byte_idx = offs_p >> 2
        sgn_bit0 = (offs_p & 3) * 2
        sgn_bit1 = sgn_bit0 + 1

        kb = tl.load(tile_base + K_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
        ksb = tl.load(tile_base + K_OFF + HALF_D + sgn_byte_idx[None, :], mask=valid[:, None], other=0).to(tl.int32)
        k_sc = tl.load((sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)), mask=valid, other=0.0).to(tl.float32)[:, None]
        km0 = tl.load(cb_pos_ptr + (kb & 0x0F))
        km1 = tl.load(cb_pos_ptr + ((kb >> 4) & 0x0F))
        kv0 = tl.where(((ksb >> sgn_bit0[None, :]) & 1) != 0, -km0, km0) * k_sc
        kv1 = tl.where(((ksb >> sgn_bit1[None, :]) & 1) != 0, -km1, km1) * k_sc
        ko = k_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        tl.store(ko + offs_p[None, :] * 2 + 0, kv0.to(tl.bfloat16), mask=valid[:, None])
        tl.store(ko + offs_p[None, :] * 2 + 1, kv1.to(tl.bfloat16), mask=valid[:, None])

        vb = tl.load(tile_base + V_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
        vsb = tl.load(tile_base + V_OFF + HALF_D + sgn_byte_idx[None, :], mask=valid[:, None], other=0).to(tl.int32)
        v_sc = tl.load((sc_base + VSC_OFF).to(tl.pointer_type(tl.float16)), mask=valid, other=0.0).to(tl.float32)[:, None]
        vm0 = tl.load(cb_pos_ptr + (vb & 0x0F))
        vm1 = tl.load(cb_pos_ptr + ((vb >> 4) & 0x0F))
        vv0 = tl.where(((vsb >> sgn_bit0[None, :]) & 1) != 0, -vm0, vm0) * v_sc
        vv1 = tl.where(((vsb >> sgn_bit1[None, :]) & 1) != 0, -vm1, vm1) * v_sc
        vo = v_out_ptr + pos[:, None] * stride_ot + pid_h * stride_oh
        tl.store(vo + offs_p[None, :] * 2 + 0, vv0.to(tl.bfloat16), mask=valid[:, None])
        tl.store(vo + offs_p[None, :] * 2 + 1, vv1.to(tl.bfloat16), mask=valid[:, None])


def _to_fp16_bytes(t: torch.Tensor) -> torch.Tensor:
    q = t.clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
    return q.view(torch.uint8).reshape(*t.shape, 2)


def _from_fp16_bytes(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).squeeze(-1).float()


def _quantize_rotated_tensor(
    x_rot: torch.Tensor,  # (N, Hk, D) float32
    bits: int,
    scale_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    cb, thr = get_lloyd_max_codebook(bits, x_rot.device)
    rms = x_rot.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
    z = x_rot / rms
    codes = torch.bucketize(z.contiguous(), thr)
    q_z = cb[codes]
    if scale_mode == "rms":
        q_rms = q_z.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
        sc = rms / q_rms
    elif scale_mode == "unbiased":
        num = (x_rot * q_z).mean(dim=-1, keepdim=True)
        den = q_z.pow(2).mean(dim=-1, keepdim=True).add(1e-12)
        sc = (num / den) / (1.0 - LM_DELTA[bits])
    else:
        sc = rms
    return pack_bits(codes, bits), _to_fp16_bytes(sc.squeeze(-1))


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
        offs = slot_offsets(D, preset)
        if preset.k_bits == 2:
            cb, thr = get_lloyd_max_codebook(2, key.device)
            kernel = _manifold_store_2b_kernel
        elif preset.k_bits == 4:
            cb, thr = get_lloyd_max_codebook(4, key.device)
            kernel = _manifold_store_4b_kernel
        else:
            cb, thr = get_lloyd_max_5b_pos(key.device)
            kernel = _manifold_store_5b_kernel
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
            KSC_OFF=offs["k_sc"][0],
            V_OFF=offs["v_codes"][0],
            VSC_OFF=offs["v_sc"][0],
            HEAD_DIM=D,
            INV_ONE_MINUS_DELTA_K=(1.0 / (1.0 - LM_DELTA[preset.k_bits])) if preset.k_unbiased else 1.0,
            INV_ONE_MINUS_DELTA_V=(1.0 / (1.0 - LM_DELTA[preset.v_bits])) if preset.v_unbiased else 1.0,
        )
        return

    logger.warning_once(
        "ManifoldKV store falling back to PyTorch reference (on_gpu=%s, HAVE_TRITON=%s, D=%d).",
        on_gpu, HAVE_TRITON, D,
    )
    # CPU reference fallback
    k_codes, k_sc_b = _quantize_rotated_tensor(
        k_rot, preset.k_bits, scale_mode=("unbiased" if preset.k_unbiased else "rms")
    )
    v_codes, v_sc_b = _quantize_rotated_tensor(
        v_rot, preset.v_bits, scale_mode=("unbiased" if preset.v_unbiased else "rms")
    )
    slots = torch.zeros((N, Hk, ss), device=key.device, dtype=torch.uint8)
    offs = slot_offsets(D, preset)
    slots[:, :, offs["k_codes"][0] : offs["k_codes"][1]] = k_codes
    slots[:, :, offs["k_sc"][0] : offs["k_sc"][1]] = k_sc_b
    slots[:, :, offs["v_codes"][0] : offs["v_codes"][1]] = v_codes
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
    k_sc = _from_fp16_bytes(slots[..., offs["k_sc"][0] : offs["k_sc"][1]])

    v_c = unpack_bits(slots[..., offs["v_codes"][0] : offs["v_codes"][1]], preset.v_bits, head_dim)
    v_sc = _from_fp16_bytes(slots[..., offs["v_sc"][0] : offs["v_sc"][1]])

    k_rot = cb_k[k_c] * k_sc.unsqueeze(-1)
    v_rot = cb_v[v_c] * v_sc.unsqueeze(-1)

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


def manifold_unpack_paged_to_bf16(
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table_row: torch.Tensor,  # (max_num_blocks,) int32
    kv_len: int,
    head_dim: int,
    preset: ManifoldPreset,
    k_out: torch.Tensor,  # (kv_len, Hk, D) bfloat16
    v_out: torch.Tensor,  # (kv_len, Hk, D) bfloat16
) -> None:
    """Single-launch fused Triton unpack of paged ManifoldKV -> rotated BF16 scratch."""
    Hk = kv_cache.shape[2]
    block_size = kv_cache.shape[1]
    offs = slot_offsets(head_dim, preset)
    bt = block_table_row.to(torch.int32).contiguous()
    tile_t = 64
    grid = ((kv_len + tile_t - 1) // tile_t, Hk)
    if preset.k_bits == 2:
        cb_k, _ = get_lloyd_max_codebook(2, kv_cache.device)
        cb_v, _ = get_lloyd_max_codebook(2, kv_cache.device)
        _manifold_unpack_paged_2b_kernel[grid](
            kv_cache, bt, cb_k, cb_v, k_out, v_out, kv_len,
            kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
            k_out.stride(0), k_out.stride(1),
            K_OFF=offs["k_codes"][0], KSC_OFF=offs["k_sc"][0],
            V_OFF=offs["v_codes"][0], VSC_OFF=offs["v_sc"][0],
            BLOCK_SIZE=block_size, HEAD_DIM=head_dim, TILE_T=tile_t,
            num_warps=4,
        )
    elif preset.k_bits == 4:
        cb_k, _ = get_lloyd_max_codebook(4, kv_cache.device)
        cb_v, _ = get_lloyd_max_codebook(4, kv_cache.device)
        _manifold_unpack_paged_4b_kernel[grid](
            kv_cache, bt, cb_k, cb_v, k_out, v_out, kv_len,
            kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
            k_out.stride(0), k_out.stride(1),
            K_OFF=offs["k_codes"][0], KSC_OFF=offs["k_sc"][0],
            V_OFF=offs["v_codes"][0], VSC_OFF=offs["v_sc"][0],
            BLOCK_SIZE=block_size, HEAD_DIM=head_dim, TILE_T=tile_t,
            num_warps=4,
        )
    else:
        cb_pos, _ = get_lloyd_max_5b_pos(kv_cache.device)
        _manifold_unpack_paged_5b_kernel[grid](
            kv_cache, bt, cb_pos, k_out, v_out, kv_len,
            kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
            k_out.stride(0), k_out.stride(1),
            K_OFF=offs["k_codes"][0], KSC_OFF=offs["k_sc"][0],
            V_OFF=offs["v_codes"][0], VSC_OFF=offs["v_sc"][0],
            BLOCK_SIZE=block_size, HEAD_DIM=head_dim, TILE_T=tile_t,
            num_warps=4,
        )
