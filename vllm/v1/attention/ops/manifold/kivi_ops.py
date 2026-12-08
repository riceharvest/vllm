# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-tree KIVI-2bit (Liu et al., ICML 2024) baseline ops for vLLM v1 (CUDA & Intel XPU).

Implements exact KIVI-2bit (group size G=64, residual length R=64) inside the same
planar head-major sub-block engine and collision-free 64-token exact BF16 tail ring
as ManifoldKV-v2 for a strictly apples-to-apples systems and quality comparison:
  - Keys:   per-channel asymmetric 2-bit quantization over 64-token sub-blocks
            (FP16 scale + zero-point per channel -> 8 B/tok/head @ D=128)
  - Values: per-token group-64 asymmetric 2-bit quantization
            (FP16 scale + zero-point per 64-channel group -> 8 B/tok/head @ D=128)
  - Residual tail: exact 64-token BF16 tail ring (raw post-RoPE space, no rotation)
  - Sinks:  exact BF16 preservation for positions 0..3 (matching ManifoldKV-v2)

Packed slot size at block_size >= 64 (sub_blk = 64):
  - D=128: 32 (K) + 32 (V) + 8 (K meta) + 8 (V meta) = 80 B/tok/head (6.40x vs BF16)
  - D=256: 64 (K) + 64 (V) + 16 (K meta) + 16 (V meta) = 160 B/tok/head (6.40x vs BF16)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.v1.attention.ops.manifold.format import (
    NUM_EXACT_SINKS,
    dc_subblock_size,
    pack_bits,
    unpack_bits,
)
from vllm.v1.attention.ops.manifold.tail_ring import compute_bp_tail_layout
from vllm.v1.attention.ops.manifold.triton_store import (
    HAVE_TRITON,
    _is_graph_capturing,
    as_planar_subblocks,
)

KIVI_GROUP_SIZE = 64
KIVI_TAIL_SUB_BLK = 64


def kivi_subblock_layout(head_dim: int, sub_blk: int = 64) -> dict[str, tuple[int, int]]:
    """Byte (start, end) offsets inside ONE planar (phys_sub, kv_head) KIVI-2bit buffer."""
    if head_dim % KIVI_GROUP_SIZE != 0:
        raise ValueError(
            f"kivi_2b2b requires head_dim % {KIVI_GROUP_SIZE} == 0, got {head_dim}"
        )
    k_pack = (head_dim * 2) // 8
    v_pack = (head_dim * 2) // 8
    n_vgrp = head_dim // KIVI_GROUP_SIZE
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", sub_blk * k_pack),
        ("v_codes", sub_blk * v_pack),
        ("k_sc", head_dim * 2),
        ("k_zp", head_dim * 2),
        ("v_sc", sub_blk * n_vgrp * 2),
        ("v_zp", sub_blk * n_vgrp * 2),
    ):
        out[name] = (o, o + sz)
        o += sz
    return out


def kivi_slot_size(head_dim: int, block_size: int = 64) -> int:
    """Total 4-byte-aligned byte size per (token, kv_head) for KIVI-2bit."""
    sub_blk = dc_subblock_size(block_size)
    raw_sub = kivi_subblock_layout(head_dim, sub_blk=sub_blk)["v_zp"][1]
    per_tok = (raw_sub + sub_blk - 1) // sub_blk
    return ((per_tok + 3) // 4) * 4


if HAVE_TRITON:
    import triton
    import triton.language as tl

    from vllm.v1.attention.ops.manifold.tail_ring import _manifold_tail_append_kernel
    from vllm.v1.attention.ops.manifold.triton_decode import _choose_num_splits

    @triton.jit
    def _kivi_tail_flush_2b_kernel(
        block_table_ptr,   # (B, max_num_blocks) int32
        seq_lens_ptr,      # (B,) int32
        tail_slot_ids_ptr, # (B,) int32
        tail_k_ptr,        # (TAIL_SLOTS, 64, Hk, D) bf16 (unrotated raw post-RoPE)
        tail_v_ptr,        # (TAIL_SLOTS, 64, Hk, D) bf16
        tail_owner_blk_ptr,# (TAIL_SLOTS,) int32
        tail_valid_sub_ptr,# (TAIL_SLOTS,) int32
        kv_sub_ptr,        # (num_blocks, n_sub, Hk, sub_bytes) uint8
        stride_btb,
        stride_ts, stride_tt, stride_th,
        stride_cb, stride_cs, stride_ch,
        K_OFF: tl.constexpr, V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr, KZP_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr, VZP_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        IS_PARTIAL: tl.constexpr = False,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
    ):
        """Graph-safe online KIVI-2bit flush (full 64-tok or partial eviction)."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        if HAS_BP_TAIL:
            seq_len = tl.load(seq_lens_ptr + pid_b)
            if seq_len <= 0 or (seq_len & 63) != 0:
                return
            if tl.load(tail_v_ptr + pid_b * STRIDE_TBT) <= 0:
                return
            pos_last = seq_len - 1
            sub_idx = pos_last // 64
            blk_idx = pos_last // BLOCK_SIZE
            sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
            phys_blk_i32 = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
            t_slot = tl.zeros((), dtype=tl.int64)
            valid_len = 64
        else:
            if IS_PARTIAL:
                row_ptr = block_table_ptr + pid_b * 5
                t_slot_i32 = tl.load(row_ptr + 0)
                phys_blk_i32 = tl.load(row_ptr + 1)
                sub_in_blk = tl.load(row_ptr + 2)
                sub_idx = tl.load(row_ptr + 3)
                valid_len = tl.load(row_ptr + 4)
                if valid_len <= 0 or t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                    return
                t_slot = t_slot_i32.to(tl.int64)
            else:
                seq_len = tl.load(seq_lens_ptr + pid_b)
                if seq_len <= 0 or (seq_len & 63) != 0:
                    return
                pos_last = seq_len - 1
                sub_idx = pos_last // 64
                blk_idx = pos_last // BLOCK_SIZE
                sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // 64
                phys_blk_i32 = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
                if HAS_SLOT_IDS:
                    t_slot_i32 = tl.load(tail_slot_ids_ptr + pid_b)
                    if t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                        return
                    t_slot = t_slot_i32.to(tl.int64)
                else:
                    t_slot = (phys_blk_i32 % TAIL_SLOTS).to(tl.int64)
                valid_len = 64
            if tl.load(tail_owner_blk_ptr + t_slot) != phys_blk_i32:
                return
            if tl.load(tail_valid_sub_ptr + t_slot) != sub_idx:
                return

        phys_blk = phys_blk_i32.to(tl.int64)
        sub_base = kv_sub_ptr + phys_blk * stride_cb + sub_in_blk * stride_cs + pid_h * stride_ch
        if not HAS_BP_TAIL:
            if HAS_PAGED_TAIL:
                tk_base_ptr = tl.load(tail_k_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16)) + (t_slot & 7) * stride_ts + pid_h * stride_th
                tv_base_ptr = tl.load(tail_v_ptr + (t_slot >> 3)).to(tl.pointer_type(tl.bfloat16)) + (t_slot & 7) * stride_ts + pid_h * stride_th
            else:
                tk_base_ptr = tail_k_ptr + t_slot * stride_ts + pid_h * stride_th
                tv_base_ptr = tail_v_ptr + t_slot * stride_ts + pid_h * stride_th

        PACK_D: tl.constexpr = HEAD_DIM // 4
        N_VGRP: tl.constexpr = HEAD_DIM // 64
        offs_p = tl.arange(0, PACK_D)
        is_sub0 = sub_idx == 0

        # Pass 1: per-channel min/max of K across valid tokens (excluding sinks 0..3 on sub0)
        kmin0 = tl.full((PACK_D,), 1e30, dtype=tl.float32)
        kmin1 = tl.full((PACK_D,), 1e30, dtype=tl.float32)
        kmin2 = tl.full((PACK_D,), 1e30, dtype=tl.float32)
        kmin3 = tl.full((PACK_D,), 1e30, dtype=tl.float32)
        kmax0 = tl.full((PACK_D,), -1e30, dtype=tl.float32)
        kmax1 = tl.full((PACK_D,), -1e30, dtype=tl.float32)
        kmax2 = tl.full((PACK_D,), -1e30, dtype=tl.float32)
        kmax3 = tl.full((PACK_D,), -1e30, dtype=tl.float32)
        for t in range(0, 64):
            if ((not is_sub0) or (t >= 4)) and ((not IS_PARTIAL) or (t < valid_len)):
                if HAS_BP_TAIL:
                    tb_i = t // TOKS_PER_BLK
                    tb_off = t - tb_i * TOKS_PER_BLK
                    t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(tl.int64)
                    kt = tail_k_ptr + t_phys * stride_ts + tb_off * stride_tt + pid_h * stride_th
                else:
                    kt = tk_base_ptr + t * stride_tt
                x0 = tl.load(kt + offs_p * 4 + 0).to(tl.float32)
                x1 = tl.load(kt + offs_p * 4 + 1).to(tl.float32)
                x2 = tl.load(kt + offs_p * 4 + 2).to(tl.float32)
                x3 = tl.load(kt + offs_p * 4 + 3).to(tl.float32)
                kmin0 = tl.minimum(kmin0, x0); kmax0 = tl.maximum(kmax0, x0)
                kmin1 = tl.minimum(kmin1, x1); kmax1 = tl.maximum(kmax1, x1)
                kmin2 = tl.minimum(kmin2, x2); kmax2 = tl.maximum(kmax2, x2)
                kmin3 = tl.minimum(kmin3, x3); kmax3 = tl.maximum(kmax3, x3)
        # Guard empty non-sink range (sub0 with valid_len <= 4)
        kmin0 = tl.where(kmin0 > 1e20, 0.0, kmin0); kmax0 = tl.where(kmax0 < -1e20, 0.0, kmax0)
        kmin1 = tl.where(kmin1 > 1e20, 0.0, kmin1); kmax1 = tl.where(kmax1 < -1e20, 0.0, kmax1)
        kmin2 = tl.where(kmin2 > 1e20, 0.0, kmin2); kmax2 = tl.where(kmax2 < -1e20, 0.0, kmax2)
        kmin3 = tl.where(kmin3 > 1e20, 0.0, kmin3); kmax3 = tl.where(kmax3 < -1e20, 0.0, kmax3)

        ksc0_f16 = ((kmax0 - kmin0) / 3.0).to(tl.float16)
        ksc1_f16 = ((kmax1 - kmin1) / 3.0).to(tl.float16)
        ksc2_f16 = ((kmax2 - kmin2) / 3.0).to(tl.float16)
        ksc3_f16 = ((kmax3 - kmin3) / 3.0).to(tl.float16)
        kzp0_f16 = kmin0.to(tl.float16)
        kzp1_f16 = kmin1.to(tl.float16)
        kzp2_f16 = kmin2.to(tl.float16)
        kzp3_f16 = kmin3.to(tl.float16)

        ksc_ptr = (sub_base + KSC_OFF).to(tl.pointer_type(tl.float16))
        kzp_ptr = (sub_base + KZP_OFF).to(tl.pointer_type(tl.float16))
        tl.store(ksc_ptr + offs_p * 4 + 0, ksc0_f16)
        tl.store(ksc_ptr + offs_p * 4 + 1, ksc1_f16)
        tl.store(ksc_ptr + offs_p * 4 + 2, ksc2_f16)
        tl.store(ksc_ptr + offs_p * 4 + 3, ksc3_f16)
        tl.store(kzp_ptr + offs_p * 4 + 0, kzp0_f16)
        tl.store(kzp_ptr + offs_p * 4 + 1, kzp1_f16)
        tl.store(kzp_ptr + offs_p * 4 + 2, kzp2_f16)
        tl.store(kzp_ptr + offs_p * 4 + 3, kzp3_f16)

        ks0 = ksc0_f16.to(tl.float32); kz0 = kzp0_f16.to(tl.float32)
        ks1 = ksc1_f16.to(tl.float32); kz1 = kzp1_f16.to(tl.float32)
        ks2 = ksc2_f16.to(tl.float32); kz2 = kzp2_f16.to(tl.float32)
        ks3 = ksc3_f16.to(tl.float32); kz3 = kzp3_f16.to(tl.float32)
        ik0 = tl.where(ks0 > 1e-8, 1.0 / tl.maximum(ks0, 1e-8), 0.0)
        ik1 = tl.where(ks1 > 1e-8, 1.0 / tl.maximum(ks1, 1e-8), 0.0)
        ik2 = tl.where(ks2 > 1e-8, 1.0 / tl.maximum(ks2, 1e-8), 0.0)
        ik3 = tl.where(ks3 > 1e-8, 1.0 / tl.maximum(ks3, 1e-8), 0.0)

        vsc_ptr = (sub_base + VSC_OFF).to(tl.pointer_type(tl.float16))
        vzp_ptr = (sub_base + VZP_OFF).to(tl.pointer_type(tl.float16))
        offs_g = tl.arange(0, 16)  # 16 * 4 = 64 channels per V group

        # Pass 2: quantize & pack K (per-channel) and V (per-token group-64)
        for t in range(0, 64):
            if (not IS_PARTIAL) or (t < valid_len):
                if HAS_BP_TAIL:
                    tb_i = t // TOKS_PER_BLK
                    tb_off = t - tb_i * TOKS_PER_BLK
                    t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(tl.int64)
                    kt = tail_k_ptr + t_phys * stride_ts + tb_off * stride_tt + pid_h * stride_th
                    vt_bp = kt + HK_CONST * HEAD_DIM
                else:
                    kt = tk_base_ptr + t * stride_tt
                    vt_bp = tv_base_ptr + t * stride_tt
                xk0 = tl.load(kt + offs_p * 4 + 0).to(tl.float32)
                xk1 = tl.load(kt + offs_p * 4 + 1).to(tl.float32)
                xk2 = tl.load(kt + offs_p * 4 + 2).to(tl.float32)
                xk3 = tl.load(kt + offs_p * 4 + 3).to(tl.float32)
                qk0 = tl.minimum(tl.maximum(tl.floor((xk0 - kz0) * ik0 + 0.5), 0.0), 3.0).to(tl.uint32)
                qk1 = tl.minimum(tl.maximum(tl.floor((xk1 - kz1) * ik1 + 0.5), 0.0), 3.0).to(tl.uint32)
                qk2 = tl.minimum(tl.maximum(tl.floor((xk2 - kz2) * ik2 + 0.5), 0.0), 3.0).to(tl.uint32)
                qk3 = tl.minimum(tl.maximum(tl.floor((xk3 - kz3) * ik3 + 0.5), 0.0), 3.0).to(tl.uint32)
                tl.store(sub_base + K_OFF + t * PACK_D + offs_p, (qk0 | (qk1 << 2) | (qk2 << 4) | (qk3 << 6)).to(tl.uint8))

                vt = vt_bp
                for g in tl.static_range(N_VGRP):
                    gb = g * 64
                    y0 = tl.load(vt + gb + offs_g * 4 + 0).to(tl.float32)
                    y1 = tl.load(vt + gb + offs_g * 4 + 1).to(tl.float32)
                    y2 = tl.load(vt + gb + offs_g * 4 + 2).to(tl.float32)
                    y3 = tl.load(vt + gb + offs_g * 4 + 3).to(tl.float32)
                    vmin = tl.min(tl.minimum(tl.minimum(y0, y1), tl.minimum(y2, y3)), axis=0)
                    vmax = tl.max(tl.maximum(tl.maximum(y0, y1), tl.maximum(y2, y3)), axis=0)
                    vsc_f16 = ((vmax - vmin) / 3.0).to(tl.float16)
                    vzp_f16 = vmin.to(tl.float16)
                    tl.store(vsc_ptr + t * N_VGRP + g, vsc_f16)
                    tl.store(vzp_ptr + t * N_VGRP + g, vzp_f16)
                    vs = vsc_f16.to(tl.float32)
                    vz = vzp_f16.to(tl.float32)
                    iv = tl.where(vs > 1e-8, 1.0 / tl.maximum(vs, 1e-8), 0.0)
                    qv0 = tl.minimum(tl.maximum(tl.floor((y0 - vz) * iv + 0.5), 0.0), 3.0).to(tl.uint32)
                    qv1 = tl.minimum(tl.maximum(tl.floor((y1 - vz) * iv + 0.5), 0.0), 3.0).to(tl.uint32)
                    qv2 = tl.minimum(tl.maximum(tl.floor((y2 - vz) * iv + 0.5), 0.0), 3.0).to(tl.uint32)
                    qv3 = tl.minimum(tl.maximum(tl.floor((y3 - vz) * iv + 0.5), 0.0), 3.0).to(tl.uint32)
                    tl.store(
                        sub_base + V_OFF + t * PACK_D + g * 16 + offs_g,
                        (qv0 | (qv1 << 2) | (qv2 << 4) | (qv3 << 6)).to(tl.uint8),
                    )

    @triton.jit
    def _kivi_prefill_store_2b_kernel(
        k_ptr,             # (N, Hk, D) bf16/fp16/fp32
        v_ptr,             # (N, Hk, D) bf16/fp16/fp32
        kv_sub_ptr,        # (num_blocks, n_sub, Hk, sub_bytes) uint8
        sub_tok_idx_ptr,   # (M, SUB_BLK) int32 (unused if CONTIG_TOK)
        sub_ids_ptr,       # (M,) int64/int32
        stride_kn, stride_kh,
        stride_vn, stride_vh,
        stride_cb, stride_cs, stride_ch,
        K_OFF: tl.constexpr, V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr, KZP_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr, VZP_OFF: tl.constexpr,
        N_SUB: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        CONTIG_TOK: tl.constexpr,
    ):
        """Fused single-launch Triton KIVI-2bit prefill store (per-channel K + per-token G=64 V)."""
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_t = tl.arange(0, SUB_BLK)
        PACK_D: tl.constexpr = HEAD_DIM // 4
        N_VGRP: tl.constexpr = HEAD_DIM // 64
        offs_p = tl.arange(0, PACK_D)
        offs_g = tl.arange(0, 16)

        if CONTIG_TOK:
            tok_idx = (pid_m * SUB_BLK + offs_t).to(tl.int64)
        else:
            tok_idx = tl.load(sub_tok_idx_ptr + pid_m * SUB_BLK + offs_t).to(tl.int64)

        sub_id = tl.load(sub_ids_ptr + pid_m).to(tl.int64)
        blk = sub_id // N_SUB
        sib = sub_id - blk * N_SUB
        sub_base = kv_sub_ptr + blk * stride_cb + sib * stride_cs + pid_h * stride_ch

        # Load K as 4 register-local (SUB_BLK, PACK_D) slices so scales/zero-points stay
        # strictly in registers (zero global store-then-load race across Xe2/CUDA sub-groups).
        base_k = k_ptr + tok_idx[:, None] * stride_kn + pid_h * stride_kh
        k0 = tl.load(base_k + offs_p[None, :] * 4 + 0).to(tl.float32)
        k1 = tl.load(base_k + offs_p[None, :] * 4 + 1).to(tl.float32)
        k2 = tl.load(base_k + offs_p[None, :] * 4 + 2).to(tl.float32)
        k3 = tl.load(base_k + offs_p[None, :] * 4 + 3).to(tl.float32)
        k_norm = tl.sqrt(tl.maximum(tl.sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3, axis=1), 1e-12))
        m0 = tl.sum(k_norm, axis=0) / SUB_BLK
        w0 = tl.where(k_norm <= 2.0 * tl.maximum(m0, 1e-6), 1.0, 0.0)
        m1 = tl.sum(k_norm * w0, axis=0) / tl.maximum(tl.sum(w0, axis=0), 1.0)
        inlier = k_norm <= 3.0 * tl.maximum(m1, 1e-6)

        kmin0 = tl.min(tl.where(inlier[:, None], k0, 1e30), axis=0)
        kmax0 = tl.max(tl.where(inlier[:, None], k0, -1e30), axis=0)
        kmin1 = tl.min(tl.where(inlier[:, None], k1, 1e30), axis=0)
        kmax1 = tl.max(tl.where(inlier[:, None], k1, -1e30), axis=0)
        kmin2 = tl.min(tl.where(inlier[:, None], k2, 1e30), axis=0)
        kmax2 = tl.max(tl.where(inlier[:, None], k2, -1e30), axis=0)
        kmin3 = tl.min(tl.where(inlier[:, None], k3, 1e30), axis=0)
        kmax3 = tl.max(tl.where(inlier[:, None], k3, -1e30), axis=0)
        b0 = kmin0 > kmax0; kmin0 = tl.where(b0, tl.min(k0, axis=0), kmin0); kmax0 = tl.where(b0, tl.max(k0, axis=0), kmax0)
        b1 = kmin1 > kmax1; kmin1 = tl.where(b1, tl.min(k1, axis=0), kmin1); kmax1 = tl.where(b1, tl.max(k1, axis=0), kmax1)
        b2 = kmin2 > kmax2; kmin2 = tl.where(b2, tl.min(k2, axis=0), kmin2); kmax2 = tl.where(b2, tl.max(k2, axis=0), kmax2)
        b3 = kmin3 > kmax3; kmin3 = tl.where(b3, tl.min(k3, axis=0), kmin3); kmax3 = tl.where(b3, tl.max(k3, axis=0), kmax3)

        ksc0_f16 = ((kmax0 - kmin0) / 3.0).to(tl.float16)
        ksc1_f16 = ((kmax1 - kmin1) / 3.0).to(tl.float16)
        ksc2_f16 = ((kmax2 - kmin2) / 3.0).to(tl.float16)
        ksc3_f16 = ((kmax3 - kmin3) / 3.0).to(tl.float16)
        kzp0_f16 = kmin0.to(tl.float16)
        kzp1_f16 = kmin1.to(tl.float16)
        kzp2_f16 = kmin2.to(tl.float16)
        kzp3_f16 = kmin3.to(tl.float16)

        ksc_ptr = (sub_base + KSC_OFF).to(tl.pointer_type(tl.float16))
        kzp_ptr = (sub_base + KZP_OFF).to(tl.pointer_type(tl.float16))
        tl.store(ksc_ptr + offs_p * 4 + 0, ksc0_f16)
        tl.store(ksc_ptr + offs_p * 4 + 1, ksc1_f16)
        tl.store(ksc_ptr + offs_p * 4 + 2, ksc2_f16)
        tl.store(ksc_ptr + offs_p * 4 + 3, ksc3_f16)
        tl.store(kzp_ptr + offs_p * 4 + 0, kzp0_f16)
        tl.store(kzp_ptr + offs_p * 4 + 1, kzp1_f16)
        tl.store(kzp_ptr + offs_p * 4 + 2, kzp2_f16)
        tl.store(kzp_ptr + offs_p * 4 + 3, kzp3_f16)

        ks0 = ksc0_f16.to(tl.float32); kz0 = kzp0_f16.to(tl.float32)
        ks1 = ksc1_f16.to(tl.float32); kz1 = kzp1_f16.to(tl.float32)
        ks2 = ksc2_f16.to(tl.float32); kz2 = kzp2_f16.to(tl.float32)
        ks3 = ksc3_f16.to(tl.float32); kz3 = kzp3_f16.to(tl.float32)
        ik0 = tl.where(ks0 > 1e-8, 1.0 / tl.maximum(ks0, 1e-8), 0.0)
        ik1 = tl.where(ks1 > 1e-8, 1.0 / tl.maximum(ks1, 1e-8), 0.0)
        ik2 = tl.where(ks2 > 1e-8, 1.0 / tl.maximum(ks2, 1e-8), 0.0)
        ik3 = tl.where(ks3 > 1e-8, 1.0 / tl.maximum(ks3, 1e-8), 0.0)

        vsc_ptr = (sub_base + VSC_OFF).to(tl.pointer_type(tl.float16))
        vzp_ptr = (sub_base + VZP_OFF).to(tl.pointer_type(tl.float16))

        for t in range(0, SUB_BLK):
            ti = (pid_m * SUB_BLK + t) if CONTIG_TOK else tl.load(sub_tok_idx_ptr + pid_m * SUB_BLK + t).to(tl.int64)
            kb = k_ptr + ti * stride_kn + pid_h * stride_kh
            x0 = tl.load(kb + offs_p * 4 + 0).to(tl.float32)
            x1 = tl.load(kb + offs_p * 4 + 1).to(tl.float32)
            x2 = tl.load(kb + offs_p * 4 + 2).to(tl.float32)
            x3 = tl.load(kb + offs_p * 4 + 3).to(tl.float32)
            q0 = tl.minimum(tl.maximum(tl.floor((x0 - kz0) * ik0 + 0.5), 0.0), 3.0).to(tl.uint32)
            q1 = tl.minimum(tl.maximum(tl.floor((x1 - kz1) * ik1 + 0.5), 0.0), 3.0).to(tl.uint32)
            q2 = tl.minimum(tl.maximum(tl.floor((x2 - kz2) * ik2 + 0.5), 0.0), 3.0).to(tl.uint32)
            q3 = tl.minimum(tl.maximum(tl.floor((x3 - kz3) * ik3 + 0.5), 0.0), 3.0).to(tl.uint32)
            tl.store(
                sub_base + K_OFF + t * PACK_D + offs_p,
                (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8),
            )

            vb = v_ptr + ti * stride_vn + pid_h * stride_vh
            for g in tl.static_range(N_VGRP):
                gb = g * 64
                y0 = tl.load(vb + gb + offs_g * 4 + 0).to(tl.float32)
                y1 = tl.load(vb + gb + offs_g * 4 + 1).to(tl.float32)
                y2 = tl.load(vb + gb + offs_g * 4 + 2).to(tl.float32)
                y3 = tl.load(vb + gb + offs_g * 4 + 3).to(tl.float32)
                vmin = tl.minimum(
                    tl.minimum(tl.min(y0, axis=0), tl.min(y1, axis=0)),
                    tl.minimum(tl.min(y2, axis=0), tl.min(y3, axis=0)),
                )
                vmax = tl.maximum(
                    tl.maximum(tl.max(y0, axis=0), tl.max(y1, axis=0)),
                    tl.maximum(tl.max(y2, axis=0), tl.max(y3, axis=0)),
                )
                vsc_f16 = ((vmax - vmin) / 3.0).to(tl.float16)
                vzp_f16 = vmin.to(tl.float16)
                tl.store(vsc_ptr + t * N_VGRP + g, vsc_f16)
                tl.store(vzp_ptr + t * N_VGRP + g, vzp_f16)
                vs = vsc_f16.to(tl.float32)
                vz = vzp_f16.to(tl.float32)
                iv = tl.where(vs > 1e-8, 1.0 / tl.maximum(vs, 1e-8), 0.0)
                qv0 = tl.minimum(tl.maximum(tl.floor((y0 - vz) * iv + 0.5), 0.0), 3.0).to(tl.uint32)
                qv1 = tl.minimum(tl.maximum(tl.floor((y1 - vz) * iv + 0.5), 0.0), 3.0).to(tl.uint32)
                qv2 = tl.minimum(tl.maximum(tl.floor((y2 - vz) * iv + 0.5), 0.0), 3.0).to(tl.uint32)
                qv3 = tl.minimum(tl.maximum(tl.floor((y3 - vz) * iv + 0.5), 0.0), 3.0).to(tl.uint32)
                tl.store(
                    sub_base + V_OFF + t * PACK_D + g * 16 + offs_g,
                    (qv0 | (qv1 << 2) | (qv2 << 4) | (qv3 << 6)).to(tl.uint8),
                )

    @triton.jit
    def _kivi_unpack_paged_2b_planar_kernel(
        kv_sub_ptr,        # (num_blocks, n_sub, Hk, sub_bytes) uint8
        block_table_ptr,   # (max_num_blocks,) int32
        k_out_ptr,         # (kv_len, Hk, D) bf16
        v_out_ptr,         # (kv_len, Hk, D) bf16
        kv_len,
        stride_cb, stride_cs, stride_ch,
        stride_ot, stride_oh,
        K_OFF: tl.constexpr, V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr, KZP_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr, VZP_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Fused single-launch Triton unpack of planar KIVI-2bit directly into BF16 scratch."""
        pid_s = tl.program_id(0)
        pid_h = tl.program_id(1)
        t_start = pid_s * SUB_BLK
        if t_start >= kv_len:
            return
        blk_idx = t_start // BLOCK_SIZE
        sub_in_blk = (t_start - blk_idx * BLOCK_SIZE) // SUB_BLK
        phys_blk = tl.load(block_table_ptr + blk_idx).to(tl.int64)
        sub_base = kv_sub_ptr + phys_blk * stride_cb + sub_in_blk * stride_cs + pid_h * stride_ch

        PACK_D: tl.constexpr = HEAD_DIM // 4
        N_VGRP: tl.constexpr = HEAD_DIM // 64
        offs_p = tl.arange(0, PACK_D)
        offs_g = tl.arange(0, 16)

        ksc_ptr = (sub_base + KSC_OFF).to(tl.pointer_type(tl.float16))
        kzp_ptr = (sub_base + KZP_OFF).to(tl.pointer_type(tl.float16))
        ks0 = tl.load(ksc_ptr + offs_p * 4 + 0).to(tl.float32)
        ks1 = tl.load(ksc_ptr + offs_p * 4 + 1).to(tl.float32)
        ks2 = tl.load(ksc_ptr + offs_p * 4 + 2).to(tl.float32)
        ks3 = tl.load(ksc_ptr + offs_p * 4 + 3).to(tl.float32)
        kz0 = tl.load(kzp_ptr + offs_p * 4 + 0).to(tl.float32)
        kz1 = tl.load(kzp_ptr + offs_p * 4 + 1).to(tl.float32)
        kz2 = tl.load(kzp_ptr + offs_p * 4 + 2).to(tl.float32)
        kz3 = tl.load(kzp_ptr + offs_p * 4 + 3).to(tl.float32)

        vsc_ptr = (sub_base + VSC_OFF).to(tl.pointer_type(tl.float16))
        vzp_ptr = (sub_base + VZP_OFF).to(tl.pointer_type(tl.float16))

        for t in range(0, SUB_BLK):
            pos = t_start + t
            if pos < kv_len:
                pk = tl.load(sub_base + K_OFF + t * PACK_D + offs_p).to(tl.uint32)
                k0 = ((pk & 0x03).to(tl.float32) * ks0 + kz0).to(tl.bfloat16)
                k1 = (((pk >> 2) & 0x03).to(tl.float32) * ks1 + kz1).to(tl.bfloat16)
                k2 = (((pk >> 4) & 0x03).to(tl.float32) * ks2 + kz2).to(tl.bfloat16)
                k3 = (((pk >> 6) & 0x03).to(tl.float32) * ks3 + kz3).to(tl.bfloat16)
                ko = k_out_ptr + pos * stride_ot + pid_h * stride_oh
                tl.store(ko + offs_p * 4 + 0, k0)
                tl.store(ko + offs_p * 4 + 1, k1)
                tl.store(ko + offs_p * 4 + 2, k2)
                tl.store(ko + offs_p * 4 + 3, k3)

                vo = v_out_ptr + pos * stride_ot + pid_h * stride_oh
                for g in tl.static_range(N_VGRP):
                    vs = tl.load(vsc_ptr + t * N_VGRP + g).to(tl.float32)
                    vz = tl.load(vzp_ptr + t * N_VGRP + g).to(tl.float32)
                    pv = tl.load(sub_base + V_OFF + t * PACK_D + g * 16 + offs_g).to(tl.uint32)
                    v0 = ((pv & 0x03).to(tl.float32) * vs + vz).to(tl.bfloat16)
                    v1 = (((pv >> 2) & 0x03).to(tl.float32) * vs + vz).to(tl.bfloat16)
                    v2 = (((pv >> 4) & 0x03).to(tl.float32) * vs + vz).to(tl.bfloat16)
                    v3 = (((pv >> 6) & 0x03).to(tl.float32) * vs + vz).to(tl.bfloat16)
                    gb = g * 64
                    tl.store(vo + gb + offs_g * 4 + 0, v0)
                    tl.store(vo + gb + offs_g * 4 + 1, v1)
                    tl.store(vo + gb + offs_g * 4 + 2, v2)
                    tl.store(vo + gb + offs_g * 4 + 3, v3)

    @triton.jit
    def _kivi_paged_decode_2b_splitk_kernel(
        q_ptr,             # (B, Q_LEN, Hq, D) fp32 (unrotated raw post-RoPE)
        kv_sub_ptr,        # (num_blocks, n_sub, Hk, sub_bytes) uint8
        block_table_ptr,   # (B, max_num_blocks) int32
        seq_lens_ptr,      # (B,) int32
        sink_k_ptr, sink_v_ptr, blk_to_sink_ptr,
        tail_k_ptr, tail_v_ptr, tail_owner_blk_ptr, tail_valid_sub_ptr, tail_slot_ids_ptr,
        mid_o_ptr, mid_lse_ptr, scale,
        stride_qb, stride_qq, stride_qh,
        stride_cb, stride_cs, stride_ch, stride_btb,
        stride_sks, stride_skt, stride_skh,
        stride_ts, stride_tt, stride_th,
        stride_mob, stride_moq, stride_moh, stride_mos,
        stride_lb, stride_lq, stride_lh,
        K_OFF: tl.constexpr, V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr, KZP_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr, VZP_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr, Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr, BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr, SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr, NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr, TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
        MAX_TBT_IDX: tl.constexpr = 7,
    ):
        """Fused KIVI-2bit split-K FlashDecoding kernel (exact sinks + exact BF16 tail + 2-bit K/V)."""
        pid_bm = tl.program_id(0)
        pid_b = pid_bm // NUM_M_TILES
        pid_m = pid_bm - pid_b * NUM_M_TILES
        pid_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        M_ACT: tl.constexpr = Q_LEN * NUM_KV_GROUPS
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < M_ACT
        q_step = tl.minimum(offs_m // NUM_KV_GROUPS, Q_LEN - 1)
        offs_g = tl.minimum(offs_m - (offs_m // NUM_KV_GROUPS) * NUM_KV_GROUPS, NUM_KV_GROUPS - 1)
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g

        seq_len = tl.load(seq_lens_ptr + pid_b)
        past_len = seq_len - Q_LEN
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, past_len - SLIDING_WINDOW + 1)
        eff_len = tl.maximum(0, seq_len - start_all)

        use_tail = False
        tail_slot = 0
        tail_start = seq_len
        tail_rem = 0
        quant_end = seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == 64):
            if eff_len > 0:
                pos_last = seq_len - 1
                cur_sub = pos_last // 64
                t_rem = seq_len - cur_sub * 64
                if t_rem < 64:
                    if HAS_BP_TAIL:
                        if tl.load(tail_v_ptr + pid_b * STRIDE_TBT) > 0:
                            use_tail = True
                            tail_start = cur_sub * 64
                            tail_rem = t_rem
                            quant_end = tail_start
                    else:
                        t_blk_idx = pos_last // BLOCK_SIZE
                        t_phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + t_blk_idx)
                        t_sl = tl.load(tail_slot_ids_ptr + pid_b) if HAS_SLOT_IDS else (t_phys_blk % TAIL_SLOTS)
                        if (t_sl >= 0) and (t_sl < TAIL_SLOTS):
                            if (tl.load(tail_owner_blk_ptr + t_sl) == t_phys_blk) and (
                                tl.load(tail_valid_sub_ptr + t_sl) == cur_sub
                            ):
                                use_tail = True
                                tail_slot = t_sl
                                tail_start = cur_sub * 64
                                tail_rem = t_rem
                                quant_end = tail_start

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        PACK_D: tl.constexpr = HEAD_DIM // 4
        N_VGRP: tl.constexpr = HEAD_DIM // 64
        offs_p = tl.arange(0, PACK_D)
        offs_t = tl.arange(0, TILE_T)
        vgrp_idx = offs_p // 16  # maps PACK_D index -> group in [0..N_VGRP-1]

        q_base = q_ptr + pid_b * stride_qb + q_step[:, None] * stride_qq + q_heads[:, None] * stride_qh
        qf0 = tl.load(q_base + offs_p[None, :] * 4 + 0, mask=m_valid[:, None], other=0.0)
        qf1 = tl.load(q_base + offs_p[None, :] * 4 + 1, mask=m_valid[:, None], other=0.0)
        qf2 = tl.load(q_base + offs_p[None, :] * 4 + 2, mask=m_valid[:, None], other=0.0)
        qf3 = tl.load(q_base + offs_p[None, :] * 4 + 3, mask=m_valid[:, None], other=0.0)
        q0 = qf0.to(tl.float16); q1 = qf1.to(tl.float16)
        q2 = qf2.to(tl.float16); q3 = qf3.to(tl.float16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)

        has_seq_sink = False
        sink_slot = -1
        if HAS_EXACT_SINKS:
            if eff_len > 0:
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                sink_slot = tl.load(blk_to_sink_ptr + blk0)
                has_seq_sink = (sink_slot >= 0) and (start_all < 4)

        if HAS_EXACT_SINKS and pid_s == 0:
            if has_seq_sink:
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < seq_len):
                        sb_k = sink_k_ptr + sink_slot * stride_sks + st * stride_skt + pid_kv * stride_skh
                        ek0 = tl.load(sb_k + offs_p * 4 + 0).to(tl.float32)
                        ek1 = tl.load(sb_k + offs_p * 4 + 1).to(tl.float32)
                        ek2 = tl.load(sb_k + offs_p * 4 + 2).to(tl.float32)
                        ek3 = tl.load(sb_k + offs_p * 4 + 3).to(tl.float32)
                        dot_s = scale * tl.sum(
                            qf0 * ek0[None, :] + qf1 * ek1[None, :] + qf2 * ek2[None, :] + qf3 * ek3[None, :],
                            axis=1,
                        )
                        if Q_LEN > 1:
                            sv_m = (st <= (past_len + q_step))
                            if SLIDING_WINDOW > 0:
                                sv_m = sv_m & (st >= (past_len + q_step - SLIDING_WINDOW + 1))
                            logit_s = tl.where(sv_m, dot_s, -float("inf"))
                        else:
                            logit_s = dot_s
                        m_new = tl.maximum(m_i, logit_s)
                        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                        ps = tl.where(m_new > -1e30, tl.exp(logit_s - m_new), 0.0)
                        l_i = l_i * alpha + ps
                        m_i = m_new
                        sb_v = sink_v_ptr + sink_slot * stride_sks + st * stride_skt + pid_kv * stride_skh
                        ev0 = tl.load(sb_v + offs_p * 4 + 0).to(tl.float32)
                        ev1 = tl.load(sb_v + offs_p * 4 + 1).to(tl.float32)
                        ev2 = tl.load(sb_v + offs_p * 4 + 2).to(tl.float32)
                        ev3 = tl.load(sb_v + offs_p * 4 + 3).to(tl.float32)
                        acc0 = acc0 * alpha[:, None] + ps[:, None] * ev0[None, :]
                        acc1 = acc1 * alpha[:, None] + ps[:, None] * ev1[None, :]
                        acc2 = acc2 * alpha[:, None] + ps[:, None] * ev2[None, :]
                        acc3 = acc3 * alpha[:, None] + ps[:, None] * ev3[None, :]

        if HAS_EXACT_TAIL and (SUB_BLK == 64) and pid_s == 0:
            if use_tail:
                ts_i64 = tail_slot.to(tl.int64)
                if not HAS_BP_TAIL:
                    if HAS_PAGED_TAIL:
                        tk_slot_base = tl.load(tail_k_ptr + (ts_i64 >> 3)).to(tl.pointer_type(tl.bfloat16)) + (ts_i64 & 7) * stride_ts
                        tv_slot_base = tl.load(tail_v_ptr + (ts_i64 >> 3)).to(tl.pointer_type(tl.bfloat16)) + (ts_i64 & 7) * stride_ts
                    else:
                        tk_slot_base = tail_k_ptr + ts_i64 * stride_ts
                        tv_slot_base = tail_v_ptr + ts_i64 * stride_ts
                for tail_off in tl.static_range(0, 64, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (t_idx < tail_rem) & (pos_t >= start_all) & (pos_t < seq_len)
                        if HAS_EXACT_SINKS:
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        if HAS_BP_TAIL:
                            tb_i = tl.minimum(t_idx // TOKS_PER_BLK, MAX_TBT_IDX)
                            tb_off = t_idx - tb_i * TOKS_PER_BLK
                            t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i, mask=valid_t, other=0).to(tl.int64)
                            tk_base = tail_k_ptr + t_phys[:, None] * stride_ts + tb_off[:, None] * stride_tt + pid_kv * stride_th
                            tv_base_bp = tk_base + HK_CONST * HEAD_DIM
                        else:
                            tk_base = tk_slot_base + t_idx[:, None] * stride_tt + pid_kv * stride_th
                            tv_base_bp = tv_slot_base + t_idx[:, None] * stride_tt + pid_kv * stride_th
                        tk0 = tl.load(tk_base + offs_p[None, :] * 4 + 0, mask=valid_t[:, None], other=0.0).to(tl.float16)
                        tk1 = tl.load(tk_base + offs_p[None, :] * 4 + 1, mask=valid_t[:, None], other=0.0).to(tl.float16)
                        tk2 = tl.load(tk_base + offs_p[None, :] * 4 + 2, mask=valid_t[:, None], other=0.0).to(tl.float16)
                        tk3 = tl.load(tk_base + offs_p[None, :] * 4 + 3, mask=valid_t[:, None], other=0.0).to(tl.float16)
                        dot_t = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
                        dot_t = tl.dot(q0, tl.trans(tk0), dot_t)
                        dot_t = tl.dot(q1, tl.trans(tk1), dot_t)
                        dot_t = tl.dot(q2, tl.trans(tk2), dot_t)
                        dot_t = tl.dot(q3, tl.trans(tk3), dot_t)
                        raw_lt = scale * dot_t
                        if Q_LEN > 1:
                            pv_t = valid_t[None, :] & (pos_t[None, :] <= (past_len + q_step[:, None]))
                            if SLIDING_WINDOW > 0:
                                pv_t = pv_t & (pos_t[None, :] >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1))
                            lt = tl.where(pv_t, raw_lt, -float("inf"))
                        else:
                            lt = tl.where(valid_t[None, :], raw_lt, -float("inf"))
                        t_max = tl.max(lt, axis=1)
                        m_new = tl.maximum(m_i, t_max)
                        alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
                        pt = tl.where(m_new[:, None] > -1e30, tl.exp(lt - m_new[:, None]), 0.0)
                        l_i = l_i * alpha + tl.sum(pt, axis=1)
                        m_i = m_new
                        tv_base = tv_base_bp
                        tv0 = tl.load(tv_base + offs_p[None, :] * 4 + 0, mask=valid_t[:, None], other=0.0).to(tl.float16)
                        tv1 = tl.load(tv_base + offs_p[None, :] * 4 + 1, mask=valid_t[:, None], other=0.0).to(tl.float16)
                        tv2 = tl.load(tv_base + offs_p[None, :] * 4 + 2, mask=valid_t[:, None], other=0.0).to(tl.float16)
                        tv3 = tl.load(tv_base + offs_p[None, :] * 4 + 3, mask=valid_t[:, None], other=0.0).to(tl.float16)
                        pt16 = pt.to(tl.float16)
                        acc0 = tl.dot(pt16, tv0, acc0 * alpha[:, None])
                        acc1 = tl.dot(pt16, tv1, acc1 * alpha[:, None])
                        acc2 = tl.dot(pt16, tv2, acc2 * alpha[:, None])
                        acc3 = tl.dot(pt16, tv3, acc3 * alpha[:, None])

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = (pos >= start_all) & (pos < quant_end)
            if HAS_EXACT_SINKS:
                if has_seq_sink:
                    valid = valid & (pos >= 4)

            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            sub_in_blk = blk_off0 // SUB_BLK
            sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
            sub_base = kv_sub_ptr + phys_blk * stride_cb + sub_in_blk * stride_cs + pid_kv * stride_ch

            # Per-channel K scale and zero-point loaded ONCE per tile:
            # <q, q_k * k_sc + k_zp> = <q * k_sc, q_k> + <q, k_zp>
            ksc_p = (sub_base + KSC_OFF).to(tl.pointer_type(tl.float16))
            kzp_p = (sub_base + KZP_OFF).to(tl.pointer_type(tl.float16))
            ks0 = tl.load(ksc_p + offs_p * 4 + 0).to(tl.float32)
            ks1 = tl.load(ksc_p + offs_p * 4 + 1).to(tl.float32)
            ks2 = tl.load(ksc_p + offs_p * 4 + 2).to(tl.float32)
            ks3 = tl.load(ksc_p + offs_p * 4 + 3).to(tl.float32)
            kz0 = tl.load(kzp_p + offs_p * 4 + 0).to(tl.float32)
            kz1 = tl.load(kzp_p + offs_p * 4 + 1).to(tl.float32)
            kz2 = tl.load(kzp_p + offs_p * 4 + 2).to(tl.float32)
            kz3 = tl.load(kzp_p + offs_p * 4 + 3).to(tl.float32)

            q_dot_kzp = tl.sum(
                qf0 * kz0[None, :] + qf1 * kz1[None, :] + qf2 * kz2[None, :] + qf3 * kz3[None, :],
                axis=1,
            )
            qs0 = (qf0 * ks0[None, :]).to(tl.float16)
            qs1 = (qf1 * ks1[None, :]).to(tl.float16)
            qs2 = (qf2 * ks2[None, :]).to(tl.float16)
            qs3 = (qf3 * ks3[None, :]).to(tl.float16)

            kb = tl.load(
                sub_base + K_OFF + (sub_off0 + offs_t[:, None]) * PACK_D + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.uint32)
            kc0 = (kb & 3).to(tl.float16)
            kc1 = ((kb >> 2) & 3).to(tl.float16)
            kc2 = ((kb >> 4) & 3).to(tl.float16)
            kc3 = ((kb >> 6) & 3).to(tl.float16)

            dot_z = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(qs0, tl.trans(kc0), dot_z)
            dot_z = tl.dot(qs1, tl.trans(kc1), dot_z)
            dot_z = tl.dot(qs2, tl.trans(kc2), dot_z)
            dot_z = tl.dot(qs3, tl.trans(kc3), dot_z)

            raw_logits = scale * (dot_z + q_dot_kzp[:, None])
            if Q_LEN > 1:
                pair_valid = valid[None, :] & (pos[None, :] <= (past_len + q_step[:, None]))
                if SLIDING_WINDOW > 0:
                    pair_valid = pair_valid & (pos[None, :] >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1))
                logits = tl.where(pair_valid, raw_logits, -float("inf"))
            else:
                logits = tl.where(valid[None, :], raw_logits, -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            # Per-token group-64 V dequantization: v_hat = v_code * v_sc + v_zp
            vsc_p = (sub_base + VSC_OFF).to(tl.pointer_type(tl.float16))
            vzp_p = (sub_base + VZP_OFF).to(tl.pointer_type(tl.float16))
            vsc_tg = tl.load(
                vsc_p + (sub_off0 + offs_t[:, None]) * N_VGRP + vgrp_idx[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            vzp_tg = tl.load(
                vzp_p + (sub_off0 + offs_t[:, None]) * N_VGRP + vgrp_idx[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)

            vb = tl.load(
                sub_base + V_OFF + (sub_off0 + offs_t[:, None]) * PACK_D + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.uint32)
            vv0 = ((vb & 3).to(tl.float32) * vsc_tg + vzp_tg).to(tl.float16)
            vv1 = (((vb >> 2) & 3).to(tl.float32) * vsc_tg + vzp_tg).to(tl.float16)
            vv2 = (((vb >> 4) & 3).to(tl.float32) * vsc_tg + vzp_tg).to(tl.float16)
            vv3 = (((vb >> 6) & 3).to(tl.float32) * vsc_tg + vzp_tg).to(tl.float16)

            p16 = p.to(tl.float16)
            acc0 = tl.dot(p16, vv0, acc0 * alpha[:, None])
            acc1 = tl.dot(p16, vv1, acc1 * alpha[:, None])
            acc2 = tl.dot(p16, vv2, acc2 * alpha[:, None])
            acc3 = tl.dot(p16, vv3, acc3 * alpha[:, None])

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr + pid_b * stride_mob + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh + pid_s * stride_mos
        )
        tl.store(mo_base + offs_p[None, :] * 4 + 0, acc0 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 1, acc1 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 2, acc2 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 3, acc3 * inv_l, mask=m_valid[:, None])
        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_step * stride_lq + q_heads * stride_lh + pid_s
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=m_valid,
        )


def kivi_store(
    key: torch.Tensor,          # (N, Hk, D)
    value: torch.Tensor,        # (N, Hk, D)
    kv_cache: torch.Tensor,     # (num_blocks, block_size, Hk, ss) uint8
    slot_mapping: torch.Tensor, # (N,) int64/int32
) -> None:
    """Quantize and scatter-store KIVI-2bit (per-channel K over 64-tok sub-blocks, per-token G=64 V)."""
    N, Hk, D = key.shape
    if N == 0:
        return
    num_blocks, block_size, _, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    if sub_blk > N or _is_graph_capturing(key.device):
        return
    layout = kivi_subblock_layout(D, sub_blk=sub_blk)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    n_sub = block_size // sub_blk
    n_vgrp = D // KIVI_GROUP_SIZE
    pack_d = (D * 2) // 8

    sm = slot_mapping.to(torch.int64)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    can_triton = HAVE_TRITON and on_gpu and (D % KIVI_GROUP_SIZE == 0) and (D & (D - 1)) == 0 and (sub_blk & (sub_blk - 1)) == 0 and (D <= 128 or key.is_cuda)

    # Fast zero-sort Triton path for contiguous aligned full sub-blocks
    if can_triton and (N % sub_blk == 0):
        M_fast = N // sub_blk
        sm_2d = sm.view(M_fast, sub_blk)
        first = sm_2d[:, 0]
        ar = torch.arange(sub_blk, device=key.device, dtype=sm.dtype)
        if bool(((first >= 0) & ((first % sub_blk) == 0) & ((sm_2d - first.unsqueeze(1)) == ar.unsqueeze(0)).all(dim=1)).all()):
            fast_subs = (first // sub_blk).contiguous()
            k_c = key.contiguous()
            v_c = value.contiguous()
            _kivi_prefill_store_2b_kernel[(M_fast, Hk)](
                k_c, v_c, kv_sub4d, fast_subs, fast_subs,
                k_c.stride(0), k_c.stride(1),
                v_c.stride(0), v_c.stride(1),
                kv_sub4d.stride(0), kv_sub4d.stride(1), kv_sub4d.stride(2),
                K_OFF=layout["k_codes"][0], V_OFF=layout["v_codes"][0],
                KSC_OFF=layout["k_sc"][0], KZP_OFF=layout["k_zp"][0],
                VSC_OFF=layout["v_sc"][0], VZP_OFF=layout["v_zp"][0],
                N_SUB=n_sub, SUB_BLK=sub_blk, HEAD_DIM=D,
                CONTIG_TOK=True,
            )
            return

    valid = sm >= 0
    if not bool(valid.any()):
        return

    # Full sub-blocks get exact KIVI per-channel K quantization (excluding outlier sinks > 3x median)
    sub_ids = torch.where(valid, sm // sub_blk, torch.full_like(sm, -1))
    valid_subs = sub_ids[valid]
    uniq, inv, counts = torch.unique(valid_subs, return_inverse=True, return_counts=True)
    full_mask = counts == sub_blk

    if bool(full_mask.any()):
        M = int(full_mask.sum().item())
        tok_is_full = full_mask[inv]
        full_tok_idx = valid.nonzero(as_tuple=False).squeeze(-1)[tok_is_full]
        full_sub_of_tok = sub_ids[full_tok_idx]
        order = torch.argsort(full_sub_of_tok, stable=True)
        sorted_idx = full_tok_idx[order].view(M, sub_blk)
        sorted_subs = full_sub_of_tok[order].view(M, sub_blk)[:, 0]

        if can_triton:
            k_c = key.contiguous()
            v_c = value.contiguous()
            si32 = sorted_idx.to(torch.int32).contiguous()
            ss64 = sorted_subs.contiguous()
            _kivi_prefill_store_2b_kernel[(M, Hk)](
                k_c, v_c, kv_sub4d, si32, ss64,
                k_c.stride(0), k_c.stride(1),
                v_c.stride(0), v_c.stride(1),
                kv_sub4d.stride(0), kv_sub4d.stride(1), kv_sub4d.stride(2),
                K_OFF=layout["k_codes"][0], V_OFF=layout["v_codes"][0],
                KSC_OFF=layout["k_sc"][0], KZP_OFF=layout["k_zp"][0],
                VSC_OFF=layout["v_sc"][0], VZP_OFF=layout["v_zp"][0],
                N_SUB=n_sub, SUB_BLK=sub_blk, HEAD_DIM=D,
                CONTIG_TOK=False,
            )
            return

        k_f = key.float()
        v_f = value.float()
        k_grp = k_f[sorted_idx]  # (M, sub_blk, Hk, D)
        v_grp = v_f[sorted_idx]  # (M, sub_blk, Hk, D)

        # Exclude massive-activation sinks (> 3x sub-block median norm) from per-channel K range
        k_norm = k_grp.square().sum(dim=-1).sqrt()  # (M, sub_blk, Hk)
        k_med = k_norm.median(dim=1, keepdim=True).values.clamp_min(1e-6)
        inlier = k_norm <= 3.0 * k_med  # (M, sub_blk, Hk)
        k_for_min = torch.where(inlier.unsqueeze(-1), k_grp, torch.full_like(k_grp, 1e30))
        k_for_max = torch.where(inlier.unsqueeze(-1), k_grp, torch.full_like(k_grp, -1e30))
        k_min = k_for_min.amin(dim=1)  # (M, Hk, D)
        k_max = k_for_max.amax(dim=1)
        # Fallback if all masked (shouldn't happen)
        bad = k_min > k_max
        if bool(bad.any()):
            k_min = torch.where(bad, k_grp.amin(dim=1), k_min)
            k_max = torch.where(bad, k_grp.amax(dim=1), k_max)

        k_sc_f16 = ((k_max - k_min) / 3.0).to(torch.float16)
        k_zp_f16 = k_min.to(torch.float16)
        k_sc_f = k_sc_f16.float().unsqueeze(1)
        k_zp_f = k_zp_f16.float().unsqueeze(1)
        ik = torch.where(k_sc_f > 1e-8, 1.0 / k_sc_f.clamp_min(1e-8), torch.zeros_like(k_sc_f))
        k_q = ((k_grp - k_zp_f) * ik).round().clamp(0, 3).to(torch.uint8)  # (M, sub_blk, Hk, D)
        k_packed = pack_bits(k_q.transpose(1, 2), 2)  # (M, Hk, sub_blk, pack_d)

        # Per-token group-64 V quantization
        v_g = v_grp.transpose(1, 2).reshape(M, Hk, sub_blk, n_vgrp, KIVI_GROUP_SIZE)
        v_min = v_g.amin(dim=-1)  # (M, Hk, sub_blk, n_vgrp)
        v_max = v_g.amax(dim=-1)
        v_sc_f16 = ((v_max - v_min) / 3.0).to(torch.float16)
        v_zp_f16 = v_min.to(torch.float16)
        v_sc_f = v_sc_f16.float().unsqueeze(-1)
        v_zp_f = v_zp_f16.float().unsqueeze(-1)
        iv = torch.where(v_sc_f > 1e-8, 1.0 / v_sc_f.clamp_min(1e-8), torch.zeros_like(v_sc_f))
        v_q = ((v_g - v_zp_f) * iv).round().clamp(0, 3).to(torch.uint8).reshape(M, Hk, sub_blk, D)
        v_packed = pack_bits(v_q, 2)  # (M, Hk, sub_blk, pack_d)

        s_blks = sorted_subs // n_sub
        s_sib = sorted_subs - s_blks * n_sub
        kv_sub4d[s_blks, s_sib, :, layout["k_codes"][0] : layout["k_codes"][1]] = k_packed.reshape(M, Hk, sub_blk * pack_d)
        kv_sub4d[s_blks, s_sib, :, layout["v_codes"][0] : layout["v_codes"][1]] = v_packed.reshape(M, Hk, sub_blk * pack_d)
        kv_sub4d[s_blks, s_sib, :, layout["k_sc"][0] : layout["k_sc"][1]] = k_sc_f16.contiguous().view(torch.uint8).reshape(M, Hk, D * 2)
        kv_sub4d[s_blks, s_sib, :, layout["k_zp"][0] : layout["k_zp"][1]] = k_zp_f16.contiguous().view(torch.uint8).reshape(M, Hk, D * 2)
        kv_sub4d[s_blks, s_sib, :, layout["v_sc"][0] : layout["v_sc"][1]] = v_sc_f16.contiguous().view(torch.uint8).reshape(M, Hk, sub_blk * n_vgrp * 2)
        kv_sub4d[s_blks, s_sib, :, layout["v_zp"][0] : layout["v_zp"][1]] = v_zp_f16.contiguous().view(torch.uint8).reshape(M, Hk, sub_blk * n_vgrp * 2)


def kivi_tail_update_and_flush(
    key: torch.Tensor,              # (B, Hk, D)
    value: torch.Tensor,            # (B, Hk, D)
    kv_cache: torch.Tensor,         # (num_blocks, block_size, Hk, ss) uint8
    block_table: torch.Tensor,      # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,         # (B,) int32
    tail_k: torch.Tensor | None,
    tail_v: torch.Tensor | None,
    tail_owner_blk: torch.Tensor | None,
    tail_valid_sub: torch.Tensor | None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    tail_slot_ids: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
) -> None:
    """Graph-safe KIVI-2bit decode tail update + online 64-token per-channel K / per-token V flush."""
    B, Hk, D = key.shape
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    has_bp_tail = tail_blk_table is not None
    if has_bp_tail:
        k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
        has_paged_tail = False
        tail_slots = 1
        if k_tail <= 0 or toks_per_blk <= 0:
            return
    else:
        if tail_k is None or tail_v is None or tail_owner_blk is None or tail_valid_sub is None:
            return
        toks_per_blk = 1
        has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
        tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if B == 0 or block_size < KIVI_TAIL_SUB_BLK or dc_subblock_size(block_size) != KIVI_TAIL_SUB_BLK or tail_slots <= 0:
        return
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if not (HAVE_TRITON and on_gpu and (D % KIVI_GROUP_SIZE == 0)):
        return

    k_f = key.float().contiguous()
    v_f = value.float().contiguous()
    bt = block_table.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()
    has_slot_ids = (not has_bp_tail) and (tail_slot_ids is not None)
    ts_ptr = tail_slot_ids.to(torch.int32).contiguous() if has_slot_ids else sl

    has_exact_sinks = blk_to_sink is not None and sink_k is not None and sink_v is not None
    b2s_ptr = blk_to_sink if has_exact_sinks else sl
    sk_ptr = sink_k if has_exact_sinks else k_f
    sv_ptr = sink_v if has_exact_sinks else v_f
    if has_bp_tail:
        tk_arg = kv_cache.view(torch.bfloat16)
        tv_arg = tail_blk_table.to(torch.int32).contiguous()
        tob_arg = sl
        tvs_arg = sl
        t_stride_s = (block_size * Hk * ss) // 2
        t_stride_t = 2 * Hk * D
        t_stride_h = D
        stride_tbt = tv_arg.stride(0)
    else:
        tk_arg = tail_k
        tv_arg = tail_v
        tob_arg = tail_owner_blk
        tvs_arg = tail_valid_sub
        t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
        t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
        t_stride_h = D if has_paged_tail else tail_k.stride(2)
        stride_tbt = 8

    _manifold_tail_append_kernel[(B, Hk)](
        k_f, v_f, bt, sl, ts_ptr,
        b2s_ptr, sk_ptr, sv_ptr,
        tk_arg, tv_arg, tob_arg, tvs_arg,
        k_f.stride(0), k_f.stride(1),
        v_f.stride(0), v_f.stride(1),
        bt.stride(0),
        sk_ptr.stride(0) if has_exact_sinks else 0,
        sk_ptr.stride(1) if has_exact_sinks else 0,
        sk_ptr.stride(2) if has_exact_sinks else 0,
        t_stride_s, t_stride_t, t_stride_h,
        BLOCK_SIZE=block_size,
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        HAS_EXACT_SINKS=has_exact_sinks,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
    )

    kv_sub4d = as_planar_subblocks(kv_cache, KIVI_TAIL_SUB_BLK)
    layout = kivi_subblock_layout(D, sub_blk=KIVI_TAIL_SUB_BLK)
    _kivi_tail_flush_2b_kernel[(B, Hk)](
        bt, sl, ts_ptr,
        tk_arg, tv_arg, tob_arg, tvs_arg,
        kv_sub4d,
        bt.stride(0),
        t_stride_s, t_stride_t, t_stride_h,
        kv_sub4d.stride(0), kv_sub4d.stride(1), kv_sub4d.stride(2),
        K_OFF=layout["k_codes"][0], V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0], KZP_OFF=layout["k_zp"][0],
        VSC_OFF=layout["v_sc"][0], VZP_OFF=layout["v_zp"][0],
        BLOCK_SIZE=block_size, TAIL_SLOTS=tail_slots, HEAD_DIM=D,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
    )


def kivi_tail_flush_subblock(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    completed_seq_len: int,
    tail_k: torch.Tensor | None,
    tail_v: torch.Tensor | None,
    tail_owner_blk: torch.Tensor | None,
    tail_valid_sub: torch.Tensor | None,
    tail_slot_id: int | None = None,
    head_dim: int | None = None,
    tail_blk_row: torch.Tensor | None = None,
) -> None:
    """Flush a single completed 64-token KIVI tail sub-block (continuation prefill)."""
    block_size, Hk, ss = kv_cache.shape[1], kv_cache.shape[2], kv_cache.shape[3]
    has_bp_tail = tail_blk_row is not None
    if has_bp_tail:
        D = int(head_dim)
        k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
        has_paged_tail = False
        tail_slots = 1
        if k_tail <= 0 or toks_per_blk <= 0:
            return
    else:
        if tail_k is None or tail_v is None or tail_owner_blk is None or tail_valid_sub is None:
            return
        toks_per_blk = 1
        has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
        D = int(head_dim) if head_dim is not None else tail_k.shape[3]
        tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if (
        completed_seq_len <= 0
        or (completed_seq_len & 63) != 0
        or block_size < KIVI_TAIL_SUB_BLK
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or tail_slots <= 0
    ):
        return
    kv_sub4d = as_planar_subblocks(kv_cache, KIVI_TAIL_SUB_BLK)
    layout = kivi_subblock_layout(D, sub_blk=KIVI_TAIL_SUB_BLK)
    bt = block_table_row.unsqueeze(0).to(torch.int32).contiguous()
    sl = torch.tensor([completed_seq_len], device=kv_cache.device, dtype=torch.int32)
    has_slot_ids = (not has_bp_tail) and (tail_slot_id is not None)
    ts_ptr = (
        torch.tensor([int(tail_slot_id)], device=kv_cache.device, dtype=torch.int32)
        if has_slot_ids
        else sl
    )
    if has_bp_tail:
        tk_arg = kv_cache.view(torch.bfloat16)
        tv_arg = tail_blk_row.unsqueeze(0).to(torch.int32).contiguous()
        tob_arg = sl
        tvs_arg = sl
        t_stride_s = (block_size * Hk * ss) // 2
        t_stride_t = 2 * Hk * D
        t_stride_h = D
        stride_tbt = tv_arg.stride(0)
    else:
        tk_arg = tail_k
        tv_arg = tail_v
        tob_arg = tail_owner_blk
        tvs_arg = tail_valid_sub
        t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
        t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
        t_stride_h = D if has_paged_tail else tail_k.stride(2)
        stride_tbt = 8
    _kivi_tail_flush_2b_kernel[(1, Hk)](
        bt, sl, ts_ptr,
        tk_arg, tv_arg, tob_arg, tvs_arg,
        kv_sub4d,
        bt.stride(0),
        t_stride_s, t_stride_t, t_stride_h,
        kv_sub4d.stride(0), kv_sub4d.stride(1), kv_sub4d.stride(2),
        K_OFF=layout["k_codes"][0], V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0], KZP_OFF=layout["k_zp"][0],
        VSC_OFF=layout["v_sc"][0], VZP_OFF=layout["v_zp"][0],
        BLOCK_SIZE=block_size, TAIL_SLOTS=tail_slots, HEAD_DIM=D,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
    )


def kivi_tail_flush_evicted(
    kv_cache: torch.Tensor,
    evict_meta: torch.Tensor,
    tail_k: torch.Tensor,
    tail_v: torch.Tensor,
    tail_owner_blk: torch.Tensor,
    tail_valid_sub: torch.Tensor,
    head_dim: int | None = None,
) -> None:
    """Graph-safe partial-block KIVI-2bit flush on request completion or slot eviction."""
    M = evict_meta.shape[0]
    block_size, Hk = kv_cache.shape[1], kv_cache.shape[2]
    has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
    D = int(head_dim) if head_dim is not None else tail_k.shape[3]
    tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if (
        M <= 0
        or block_size < KIVI_TAIL_SUB_BLK
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or tail_slots <= 0
    ):
        return
    kv_sub4d = as_planar_subblocks(kv_cache, KIVI_TAIL_SUB_BLK)
    layout = kivi_subblock_layout(D, sub_blk=KIVI_TAIL_SUB_BLK)
    em = evict_meta.to(torch.int32).contiguous()
    t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
    t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
    t_stride_h = D if has_paged_tail else tail_k.stride(2)
    _kivi_tail_flush_2b_kernel[(M, Hk)](
        em, em, em,
        tail_k, tail_v, tail_owner_blk, tail_valid_sub,
        kv_sub4d,
        5,
        t_stride_s, t_stride_t, t_stride_h,
        kv_sub4d.stride(0), kv_sub4d.stride(1), kv_sub4d.stride(2),
        K_OFF=layout["k_codes"][0], V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0], KZP_OFF=layout["k_zp"][0],
        VSC_OFF=layout["v_sc"][0], VZP_OFF=layout["v_zp"][0],
        BLOCK_SIZE=block_size, TAIL_SLOTS=tail_slots, HEAD_DIM=D,
        HAS_SLOT_IDS=True,
        IS_PARTIAL=True,
        HAS_PAGED_TAIL=has_paged_tail,
    )


def kivi_unpack_paged_to_bf16(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    head_dim: int,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
) -> None:
    """Single-launch fused Triton unpack of planar KIVI-2bit (+ exact sinks) into BF16 scratch."""
    if kv_len <= 0:
        return
    num_blocks, block_size, Hk, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = kivi_subblock_layout(head_dim, sub_blk=sub_blk)
    bt = block_table_row.to(torch.int32).contiguous()
    grid = ((kv_len + sub_blk - 1) // sub_blk, Hk)
    _kivi_unpack_paged_2b_planar_kernel[grid](
        kv_sub4d, bt, k_out, v_out, kv_len,
        kv_sub4d.stride(0), kv_sub4d.stride(1), kv_sub4d.stride(2),
        k_out.stride(0), k_out.stride(1),
        K_OFF=layout["k_codes"][0], V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0], KZP_OFF=layout["k_zp"][0],
        VSC_OFF=layout["v_sc"][0], VZP_OFF=layout["v_zp"][0],
        BLOCK_SIZE=block_size, SUB_BLK=sub_blk, HEAD_DIM=head_dim,
        num_warps=4,
    )
    if sink_k is not None and sink_v is not None and blk_to_sink is not None:
        b0 = int(bt[0].item())
        s_slot = int(blk_to_sink[b0].item())
        if s_slot >= 0:
            ns = min(NUM_EXACT_SINKS, kv_len)
            k_out[:ns].copy_(sink_k[s_slot, :ns].to(k_out.dtype))
            v_out[:ns].copy_(sink_v[s_slot, :ns].to(v_out.dtype))


def kivi_dequant_kv(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Dequantize KIVI-2bit planar KV cache into per-sequence (K_b, V_b) tensors."""
    num_blocks, block_size, Hk, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    n_vgrp = head_dim // KIVI_GROUP_SIZE
    pack_d = (head_dim * 2) // 8
    layout = kivi_subblock_layout(head_dim, sub_blk=sub_blk)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)

    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for b in range(seq_lens.shape[0]):
        L = int(seq_lens[b].item())
        if L == 0:
            ks.append(torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype))
            vs.append(torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype))
            continue
        n_blk = (L + block_size - 1) // block_size
        blks = block_table[b, :n_blk].long()
        n_subs_needed = (L + sub_blk - 1) // sub_blk
        b_idx = blks.unsqueeze(1).expand(n_blk, n_sub).reshape(-1)[:n_subs_needed]
        s_idx = torch.arange(n_sub, device=kv_cache.device).unsqueeze(0).expand(n_blk, n_sub).reshape(-1)[:n_subs_needed]
        slc = kv_sub4d[b_idx, s_idx]  # (M, Hk, sub_bytes)
        M = slc.shape[0]

        k_raw = slc[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(M, Hk, sub_blk, pack_d)
        v_raw = slc[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(M, Hk, sub_blk, pack_d)
        k_c = unpack_bits(k_raw, 2, head_dim).float()  # (M, Hk, sub_blk, D)
        v_c = unpack_bits(v_raw, 2, head_dim).float()

        k_sc = slc[:, :, layout["k_sc"][0] : layout["k_sc"][1]].contiguous().view(torch.float16).reshape(M, Hk, 1, head_dim).float()
        k_zp = slc[:, :, layout["k_zp"][0] : layout["k_zp"][1]].contiguous().view(torch.float16).reshape(M, Hk, 1, head_dim).float()
        v_sc = slc[:, :, layout["v_sc"][0] : layout["v_sc"][1]].contiguous().view(torch.float16).reshape(M, Hk, sub_blk, n_vgrp, 1).float()
        v_zp = slc[:, :, layout["v_zp"][0] : layout["v_zp"][1]].contiguous().view(torch.float16).reshape(M, Hk, sub_blk, n_vgrp, 1).float()

        kb = (k_c * k_sc + k_zp).transpose(1, 2).reshape(M * sub_blk, Hk, head_dim)[:L].to(out_dtype)
        vb = (v_c.reshape(M, Hk, sub_blk, n_vgrp, KIVI_GROUP_SIZE) * v_sc + v_zp).reshape(M, Hk, sub_blk, head_dim).transpose(1, 2).reshape(M * sub_blk, Hk, head_dim)[:L].to(out_dtype)

        if sink_k is not None and sink_v is not None and blk_to_sink is not None:
            s_slot = int(blk_to_sink[int(blks[0].item())].item())
            if s_slot >= 0:
                ns = min(NUM_EXACT_SINKS, L)
                kb[:ns] = sink_k[s_slot, :ns].to(out_dtype)
                vb[:ns] = sink_v[s_slot, :ns].to(out_dtype)
        ks.append(kb)
        vs.append(vb)
    return ks, vs


def kivi_paged_decode_attention(
    query: torch.Tensor,          # (B, Hq, D)
    kv_cache: torch.Tensor,       # (num_blocks, block_size, Hk, ss) uint8
    block_table: torch.Tensor,    # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,       # (B,) int32
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    max_seq_len: int | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    exact_tail_k: torch.Tensor | None = None,
    exact_tail_v: torch.Tensor | None = None,
    tail_owner_blk: torch.Tensor | None = None,
    tail_valid_sub: torch.Tensor | None = None,
    tail_slot_ids: torch.Tensor | None = None,
    q_len: int = 1,
    tail_blk_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused KIVI-2bit split-K FlashDecoding (and verify when q_len > 1)."""
    if query.ndim == 3:
        q4 = query.float().unsqueeze(1).contiguous()
        squeeze_q = True
    else:
        q4 = query.float().contiguous()
        squeeze_q = False
    B, ql, Hq, D = q4.shape
    num_blocks, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = Hq // Hk
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0
    sub_blk = dc_subblock_size(block_size)
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)

    if HAVE_TRITON and on_gpu and (D % KIVI_GROUP_SIZE == 0) and (block_size % 16 == 0):
        kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
        layout = kivi_subblock_layout(D, sub_blk=sub_blk)
        bt = block_table.to(torch.int32).contiguous()
        sl = seq_lens.to(torch.int32).contiguous()
        tile_t = min(sub_blk, 32) if D >= 256 else min(sub_blk, 64)
        ns = _choose_num_splits(B, Hk, max_seq_len, tile_t) if max_seq_len is not None else 16
        m_act = ql * num_kv_groups
        block_m = 16
        num_m_tiles = (m_act + block_m - 1) // block_m
        mid_o = torch.empty((B, ql, Hq, ns, D), device=query.device, dtype=torch.float32)
        mid_lse = torch.empty((B, ql, Hq, ns), device=query.device, dtype=torch.float32)

        has_exact_sinks = (
            exact_sink_k is not None
            and exact_sink_v is not None
            and blk_to_sink is not None
            and sinks is None
        )
        sk_ptr = exact_sink_k if has_exact_sinks else q4
        sv_ptr = exact_sink_v if has_exact_sinks else q4
        b2s_ptr = blk_to_sink if has_exact_sinks else sl

        has_bp_tail = (tail_blk_table is not None) and (sub_blk == 64)
        if has_bp_tail:
            k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
            has_bp_tail = k_tail > 0 and toks_per_blk > 0
        else:
            k_tail, toks_per_blk = 0, 1

        has_paged_tail = (
            (not has_bp_tail)
            and exact_tail_k is not None
            and exact_tail_v is not None
            and exact_tail_k.ndim == 1
            and exact_tail_k.dtype == torch.uint64
        )
        has_exact_tail = has_bp_tail or (
            exact_tail_k is not None
            and exact_tail_v is not None
            and tail_owner_blk is not None
            and tail_valid_sub is not None
            and sub_blk == 64
            and (tail_owner_blk.shape[0] > 0 if has_paged_tail else exact_tail_k.shape[0] > 0)
        )
        if has_bp_tail:
            tk_ptr = kv_cache.view(torch.bfloat16)
            tv_ptr = tail_blk_table.to(torch.int32).contiguous()
            tob_ptr = sl
            tvs_ptr = sl
            has_slot_ids = False
            ts_ptr = sl
            tail_slots = 1
            t_stride_s = (block_size * Hk * ss) // 2
            t_stride_t = 2 * Hk * D
            t_stride_h = D
            stride_tbt = tv_ptr.stride(0)
            max_tbt_idx = max(0, k_tail - 1)
        else:
            tk_ptr = exact_tail_k if has_exact_tail else q4
            tv_ptr = exact_tail_v if has_exact_tail else q4
            tob_ptr = tail_owner_blk if has_exact_tail else sl
            tvs_ptr = tail_valid_sub if has_exact_tail else sl
            has_slot_ids = has_exact_tail and (tail_slot_ids is not None)
            ts_ptr = tail_slot_ids.to(torch.int32).contiguous() if has_slot_ids else sl
            tail_slots = (
                tail_owner_blk.shape[0]
                if (has_exact_tail and has_paged_tail)
                else (exact_tail_k.shape[0] if has_exact_tail else 1)
            )
            t_stride_s = (64 * Hk * D) if has_paged_tail else (tk_ptr.stride(0) if has_exact_tail else 0)
            t_stride_t = (Hk * D) if has_paged_tail else (tk_ptr.stride(1) if has_exact_tail else 0)
            t_stride_h = D if has_paged_tail else (tk_ptr.stride(2) if has_exact_tail else 0)
            stride_tbt = 8
            max_tbt_idx = 7

        _kivi_paged_decode_2b_splitk_kernel[(B * num_m_tiles, Hk, ns)](
            q4, kv_sub4d, bt, sl,
            sk_ptr, sv_ptr, b2s_ptr,
            tk_ptr, tv_ptr, tob_ptr, tvs_ptr, ts_ptr,
            mid_o, mid_lse, scale,
            q4.stride(0), q4.stride(1), q4.stride(2),
            kv_sub4d.stride(0), kv_sub4d.stride(1), kv_sub4d.stride(2),
            bt.stride(0),
            sk_ptr.stride(0) if has_exact_sinks else 0,
            sk_ptr.stride(1) if has_exact_sinks else 0,
            sk_ptr.stride(2) if has_exact_sinks else 0,
            t_stride_s, t_stride_t, t_stride_h,
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
            K_OFF=layout["k_codes"][0], V_OFF=layout["v_codes"][0],
            KSC_OFF=layout["k_sc"][0], KZP_OFF=layout["k_zp"][0],
            VSC_OFF=layout["v_sc"][0], VZP_OFF=layout["v_zp"][0],
            NUM_KV_GROUPS=num_kv_groups, Q_LEN=ql, NUM_M_TILES=num_m_tiles,
            BLOCK_M=block_m, BLOCK_SIZE=block_size, SUB_BLK=sub_blk,
            HEAD_DIM=D, NUM_SPLITS=ns, SLIDING_WINDOW=sw, TILE_T=tile_t,
            HAS_EXACT_SINKS=has_exact_sinks,
            HAS_EXACT_TAIL=has_exact_tail,
            TAIL_SLOTS=tail_slots,
            HAS_SLOT_IDS=has_slot_ids,
            HAS_PAGED_TAIL=has_paged_tail,
            HAS_BP_TAIL=has_bp_tail,
            TOKS_PER_BLK=toks_per_blk,
            STRIDE_TBT=stride_tbt,
            HK_CONST=Hk,
            MAX_TBT_IDX=max_tbt_idx,
            num_warps=4,
        )
        if sinks is not None:
            sink_lse = sinks.to(device=query.device, dtype=torch.float32).view(1, 1, Hq, 1).expand(B, ql, Hq, 1)
            probs = torch.softmax(torch.cat([mid_lse, sink_lse], dim=-1), dim=-1)[..., :ns]
        else:
            probs = torch.softmax(mid_lse, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        out = torch.sum(mid_o * probs.unsqueeze(-1), dim=3).to(query.dtype)
        return out.squeeze(1) if squeeze_q else out

    # CPU fallback
    ks, vs = kivi_dequant_kv(
        kv_cache, block_table, seq_lens, D, out_dtype=torch.float32,
        sink_k=exact_sink_k, sink_v=exact_sink_v, blk_to_sink=blk_to_sink,
    )
    res = torch.zeros((B, ql, Hq, D), device=query.device, dtype=query.dtype)
    for b in range(B):
        kb, vb = ks[b], vs[b]
        L = kb.shape[0]
        if L == 0:
            continue
        kh = kb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        vh = vb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        qb = q4[b].transpose(0, 1)
        logits = torch.bmm(qb, kh.transpose(1, 2)) * scale
        probs = F.softmax(logits, dim=-1)
        res[b] = torch.bmm(probs, vh).transpose(0, 1).to(query.dtype)
    return res.squeeze(1) if squeeze_q else res
