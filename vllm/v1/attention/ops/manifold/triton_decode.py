# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified GQA-grouped, block-tiled Xe2/CUDA split-K FlashDecoding & Speculative-Verify Triton kernels.

Key design:
  - Rotation-invariant attention: <Q, K> = <Q @ R, K @ R> and sum_t p_t V_t = (sum_t p_t V_rot,t) @ R^T.
  - **Unified decode (`Q_LEN = 1`) & speculative verify (`Q_LEN = 2..16`, MTP / DSpark / DFlash)**:
    folds `M = Q_LEN * NUM_KV_GROUPS` into `BLOCK_M = 16` tiles across `grid_m` so `tl.dot` always lowers
    to hardware XMX DPAS / TensorCore instructions without GRF spilling, loading each KV tile ONCE per M-tile.
  - **4+1 sign-magnitude bit-sliced 5-bit kernel**: 2 coalesced loads (`mag4` + `sgn1`), 16-entry positive
    LUT + sign flip, and only 2 `tl.dot` calls per tile (matching 4b4b speed at 5-bit FP8-beating quality).
  - **Xe2/CUDA tiling**: `TILE_T = 16`, `num_warps = 4`, `grf_mode="256"` on XPU.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.v1.attention.ops.manifold.format import (
    ManifoldPreset,
    get_lloyd_max_5b_pos,
    get_lloyd_max_codebook,
    slot_offsets,
)
from vllm.v1.attention.ops.manifold.triton_store import manifold_dequant_kv

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


def _choose_num_splits(B: int, Hk: int, max_seq_len: int) -> int:
    if max_seq_len < 256:
        return 1
    if max_seq_len < 1024:
        return 8 if B * Hk <= 32 else 4
    if max_seq_len < 4096:
        return 16 if B * Hk <= 32 else 8
    if max_seq_len < 65536:
        return 32 if B * Hk <= 64 else 16
    return 64 if B * Hk <= 64 else 32


if HAVE_TRITON:

    @triton.jit
    def _manifold_paged_decode_2b_splitk_kernel(
        q_rot_ptr,  # (B, Q_LEN, Hq, D) fp32
        kv_cache_ptr,  # (num_blocks, block_size, Hk, slot_size) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        cb_k_ptr,  # (4,) fp32
        cb_v_ptr,  # (4,) fp32
        mid_o_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS) fp32
        scale,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_btb,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """Unified (B*NUM_M_TILES, Hk, NUM_SPLITS) 2-bit XMX/TensorCore FlashDecoding + Speculative Verify."""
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

        t_start_all = start_all // TILE_T
        t_end_all = (seq_len + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)

        if eff_len <= 0:
            tile_hi = tile_lo

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)
        offs_t = tl.arange(0, TILE_T)

        q_base = q_rot_ptr + pid_b * stride_qb + q_step[:, None] * stride_qq + q_heads[:, None] * stride_qh
        q0 = tl.load(q_base + offs_p[None, :] * 4 + 0, mask=m_valid[:, None], other=0.0).to(tl.float16)
        q1 = tl.load(q_base + offs_p[None, :] * 4 + 1, mask=m_valid[:, None], other=0.0).to(tl.float16)
        q2 = tl.load(q_base + offs_p[None, :] * 4 + 2, mask=m_valid[:, None], other=0.0).to(tl.float16)
        q3 = tl.load(q_base + offs_p[None, :] * 4 + 3, mask=m_valid[:, None], other=0.0).to(tl.float16)

        k_c0 = tl.load(cb_k_ptr + 0).to(tl.float16)
        k_c1 = tl.load(cb_k_ptr + 1).to(tl.float16)
        k_c2 = tl.load(cb_k_ptr + 2).to(tl.float16)
        k_c3 = tl.load(cb_k_ptr + 3).to(tl.float16)
        v_c0 = tl.load(cb_v_ptr + 0).to(tl.float16)
        v_c1 = tl.load(cb_v_ptr + 1).to(tl.float16)
        v_c2 = tl.load(cb_v_ptr + 2).to(tl.float16)
        v_c3 = tl.load(cb_v_ptr + 3).to(tl.float16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = (pos >= start_all) & (pos < seq_len)

            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
            tile_base = (
                kv_cache_ptr
                + phys_blk * stride_cb
                + (blk_off0 + offs_t[:, None]) * stride_ct
                + pid_kv * stride_ch
            )
            sc_base = (
                kv_cache_ptr
                + phys_blk * stride_cb
                + (blk_off0 + offs_t) * stride_ct
                + pid_kv * stride_ch
            )

            kb = tl.load(tile_base + K_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.uint32)
            kc0 = kb & 3; kc1 = (kb >> 2) & 3; kc2 = (kb >> 4) & 3; kc3 = (kb >> 6) & 3
            kv0 = tl.where(kc0 == 0, k_c0, tl.where(kc0 == 1, k_c1, tl.where(kc0 == 2, k_c2, k_c3)))
            kv1 = tl.where(kc1 == 0, k_c0, tl.where(kc1 == 1, k_c1, tl.where(kc1 == 2, k_c2, k_c3)))
            kv2 = tl.where(kc2 == 0, k_c0, tl.where(kc2 == 1, k_c1, tl.where(kc2 == 2, k_c2, k_c3)))
            kv3 = tl.where(kc3 == 0, k_c0, tl.where(kc3 == 1, k_c1, tl.where(kc3 == 2, k_c2, k_c3)))

            k_sc = tl.load(
                (sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)

            dot_z = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
            dot_z = tl.dot(q2, tl.trans(kv2), dot_z)
            dot_z = tl.dot(q3, tl.trans(kv3), dot_z)
            if Q_LEN > 1:
                pair_valid = valid[None, :] & (pos[None, :] <= (past_len + q_step[:, None]))
                if SLIDING_WINDOW > 0:
                    pair_valid = pair_valid & (pos[None, :] >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1))
                logits = tl.where(pair_valid, scale * (dot_z * k_sc[None, :]), -float("inf"))
            else:
                logits = tl.where(valid[None, :], scale * (dot_z * k_sc[None, :]), -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            vb = tl.load(tile_base + V_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.uint32)
            vc0 = vb & 3; vc1 = (vb >> 2) & 3; vc2 = (vb >> 4) & 3; vc3 = (vb >> 6) & 3
            vv0 = tl.where(vc0 == 0, v_c0, tl.where(vc0 == 1, v_c1, tl.where(vc0 == 2, v_c2, v_c3)))
            vv1 = tl.where(vc1 == 0, v_c0, tl.where(vc1 == 1, v_c1, tl.where(vc1 == 2, v_c2, v_c3)))
            vv2 = tl.where(vc2 == 0, v_c0, tl.where(vc2 == 1, v_c1, tl.where(vc2 == 2, v_c2, v_c3)))
            vv3 = tl.where(vc3 == 0, v_c0, tl.where(vc3 == 1, v_c1, tl.where(vc3 == 2, v_c2, v_c3)))

            v_sc = tl.load(
                (sc_base + VSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)
            pv = (p * v_sc[None, :]).to(tl.float16)
            acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
            acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])
            acc2 = tl.dot(pv, vv2, acc2 * alpha[:, None])
            acc3 = tl.dot(pv, vv3, acc3 * alpha[:, None])

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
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

    @triton.jit
    def _manifold_paged_decode_4b_splitk_kernel(
        q_rot_ptr,  # (B, Q_LEN, Hq, D) fp32
        kv_cache_ptr,  # (num_blocks, block_size, Hk, slot_size) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        cb_k_ptr,  # (16,) fp32
        cb_v_ptr,  # (16,) fp32
        mid_o_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS) fp32
        scale,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_btb,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """Unified (B*NUM_M_TILES, Hk, NUM_SPLITS) 4-bit XMX/TensorCore FlashDecoding + Speculative Verify."""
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

        t_start_all = start_all // TILE_T
        t_end_all = (seq_len + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)

        if eff_len <= 0:
            tile_hi = tile_lo

        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)
        offs_t = tl.arange(0, TILE_T)

        q_base = q_rot_ptr + pid_b * stride_qb + q_step[:, None] * stride_qq + q_heads[:, None] * stride_qh
        q0 = tl.load(q_base + offs_p[None, :] * 2 + 0, mask=m_valid[:, None], other=0.0).to(tl.float16)
        q1 = tl.load(q_base + offs_p[None, :] * 2 + 1, mask=m_valid[:, None], other=0.0).to(tl.float16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, PACK_D), dtype=tl.float32)

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = (pos >= start_all) & (pos < seq_len)

            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
            tile_base = (
                kv_cache_ptr
                + phys_blk * stride_cb
                + (blk_off0 + offs_t[:, None]) * stride_ct
                + pid_kv * stride_ch
            )
            sc_base = (
                kv_cache_ptr
                + phys_blk * stride_cb
                + (blk_off0 + offs_t) * stride_ct
                + pid_kv * stride_ch
            )

            kb = tl.load(tile_base + K_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
            kv0 = tl.load(cb_k_ptr + (kb & 0x0F)).to(tl.float16)
            kv1 = tl.load(cb_k_ptr + ((kb >> 4) & 0x0F)).to(tl.float16)

            k_sc = tl.load(
                (sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)

            dot_z = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
            if Q_LEN > 1:
                pair_valid = valid[None, :] & (pos[None, :] <= (past_len + q_step[:, None]))
                if SLIDING_WINDOW > 0:
                    pair_valid = pair_valid & (pos[None, :] >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1))
                logits = tl.where(pair_valid, scale * (dot_z * k_sc[None, :]), -float("inf"))
            else:
                logits = tl.where(valid[None, :], scale * (dot_z * k_sc[None, :]), -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            vb = tl.load(tile_base + V_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
            vv0 = tl.load(cb_v_ptr + (vb & 0x0F)).to(tl.float16)
            vv1 = tl.load(cb_v_ptr + ((vb >> 4) & 0x0F)).to(tl.float16)

            v_sc = tl.load(
                (sc_base + VSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)
            pv = (p * v_sc[None, :]).to(tl.float16)
            acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
            acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        tl.store(mo_base + offs_p[None, :] * 2 + 0, acc0 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 2 + 1, acc1 * inv_l, mask=m_valid[:, None])
        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_step * stride_lq + q_heads * stride_lh + pid_s
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=m_valid,
        )

    @triton.jit
    def _manifold_paged_decode_5b_splitk_kernel(
        q_rot_ptr,  # (B, Q_LEN, Hq, D) fp32
        kv_cache_ptr,  # (num_blocks, block_size, Hk, slot_size) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        cb_pos_ptr,  # (16,) fp32 positive magnitudes
        _unused_ptr,  # kept for uniform signature
        mid_o_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,  # (B, Q_LEN, Hq, NUM_SPLITS) fp32
        scale,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_btb,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        Q_LEN: tl.constexpr,
        NUM_M_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """Unified (B*NUM_M_TILES, Hk, NUM_SPLITS) 4+1 bit-sliced 5-bit XMX FlashDecoding + Speculative Verify.

        Uses identical 2-dot nibble path to 4b4b + 1-bit sign flip (0 extra bytes, ~3x faster than 5-byte straddled).
        """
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

        t_start_all = start_all // TILE_T
        t_end_all = (seq_len + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)

        if eff_len <= 0:
            tile_hi = tile_lo

        HALF_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, HALF_D)
        sgn_byte_idx = offs_p >> 2
        sgn_bit0 = (offs_p & 3) * 2
        sgn_bit1 = sgn_bit0 + 1
        offs_t = tl.arange(0, TILE_T)

        q_base = q_rot_ptr + pid_b * stride_qb + q_step[:, None] * stride_qq + q_heads[:, None] * stride_qh
        q0 = tl.load(q_base + offs_p[None, :] * 2 + 0, mask=m_valid[:, None], other=0.0).to(tl.float16)
        q1 = tl.load(q_base + offs_p[None, :] * 2 + 1, mask=m_valid[:, None], other=0.0).to(tl.float16)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = (pos >= start_all) & (pos < seq_len)

            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
            tile_base = (
                kv_cache_ptr
                + phys_blk * stride_cb
                + (blk_off0 + offs_t[:, None]) * stride_ct
                + pid_kv * stride_ch
            )
            sc_base = (
                kv_cache_ptr
                + phys_blk * stride_cb
                + (blk_off0 + offs_t) * stride_ct
                + pid_kv * stride_ch
            )

            kb = tl.load(tile_base + K_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
            ksb = tl.load(tile_base + K_OFF + HALF_D + sgn_byte_idx[None, :], mask=valid[:, None], other=0).to(tl.int32)
            km0 = tl.load(cb_pos_ptr + (kb & 0x0F))
            km1 = tl.load(cb_pos_ptr + ((kb >> 4) & 0x0F))
            kv0 = tl.where(((ksb >> sgn_bit0[None, :]) & 1) != 0, -km0, km0).to(tl.float16)
            kv1 = tl.where(((ksb >> sgn_bit1[None, :]) & 1) != 0, -km1, km1).to(tl.float16)

            k_sc = tl.load(
                (sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)

            dot_z = tl.zeros((BLOCK_M, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
            if Q_LEN > 1:
                pair_valid = valid[None, :] & (pos[None, :] <= (past_len + q_step[:, None]))
                if SLIDING_WINDOW > 0:
                    pair_valid = pair_valid & (pos[None, :] >= (past_len + q_step[:, None] - SLIDING_WINDOW + 1))
                logits = tl.where(pair_valid, scale * (dot_z * k_sc[None, :]), -float("inf"))
            else:
                logits = tl.where(valid[None, :], scale * (dot_z * k_sc[None, :]), -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(m_new[:, None] > -1e30, tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            vb = tl.load(tile_base + V_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
            vsb = tl.load(tile_base + V_OFF + HALF_D + sgn_byte_idx[None, :], mask=valid[:, None], other=0).to(tl.int32)
            vm0 = tl.load(cb_pos_ptr + (vb & 0x0F))
            vm1 = tl.load(cb_pos_ptr + ((vb >> 4) & 0x0F))
            vv0 = tl.where(((vsb >> sgn_bit0[None, :]) & 1) != 0, -vm0, vm0).to(tl.float16)
            vv1 = tl.where(((vsb >> sgn_bit1[None, :]) & 1) != 0, -vm1, vm1).to(tl.float16)

            v_sc = tl.load(
                (sc_base + VSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)
            pv = (p * v_sc[None, :]).to(tl.float16)
            acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
            acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = (
            mid_o_ptr
            + pid_b * stride_mob
            + q_step[:, None] * stride_moq
            + q_heads[:, None] * stride_moh
            + pid_s * stride_mos
        )
        tl.store(mo_base + offs_p[None, :] * 2 + 0, acc0 * inv_l, mask=m_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 2 + 1, acc1 * inv_l, mask=m_valid[:, None])
        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_step * stride_lq + q_heads * stride_lh + pid_s
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=m_valid,
        )


def _launch_splitk(
    q_rot: torch.Tensor,  # (B, Q_LEN, Hq, D) fp32 contiguous
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table: torch.Tensor,  # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,  # (B,) int32
    R: torch.Tensor,  # (D, D) fp32
    preset: ManifoldPreset,
    scale: float,
    sw: int,
    sinks: torch.Tensor | None,
    num_splits: int | None,
    max_seq_len: int | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    B, q_len, Hq, D = q_rot.shape
    Hk = kv_cache.shape[2]
    num_kv_groups = Hq // Hk
    block_size = kv_cache.shape[1]
    is_xpu = getattr(q_rot, "is_xpu", False)

    offs = slot_offsets(D, preset)
    bt = block_table.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()

    if num_splits is not None:
        ns = num_splits
    elif max_seq_len is not None:
        ns = _choose_num_splits(B, Hk, max_seq_len)
    else:
        ns = 16

    m_act = q_len * num_kv_groups
    # Fix BLOCK_M=16 and tile M across grid_m so D=256 MTP verify never exceeds Xe2's 64 KiB GRF ceiling
    block_m = 16
    num_m_tiles = (m_act + block_m - 1) // block_m
    tile_t = 16
    n_warps = 4

    mid_o = torch.empty((B, q_len, Hq, ns, D), device=q_rot.device, dtype=torch.float32)
    mid_lse = torch.empty((B, q_len, Hq, ns), device=q_rot.device, dtype=torch.float32)

    if preset.k_bits == 2:
        cb_k, _ = get_lloyd_max_codebook(2, q_rot.device)
        cb_v, _ = get_lloyd_max_codebook(2, q_rot.device)
        kernel = _manifold_paged_decode_2b_splitk_kernel
    elif preset.k_bits == 4:
        cb_k, _ = get_lloyd_max_codebook(4, q_rot.device)
        cb_v, _ = get_lloyd_max_codebook(4, q_rot.device)
        kernel = _manifold_paged_decode_4b_splitk_kernel
    else:
        cb_k, _ = get_lloyd_max_5b_pos(q_rot.device)
        cb_v = cb_k
        kernel = _manifold_paged_decode_5b_splitk_kernel

    kernel[(B * num_m_tiles, Hk, ns)](
        q_rot,
        kv_cache,
        bt,
        sl,
        cb_k,
        cb_v,
        mid_o,
        mid_lse,
        scale,
        q_rot.stride(0),
        q_rot.stride(1),
        q_rot.stride(2),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        bt.stride(0),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        K_OFF=offs["k_codes"][0],
        KSC_OFF=offs["k_sc"][0],
        V_OFF=offs["v_codes"][0],
        VSC_OFF=offs["v_sc"][0],
        NUM_KV_GROUPS=num_kv_groups,
        Q_LEN=q_len,
        NUM_M_TILES=num_m_tiles,
        BLOCK_M=block_m,
        BLOCK_SIZE=block_size,
        HEAD_DIM=D,
        NUM_SPLITS=ns,
        SLIDING_WINDOW=sw,
        TILE_T=tile_t,
        num_warps=n_warps,
        **({"grf_mode": "256"} if is_xpu else {}),
    )

    if sinks is not None:
        sink_lse = sinks.to(device=q_rot.device, dtype=torch.float32).view(1, 1, Hq, 1).expand(B, q_len, Hq, 1)
        all_lse = torch.cat([mid_lse, sink_lse], dim=-1)
        probs = torch.softmax(all_lse, dim=-1)[..., :ns]
    else:
        probs = torch.softmax(mid_lse, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    out_rot = torch.sum(mid_o * probs.unsqueeze(-1), dim=3)  # (B, q_len, Hq, D)
    return torch.matmul(out_rot, R.T.contiguous()).to(out_dtype)


def manifold_paged_verify_attention(
    query: torch.Tensor,  # (q_len, Hq, D) for a single request (1 <= q_len <= 16)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table_row: torch.Tensor,  # (max_num_blocks,) int32
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    seq_len_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass Xe2/CUDA Split-K speculative-verify attention for 1 <= q_len <= 16."""
    q_len, Hq, D = query.shape
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0
    R = R_mat.to(device=query.device, dtype=torch.float32)
    q_rot = torch.matmul(query.float(), R).unsqueeze(0).contiguous()  # (1, q_len, Hq, D)
    bt = block_table_row.unsqueeze(0)
    sl = seq_len_tensor if seq_len_tensor is not None else torch.tensor([kv_len], device=query.device, dtype=torch.int32)
    out = _launch_splitk(
        q_rot=q_rot,
        kv_cache=kv_cache,
        block_table=bt,
        seq_lens=sl,
        R=R,
        preset=preset,
        scale=scale,
        sw=sw,
        sinks=sinks,
        num_splits=None,
        max_seq_len=kv_len,
        out_dtype=query.dtype,
    )
    return out.squeeze(0)  # (q_len, Hq, D)


def manifold_paged_decode_attention(
    query: torch.Tensor,  # (B, Hq, D)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table: torch.Tensor,  # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,  # (B,) int32
    R_mat: torch.Tensor,  # (D, D) forward RHT matrix; inverse is R_mat.T
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    max_seq_len: int | None = None,
) -> torch.Tensor:
    """Fused GQA-grouped, block-tiled split-K FlashDecoding for ManifoldKV."""
    B, Hq, D = query.shape
    Hk = kv_cache.shape[2]
    num_kv_groups = Hq // Hk
    block_size = kv_cache.shape[1]
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0

    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and (D & (D - 1)) == 0
        and preset.k_bits == preset.v_bits
        and (block_size % 16 == 0)
        and D >= 64
    ):
        assert kv_cache.is_contiguous(), "kv_cache must be contiguous"
        R = R_mat.to(device=query.device, dtype=torch.float32)
        q_rot = torch.matmul(query.float(), R).unsqueeze(1).contiguous()  # (B, 1, Hq, D)
        res = _launch_splitk(
            q_rot=q_rot,
            kv_cache=kv_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            R=R,
            preset=preset,
            scale=scale,
            sw=sw,
            sinks=sinks,
            num_splits=num_splits,
            max_seq_len=max_seq_len,
            out_dtype=query.dtype,
        ).squeeze(1)
        if out is not None:
            out.copy_(res)
            return out
        return res

    logger.warning_once(
        "ManifoldKV decode falling back to PyTorch reference (on_gpu=%s, HAVE_TRITON=%s, D=%d, block_size=%d).",
        on_gpu, HAVE_TRITON, D, block_size,
    )
    # Exact CPU/reference fallback
    ks, vs = manifold_dequant_kv(
        kv_cache, block_table, seq_lens, D, R_mat, preset, out_dtype=torch.float32
    )
    res = torch.zeros((B, Hq, D), device=query.device, dtype=query.dtype)
    for b in range(B):
        kb, vb = ks[b], vs[b]
        L = kb.shape[0]
        if L == 0:
            continue
        if sw > 0 and L > sw:
            kb = kb[-sw:]
            vb = vb[-sw:]
        kh = kb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        vh = vb.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        qb = query[b].float().unsqueeze(1)
        logits = torch.bmm(qb, kh.transpose(1, 2)).squeeze(1) * scale
        if sinks is not None:
            sink_col = sinks.to(device=query.device, dtype=torch.float32).view(Hq, 1)
            probs = F.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[:, :-1]
        else:
            probs = F.softmax(logits, dim=-1)
        ob = torch.bmm(probs.unsqueeze(1), vh).squeeze(1)
        res[b] = ob.to(query.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
