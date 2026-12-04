# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused GQA-grouped, block-tiled split-K FlashDecoding Triton kernel for ManifoldKV (CUDA & XPU).

Key design:
  - Rotation-invariant attention: <Q, K> = <Q @ R, K @ R> and sum_t p_t V_t = (sum_t p_t V_rot,t) @ R^T.
  - **GQA-grouped grid `(B, Hk, NUM_SPLITS)`**: loads and dequantizes each KV tile ONCE
    for all `NUM_KV_GROUPS` query heads sharing a KV head (6x fewer KV reads & unpacks on
    Qwen3.8-27B, 4x-8x on Llama-3/Qwen3), using hardware TensorCore/XMX `tl.dot`.
  - **Block-tiled (`TILE_T = 16`)**: 1 `block_table` load, coalesced 2D KV loads, and
    1 online-softmax update per 16 tokens; zero host syncs (CUDA/XPU graph-safe).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.v1.attention.ops.manifold.format import (
    ManifoldPreset,
    get_lloyd_max_codebook,
    slot_offsets,
)
from vllm.v1.attention.ops.manifold.triton_store import manifold_dequant_kv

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
        q_rot_ptr,  # (B, Hq, D) fp32
        kv_cache_ptr,  # (num_blocks, block_size, Hk, slot_size) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        cb_k_ptr,  # (4,) fp32
        cb_v_ptr,  # (4,) fp32
        mid_o_ptr,  # (B, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,  # (B, Hq, NUM_SPLITS) fp32
        scale,
        stride_qb,
        stride_qh,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_btb,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        G_PAD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """GQA-grouped (B, Hk, NUM_SPLITS) block-tiled TensorCore/XMX 2-bit FlashDecoding."""
        pid_b = tl.program_id(0)
        pid_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_g = tl.arange(0, G_PAD)
        g_valid = offs_g < NUM_KV_GROUPS
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g  # (G_PAD,)

        seq_len = tl.load(seq_lens_ptr + pid_b)
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, seq_len - SLIDING_WINDOW)
        eff_len = tl.maximum(0, seq_len - start_all)

        t_start_all = start_all // TILE_T
        t_end_all = (seq_len + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)

        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_heads * stride_lh + pid_s
        if eff_len <= 0:
            tile_hi = tile_lo

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)  # (PACK_D,)
        offs_t = tl.arange(0, TILE_T)  # (TILE_T,)

        # Load all NUM_KV_GROUPS query heads once into fp16 tiles: (G_PAD, PACK_D)
        q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh
        q0 = tl.load(q_base + offs_p[None, :] * 4 + 0, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q1 = tl.load(q_base + offs_p[None, :] * 4 + 1, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q2 = tl.load(q_base + offs_p[None, :] * 4 + 2, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q3 = tl.load(q_base + offs_p[None, :] * 4 + 3, mask=g_valid[:, None], other=0.0).to(tl.float16)

        k_c0 = tl.load(cb_k_ptr + 0).to(tl.float16)
        k_c1 = tl.load(cb_k_ptr + 1).to(tl.float16)
        k_c2 = tl.load(cb_k_ptr + 2).to(tl.float16)
        k_c3 = tl.load(cb_k_ptr + 3).to(tl.float16)
        v_c0 = tl.load(cb_v_ptr + 0).to(tl.float16)
        v_c1 = tl.load(cb_v_ptr + 1).to(tl.float16)
        v_c2 = tl.load(cb_v_ptr + 2).to(tl.float16)
        v_c3 = tl.load(cb_v_ptr + 3).to(tl.float16)

        m_i = tl.full((G_PAD,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((G_PAD,), dtype=tl.float32)
        acc0 = tl.zeros((G_PAD, PACK_D), dtype=tl.float32)
        acc1 = tl.zeros((G_PAD, PACK_D), dtype=tl.float32)
        acc2 = tl.zeros((G_PAD, PACK_D), dtype=tl.float32)
        acc3 = tl.zeros((G_PAD, PACK_D), dtype=tl.float32)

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

            # Single coalesced 2D load shared across all NUM_KV_GROUPS query heads!
            kb = tl.load(tile_base + K_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.uint32)
            kc0 = kb & 3
            kc1 = (kb >> 2) & 3
            kc2 = (kb >> 4) & 3
            kc3 = (kb >> 6) & 3
            kv0 = tl.where(kc0 == 0, k_c0, tl.where(kc0 == 1, k_c1, tl.where(kc0 == 2, k_c2, k_c3)))
            kv1 = tl.where(kc1 == 0, k_c0, tl.where(kc1 == 1, k_c1, tl.where(kc1 == 2, k_c2, k_c3)))
            kv2 = tl.where(kc2 == 0, k_c0, tl.where(kc2 == 1, k_c1, tl.where(kc2 == 2, k_c2, k_c3)))
            kv3 = tl.where(kc3 == 0, k_c0, tl.where(kc3 == 1, k_c1, tl.where(kc3 == 2, k_c2, k_c3)))

            k_sc = tl.load(
                (sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)

            # TensorCore / XMX dot: (G_PAD, PACK_D) @ (PACK_D, TILE_T) -> (G_PAD, TILE_T) fp32
            dot_z = tl.zeros((G_PAD, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
            dot_z = tl.dot(q2, tl.trans(kv2), dot_z)
            dot_z = tl.dot(q3, tl.trans(kv3), dot_z)
            logits = tl.where(valid[None, :], scale * (dot_z * k_sc[None, :]), -float("inf"))

            tile_max = tl.max(logits, axis=1)  # (G_PAD,)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid[None, :], tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            vb = tl.load(tile_base + V_OFF + offs_p[None, :], mask=valid[:, None], other=0).to(tl.uint32)
            vc0 = vb & 3
            vc1 = (vb >> 2) & 3
            vc2 = (vb >> 4) & 3
            vc3 = (vb >> 6) & 3
            vv0 = tl.where(vc0 == 0, v_c0, tl.where(vc0 == 1, v_c1, tl.where(vc0 == 2, v_c2, v_c3)))
            vv1 = tl.where(vc1 == 0, v_c0, tl.where(vc1 == 1, v_c1, tl.where(vc1 == 2, v_c2, v_c3)))
            vv2 = tl.where(vc2 == 0, v_c0, tl.where(vc2 == 1, v_c1, tl.where(vc2 == 2, v_c2, v_c3)))
            vv3 = tl.where(vc3 == 0, v_c0, tl.where(vc3 == 1, v_c1, tl.where(vc3 == 2, v_c2, v_c3)))

            v_sc = tl.load(
                (sc_base + VSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)
            pv = (p * v_sc[None, :]).to(tl.float16)  # (G_PAD, TILE_T)
            acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
            acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])
            acc2 = tl.dot(pv, vv2, acc2 * alpha[:, None])
            acc3 = tl.dot(pv, vv3, acc3 * alpha[:, None])

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh + pid_s * stride_mos
        tl.store(mo_base + offs_p[None, :] * 4 + 0, acc0 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 1, acc1 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 2, acc2 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 4 + 3, acc3 * inv_l, mask=g_valid[:, None])
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=g_valid,
        )

    @triton.jit
    def _manifold_paged_decode_4b_splitk_kernel(
        q_rot_ptr,  # (B, Hq, D) fp32
        kv_cache_ptr,  # (num_blocks, block_size, Hk, slot_size) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        cb_k_ptr,  # (16,) fp32
        cb_v_ptr,  # (16,) fp32
        mid_o_ptr,  # (B, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,  # (B, Hq, NUM_SPLITS) fp32
        scale,
        stride_qb,
        stride_qh,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_btb,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        G_PAD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """GQA-grouped (B, Hk, NUM_SPLITS) block-tiled TensorCore/XMX 4-bit FlashDecoding."""
        pid_b = tl.program_id(0)
        pid_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_g = tl.arange(0, G_PAD)
        g_valid = offs_g < NUM_KV_GROUPS
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g

        seq_len = tl.load(seq_lens_ptr + pid_b)
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, seq_len - SLIDING_WINDOW)
        eff_len = tl.maximum(0, seq_len - start_all)

        t_start_all = start_all // TILE_T
        t_end_all = (seq_len + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)

        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_heads * stride_lh + pid_s
        if eff_len <= 0:
            tile_hi = tile_lo

        PACK_D: tl.constexpr = HEAD_DIM // 2
        offs_p = tl.arange(0, PACK_D)
        offs_t = tl.arange(0, TILE_T)

        q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh
        q0 = tl.load(q_base + offs_p[None, :] * 2 + 0, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q1 = tl.load(q_base + offs_p[None, :] * 2 + 1, mask=g_valid[:, None], other=0.0).to(tl.float16)

        m_i = tl.full((G_PAD,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((G_PAD,), dtype=tl.float32)
        acc0 = tl.zeros((G_PAD, PACK_D), dtype=tl.float32)
        acc1 = tl.zeros((G_PAD, PACK_D), dtype=tl.float32)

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

            dot_z = tl.zeros((G_PAD, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
            logits = tl.where(valid[None, :], scale * (dot_z * k_sc[None, :]), -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid[None, :], tl.exp(logits - m_new[:, None]), 0.0)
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
        mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh + pid_s * stride_mos
        tl.store(mo_base + offs_p[None, :] * 2 + 0, acc0 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + offs_p[None, :] * 2 + 1, acc1 * inv_l, mask=g_valid[:, None])
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=g_valid,
        )

    @triton.jit
    def _manifold_paged_decode_5b_splitk_kernel(
        q_rot_ptr,  # (B, Hq, D) fp32
        kv_cache_ptr,  # (num_blocks, block_size, Hk, slot_size) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        cb_k_ptr,  # (32,) fp32
        cb_v_ptr,  # (32,) fp32
        mid_o_ptr,  # (B, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,  # (B, Hq, NUM_SPLITS) fp32
        scale,
        stride_qb,
        stride_qh,
        stride_cb,
        stride_ct,
        stride_ch,
        stride_btb,
        stride_mob,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lh,
        K_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        G_PAD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
        TILE_T: tl.constexpr,
    ):
        """GQA-grouped (B, Hk, NUM_SPLITS) block-tiled TensorCore/XMX 5-bit FlashDecoding."""
        pid_b = tl.program_id(0)
        pid_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_g = tl.arange(0, G_PAD)
        g_valid = offs_g < NUM_KV_GROUPS
        q_heads = pid_kv * NUM_KV_GROUPS + offs_g

        seq_len = tl.load(seq_lens_ptr + pid_b)
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, seq_len - SLIDING_WINDOW)
        eff_len = tl.maximum(0, seq_len - start_all)

        t_start_all = start_all // TILE_T
        t_end_all = (seq_len + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)

        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_heads * stride_lh + pid_s
        if eff_len <= 0:
            tile_hi = tile_lo

        N_GRP: tl.constexpr = HEAD_DIM // 8
        g = tl.arange(0, N_GRP)  # (N_GRP,)
        offs_t = tl.arange(0, TILE_T)  # (TILE_T,)

        q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh
        q0 = tl.load(q_base + g[None, :] * 8 + 0, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q1 = tl.load(q_base + g[None, :] * 8 + 1, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q2 = tl.load(q_base + g[None, :] * 8 + 2, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q3 = tl.load(q_base + g[None, :] * 8 + 3, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q4 = tl.load(q_base + g[None, :] * 8 + 4, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q5 = tl.load(q_base + g[None, :] * 8 + 5, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q6 = tl.load(q_base + g[None, :] * 8 + 6, mask=g_valid[:, None], other=0.0).to(tl.float16)
        q7 = tl.load(q_base + g[None, :] * 8 + 7, mask=g_valid[:, None], other=0.0).to(tl.float16)

        m_i = tl.full((G_PAD,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((G_PAD,), dtype=tl.float32)
        acc0 = tl.zeros((G_PAD, N_GRP), dtype=tl.float32)
        acc1 = tl.zeros((G_PAD, N_GRP), dtype=tl.float32)
        acc2 = tl.zeros((G_PAD, N_GRP), dtype=tl.float32)
        acc3 = tl.zeros((G_PAD, N_GRP), dtype=tl.float32)
        acc4 = tl.zeros((G_PAD, N_GRP), dtype=tl.float32)
        acc5 = tl.zeros((G_PAD, N_GRP), dtype=tl.float32)
        acc6 = tl.zeros((G_PAD, N_GRP), dtype=tl.float32)
        acc7 = tl.zeros((G_PAD, N_GRP), dtype=tl.float32)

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

            g5 = g[None, :] * 5
            kb0 = tl.load(tile_base + K_OFF + g5 + 0, mask=valid[:, None], other=0).to(tl.int64)
            kb1 = tl.load(tile_base + K_OFF + g5 + 1, mask=valid[:, None], other=0).to(tl.int64)
            kb2 = tl.load(tile_base + K_OFF + g5 + 2, mask=valid[:, None], other=0).to(tl.int64)
            kb3 = tl.load(tile_base + K_OFF + g5 + 3, mask=valid[:, None], other=0).to(tl.int64)
            kb4 = tl.load(tile_base + K_OFF + g5 + 4, mask=valid[:, None], other=0).to(tl.int64)
            kw = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24) | (kb4 << 32)

            kv0 = tl.load(cb_k_ptr + ((kw >> 0) & 31)).to(tl.float16)
            kv1 = tl.load(cb_k_ptr + ((kw >> 5) & 31)).to(tl.float16)
            kv2 = tl.load(cb_k_ptr + ((kw >> 10) & 31)).to(tl.float16)
            kv3 = tl.load(cb_k_ptr + ((kw >> 15) & 31)).to(tl.float16)
            kv4 = tl.load(cb_k_ptr + ((kw >> 20) & 31)).to(tl.float16)
            kv5 = tl.load(cb_k_ptr + ((kw >> 25) & 31)).to(tl.float16)
            kv6 = tl.load(cb_k_ptr + ((kw >> 30) & 31)).to(tl.float16)
            kv7 = tl.load(cb_k_ptr + ((kw >> 35) & 31)).to(tl.float16)

            k_sc = tl.load(
                (sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)),
                mask=valid,
                other=tl.zeros((TILE_T,), dtype=tl.float16),
            ).to(tl.float32)

            dot_z = tl.zeros((G_PAD, TILE_T), dtype=tl.float32)
            dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
            dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
            dot_z = tl.dot(q2, tl.trans(kv2), dot_z)
            dot_z = tl.dot(q3, tl.trans(kv3), dot_z)
            dot_z = tl.dot(q4, tl.trans(kv4), dot_z)
            dot_z = tl.dot(q5, tl.trans(kv5), dot_z)
            dot_z = tl.dot(q6, tl.trans(kv6), dot_z)
            dot_z = tl.dot(q7, tl.trans(kv7), dot_z)
            logits = tl.where(valid[None, :], scale * (dot_z * k_sc[None, :]), -float("inf"))

            tile_max = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.where(m_new > -1e30, tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid[None, :], tl.exp(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            vb0 = tl.load(tile_base + V_OFF + g5 + 0, mask=valid[:, None], other=0).to(tl.int64)
            vb1 = tl.load(tile_base + V_OFF + g5 + 1, mask=valid[:, None], other=0).to(tl.int64)
            vb2 = tl.load(tile_base + V_OFF + g5 + 2, mask=valid[:, None], other=0).to(tl.int64)
            vb3 = tl.load(tile_base + V_OFF + g5 + 3, mask=valid[:, None], other=0).to(tl.int64)
            vb4 = tl.load(tile_base + V_OFF + g5 + 4, mask=valid[:, None], other=0).to(tl.int64)
            vw = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24) | (vb4 << 32)

            vv0 = tl.load(cb_v_ptr + ((vw >> 0) & 31)).to(tl.float16)
            vv1 = tl.load(cb_v_ptr + ((vw >> 5) & 31)).to(tl.float16)
            vv2 = tl.load(cb_v_ptr + ((vw >> 10) & 31)).to(tl.float16)
            vv3 = tl.load(cb_v_ptr + ((vw >> 15) & 31)).to(tl.float16)
            vv4 = tl.load(cb_v_ptr + ((vw >> 20) & 31)).to(tl.float16)
            vv5 = tl.load(cb_v_ptr + ((vw >> 25) & 31)).to(tl.float16)
            vv6 = tl.load(cb_v_ptr + ((vw >> 30) & 31)).to(tl.float16)
            vv7 = tl.load(cb_v_ptr + ((vw >> 35) & 31)).to(tl.float16)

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
            acc4 = tl.dot(pv, vv4, acc4 * alpha[:, None])
            acc5 = tl.dot(pv, vv5, acc5 * alpha[:, None])
            acc6 = tl.dot(pv, vv6, acc6 * alpha[:, None])
            acc7 = tl.dot(pv, vv7, acc7 * alpha[:, None])

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh + pid_s * stride_mos
        tl.store(mo_base + g[None, :] * 8 + 0, acc0 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + g[None, :] * 8 + 1, acc1 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + g[None, :] * 8 + 2, acc2 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + g[None, :] * 8 + 3, acc3 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + g[None, :] * 8 + 4, acc4 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + g[None, :] * 8 + 5, acc5 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + g[None, :] * 8 + 6, acc6 * inv_l, mask=g_valid[:, None])
        tl.store(mo_base + g[None, :] * 8 + 7, acc7 * inv_l, mask=g_valid[:, None])
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")),
            mask=g_valid,
        )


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
        and (D >= 128 if preset.k_bits == 5 else D >= 64)
    ):
        assert kv_cache.is_contiguous(), "kv_cache must be contiguous"
        R = R_mat.to(device=query.device, dtype=torch.float32)
        q_rot = torch.matmul(query.float(), R).contiguous()
        cb_k, _ = get_lloyd_max_codebook(preset.k_bits, query.device)
        cb_v, _ = get_lloyd_max_codebook(preset.v_bits, query.device)
        offs = slot_offsets(D, preset)
        bt = block_table.to(torch.int32).contiguous()
        sl = seq_lens.to(torch.int32).contiguous()

        if num_splits is not None:
            ns = num_splits
        elif max_seq_len is not None:
            ns = _choose_num_splits(B, Hk, max_seq_len)
        else:
            ns = 16

        g_pad = max(16, 1 << (num_kv_groups - 1).bit_length())
        mid_o = torch.zeros((B, Hq, ns, D), device=query.device, dtype=torch.float32)
        mid_lse = torch.full((B, Hq, ns), float("-inf"), device=query.device, dtype=torch.float32)

        if preset.k_bits == 2:
            kernel = _manifold_paged_decode_2b_splitk_kernel
        elif preset.k_bits == 4:
            kernel = _manifold_paged_decode_4b_splitk_kernel
        else:
            kernel = _manifold_paged_decode_5b_splitk_kernel
        kernel[(B, Hk, ns)](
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
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            bt.stride(0),
            mid_o.stride(0),
            mid_o.stride(1),
            mid_o.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            K_OFF=offs["k_codes"][0],
            KSC_OFF=offs["k_sc"][0],
            V_OFF=offs["v_codes"][0],
            VSC_OFF=offs["v_sc"][0],
            NUM_KV_GROUPS=num_kv_groups,
            G_PAD=g_pad,
            BLOCK_SIZE=block_size,
            HEAD_DIM=D,
            NUM_SPLITS=ns,
            SLIDING_WINDOW=sw,
            TILE_T=16,
        )

        if sinks is not None:
            sink_lse = sinks.to(device=query.device, dtype=torch.float32).view(1, Hq, 1).expand(B, Hq, 1)
            all_lse = torch.cat([mid_lse, sink_lse], dim=-1)
            probs = torch.softmax(all_lse, dim=-1)[..., :ns]
        else:
            probs = torch.softmax(mid_lse, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        out_rot = torch.sum(mid_o * probs.unsqueeze(-1), dim=2)
        res = torch.matmul(out_rot, R.T.contiguous()).to(query.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    # Exact CPU reference fallback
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
