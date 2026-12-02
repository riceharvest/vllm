# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused packed Manifold-KV relative-bias attention for Inkling2 on Intel XPU.

Operates directly on packed uint8 paged KV cache
``(num_blocks, block_size, num_kv_heads, slot_size)`` written by
``manifold_store`` (3.12x compression for ``manifold_5b5b_fp16`` and 7.53x for
``manifold_2b2b`` at D=128) with zero BF16 KV cache allocation.

Supports prefill, single-token decode, DSpark block-verify (q_len=8), sliding
window & global attention, relative position bias (E=1024), per-query sinks,
output gating (applied after unrotating back to the original basis), and
XPU Graph capture.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.manifold.format import (
    ManifoldPreset,
    get_lloyd_max_codebook,
    slot_offsets,
)

from .attention import _SHEAR_TILE, gate_sink

_LN2 = 0.6931471805599453


@triton.jit
def _manifold_rel_attn_2b_kernel(
    QRot,
    KVCache,
    Rel,
    CbK,
    CbV,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    OutRot,
    Lse,
    num_tokens,
    num_splits,
    qk_scale,
    stride_q_t,
    stride_q_h,
    stride_cb,
    stride_ct,
    stride_ch,
    stride_rel_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    K_OFF: tl.constexpr,
    KSC_OFF: tl.constexpr,
    V_OFF: tl.constexpr,
    VSC_OFF: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLIT_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DRAFT: tl.constexpr = False,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    PACK_D: tl.constexpr = D // 4

    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)

    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    if DRAFT:
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1

    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_p = tl.arange(0, PACK_D)
    offs_n = tl.arange(0, BLOCK_N)
    q_base = QRot + token[:, None] * stride_q_t + head[:, None] * stride_q_h
    q0 = tl.load(q_base + offs_p[None, :] * 4 + 0, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q1 = tl.load(q_base + offs_p[None, :] * 4 + 1, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q2 = tl.load(q_base + offs_p[None, :] * 4 + 2, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q3 = tl.load(q_base + offs_p[None, :] * 4 + 3, mask=row_valid[:, None], other=0.0).to(tl.float16)

    k_c0 = tl.load(CbK + 0).to(tl.float16)
    k_c1 = tl.load(CbK + 1).to(tl.float16)
    k_c2 = tl.load(CbK + 2).to(tl.float16)
    k_c3 = tl.load(CbK + 3).to(tl.float16)
    v_c0 = tl.load(CbV + 0).to(tl.float16)
    v_c1 = tl.load(CbV + 1).to(tl.float16)
    v_c2 = tl.load(CbV + 2).to(tl.float16)
    v_c3 = tl.load(CbV + 3).to(tl.float16)

    if not DRAFT:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc0 = tl.zeros([BLOCK_M, PACK_D], tl.float32)
    acc1 = tl.zeros([BLOCK_M, PACK_D], tl.float32)
    acc2 = tl.zeros([BLOCK_M, PACK_D], tl.float32)
    acc3 = tl.zeros([BLOCK_M, PACK_D], tl.float32)

    for idx in range(num_iters):
        n = n_lo + split + idx * num_splits
        pos0 = n * BLOCK_N
        keys = pos0 + offs_n
        key_valid = keys < seqlen_k

        blk_idx = pos0 // PAGE
        blk_off0 = pos0 - blk_idx * PAGE
        phys_blk = tl.load(BlockTable + req * stride_bt + blk_idx).to(tl.int64)
        tile_base = (
            KVCache
            + phys_blk * stride_cb
            + (blk_off0 + offs_n[:, None]) * stride_ct
            + kv_head * stride_ch
        )
        sc_base = (
            KVCache
            + phys_blk * stride_cb
            + (blk_off0 + offs_n) * stride_ct
            + kv_head * stride_ch
        )

        kb = tl.load(tile_base + K_OFF + offs_p[None, :], mask=key_valid[:, None], other=0).to(tl.uint32)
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
            mask=key_valid,
            other=tl.zeros([BLOCK_N], dtype=tl.float16),
        ).to(tl.float32)

        dot_z = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
        dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
        dot_z = tl.dot(q2, tl.trans(kv2), dot_z)
        dot_z = tl.dot(q3, tl.trans(kv3), dot_z)
        s = (dot_z * k_sc[None, :]) * qk_scale

        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < WINDOW
        if not DRAFT:
            if pos_lo - (pos0 + BLOCK_N - 1) < E:
                in_extent = visible & (dist < E) & row_valid[:, None]
                bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
                s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        vb = tl.load(tile_base + V_OFF + offs_p[None, :], mask=key_valid[:, None], other=0).to(tl.uint32)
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
            mask=key_valid,
            other=tl.zeros([BLOCK_N], dtype=tl.float16),
        ).to(tl.float32)
        pv = (p * v_sc[None, :]).to(tl.float16)
        acc0 = tl.dot(pv, vv0, acc0 * alpha[:, None])
        acc1 = tl.dot(pv, vv1, acc1 * alpha[:, None])
        acc2 = tl.dot(pv, vv2, acc2 * alpha[:, None])
        acc3 = tl.dot(pv, vv3, acc3 * alpha[:, None])
        m_i = m_new

    empty = l_i == 0.0
    inv_l = 1.0 / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if SPLIT_MODE:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        o_base = OutRot + part[:, None] * D
        tl.store(o_base + offs_p[None, :] * 4 + 0, acc0 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + offs_p[None, :] * 4 + 1, acc1 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + offs_p[None, :] * 4 + 2, acc2 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + offs_p[None, :] * 4 + 3, acc3 * inv_l, mask=row_valid[:, None])
    else:
        o_base = OutRot + token[:, None] * stride_out_t + head[:, None] * stride_out_h
        tl.store(o_base + offs_p[None, :] * 4 + 0, acc0 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + offs_p[None, :] * 4 + 1, acc1 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + offs_p[None, :] * 4 + 2, acc2 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + offs_p[None, :] * 4 + 3, acc3 * inv_l, mask=row_valid[:, None])
        tl.store(Lse + head * stride_lse_h + token * stride_lse_t, lse2 * 0.6931471805599453, mask=row_valid)


@triton.jit
def _manifold_rel_attn_5b_kernel(
    QRot,
    KVCache,
    Rel,
    CbK,
    CbV,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    OutRot,
    Lse,
    num_tokens,
    num_splits,
    qk_scale,
    stride_q_t,
    stride_q_h,
    stride_cb,
    stride_ct,
    stride_ch,
    stride_rel_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    K_OFF: tl.constexpr,
    KSC_OFF: tl.constexpr,
    V_OFF: tl.constexpr,
    VSC_OFF: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLIT_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DRAFT: tl.constexpr = False,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    N_GRP: tl.constexpr = D // 8

    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)

    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    if DRAFT:
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1

    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    g = tl.arange(0, N_GRP)
    offs_n = tl.arange(0, BLOCK_N)
    q_base = QRot + token[:, None] * stride_q_t + head[:, None] * stride_q_h
    q0 = tl.load(q_base + g[None, :] * 8 + 0, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q1 = tl.load(q_base + g[None, :] * 8 + 1, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q2 = tl.load(q_base + g[None, :] * 8 + 2, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q3 = tl.load(q_base + g[None, :] * 8 + 3, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q4 = tl.load(q_base + g[None, :] * 8 + 4, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q5 = tl.load(q_base + g[None, :] * 8 + 5, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q6 = tl.load(q_base + g[None, :] * 8 + 6, mask=row_valid[:, None], other=0.0).to(tl.float16)
    q7 = tl.load(q_base + g[None, :] * 8 + 7, mask=row_valid[:, None], other=0.0).to(tl.float16)

    if not DRAFT:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc0 = tl.zeros([BLOCK_M, N_GRP], tl.float32)
    acc1 = tl.zeros([BLOCK_M, N_GRP], tl.float32)
    acc2 = tl.zeros([BLOCK_M, N_GRP], tl.float32)
    acc3 = tl.zeros([BLOCK_M, N_GRP], tl.float32)
    acc4 = tl.zeros([BLOCK_M, N_GRP], tl.float32)
    acc5 = tl.zeros([BLOCK_M, N_GRP], tl.float32)
    acc6 = tl.zeros([BLOCK_M, N_GRP], tl.float32)
    acc7 = tl.zeros([BLOCK_M, N_GRP], tl.float32)

    g5 = g[None, :] * 5
    for idx in range(num_iters):
        n = n_lo + split + idx * num_splits
        pos0 = n * BLOCK_N
        keys = pos0 + offs_n
        key_valid = keys < seqlen_k

        blk_idx = pos0 // PAGE
        blk_off0 = pos0 - blk_idx * PAGE
        phys_blk = tl.load(BlockTable + req * stride_bt + blk_idx).to(tl.int64)
        tile_base = (
            KVCache
            + phys_blk * stride_cb
            + (blk_off0 + offs_n[:, None]) * stride_ct
            + kv_head * stride_ch
        )
        sc_base = (
            KVCache
            + phys_blk * stride_cb
            + (blk_off0 + offs_n) * stride_ct
            + kv_head * stride_ch
        )

        kb0 = tl.load(tile_base + K_OFF + g5 + 0, mask=key_valid[:, None], other=0).to(tl.int64)
        kb1 = tl.load(tile_base + K_OFF + g5 + 1, mask=key_valid[:, None], other=0).to(tl.int64)
        kb2 = tl.load(tile_base + K_OFF + g5 + 2, mask=key_valid[:, None], other=0).to(tl.int64)
        kb3 = tl.load(tile_base + K_OFF + g5 + 3, mask=key_valid[:, None], other=0).to(tl.int64)
        kb4 = tl.load(tile_base + K_OFF + g5 + 4, mask=key_valid[:, None], other=0).to(tl.int64)
        kw = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24) | (kb4 << 32)

        kv0 = tl.load(CbK + ((kw >> 0) & 31)).to(tl.float16)
        kv1 = tl.load(CbK + ((kw >> 5) & 31)).to(tl.float16)
        kv2 = tl.load(CbK + ((kw >> 10) & 31)).to(tl.float16)
        kv3 = tl.load(CbK + ((kw >> 15) & 31)).to(tl.float16)
        kv4 = tl.load(CbK + ((kw >> 20) & 31)).to(tl.float16)
        kv5 = tl.load(CbK + ((kw >> 25) & 31)).to(tl.float16)
        kv6 = tl.load(CbK + ((kw >> 30) & 31)).to(tl.float16)
        kv7 = tl.load(CbK + ((kw >> 35) & 31)).to(tl.float16)

        k_sc = tl.load(
            (sc_base + KSC_OFF).to(tl.pointer_type(tl.float16)),
            mask=key_valid,
            other=tl.zeros([BLOCK_N], dtype=tl.float16),
        ).to(tl.float32)

        dot_z = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        dot_z = tl.dot(q0, tl.trans(kv0), dot_z)
        dot_z = tl.dot(q1, tl.trans(kv1), dot_z)
        dot_z = tl.dot(q2, tl.trans(kv2), dot_z)
        dot_z = tl.dot(q3, tl.trans(kv3), dot_z)
        dot_z = tl.dot(q4, tl.trans(kv4), dot_z)
        dot_z = tl.dot(q5, tl.trans(kv5), dot_z)
        dot_z = tl.dot(q6, tl.trans(kv6), dot_z)
        dot_z = tl.dot(q7, tl.trans(kv7), dot_z)
        s = (dot_z * k_sc[None, :]) * qk_scale

        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < WINDOW
        if not DRAFT:
            if pos_lo - (pos0 + BLOCK_N - 1) < E:
                in_extent = visible & (dist < E) & row_valid[:, None]
                bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
                s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        vb0 = tl.load(tile_base + V_OFF + g5 + 0, mask=key_valid[:, None], other=0).to(tl.int64)
        vb1 = tl.load(tile_base + V_OFF + g5 + 1, mask=key_valid[:, None], other=0).to(tl.int64)
        vb2 = tl.load(tile_base + V_OFF + g5 + 2, mask=key_valid[:, None], other=0).to(tl.int64)
        vb3 = tl.load(tile_base + V_OFF + g5 + 3, mask=key_valid[:, None], other=0).to(tl.int64)
        vb4 = tl.load(tile_base + V_OFF + g5 + 4, mask=key_valid[:, None], other=0).to(tl.int64)
        vw = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24) | (vb4 << 32)

        vv0 = tl.load(CbV + ((vw >> 0) & 31)).to(tl.float16)
        vv1 = tl.load(CbV + ((vw >> 5) & 31)).to(tl.float16)
        vv2 = tl.load(CbV + ((vw >> 10) & 31)).to(tl.float16)
        vv3 = tl.load(CbV + ((vw >> 15) & 31)).to(tl.float16)
        vv4 = tl.load(CbV + ((vw >> 20) & 31)).to(tl.float16)
        vv5 = tl.load(CbV + ((vw >> 25) & 31)).to(tl.float16)
        vv6 = tl.load(CbV + ((vw >> 30) & 31)).to(tl.float16)
        vv7 = tl.load(CbV + ((vw >> 35) & 31)).to(tl.float16)

        v_sc = tl.load(
            (sc_base + VSC_OFF).to(tl.pointer_type(tl.float16)),
            mask=key_valid,
            other=tl.zeros([BLOCK_N], dtype=tl.float16),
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
        m_i = m_new

    empty = l_i == 0.0
    inv_l = 1.0 / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if SPLIT_MODE:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        o_base = OutRot + part[:, None] * D
        tl.store(o_base + g[None, :] * 8 + 0, acc0 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 1, acc1 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 2, acc2 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 3, acc3 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 4, acc4 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 5, acc5 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 6, acc6 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 7, acc7 * inv_l, mask=row_valid[:, None])
    else:
        o_base = OutRot + token[:, None] * stride_out_t + head[:, None] * stride_out_h
        tl.store(o_base + g[None, :] * 8 + 0, acc0 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 1, acc1 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 2, acc2 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 3, acc3 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 4, acc4 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 5, acc5 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 6, acc6 * inv_l, mask=row_valid[:, None])
        tl.store(o_base + g[None, :] * 8 + 7, acc7 * inv_l, mask=row_valid[:, None])
        tl.store(Lse + head * stride_lse_h + token * stride_lse_t, lse2 * 0.6931471805599453, mask=row_valid)


def manifold_rel_attention(
    q: torch.Tensor,
    kv_packed: torch.Tensor,
    rel_logits: torch.Tensor | None,
    gate: torch.Tensor | None,
    sinks: torch.Tensor | None,
    out: torch.Tensor,
    *,
    H_mat: torch.Tensor,
    preset: ManifoldPreset,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int = 1,
    num_actual_tokens: int | None = None,
    draft: bool = False,
) -> None:
    """Compute Inkling2 relative-bias gated attention (or DSpark draft attention)
    directly from packed ManifoldKV."""
    num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0 or max_query_len == 0:
        return
    if num_actual_tokens is None:
        num_actual_tokens = num_tokens
    num_reqs = cu_seqlens_q.shape[0] - 1
    page, num_kv_heads = kv_packed.shape[1], kv_packed.shape[2]
    g_ratio = num_heads // num_kv_heads
    rel_extent = 0 if (draft or rel_logits is None) else rel_logits.shape[2] - 256
    block_m = 32
    block_n = 16
    tokens_per_m = block_m // g_ratio
    offs = slot_offsets(head_dim, preset)
    k_off = offs["k_codes"][0]
    ksc_off = offs["k_sc"][0]
    v_off = offs["v_codes"][0]
    vsc_off = offs["v_sc"][0]
    cb_k, _ = get_lloyd_max_codebook(preset.k_bits, q.device)
    cb_v, _ = get_lloyd_max_codebook(preset.v_bits, q.device)

    # Rotate Q once: (T, Hq, D) @ (D, D) -> (T, Hq, D)
    q_rot = torch.matmul(q.to(H_mat.dtype), H_mat).to(q.dtype).contiguous()
    rel_ptr = q_rot if (draft or rel_logits is None) else rel_logits
    stride_rel_t = 0 if (draft or rel_logits is None) else rel_logits.stride(0)
    kernel = (
        _manifold_rel_attn_2b_kernel
        if preset.k_bits == 2
        else _manifold_rel_attn_5b_kernel
    )
    grid = (
        triton.cdiv(max_query_len, tokens_per_m),
        num_kv_heads * num_splits,
        num_reqs,
    )
    qk_scale = softmax_scale * 1.4426950408889634

    if num_splits == 1:
        o_rot = torch.empty(
            (num_tokens, num_heads, head_dim), dtype=torch.float32, device=q.device
        )
        lse = torch.empty(
            (num_heads, num_tokens), dtype=torch.float32, device=q.device
        )
        kernel[grid](
            q_rot,
            kv_packed,
            rel_ptr,
            cb_k,
            cb_v,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_rot,
            lse,
            num_tokens,
            1,
            qk_scale,
            q_rot.stride(0),
            q_rot.stride(1),
            kv_packed.stride(0),
            kv_packed.stride(1),
            kv_packed.stride(2),
            stride_rel_t,
            block_table.stride(0),
            o_rot.stride(0),
            o_rot.stride(1),
            lse.stride(0),
            lse.stride(1),
            K_OFF=k_off,
            KSC_OFF=ksc_off,
            V_OFF=v_off,
            VSC_OFF=vsc_off,
            H=num_heads,
            G=g_ratio,
            D=head_dim,
            E=rel_extent,
            PAGE=page,
            WINDOW=window,
            SPLIT_MODE=False,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            DRAFT=draft,
        )
        lse = lse.t().contiguous()
    else:
        o_part = torch.empty(
            (num_splits, num_tokens, num_heads, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        lse_part = torch.empty(
            (num_splits, num_tokens, num_heads),
            dtype=torch.float32,
            device=q.device,
        )
        kernel[grid](
            q_rot,
            kv_packed,
            rel_ptr,
            cb_k,
            cb_v,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_part,
            lse_part,
            num_tokens,
            num_splits,
            qk_scale,
            q_rot.stride(0),
            q_rot.stride(1),
            kv_packed.stride(0),
            kv_packed.stride(1),
            kv_packed.stride(2),
            stride_rel_t,
            block_table.stride(0),
            0,
            0,
            0,
            0,
            K_OFF=k_off,
            KSC_OFF=ksc_off,
            V_OFF=v_off,
            VSC_OFF=vsc_off,
            H=num_heads,
            G=g_ratio,
            D=head_dim,
            E=rel_extent,
            PAGE=page,
            WINDOW=window,
            SPLIT_MODE=True,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            DRAFT=draft,
        )
        # Combine splits in rotated basis (XPU-graph-safe, pure tensor ops)
        lse_max = lse_part.max(dim=0, keepdim=True).values
        lse_safe = torch.where(
            lse_max == float("-inf"), torch.zeros_like(lse_max), lse_max
        )
        w = torch.exp2(lse_part - lse_safe)
        denom = w.sum(dim=0)  # (T, H)
        inv_denom = 1.0 / torch.where(denom == 0.0, torch.ones_like(denom), denom)
        o_rot = (o_part * (w * inv_denom.unsqueeze(0)).unsqueeze(-1)).sum(dim=0)
        lse2 = torch.where(
            denom == 0.0,
            torch.full_like(denom, float("-inf")),
            lse_max.squeeze(0) + torch.log2(torch.where(denom == 0.0, torch.ones_like(denom), denom)),
        )
        lse = (lse2 * _LN2).contiguous()

    # Unrotate back to original basis
    o_unrot = torch.matmul(o_rot.to(H_mat.dtype), H_mat.t()).to(torch.float32)
    if draft:
        out[:num_actual_tokens].copy_(
            o_unrot[:num_actual_tokens].to(out.dtype).reshape(num_actual_tokens, -1)
        )
    else:
        assert gate is not None and sinks is not None
        gate_sink(o_unrot, gate, lse, sinks, out)
    if num_actual_tokens < out.shape[0]:
        out[num_actual_tokens:].zero_()
