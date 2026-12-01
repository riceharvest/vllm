# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused split-K FlashDecoding paged Triton decode attention for ManifoldKV.

Key property: Because H_D is orthonormal (H_D @ H_D^T = I), inner products are
rotation-invariant:
    <Q, K> = <Q @ H_D, K @ H_D> = <Q_rot, K_rot>
and attention output is linear in V:
    sum_t p_t V_t = (sum_t p_t V_rot,t) @ H_D.

Split-K FlashDecoding parallelizes the sequence dimension across ``NUM_SPLITS``
thread blocks per ``(batch, head)``, saturating all SMs at 4K-128K context with
zero full-KV materialization, then reduces partial ``(acc_s, lse_s)`` in fp32
(including optional learned sink logits) and rotates back once by H_D.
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

_FP8_LUT_CACHE: dict[str, torch.Tensor] = {}


def _get_fp8_e4m3_lut(device: torch.device | str) -> torch.Tensor:
    """256-entry uint8 -> float32 LUT for FP8 E4M3FN (SM75/SM86/SM89/SM90/ROCm/XPU)."""
    key = str(torch.device(device))
    if key not in _FP8_LUT_CACHE:
        lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        lut = torch.nan_to_num(lut, nan=0.0, posinf=448.0, neginf=-448.0)
        _FP8_LUT_CACHE[key] = lut.to(device=device, dtype=torch.float32).contiguous()
    return _FP8_LUT_CACHE[key]


def _choose_num_splits(B: int, Hq: int, max_seq_len: int) -> int:
    """Pick split-K count to saturate SMs without launch overhead on short sequences."""
    if max_seq_len < 256:
        return 1
    if max_seq_len < 1024:
        return 4 if B * Hq <= 64 else 2
    if max_seq_len < 4096:
        return 8 if B * Hq <= 64 else 4
    return 16 if B * Hq <= 128 else 8


if HAVE_TRITON:

    @triton.jit
    def _manifold_paged_decode_2b_splitk_kernel(
        q_rot_ptr,  # (B, Hq, D) fp32
        kv_cache_ptr,  # (num_blocks, block_size, Hk, slot_size) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,  # (B,) int32
        cb_k_ptr,  # (4,) fp32
        cb_v_ptr,  # (4,) fp32
        fp8_lut_ptr,  # (256,) fp32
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
        KMU_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_s = tl.program_id(2)
        kv_h = pid_h // NUM_KV_GROUPS

        seq_len = tl.load(seq_lens_ptr + pid_b)
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, seq_len - SLIDING_WINDOW)
        eff_len = tl.maximum(0, seq_len - start_all)

        chunk = (eff_len + NUM_SPLITS - 1) // NUM_SPLITS
        s_start = start_all + pid_s * chunk
        s_end = tl.minimum(seq_len, s_start + chunk)

        lse_addr = mid_lse_ptr + pid_b * stride_lb + pid_h * stride_lh + pid_s
        if s_start >= s_end:
            tl.store(lse_addr, -float("inf"))
            return

        PACK_D: tl.constexpr = HEAD_DIM // 4
        offs_p = tl.arange(0, PACK_D)
        q_base = q_rot_ptr + pid_b * stride_qb + pid_h * stride_qh
        q0 = tl.load(q_base + offs_p * 4 + 0)
        q1 = tl.load(q_base + offs_p * 4 + 1)
        q2 = tl.load(q_base + offs_p * 4 + 2)
        q3 = tl.load(q_base + offs_p * 4 + 3)
        q_sum = tl.sum(q0 + q1 + q2 + q3, axis=0)

        k_c0 = tl.load(cb_k_ptr + 0)
        k_c1 = tl.load(cb_k_ptr + 1)
        k_c2 = tl.load(cb_k_ptr + 2)
        k_c3 = tl.load(cb_k_ptr + 3)
        v_c0 = tl.load(cb_v_ptr + 0)
        v_c1 = tl.load(cb_v_ptr + 1)
        v_c2 = tl.load(cb_v_ptr + 2)
        v_c3 = tl.load(cb_v_ptr + 3)

        m_i = -float("inf")
        l_i = 0.0
        acc0 = tl.zeros((PACK_D,), dtype=tl.float32)
        acc1 = tl.zeros((PACK_D,), dtype=tl.float32)
        acc2 = tl.zeros((PACK_D,), dtype=tl.float32)
        acc3 = tl.zeros((PACK_D,), dtype=tl.float32)

        for pos in range(s_start, s_end):
            blk_idx = pos // BLOCK_SIZE
            blk_off = pos - blk_idx * BLOCK_SIZE
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
            slot_base = kv_cache_ptr + phys_blk * stride_cb + blk_off * stride_ct + kv_h * stride_ch

            kb = tl.load(slot_base + K_OFF + offs_p).to(tl.uint32)
            kc0 = kb & 3
            kc1 = (kb >> 2) & 3
            kc2 = (kb >> 4) & 3
            kc3 = (kb >> 6) & 3
            kv0 = tl.where(kc0 == 0, k_c0, tl.where(kc0 == 1, k_c1, tl.where(kc0 == 2, k_c2, k_c3)))
            kv1 = tl.where(kc1 == 0, k_c0, tl.where(kc1 == 1, k_c1, tl.where(kc1 == 2, k_c2, k_c3)))
            kv2 = tl.where(kc2 == 0, k_c0, tl.where(kc2 == 1, k_c1, tl.where(kc2 == 2, k_c2, k_c3)))
            kv3 = tl.where(kc3 == 0, k_c0, tl.where(kc3 == 1, k_c1, tl.where(kc3 == 2, k_c2, k_c3)))

            k_mu = tl.load((slot_base + KMU_OFF).to(tl.pointer_type(tl.float16))).to(tl.float32)
            k_sc = tl.load((slot_base + KSC_OFF).to(tl.pointer_type(tl.float16))).to(tl.float32)

            dot_z = tl.sum(q0 * kv0 + q1 * kv1 + q2 * kv2 + q3 * kv3, axis=0)
            logit = scale * (dot_z * k_sc + q_sum * k_mu)

            m_new = tl.maximum(m_i, logit)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(logit - m_new)
            l_i = l_i * alpha + p
            m_i = m_new

            vb = tl.load(slot_base + V_OFF + offs_p).to(tl.uint32)
            vc0 = vb & 3
            vc1 = (vb >> 2) & 3
            vc2 = (vb >> 4) & 3
            vc3 = (vb >> 6) & 3
            vv0 = tl.where(vc0 == 0, v_c0, tl.where(vc0 == 1, v_c1, tl.where(vc0 == 2, v_c2, v_c3)))
            vv1 = tl.where(vc1 == 0, v_c0, tl.where(vc1 == 1, v_c1, tl.where(vc1 == 2, v_c2, v_c3)))
            vv2 = tl.where(vc2 == 0, v_c0, tl.where(vc2 == 1, v_c1, tl.where(vc2 == 2, v_c2, v_c3)))
            vv3 = tl.where(vc3 == 0, v_c0, tl.where(vc3 == 1, v_c1, tl.where(vc3 == 2, v_c2, v_c3)))

            v_mu = tl.load((slot_base + VMU_OFF).to(tl.pointer_type(tl.float16))).to(tl.float32)
            v_sc = tl.load((slot_base + VSC_OFF).to(tl.pointer_type(tl.float16))).to(tl.float32)

            acc0 = acc0 * alpha + p * (vv0 * v_sc + v_mu)
            acc1 = acc1 * alpha + p * (vv1 * v_sc + v_mu)
            acc2 = acc2 * alpha + p * (vv2 * v_sc + v_mu)
            acc3 = acc3 * alpha + p * (vv3 * v_sc + v_mu)

        inv_l = 1.0 / tl.maximum(l_i, 1e-12)
        mo_base = mid_o_ptr + pid_b * stride_mob + pid_h * stride_moh + pid_s * stride_mos
        tl.store(mo_base + offs_p * 4 + 0, acc0 * inv_l)
        tl.store(mo_base + offs_p * 4 + 1, acc1 * inv_l)
        tl.store(mo_base + offs_p * 4 + 2, acc2 * inv_l)
        tl.store(mo_base + offs_p * 4 + 3, acc3 * inv_l)
        tl.store(lse_addr, m_i + tl.log(tl.maximum(l_i, 1e-30)))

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
        KMU_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        SLIDING_WINDOW: tl.constexpr,
    ):
        """Split-K FlashDecoding paged decode for 5-bit FP16-scale ManifoldKV."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_s = tl.program_id(2)
        kv_h = pid_h // NUM_KV_GROUPS

        seq_len = tl.load(seq_lens_ptr + pid_b)
        start_all = 0
        if SLIDING_WINDOW > 0:
            start_all = tl.maximum(0, seq_len - SLIDING_WINDOW)
        eff_len = tl.maximum(0, seq_len - start_all)

        chunk = (eff_len + NUM_SPLITS - 1) // NUM_SPLITS
        s_start = start_all + pid_s * chunk
        s_end = tl.minimum(seq_len, s_start + chunk)

        lse_addr = mid_lse_ptr + pid_b * stride_lb + pid_h * stride_lh + pid_s
        if s_start >= s_end:
            tl.store(lse_addr, -float("inf"))
            return

        N_GRP: tl.constexpr = HEAD_DIM // 8
        g = tl.arange(0, N_GRP)
        q_base = q_rot_ptr + pid_b * stride_qb + pid_h * stride_qh
        q0 = tl.load(q_base + g * 8 + 0)
        q1 = tl.load(q_base + g * 8 + 1)
        q2 = tl.load(q_base + g * 8 + 2)
        q3 = tl.load(q_base + g * 8 + 3)
        q4 = tl.load(q_base + g * 8 + 4)
        q5 = tl.load(q_base + g * 8 + 5)
        q6 = tl.load(q_base + g * 8 + 6)
        q7 = tl.load(q_base + g * 8 + 7)
        q_sum = tl.sum(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7, axis=0)

        m_i = -float("inf")
        l_i = 0.0
        acc0 = tl.zeros((N_GRP,), dtype=tl.float32)
        acc1 = tl.zeros((N_GRP,), dtype=tl.float32)
        acc2 = tl.zeros((N_GRP,), dtype=tl.float32)
        acc3 = tl.zeros((N_GRP,), dtype=tl.float32)
        acc4 = tl.zeros((N_GRP,), dtype=tl.float32)
        acc5 = tl.zeros((N_GRP,), dtype=tl.float32)
        acc6 = tl.zeros((N_GRP,), dtype=tl.float32)
        acc7 = tl.zeros((N_GRP,), dtype=tl.float32)

        for pos in range(s_start, s_end):
            blk_idx = pos // BLOCK_SIZE
            blk_off = pos - blk_idx * BLOCK_SIZE
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
            slot_base = kv_cache_ptr + phys_blk * stride_cb + blk_off * stride_ct + kv_h * stride_ch

            kb0 = tl.load(slot_base + K_OFF + g * 5 + 0).to(tl.int64)
            kb1 = tl.load(slot_base + K_OFF + g * 5 + 1).to(tl.int64)
            kb2 = tl.load(slot_base + K_OFF + g * 5 + 2).to(tl.int64)
            kb3 = tl.load(slot_base + K_OFF + g * 5 + 3).to(tl.int64)
            kb4 = tl.load(slot_base + K_OFF + g * 5 + 4).to(tl.int64)
            kw = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24) | (kb4 << 32)
            kv0 = tl.load(cb_k_ptr + ((kw >> 0) & 31))
            kv1 = tl.load(cb_k_ptr + ((kw >> 5) & 31))
            kv2 = tl.load(cb_k_ptr + ((kw >> 10) & 31))
            kv3 = tl.load(cb_k_ptr + ((kw >> 15) & 31))
            kv4 = tl.load(cb_k_ptr + ((kw >> 20) & 31))
            kv5 = tl.load(cb_k_ptr + ((kw >> 25) & 31))
            kv6 = tl.load(cb_k_ptr + ((kw >> 30) & 31))
            kv7 = tl.load(cb_k_ptr + ((kw >> 35) & 31))

            k_mu = tl.load((slot_base + KMU_OFF).to(tl.pointer_type(tl.float16))).to(tl.float32)
            k_sc = tl.load((slot_base + KSC_OFF).to(tl.pointer_type(tl.float16))).to(tl.float32)

            dot_z = tl.sum(
                q0 * kv0 + q1 * kv1 + q2 * kv2 + q3 * kv3
                + q4 * kv4 + q5 * kv5 + q6 * kv6 + q7 * kv7,
                axis=0,
            )
            logit = scale * (dot_z * k_sc + q_sum * k_mu)

            m_new = tl.maximum(m_i, logit)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(logit - m_new)
            l_i = l_i * alpha + p
            m_i = m_new

            vb0 = tl.load(slot_base + V_OFF + g * 5 + 0).to(tl.int64)
            vb1 = tl.load(slot_base + V_OFF + g * 5 + 1).to(tl.int64)
            vb2 = tl.load(slot_base + V_OFF + g * 5 + 2).to(tl.int64)
            vb3 = tl.load(slot_base + V_OFF + g * 5 + 3).to(tl.int64)
            vb4 = tl.load(slot_base + V_OFF + g * 5 + 4).to(tl.int64)
            vw = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24) | (vb4 << 32)
            vv0 = tl.load(cb_v_ptr + ((vw >> 0) & 31))
            vv1 = tl.load(cb_v_ptr + ((vw >> 5) & 31))
            vv2 = tl.load(cb_v_ptr + ((vw >> 10) & 31))
            vv3 = tl.load(cb_v_ptr + ((vw >> 15) & 31))
            vv4 = tl.load(cb_v_ptr + ((vw >> 20) & 31))
            vv5 = tl.load(cb_v_ptr + ((vw >> 25) & 31))
            vv6 = tl.load(cb_v_ptr + ((vw >> 30) & 31))
            vv7 = tl.load(cb_v_ptr + ((vw >> 35) & 31))

            v_mu = tl.load((slot_base + VMU_OFF).to(tl.pointer_type(tl.float16))).to(tl.float32)
            v_sc = tl.load((slot_base + VSC_OFF).to(tl.pointer_type(tl.float16))).to(tl.float32)

            acc0 = acc0 * alpha + p * (vv0 * v_sc + v_mu)
            acc1 = acc1 * alpha + p * (vv1 * v_sc + v_mu)
            acc2 = acc2 * alpha + p * (vv2 * v_sc + v_mu)
            acc3 = acc3 * alpha + p * (vv3 * v_sc + v_mu)
            acc4 = acc4 * alpha + p * (vv4 * v_sc + v_mu)
            acc5 = acc5 * alpha + p * (vv5 * v_sc + v_mu)
            acc6 = acc6 * alpha + p * (vv6 * v_sc + v_mu)
            acc7 = acc7 * alpha + p * (vv7 * v_sc + v_mu)

        inv_l = 1.0 / tl.maximum(l_i, 1e-12)
        mo_base = mid_o_ptr + pid_b * stride_mob + pid_h * stride_moh + pid_s * stride_mos
        tl.store(mo_base + g * 8 + 0, acc0 * inv_l)
        tl.store(mo_base + g * 8 + 1, acc1 * inv_l)
        tl.store(mo_base + g * 8 + 2, acc2 * inv_l)
        tl.store(mo_base + g * 8 + 3, acc3 * inv_l)
        tl.store(mo_base + g * 8 + 4, acc4 * inv_l)
        tl.store(mo_base + g * 8 + 5, acc5 * inv_l)
        tl.store(mo_base + g * 8 + 6, acc6 * inv_l)
        tl.store(mo_base + g * 8 + 7, acc7 * inv_l)
        tl.store(lse_addr, m_i + tl.log(tl.maximum(l_i, 1e-30)))


def manifold_paged_decode_attention(
    query: torch.Tensor,  # (B, Hq, D)
    kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size) uint8
    block_table: torch.Tensor,  # (B, max_num_blocks) int32
    seq_lens: torch.Tensor,  # (B,) int32
    H_mat: torch.Tensor,  # (D, D)
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    max_seq_len: int | None = None,
) -> torch.Tensor:
    """Fused split-K FlashDecoding paged decode attention for ManifoldKV."""
    B, Hq, D = query.shape
    Hk = kv_cache.shape[2]
    num_kv_groups = Hq // Hk
    block_size = kv_cache.shape[1]
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0

    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    use_triton_2b = (
        HAVE_TRITON
        and on_gpu
        and preset.k_bits == 2
        and preset.v_bits == 2
        and preset.fp16_scales
        and (D & (D - 1)) == 0
    )
    use_triton_5b = (
        HAVE_TRITON
        and on_gpu
        and preset.k_bits == 5
        and preset.v_bits == 5
        and preset.fp16_scales
        and (D & (D - 1)) == 0
    )

    if use_triton_2b or use_triton_5b:
        H = H_mat.to(device=query.device, dtype=torch.float32)
        q_rot = torch.matmul(query.float(), H).contiguous()
        cb_k, _ = get_lloyd_max_codebook(preset.k_bits, query.device)
        cb_v, _ = get_lloyd_max_codebook(preset.v_bits, query.device)
        offs = slot_offsets(D, preset)
        kv_c = kv_cache.contiguous()
        bt = block_table.to(torch.int32).contiguous()
        sl = seq_lens.to(torch.int32).contiguous()

        if num_splits is not None:
            ns = num_splits
        elif max_seq_len is not None:
            ns = _choose_num_splits(B, Hq, max_seq_len)
        else:
            ns = 8  # Graph-safe default without CPU-GPU .item() sync
        mid_o = torch.zeros((B, Hq, ns, D), device=query.device, dtype=torch.float32)
        mid_lse = torch.full((B, Hq, ns), float("-inf"), device=query.device, dtype=torch.float32)

        if use_triton_2b:
            fp8_lut = _get_fp8_e4m3_lut(query.device)
            _manifold_paged_decode_2b_splitk_kernel[(B, Hq, ns)](
                q_rot,
                kv_c,
                bt,
                sl,
                cb_k,
                cb_v,
                fp8_lut,
                mid_o,
                mid_lse,
                scale,
                q_rot.stride(0),
                q_rot.stride(1),
                kv_c.stride(0),
                kv_c.stride(1),
                kv_c.stride(2),
                bt.stride(0),
                mid_o.stride(0),
                mid_o.stride(1),
                mid_o.stride(2),
                mid_lse.stride(0),
                mid_lse.stride(1),
                K_OFF=offs["k_codes"][0],
                KMU_OFF=offs["k_mu"][0],
                KSC_OFF=offs["k_sc"][0],
                V_OFF=offs["v_codes"][0],
                VMU_OFF=offs["v_mu"][0],
                VSC_OFF=offs["v_sc"][0],
                NUM_KV_GROUPS=num_kv_groups,
                BLOCK_SIZE=block_size,
                HEAD_DIM=D,
                NUM_SPLITS=ns,
                SLIDING_WINDOW=sw,
            )
        else:
            _manifold_paged_decode_5b_splitk_kernel[(B, Hq, ns)](
                q_rot,
                kv_c,
                bt,
                sl,
                cb_k,
                cb_v,
                mid_o,
                mid_lse,
                scale,
                q_rot.stride(0),
                q_rot.stride(1),
                kv_c.stride(0),
                kv_c.stride(1),
                kv_c.stride(2),
                bt.stride(0),
                mid_o.stride(0),
                mid_o.stride(1),
                mid_o.stride(2),
                mid_lse.stride(0),
                mid_lse.stride(1),
                K_OFF=offs["k_codes"][0],
                KMU_OFF=offs["k_mu"][0],
                KSC_OFF=offs["k_sc"][0],
                V_OFF=offs["v_codes"][0],
                VMU_OFF=offs["v_mu"][0],
                VSC_OFF=offs["v_sc"][0],
                NUM_KV_GROUPS=num_kv_groups,
                BLOCK_SIZE=block_size,
                HEAD_DIM=D,
                NUM_SPLITS=ns,
                SLIDING_WINDOW=sw,
            )

        # Exact split-K LSE reduction (with optional learned sink logit)
        if sinks is not None:
            sink_lse = sinks.to(device=query.device, dtype=torch.float32).view(1, Hq, 1).expand(B, Hq, 1)
            all_lse = torch.cat([mid_lse, sink_lse], dim=-1)  # (B, Hq, ns + 1)
            probs = torch.softmax(all_lse, dim=-1)[..., :ns]  # (B, Hq, ns)
        else:
            probs = torch.softmax(mid_lse, dim=-1)  # (B, Hq, ns)
        probs = torch.nan_to_num(probs, nan=0.0)
        out_rot = torch.sum(mid_o * probs.unsqueeze(-1), dim=2)  # (B, Hq, D)
        res = torch.matmul(out_rot, H).to(query.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    # Exact PyTorch fallback (XPU, CPU, 3b/4b, asymmetric 5b4b/3b2b)
    ks, vs = manifold_dequant_kv(
        kv_cache, block_table, seq_lens, D, H_mat, preset, out_dtype=torch.float32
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
