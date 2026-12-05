# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV attention backend for vLLM v1.

Supports three fused packed KV-cache dtypes (all with FP16 per-token scales,
exact symmetric Lloyd-Max codebooks, Randomized Hadamard Transform, and
Bussgang unbiased K and V rescaling):
  - ``manifold_2b2b``      (7.53x at D=128, 7.76x at D=256; experimental 2-bit:
                           no DC mean, sign-bit gate, or channel weighting, so
                           dense models can degrade sharply vs 4b4b/5b5b_fp16)
  - ``manifold_4b4b``      (3.88x at D=128, 3.94x at D=256)
  - ``manifold_5b5b_fp16`` (3.12x at D=128, 3.16x at D=256)

Works across modern GQA geometries (Qwen3.8-27B / Qwen3.8-Flash-Next D=256,
Qwen3-8B / Llama-3.1-8B D=128, and models with learned sink logits or sliding
window attention) on CUDA (fused paged Triton store & split-K decode) and
Intel XPU (Triton XPU).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func,
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.backends.turboquant_attn import (
    _HAS_FLASH_ATTN,
    TurboQuantAttentionBackend,
    TurboQuantAttentionImpl,
    TurboQuantMetadata,
    TurboQuantMetadataBuilder,
)
from vllm.v1.attention.ops.manifold.format import (
    MANIFOLD_PRESETS,
    build_rht_matrix,
    get_lloyd_max_codebook,
    get_manifold_preset,
    slot_size,
)
from vllm.v1.attention.ops.manifold.triton_decode import (
    HAVE_TRITON as _HAVE_MANIFOLD_TRITON,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
)
from vllm.v1.attention.ops.manifold.triton_store import (
    manifold_dequant_slots,
    manifold_store,
    manifold_unpack_paged_to_bf16,
)
from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)

_MANIFOLD_DTYPES: list[CacheDType] = [
    "manifold_2b2b",
    "manifold_4b4b",
    "manifold_5b5b_fp16",
]

# Reusable single-layer BF16 scratch buffers for fast chunked continuation prefill
# Keyed by (device_str, Hk, D) -> (K_rot_buf, V_rot_buf); shared sequentially across all layers.
_SCRATCH_KV: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_scratch_kv(
    device: torch.device, kv_len: int, Hk: int, D: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), Hk, D)
    pair = _SCRATCH_KV.get(key)
    if pair is None or pair[0].shape[0] < kv_len:
        alloc_len = max(kv_len, 8192)
        # Round up to next multiple of 8192 to avoid frequent reallocations
        alloc_len = ((alloc_len + 8191) // 8192) * 8192
        k_buf = torch.empty((alloc_len, Hk, D), device=device, dtype=torch.bfloat16)
        v_buf = torch.empty((alloc_len, Hk, D), device=device, dtype=torch.bfloat16)
        pair = (k_buf, v_buf)
        _SCRATCH_KV[key] = pair
    return pair[0][:kv_len], pair[1][:kv_len]


class ManifoldAttentionBackend(TurboQuantAttentionBackend):
    """Standalone vLLM v1 backend for ``manifold_*`` KV-cache dtypes."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = _MANIFOLD_DTYPES
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Compute exact per-head packed slot size for the active ManifoldKV preset."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_manifold:
            return spec
        preset_name = spec.kv_quant_mode.name.lower()
        return replace(spec, state_content_bytes=slot_size(spec.head_size, preset_name))

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_KV"

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return max(16, default_block_size)

    @staticmethod
    def get_impl_cls() -> type["ManifoldAttentionImpl"]:
        return ManifoldAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["ManifoldAttentionMetadataBuilder"]:
        return ManifoldAttentionMetadataBuilder

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in MANIFOLD_PRESETS

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (64, 128, 256)

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False


class ManifoldAttentionMetadataBuilder(TurboQuantMetadataBuilder):
    """Metadata builder for ManifoldKV.

    Keeps FULL_AND_PIECEWISE when no speculative config is active, and drops
    speculative-verify batches to UNIFORM_SINGLE_TOKEN_DECODE (PIECEWISE) so
    graph capture never bakes a dummy ``seq_len == q_len`` first-chunk branch.
    Pre-allocates the single-layer BF16 continuation scratch buffer at init
    (``round_up(round_up(max_model_len, block_size), 8192) * 4 * Hk * D`` bytes,
    e.g. ~1.03 GiB at 262K for Qwen3.8-27B; sits outside ``gpu_memory_utilization``).
    """

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: Any,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        if getattr(vllm_config, "speculative_config", None) is not None:
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return cls._cudagraph_support

    def _reserve_workspace(self) -> None:
        # Pre-allocate single-layer BF16 continuation scratch at init when FA
        # varlen is available and continuation prefill can occur (chunked prefill,
        # prefix caching, or speculative decode).
        sched_cfg = self.vllm_config.scheduler_config
        cache_cfg = self.vllm_config.cache_config
        model_cfg = self.vllm_config.model_config
        can_continuation = (
            sched_cfg.enable_chunked_prefill
            or cache_cfg.enable_prefix_caching
            or getattr(self.vllm_config, "speculative_config", None) is not None
        )
        if (
            can_continuation
            and is_flash_attn_varlen_func_available()
            and model_cfg.max_model_len > 0
        ):
            bs = self.kv_cache_spec.block_size
            alloc_len = ((model_cfg.max_model_len + bs - 1) // bs) * bs
            _get_scratch_kv(
                self.device,
                alloc_len,
                self.kv_cache_spec.num_kv_heads,
                self.kv_cache_spec.head_size,
            )


class ManifoldAttentionImpl(TurboQuantAttentionImpl):
    """ManifoldKV attention implementation (RHT + Lloyd-Max + unbiased V)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "manifold_5b5b_fp16",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs,
    ):
        if logits_soft_cap is not None:
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support logits_soft_cap."
            )
        if alibi_slopes is not None:
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support alibi_slopes."
            )
        if head_size not in (64, 128, 256):
            raise ValueError(
                f"ManifoldAttentionImpl requires head_size in (64, 128, 256), got {head_size}"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.preset = get_manifold_preset(kv_cache_dtype)
        if self.preset.k_bits == 2:
            logger.warning_once(
                "manifold_2b2b is experimental without full-v2 DC/gate/channel-weighting "
                "protections; dense models may show high PPL degradation vs 4b4b/5b5b_fp16."
            )
        self.sliding_window = sliding_window
        self.sinks = kwargs.get("sinks")
        self.fa_version = get_flash_attn_version(head_size=head_size)

    def _ensure_on_device(self, layer: Any, device: torch.device | str) -> None:
        if not hasattr(layer, "_tq_cached"):
            D = self.head_size
            R = build_rht_matrix(D, device)
            layer._tq_PiT = R
            layer._tq_Pi = R
            layer._tq_Pi_half = R.to(torch.float16)
            cb_k, _ = get_lloyd_max_codebook(self.preset.k_bits, device)
            layer._tq_centroids = cb_k
            layer._mkv_zero_i32 = torch.zeros(1, device=device, dtype=torch.int32)
            layer._tq_cached = True

    def _store_kv(
        self,
        key: torch.Tensor,  # (N, Hk, D)
        value: torch.Tensor,  # (N, Hk, D)
        kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size)
        slot_mapping: torch.Tensor,
        layer: Any,
    ) -> None:
        manifold_store(
            key=key,
            value=value,
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            R_mat=layer._tq_PiT,
            preset=self.preset,
        )

    def _decode_attention(
        self,
        query: torch.Tensor,  # (B, Hq, D)
        kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size)
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        R = PiT if PiT is not None else Pi
        return manifold_paged_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=attn_metadata.block_table,
            seq_lens=attn_metadata.seq_lens,
            R_mat=R,
            preset=self.preset,
            scale=self.scale,
            sliding_window=self.sliding_window,
            sinks=self.sinks,
            max_seq_len=attn_metadata.max_seq_len,
        )

    def _streaming_tiled_attention(
        self,
        qr: torch.Tensor,  # (q_len, Hq, D) fp32
        kv_len: int,
        q_len: int,
        k_source: torch.Tensor | None,  # (kv_len, Hk, D) if first-chunk else None
        v_source: torch.Tensor | None,
        kv_cache: torch.Tensor,
        block_table_row: torch.Tensor,
        R: torch.Tensor,
        kv_chunk_tokens: int = 2048,
        q_chunk_tokens: int = 256,
    ) -> torch.Tensor:
        """O(1)-memory tiled online-softmax attention over (q_chunk, kv_chunk) with zero GQA expansion.

        Streams K/V in tiles of ``<= kv_chunk_tokens`` (default 2048) and queries in
        tiles of ``<= q_chunk_tokens`` (default 256), keeping fp32 logit/prob
        temporaries bounded (~2 MiB * Hq) even at 128K+ context.
        """
        device = qr.device
        Hq, D = self.num_heads, self.head_size
        Hk, G = self.num_kv_heads, self.num_kv_groups
        block_size = kv_cache.shape[1]
        sw = self.sliding_window if (self.sliding_window is not None and self.sliding_window > 0) else 0

        q_chunk = q_chunk_tokens
        kv_chunk_blks = max(1, kv_chunk_tokens // block_size)
        kv_chunk = kv_chunk_blks * block_size

        work_dtype = torch.bfloat16 if qr.device.type in ("cuda", "xpu") else torch.float32
        # Reshape Q as (Hk, G, q_len, D) to avoid GQA repeat_interleave on K/V
        q_grouped = qr.to(work_dtype).transpose(0, 1).view(Hk, G, q_len, D)
        out = torch.empty((Hk, G, q_len, D), device=device, dtype=torch.float32)

        sink_base = (
            self.sinks.to(device=device, dtype=torch.float32).view(Hk, G, 1)
            if self.sinks is not None
            else None
        )

        # Effective KV start across the entire query chunk (for SWA skipping)
        min_q_pos = kv_len - q_len
        kv_start_global = max(0, min_q_pos - sw + 1) if sw > 0 else 0
        # Align kv_start_global down to block_size when reading from paged cache
        if k_source is None:
            kv_start_global = (kv_start_global // block_size) * block_size

        # Outer loop over KV chunks (dequantize each KV tile ONCE across all Q chunks -> 8x faster TTFT!)
        m_all = torch.full((Hk, G, q_len), float("-inf"), device=device, dtype=torch.float32)
        l_all = torch.zeros((Hk, G, q_len), device=device, dtype=torch.float32)
        acc_all = torch.zeros((Hk, G, q_len, D), device=device, dtype=torch.float32)
        if sink_base is not None:
            m_all = sink_base.expand(Hk, G, q_len).clone()
            l_all = torch.ones((Hk, G, q_len), device=device, dtype=torch.float32)

        q_pos_all = torch.arange(kv_len - q_len, kv_len, device=device)

        for ks in range(kv_start_global, kv_len, kv_chunk):
            ke = min(ks + kv_chunk, kv_len)
            if k_source is not None:
                kc = k_source[ks:ke].to(work_dtype)
                vc = v_source[ks:ke].to(work_dtype)
            else:
                b0 = ks // block_size
                b1 = (ke + block_size - 1) // block_size
                blks = block_table_row[b0:b1].long()
                raw = kv_cache[blks].reshape((b1 - b0) * block_size, Hk, kv_cache.shape[3])
                off0 = ks - b0 * block_size
                raw = raw[off0 : off0 + (ke - ks)]
                kc, vc = manifold_dequant_slots(raw, D, R, self.preset, out_dtype=work_dtype)

            kc_t = kc.transpose(0, 1).contiguous()
            kc_t_f32 = kc_t.float().transpose(1, 2).contiguous()
            vc_t = vc.transpose(0, 1).contiguous()
            k_pos = torch.arange(ks, ke, device=device)

            for qs in range(0, q_len, q_chunk):
                qe = min(qs + q_chunk, q_len)
                if kv_len - q_len + qe - 1 < ks:
                    continue
                if sw > 0 and (ke - 1) < (kv_len - q_len + qs - sw + 1):
                    continue
                qc = q_grouped[:, :, qs:qe, :]
                qc_len = qe - qs
                q_pos = q_pos_all[qs:qe]

                logits = (
                    torch.bmm(qc.float().reshape(Hk, G * qc_len, D), kc_t_f32)
                    .view(Hk, G, qc_len, ke - ks)
                    * self.scale
                )
                # Fast path: skip mask when entire KV tile is strictly before entire Q tile (no SWA)
                if sw <= 0 and (ke - 1) <= (kv_len - q_len + qs):
                    pass
                else:
                    mask = k_pos[None, :] <= q_pos[:, None]
                    if sw > 0:
                        mask = mask & (k_pos[None, :] >= (q_pos[:, None] - sw + 1))
                    logits = logits.masked_fill(~mask.view(1, 1, qc_len, ke - ks), float("-inf"))

                m_i = m_all[:, :, qs:qe]
                tile_max = logits.amax(dim=-1)
                m_new = torch.maximum(m_i, tile_max)
                alpha = torch.where(
                    torch.isfinite(m_new), torch.exp(m_i - m_new), torch.zeros_like(m_i)
                )
                p = torch.where(
                    torch.isfinite(m_new).unsqueeze(-1),
                    torch.exp(logits - m_new.unsqueeze(-1)),
                    torch.zeros_like(logits),
                )
                l_all[:, :, qs:qe] = l_all[:, :, qs:qe] * alpha + p.sum(dim=-1)
                pv = torch.bmm(p.to(work_dtype).reshape(Hk, G * qc_len, ke - ks), vc_t).float().view(Hk, G, qc_len, D)
                acc_all[:, :, qs:qe, :] = acc_all[:, :, qs:qe, :] * alpha.unsqueeze(-1) + pv
                m_all[:, :, qs:qe] = m_new

        out = acc_all / l_all.clamp(min=1e-12).unsqueeze(-1)
        return out.reshape(Hq, q_len, D).transpose(0, 1)  # (q_len, Hq, D)

    def _prefill_attention(
        self,
        query: torch.Tensor,  # (N, Hq, D)
        key: torch.Tensor,  # (N, Hk, D)
        value: torch.Tensor,  # (N, Hk, D)
        kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size)
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: Any = None,
    ) -> torch.Tensor:
        N, Hq, D = query.shape
        Hk = key.shape[1]
        R = PiT if PiT is not None else Pi

        qsl = (
            attn_metadata.query_start_loc_cpu.tolist()
            if attn_metadata.query_start_loc_cpu is not None
            else attn_metadata.query_start_loc.tolist()
        )
        seq_lens_list = (
            attn_metadata.seq_lens_cpu.tolist()
            if attn_metadata.seq_lens_cpu is not None
            else attn_metadata.seq_lens.tolist()
        )
        num_reqs = len(qsl) - 1
        all_first_chunk = all(
            seq_lens_list[r] == (qsl[r + 1] - qsl[r]) for r in range(num_reqs)
        )

        # Fast path: ONLY when every request in the prefill batch is a first-chunk
        # prefill (no cached prefix / continuation requests mixed in).
        if (
            _HAS_FLASH_ATTN
            and self.fa_version is not None
            and self.sinks is None
            and (self.sliding_window is None or self.sliding_window <= 0)
            and all_first_chunk
            and D <= 256
        ):
            return self._flash_attn_varlen(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=attn_metadata.query_start_loc,
                cu_seqlens_k=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                max_seqlen_k=attn_metadata.max_query_len,
            )

        output = torch.zeros(N, Hq, D, device=query.device, dtype=query.dtype)
        sw = self.sliding_window
        on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
        can_triton = (
            _HAVE_MANIFOLD_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
            and self.preset.k_bits == self.preset.v_bits
            and (kv_cache.shape[1] % 16 == 0)
        )
        has_fa_varlen = (
            self.fa_version is not None
            and is_flash_attn_varlen_func_available()
            and flash_attn_varlen_func is not None
        )

        for r in range(num_reqs):
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len == 0:
                continue
            kv_len = seq_lens_list[r]

            if self.sinks is None and (sw is None or sw <= 0) and q_len == kv_len:
                logger.info_once(
                    "ManifoldKV using per-request PyTorch SDPA for first-chunk rows (fa_version=%s).",
                    self.fa_version,
                )
                qr = query[s:e].transpose(0, 1).unsqueeze(0)  # (1, Hq, q_len, D)
                kr = key[s:e].transpose(0, 1).unsqueeze(0)    # (1, Hk, kv_len, D)
                vr = value[s:e].transpose(0, 1).unsqueeze(0)
                out_r = (
                    F.scaled_dot_product_attention(
                        qr,
                        kr,
                        vr,
                        is_causal=True,
                        scale=self.scale,
                        enable_gqa=(Hk < Hq),
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                    .to(query.dtype)
                )
            elif can_triton and q_len <= 16 and q_len < kv_len:
                # Single-pass Xe2/CUDA Split-K speculative-verify kernel (MTP / DSpark / DFlash)
                out_r = manifold_paged_verify_attention(
                    query=query[s:e],
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=self.preset,
                    scale=self.scale,
                    sliding_window=sw,
                    sinks=self.sinks,
                    seq_len_tensor=attn_metadata.seq_lens[r : r + 1],
                )
            elif (
                can_triton
                and has_fa_varlen
                and self.sinks is None
                and (sw is None or sw <= 0)
                and q_len < kv_len
            ):
                # Fast single-launch Triton unpack -> reusable 1-layer BF16 scratch -> native Xe2/CUDA FA varlen
                # Runs directly in Hadamard space (zero R^T matmul on kv_len; single out @ R.T at end!)
                k_rot, v_rot = _get_scratch_kv(query.device, kv_len, Hk, D)
                manifold_unpack_paged_to_bf16(
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    kv_len=kv_len,
                    head_dim=D,
                    preset=self.preset,
                    k_out=k_rot,
                    v_out=v_rot,
                )
                R_f32 = R.to(device=query.device, dtype=torch.float32)
                q_rot = torch.matmul(query[s:e].float(), R_f32).to(torch.bfloat16)
                cu_q = attn_metadata.query_start_loc[r : r + 2] - attn_metadata.query_start_loc[r]
                zero_1 = (
                    layer._mkv_zero_i32
                    if layer is not None and hasattr(layer, "_mkv_zero_i32")
                    else torch.zeros(1, device=query.device, dtype=torch.int32)
                )
                cu_k = torch.cat([zero_1, attn_metadata.seq_lens[r : r + 1]])
                out_rot = flash_attn_varlen_func(
                    q_rot,
                    k_rot,
                    v_rot,
                    max_seqlen_q=q_len,
                    cu_seqlens_q=cu_q,
                    max_seqlen_k=kv_len,
                    cu_seqlens_k=cu_k,
                    softmax_scale=self.scale,
                    causal=True,
                    fa_version=self.fa_version,
                )
                out_r = torch.matmul(out_rot.float(), R_f32.T.contiguous()).to(query.dtype)
            else:
                logger.warning_once(
                    "ManifoldKV prefill using streaming tiled fallback (has_fa=%s, sinks=%s, sw=%s).",
                    has_fa_varlen, self.sinks is not None, sw,
                )
                out_r = self._streaming_tiled_attention(
                    qr=query[s:e].float(),
                    kv_len=kv_len,
                    q_len=q_len,
                    k_source=(key[s:e] if q_len == kv_len else None),
                    v_source=(value[s:e] if q_len == kv_len else None),
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    R=R,
                ).to(query.dtype)
            output[s:e] = out_r

        return output
