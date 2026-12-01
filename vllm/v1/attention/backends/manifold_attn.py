# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV attention backend for vLLM v1.

Supports two fused packed KV-cache dtypes (both with FP16 per-token scales,
exact symmetric Lloyd-Max codebooks, Randomized Hadamard Transform, and
unbiased V rescaling):
  - ``manifold_2b2b``      (7.11x at D=128, 7.53x at D=256)
  - ``manifold_5b5b_fp16`` (3.05x at D=128, 3.12x at D=256)

Works across modern GQA geometries (Qwen3.8-27B / Qwen3.8-Flash-Next D=256,
Qwen3-8B / Llama-3.1-8B D=128, and models with learned sink logits or sliding
window attention) on CUDA (fused paged Triton store & split-K decode),
Intel XPU (Triton XPU), and CPU.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.v1.attention.backends.turboquant_attn import (
    _HAS_FLASH_ATTN,
    TurboQuantAttentionBackend,
    TurboQuantAttentionImpl,
    TurboQuantMetadata,
)
from vllm.v1.attention.ops.manifold.format import (
    MANIFOLD_PRESETS,
    build_rht_matrix,
    get_lloyd_max_codebook,
    get_manifold_preset,
    slot_size,
)
from vllm.v1.attention.ops.manifold.triton_decode import (
    manifold_paged_decode_attention,
)
from vllm.v1.attention.ops.manifold.triton_store import (
    manifold_dequant_kv,
    manifold_store,
)
from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)

_MANIFOLD_DTYPES: list[CacheDType] = [
    "manifold_2b2b",
    "manifold_5b5b_fp16",
]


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

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in MANIFOLD_PRESETS

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (64, 128, 256)

    @classmethod
    def supports_sink(cls) -> bool:
        return True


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

        # Only dequantize from paged KV cache when at least one request has a cached prefix.
        ks_all = None
        vs_all = None
        if not all_first_chunk:
            ks_all, vs_all = manifold_dequant_kv(
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table[:num_reqs],
                seq_lens=attn_metadata.seq_lens[:num_reqs],
                head_dim=D,
                R_mat=R,
                preset=self.preset,
                out_dtype=torch.float32,
            )

        sw = self.sliding_window
        for r in range(num_reqs):
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len == 0:
                continue
            kv_len = seq_lens_list[r]
            qr = query[s:e].float().transpose(0, 1)  # (Hq, q_len, D)
            if q_len == kv_len:
                kr = key[s:e].float().transpose(0, 1)  # (Hk, kv_len, D)
                vr = value[s:e].float().transpose(0, 1)
            else:
                assert ks_all is not None and vs_all is not None
                kr = ks_all[r].transpose(0, 1)
                vr = vs_all[r].transpose(0, 1)
            if Hk < Hq:
                kr = kr.repeat_interleave(self.num_kv_groups, dim=0)
                vr = vr.repeat_interleave(self.num_kv_groups, dim=0)

            if self.sinks is None and (sw is None or sw <= 0) and q_len == kv_len:
                out_r = (
                    F.scaled_dot_product_attention(
                        qr.unsqueeze(0),
                        kr.unsqueeze(0),
                        vr.unsqueeze(0),
                        is_causal=True,
                        scale=self.scale,
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                    .to(query.dtype)
                )
            else:
                # Chunked attention along query length so peak logit memory is O(Hq * q_chunk * kv_len)
                # rather than O(Hq * q_len * kv_len), preventing prefill OOM on long contexts.
                q_chunk = 128 if kv_len > 8192 else 256
                out_chunks = []
                k_pos = torch.arange(kv_len, device=query.device)[None, :]
                sink_base = (
                    self.sinks.to(device=query.device, dtype=torch.float32).view(Hq, 1, 1)
                    if self.sinks is not None
                    else None
                )
                for q_start in range(0, q_len, q_chunk):
                    q_end = min(q_start + q_chunk, q_len)
                    qc = qr[:, q_start:q_end, :]  # (Hq, qc_len, D)
                    qc_len = q_end - q_start
                    logits = torch.bmm(qc, kr.transpose(1, 2)) * self.scale
                    q_pos = torch.arange(
                        kv_len - q_len + q_start,
                        kv_len - q_len + q_end,
                        device=query.device,
                    )[:, None]
                    mask = k_pos <= q_pos
                    if sw is not None and sw > 0:
                        mask = mask & (k_pos >= (q_pos - sw + 1))
                    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
                    if sink_base is not None:
                        sink_col = sink_base.expand(Hq, qc_len, 1)
                        probs = F.softmax(
                            torch.cat([logits, sink_col], dim=-1), dim=-1
                        )[..., :-1]
                    else:
                        probs = F.softmax(logits, dim=-1)
                    out_chunks.append(torch.bmm(probs, vr))
                out_r = torch.cat(out_chunks, dim=1).transpose(0, 1).to(query.dtype)
            output[s:e] = out_r

        return output
