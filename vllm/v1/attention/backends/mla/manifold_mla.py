# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV MLA attention backend for DeepSeek-V2/V3 & Hy4-flash architectures.

Compresses the 512-dim MLA latent ``c_kv`` via Hadamard H_512 + Lloyd-Max
(2-bit FP8-scale: 4.43x; 5-bit FP16-scale: 2.54x) while keeping the 64-dim
rotary ``k_pe`` in exact BF16.
"""
from __future__ import annotations

import math
from typing import ClassVar

import torch
import torch.nn.functional as F

from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonBackend,
    MLACommonImpl,
    MLACommonMetadata,
)
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.ops.manifold.format import (
    get_manifold_preset,
    mla_slot_size,
)
from vllm.v1.attention.ops.manifold.triton_store import (
    manifold_mla_dequant,
    manifold_mla_store,
)

logger = init_logger(__name__)

_MLA_MANIFOLD_DTYPES: list[CacheDType] = [
    "manifold_2b2b",
    "manifold_5b5b_fp16",
]


def _build_hadamard_512(device: torch.device | str) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < 512:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(512)).to(device)


class ManifoldMLABackend(MLACommonBackend):
    """vLLM v1 MLA backend for ``manifold_*`` KV-cache dtypes (Hy4-flash / DeepSeek)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = _MLA_MANIFOLD_DTYPES

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [576]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [16, 32, 64]

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "manifold_5b5b_fp16",
    ) -> tuple[int, ...]:
        preset = get_manifold_preset(cache_dtype_str)
        k_pe_dim = 64
        kv_lora_rank = head_size - k_pe_dim
        ss = mla_slot_size(kv_lora_rank, k_pe_dim, bits=preset.k_bits, fp16_scales=preset.fp16_scales)
        return (num_blocks, block_size, ss)

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_MLA"

    @staticmethod
    def get_impl_cls() -> type["ManifoldMLAImpl"]:
        return ManifoldMLAImpl


class ManifoldMLAImpl(MLACommonImpl[MLACommonMetadata]):
    """Weight-absorbed MLA decode over ManifoldKV-compressed latent ``c_kv`` + BF16 ``k_pe``."""

    can_return_lse_for_decode: bool = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int = 1,
        kv_cache_dtype: str = "manifold_5b5b_fp16",
        kv_lora_rank: int = 512,
        qk_rope_head_dim: int = 64,
        **kwargs,
    ):
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.preset = get_manifold_preset(kv_cache_dtype)
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self._H_cache: dict[str, torch.Tensor] = {}

    def _get_H(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        if key not in self._H_cache:
            self._H_cache[key] = _build_hadamard_512(device)
        return self._H_cache[key]

    def store_latent(
        self,
        c_kv: torch.Tensor,  # (N, kv_lora_rank)
        k_pe: torch.Tensor,  # (N, qk_rope_head_dim)
        mla_cache: torch.Tensor,  # (num_blocks, block_size, slot_size) uint8
        slot_mapping: torch.Tensor,  # (N,)
    ) -> None:
        manifold_mla_store(
            c_kv=c_kv,
            k_pe=k_pe,
            mla_cache=mla_cache,
            slot_mapping=slot_mapping,
            H_mat=self._get_H(c_kv.device),
            bits=self.preset.k_bits,
            fp16_scales=self.preset.fp16_scales,
        )

    def decode_mla(
        self,
        q_nope: torch.Tensor,  # (B, Hq, kv_lora_rank) absorbed query
        q_pe: torch.Tensor,  # (B, Hq, qk_rope_head_dim)
        mla_cache: torch.Tensor,  # (num_blocks, block_size, slot_size) uint8
        block_table: torch.Tensor,  # (B, max_num_blocks)
        seq_lens: torch.Tensor,  # (B,)
    ) -> torch.Tensor:
        """Absorbed MLA decode returning latent-space output ``(B, Hq, kv_lora_rank)``."""
        B, Hq, D_lat = q_nope.shape
        block_size = mla_cache.shape[1]
        H = self._get_H(q_nope.device)
        out = torch.zeros((B, Hq, D_lat), device=q_nope.device, dtype=q_nope.dtype)
        for b in range(B):
            L = int(seq_lens[b].item())
            if L == 0:
                continue
            n_blk = (L + block_size - 1) // block_size
            blks = block_table[b, :n_blk].long()
            raw = mla_cache[blks].reshape(n_blk * block_size, mla_cache.shape[-1])[:L]
            c_kv, k_pe = manifold_mla_dequant(
                raw,
                H,
                kv_lora_rank=self.kv_lora_rank,
                k_pe_dim=self.qk_rope_head_dim,
                bits=self.preset.k_bits,
                fp16_scales=self.preset.fp16_scales,
                out_dtype=torch.float32,
            )
            # Absorbed MQA logits: q_nope @ c_kv^T + q_pe @ k_pe^T
            logits = (
                torch.matmul(q_nope[b].float(), c_kv.T)
                + torch.matmul(q_pe[b].float(), k_pe.T)
            ) * self.scale  # (Hq, L)
            probs = F.softmax(logits, dim=-1)
            out[b] = torch.matmul(probs, c_kv).to(q_nope.dtype)
        return out

    def _forward_decode(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert attn_metadata.decode is not None
        out = self.decode_mla(
            q_nope=q_nope,
            q_pe=q_pe,
            mla_cache=kv_c_and_k_pe_cache,
            block_table=attn_metadata.decode.block_table,
            seq_lens=attn_metadata.decode.seq_lens,
        )
        return out, None

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        layer: object,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            q_nope, q_pe = q
        else:
            q_nope = q[..., : self.kv_lora_rank]
            q_pe = q[..., self.kv_lora_rank :]
        return self._forward_decode(q_nope, q_pe, kv_c_and_k_pe_cache, attn_metadata)
