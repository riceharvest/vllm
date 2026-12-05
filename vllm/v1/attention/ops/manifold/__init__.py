# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV paged KV-cache format, store, dequant, and fused Triton decode ops."""

from vllm.v1.attention.ops.manifold.format import (
    LM_DELTA,
    MANIFOLD_PRESETS,
    ManifoldPreset,
    build_rht_matrix,
    get_lloyd_max_codebook,
    get_manifold_preset,
    pack_bits,
    slot_offsets,
    slot_size,
    unpack_bits,
)
from vllm.v1.attention.ops.manifold.triton_decode import (
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
)
from vllm.v1.attention.ops.manifold.triton_store import (
    manifold_dequant_kv,
    manifold_dequant_slots,
    manifold_store,
)

__all__ = [
    "LM_DELTA",
    "MANIFOLD_PRESETS",
    "ManifoldPreset",
    "build_rht_matrix",
    "get_lloyd_max_codebook",
    "get_manifold_preset",
    "manifold_dequant_kv",
    "manifold_dequant_slots",
    "manifold_paged_decode_attention",
    "manifold_paged_verify_attention",
    "manifold_store",
    "pack_bits",
    "slot_offsets",
    "slot_size",
    "unpack_bits",
]
