# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hidden-stream short conv + AttnRes mix + RMSNorm for Intel XPU."""

import torch

from .attn_res import attn_res
from .sconv import short_conv

try:
    from .. import _inkling2_xe2 as _xe2
except ImportError:
    _xe2 = None

_XE2_CONV_MIX_MAX_TOKENS = 16


def conv_mix(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    conv_out: torch.Tensor,
    residual: torch.Tensor | None,
    addend: torch.Tensor | None,
    stack: torch.Tensor,
    last: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    if (
        _xe2 is not None
        and conv_out.shape[0] <= _XE2_CONV_MIX_MAX_TOKENS
        and conv_out.shape[1] == 2304
        and conv_weight.shape[1] == 4
        and queries.shape[0] <= 4
        and stack.shape[0] <= 12
        and x.dtype == torch.bfloat16
        and conv_out.dtype == torch.bfloat16
        and stack.dtype == torch.bfloat16
    ):
        return _xe2.conv_mix(
            x,
            conv_weight,
            cache,
            positions,
            block_table,
            seq_idx,
            slot_mapping,
            query_start,
            stream_offset,
            stream_width,
            conv_out,
            residual,
            addend,
            stack,
            last,
            queries,
            norm_weight,
            norm_eps,
            eps,
        )
    short_conv(
        x,
        conv_weight,
        cache,
        positions,
        block_table,
        seq_idx,
        slot_mapping,
        query_start,
        stream_offset,
        stream_width,
        addend,
        residual,
        conv_out,
    )
    return attn_res(
        stack,
        conv_out if last is None else last,
        None if last is None else conv_out,
        queries,
        norm_weight,
        norm_eps,
        True,
        eps,
    )
