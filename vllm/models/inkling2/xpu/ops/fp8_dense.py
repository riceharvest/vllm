# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-the-fly per-channel FP8 E4M3 W8A16 dense linear acceleration for Inkling2 XPU.

Opt-in via ``VLLM_INKLING2_FP8_DENSE=1``. Quantizes BF16 dense weights
(QKV+gate, O_proj, lm_head, and DSpark draft layers) to FP8 E4M3 with
per-output-channel BF16 scales once after loading and dispatches through
``torch.ops._xpu_C.fp8_gemm_w8a16`` (oneDNN W8A16, ~570-587 GB/s on B70).
"""

import os

import torch
import vllm_xpu_kernels._xpu_C  # noqa: F401

_FP8_MAX = 448.0


def fp8_dense_enabled() -> bool:
    return os.environ.get("VLLM_INKLING2_FP8_DENSE", "0").lower() in (
        "1",
        "true",
        "yes",
    )


@torch.no_grad()
def quantize_fp8_w8a16(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D BF16 weight [N, K] -> (w_fp8 [N, K] fp8_e4m3fn, scale [N] bf16)."""
    assert weight.ndim == 2 and weight.dtype == torch.bfloat16
    amax = weight.abs().amax(dim=1).clamp(min=1e-6)
    scale = (amax / _FP8_MAX).to(torch.bfloat16).contiguous()
    w_fp8 = (
        (weight.float() / scale.float().unsqueeze(1))
        .clamp(-_FP8_MAX, _FP8_MAX)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    return w_fp8, scale


def fp8_linear(
    x: torch.Tensor, w_fp8: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Compute x @ (w_fp8 * scale[:, None]).T via oneDNN W8A16 FP8 GEMM."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    out = torch.ops._xpu_C.fp8_gemm_w8a16(x_2d, w_fp8.t(), scale, None)
    if len(orig_shape) != 2:
        out = out.reshape(*orig_shape[:-1], out.shape[-1])
    return out
