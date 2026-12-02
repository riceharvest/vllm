# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 mixture-of-experts layer for Intel XPU (NVFP4 or MXFP8 routed experts)."""

from collections.abc import Callable, Sequence
import os
from typing import Literal

import torch
from torch import nn

import vllm.envs as envs
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs

from .ops.moe import (
    combine,
    grouped_gemm_mxfp8,
    grouped_gemm_nvfp4,
    select_experts,
    sort_tokens_by_expert,
    swiglu,
)

try:
    from . import _inkling2_xe2 as _xe2
except ImportError:
    _xe2 = None

try:
    from . import _inkling2_cutlass_xe2 as _cutlass
except ImportError:
    _cutlass = None

_XE2_DECODE_MAX_TOKENS = 16

QuantFormat = Literal["nvfp4", "mxfp8"]


class Inkling2Gate(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        assert config.use_gate_bias
        num_experts, hidden = config.n_routed_experts, config.hidden_size
        self.topk = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        for param in (self.weight, self.bias):
            set_weight_attrs(param, {"weight_loader": default_weight_loader})


class Inkling2Experts(nn.Module):
    supports_lora = False

    def __init__(self, config, quant_format: QuantFormat) -> None:
        super().__init__()
        self.ep_rank = get_tensor_model_parallel_rank()
        self.ep_size = get_tensor_model_parallel_world_size()
        assert config.n_routed_experts % self.ep_size == 0
        self.num_experts = config.n_routed_experts // self.ep_size
        self.topk = config.num_experts_per_tok
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        self.nvfp4 = quant_format == "nvfp4"
        hidden, inter = config.hidden_size, config.intermediate_size
        self.hidden_size, self.intermediate_size = hidden, inter

        pack, group = (2, 16) if self.nvfp4 else (1, 32)
        weight_dtype = torch.uint8 if self.nvfp4 else torch.float8_e4m3fn
        scale_dtype = torch.float8_e4m3fn if self.nvfp4 else torch.uint8
        self.shapes = ((2 * inter, hidden), (hidden, inter))
        for name, (n, k) in zip(("w13", "w2"), self.shapes):
            self._register(f"{name}_weight", (n, k // pack), weight_dtype)
            self._register(f"{name}_weight_scale", (n, k // group), scale_dtype)
            if self.nvfp4:
                self._register(f"{name}_weight_amax", (), torch.float32)
                self._register(
                    f"{name}_weight_outer_scale_denominator",
                    (1,),
                    torch.float32,
                    per_expert=False,
                )

        start = self.ep_rank * self.num_experts
        self.expert_lo = start
        self.expert_hi = start + self.num_experts
        self.register_buffer(
            "expert_bounds",
            torch.tensor([start, start + self.num_experts], dtype=torch.int32),
            persistent=False,
        )
        if self.nvfp4:
            self.register_buffer(
                "w13_outer_scale",
                torch.ones(self.num_experts, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "w2_outer_scale",
                torch.ones(self.num_experts, dtype=torch.float32),
                persistent=False,
            )

    def _register(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        per_expert: bool = True,
    ) -> None:
        if per_expert:
            shape = (self.num_experts, *shape)
        param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        loader = self._load_expert_shard if per_expert else self._load_full
        set_weight_attrs(param, {"weight_loader": loader})
        self.register_parameter(name, param)

    def _load_expert_shard(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        start = self.ep_rank * self.num_experts
        self._load_full(param, loaded[start : start + self.num_experts])

    @staticmethod
    def _load_full(param: nn.Parameter, loaded: torch.Tensor) -> None:
        assert loaded.shape == param.shape and loaded.dtype == param.dtype, (
            f"{loaded.shape} {loaded.dtype} != {param.shape} {param.dtype}"
        )
        param.data.copy_(loaded)

    def process_weights_after_loading(self) -> None:
        if self.nvfp4:
            self.w13_outer_scale.copy_(
                self.w13_weight_amax / self.w13_weight_outer_scale_denominator
            )
            self.w2_outer_scale.copy_(
                self.w2_weight_amax / self.w2_weight_outer_scale_denominator
            )

    def forward(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        reduce: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        perm, offsets, src2dst, sorted_gammas = sort_tokens_by_expert(
            ids, weights, self.num_experts
        )
        num_rows = perm.numel()
        use_cutlass = (
            _cutlass is not None
            and x.dtype == torch.bfloat16
            and x.shape[1] % 32 == 0
            and self.intermediate_size % 32 == 0
        )
        if use_cutlass:
            rows_per_expert = (offsets[1:] - offsets[:-1]).to(torch.int32).contiguous()
            x_sorted = x.index_select(0, (perm // self.topk).to(torch.int64)).contiguous()
            if self.nvfp4:
                gate_up = _cutlass.nvfp4_grouped_gemm(
                    x_sorted,
                    self.w13_weight,
                    self.w13_weight_scale,
                    self.w13_outer_scale,
                    rows_per_expert,
                )
                del x_sorted
                activated = swiglu(gate_up, sorted_gammas, self.gate_cap, self.up_cap)
                del gate_up
                down = _cutlass.nvfp4_grouped_gemm(
                    activated,
                    self.w2_weight,
                    self.w2_weight_scale,
                    self.w2_outer_scale,
                    rows_per_expert,
                )
            else:
                gate_up = _cutlass.mxfp8_grouped_gemm(
                    x_sorted,
                    self.w13_weight,
                    self.w13_weight_scale,
                    rows_per_expert,
                )
                del x_sorted
                activated = swiglu(gate_up, sorted_gammas, self.gate_cap, self.up_cap)
                del gate_up
                down = _cutlass.mxfp8_grouped_gemm(
                    activated,
                    self.w2_weight,
                    self.w2_weight_scale,
                    rows_per_expert,
                )
        elif self.nvfp4:
            gate_up = grouped_gemm_nvfp4(
                x,
                self.w13_weight,
                self.w13_weight_scale,
                self.w13_outer_scale,
                perm,
                offsets,
                num_rows,
                self.topk,
                gather=True,
            )
            activated = swiglu(gate_up, sorted_gammas, self.gate_cap, self.up_cap)
            del gate_up
            down = grouped_gemm_nvfp4(
                activated,
                self.w2_weight,
                self.w2_weight_scale,
                self.w2_outer_scale,
                perm,
                offsets,
                num_rows,
                self.topk,
                gather=False,
            )
        else:
            gate_up = grouped_gemm_mxfp8(
                x,
                self.w13_weight,
                self.w13_weight_scale,
                perm,
                offsets,
                num_rows,
                self.topk,
                gather=True,
            )
            activated = swiglu(gate_up, sorted_gammas, self.gate_cap, self.up_cap)
            del gate_up
            down = grouped_gemm_mxfp8(
                activated,
                self.w2_weight,
                self.w2_weight_scale,
                perm,
                offsets,
                num_rows,
                self.topk,
                gather=False,
            )
        if not reduce:
            return down, src2dst
        out = combine(down, src2dst, self.topk, x.dtype)
        return out if self.ep_size == 1 else tensor_model_parallel_all_reduce(out)


class Inkling2RoutingCapture(nn.Module):
    def __init__(self, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.capture_fn: Callable[[torch.Tensor], None] | None = None


class Inkling2MoE(nn.Module):
    def __init__(
        self, config, quant_format: QuantFormat, visit_ids: Sequence[int] = (0,)
    ) -> None:
        super().__init__()
        assert config.n_shared_experts == 0
        self.gate = Inkling2Gate(config)
        self.experts = Inkling2Experts(config, quant_format)
        env_topk = int(os.environ.get("VLLM_INKLING2_MOE_TOPK", "0"))
        self.eff_topk = (
            max(1, min(self.gate.topk, env_topk))
            if env_topk > 0
            else self.gate.topk
        )
        self.routing_captures = nn.ModuleList(
            Inkling2RoutingCapture(visit) for visit in visit_ids
        )
        self.register_buffer(
            "all_experts",
            torch.tensor([0, config.n_routed_experts], dtype=torch.int32),
            persistent=False,
        )

    def routed_expert_ids(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate
        ids, _ = select_experts(
            x, gate.weight, gate.bias, gate.topk, gate.route_scale, self.all_experts
        )
        return ids

    def forward(
        self,
        x: torch.Tensor,
        reduce: bool = True,
        pass_idx: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        capture_fn = self.routing_captures[pass_idx].capture_fn
        if capture_fn is not None:
            capture_fn(self.routed_expert_ids(x.contiguous()))
        x = x.contiguous()
        gate, experts = self.gate, self.experts
        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
        if (
            _xe2 is not None
            and reduce
            and x.shape[0] <= _XE2_DECODE_MAX_TOKENS
            and gate.topk == 8
        ):
            ids, weights = _xe2.fused_route(
                x,
                gate.weight,
                gate.bias,
                gate.topk,
                gate.route_scale,
                experts.expert_lo,
                experts.expert_hi,
                is_padding,
            )
            if self.eff_topk < gate.topk:
                w2d = weights.view(x.shape[0], gate.topk)
                top_w, top_idx = torch.topk(w2d, self.eff_topk, dim=-1)
                renorm = w2d.sum(dim=-1, keepdim=True) / top_w.sum(
                    dim=-1, keepdim=True
                ).clamp(min=1e-6)
                ids = ids.gather(1, top_idx).contiguous()
                weights = (top_w * renorm).reshape(-1).contiguous()
            if experts.nvfp4:
                if x.shape[0] == 1:
                    act = _xe2.nvfp4_w13_swiglu(
                        x,
                        ids,
                        weights,
                        experts.w13_weight,
                        experts.w13_weight_scale,
                        experts.w13_outer_scale,
                        experts.gate_cap,
                        experts.up_cap,
                    )
                    out = _xe2.nvfp4_w2_combine(
                        act,
                        ids,
                        experts.w2_weight,
                        experts.w2_weight_scale,
                        experts.w2_outer_scale,
                    )
                elif _cutlass is not None:
                    out = _cutlass.nvfp4_moe_decode(
                        x,
                        ids,
                        weights,
                        experts.w13_weight,
                        experts.w13_weight_scale,
                        experts.w13_outer_scale,
                        experts.w2_weight,
                        experts.w2_weight_scale,
                        experts.w2_outer_scale,
                        experts.gate_cap,
                        experts.up_cap,
                    )
                else:
                    out = _xe2.nvfp4_moe_grouped(
                        x,
                        ids,
                        weights,
                        experts.w13_weight,
                        experts.w13_weight_scale,
                        experts.w13_outer_scale,
                        experts.w2_weight,
                        experts.w2_weight_scale,
                        experts.w2_outer_scale,
                        experts.gate_cap,
                        experts.up_cap,
                    )
            else:
                if x.shape[0] == 1:
                    act = _xe2.mxfp8_w13_swiglu(
                        x,
                        ids,
                        weights,
                        experts.w13_weight,
                        experts.w13_weight_scale,
                        experts.gate_cap,
                        experts.up_cap,
                    )
                    out = _xe2.mxfp8_w2_combine(
                        act,
                        ids,
                        experts.w2_weight,
                        experts.w2_weight_scale,
                    )
                elif _cutlass is not None:
                    out = _cutlass.mxfp8_moe_decode(
                        x,
                        ids,
                        weights,
                        experts.w13_weight,
                        experts.w13_weight_scale,
                        experts.w2_weight,
                        experts.w2_weight_scale,
                        experts.gate_cap,
                        experts.up_cap,
                    )
                else:
                    out = _xe2.mxfp8_moe_grouped(
                        x,
                        ids,
                        weights,
                        experts.w13_weight,
                        experts.w13_weight_scale,
                        experts.w2_weight,
                        experts.w2_weight_scale,
                        experts.gate_cap,
                        experts.up_cap,
                    )
            return (
                out
                if experts.ep_size == 1
                else tensor_model_parallel_all_reduce(out)
            )
        ids, weights = select_experts(
            x,
            gate.weight,
            gate.bias,
            gate.topk,
            gate.route_scale,
            experts.expert_bounds,
            is_padding,
        )
        if self.eff_topk < gate.topk:
            w2d = weights.view(x.shape[0], gate.topk)
            top_w, top_idx = torch.topk(w2d, self.eff_topk, dim=-1)
            renorm = w2d.sum(dim=-1, keepdim=True) / top_w.sum(
                dim=-1, keepdim=True
            ).clamp(min=1e-6)
            ids = ids.gather(1, top_idx).contiguous()
            weights = (top_w * renorm).reshape(-1).contiguous()
        prev_topk = experts.topk
        experts.topk = self.eff_topk
        try:
            return experts(x, ids, weights, reduce=reduce)
        finally:
            experts.topk = prev_topk
