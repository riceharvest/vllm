# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV packed paged slot format, Lloyd-Max codebooks, and bit-packing.

Per-head per-position slot layout in ``kv_cache`` of shape
``(num_blocks, block_size, num_kv_heads, slot_size)`` (``uint8``):

    [ k_codes (D * k_bits // 8 B)
    | k_mu    (sc_bytes B)
    | k_sc    (sc_bytes B)
    | v_codes (D * v_bits // 8 B)
    | v_mu    (sc_bytes B)
    | v_sc    (sc_bytes B)
    | pad     (0..3 B to 4-byte alignment) ]

where ``sc_bytes = 2`` for FP16 per-token scales (used in 5-bit sub-FP8 modes)
and ``sc_bytes = 1`` for FP8 E4M3FN scales (used in 2/3/4-bit modes).

Bit-packing is LSB-first planar (zero wasted bits for 2, 3, 4, and 5 bits):
  - 2-bit: 4 codes -> 1 byte
  - 3-bit: 8 codes -> 3 bytes
  - 4-bit: 2 codes -> 1 byte
  - 5-bit: 8 codes -> 5 bytes
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

F8 = torch.float8_e4m3fn
F8_MAX = 448.0

# Exact optimal Gaussian Lloyd-Max distortion delta_b = E[(Z - Q_b(Z))^2]
# Used for unbiased value scaling: s_unbiased = s_OLS / (1 - delta_b)
LM_DELTA: dict[int, float] = {
    1: 0.36338023,
    2: 0.11748021,
    3: 0.03454184,
    4: 0.00949744,
    5: 0.00250467,
}

_LM_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


@dataclass(frozen=True)
class ManifoldPreset:
    name: str
    k_bits: int
    v_bits: int
    fp16_scales: bool = False
    v_unbiased: bool = True

    @property
    def scale_bytes(self) -> int:
        return 2 if self.fp16_scales else 1

    @property
    def scale_dtype(self) -> torch.dtype:
        return torch.float16 if self.fp16_scales else F8


MANIFOLD_PRESETS: dict[str, ManifoldPreset] = {
    "manifold_2b2b": ManifoldPreset("manifold_2b2b", k_bits=2, v_bits=2, fp16_scales=False),
    "manifold_3b2b": ManifoldPreset("manifold_3b2b", k_bits=3, v_bits=2, fp16_scales=False),
    "manifold_4b4b": ManifoldPreset("manifold_4b4b", k_bits=4, v_bits=4, fp16_scales=False),
    "manifold_5b4b_fp16": ManifoldPreset("manifold_5b4b_fp16", k_bits=5, v_bits=4, fp16_scales=True),
    "manifold_5b5b_fp16": ManifoldPreset("manifold_5b5b_fp16", k_bits=5, v_bits=5, fp16_scales=True),
}


def get_manifold_preset(kv_cache_dtype: str) -> ManifoldPreset:
    key = kv_cache_dtype.lower()
    if key not in MANIFOLD_PRESETS:
        raise ValueError(
            f"Unknown ManifoldKV dtype {kv_cache_dtype!r}. "
            f"Valid presets: {list(MANIFOLD_PRESETS)}"
        )
    return MANIFOLD_PRESETS[key]


def slot_offsets(head_dim: int, preset: ManifoldPreset) -> dict[str, tuple[int, int]]:
    """Return ``(start_byte, end_byte)`` offsets within one per-head slot."""
    if head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    k_cb = (head_dim * preset.k_bits) // 8
    v_cb = (head_dim * preset.v_bits) // 8
    sb = preset.scale_bytes
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", k_cb),
        ("k_mu", sb),
        ("k_sc", sb),
        ("v_codes", v_cb),
        ("v_mu", sb),
        ("v_sc", sb),
    ):
        out[name] = (o, o + sz)
        o += sz
    return out


def slot_size(head_dim: int, preset: ManifoldPreset | str) -> int:
    """Total 4-byte-aligned byte size of one (token, kv_head) slot."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    offs = slot_offsets(head_dim, preset)
    raw = offs["v_sc"][1]
    return ((raw + 3) // 4) * 4


def mla_slot_size(
    kv_lora_rank: int = 512,
    k_pe_dim: int = 64,
    bits: int = 5,
    fp16_scales: bool = True,
) -> int:
    """Byte size of one MLA latent slot: packed c_kv + (mu, sc) + BF16 k_pe."""
    c_cb = (kv_lora_rank * bits) // 8
    sb = 2 if fp16_scales else 1
    raw = c_cb + 2 * sb + k_pe_dim * 2
    return ((raw + 3) // 4) * 4


def get_lloyd_max_codebook(
    bits: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(centroids[2^b], thresholds[2^b - 1])`` for N(0, 1) Lloyd-Max."""
    dev = torch.device(device)
    key = (bits, str(dev))
    if key in _LM_CACHE:
        return _LM_CACHE[key]
    K = 1 << bits
    # Dense Gaussian quadrature grid (exact to <1e-6 for b <= 5)
    grid = torch.linspace(-5.5, 5.5, 40001, dtype=torch.float64)
    pdf = torch.exp(-0.5 * grid * grid)
    cdf = torch.cumsum(pdf, dim=0)
    cdf = cdf / cdf[-1]
    q = (torch.arange(K, dtype=torch.float64) + 0.5) / K
    idx = torch.searchsorted(cdf, q).clamp(0, len(grid) - 1)
    c = grid[idx].clone()
    for _ in range(80):
        t = 0.5 * (c[:-1] + c[1:])
        b_idx = torch.searchsorted(grid, t)
        bounds = torch.cat([torch.tensor([0]), b_idx, torch.tensor([len(grid)])])
        c_new = c.clone()
        for k in range(K):
            s, e = int(bounds[k].item()), int(bounds[k + 1].item())
            if e > s:
                w = pdf[s:e]
                c_new[k] = (w * grid[s:e]).sum() / w.sum()
        if torch.max(torch.abs(c_new - c)).item() < 1e-10:
            c = c_new
            break
        c = c_new
    t = 0.5 * (c[:-1] + c[1:])
    res = (c.to(device=dev, dtype=torch.float32), t.to(device=dev, dtype=torch.float32))
    _LM_CACHE[key] = res
    return res


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes ``[..., D]`` (``D % 8 == 0``) into ``[..., D * bits // 8]`` uint8."""
    c = codes.to(torch.uint8)
    *lead, D = c.shape
    if bits == 2:
        g = c.reshape(*lead, D // 4, 4)
        return (g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)).contiguous()
    if bits == 4:
        g = c.reshape(*lead, D // 2, 2)
        return (g[..., 0] | (g[..., 1] << 4)).contiguous()
    if bits == 3:
        g = c.reshape(*lead, D // 8, 8).to(torch.int32)
        w = (
            g[..., 0]
            | (g[..., 1] << 3)
            | (g[..., 2] << 6)
            | (g[..., 3] << 9)
            | (g[..., 4] << 12)
            | (g[..., 5] << 15)
            | (g[..., 6] << 18)
            | (g[..., 7] << 21)
        )
        b0 = (w & 0xFF).to(torch.uint8)
        b1 = ((w >> 8) & 0xFF).to(torch.uint8)
        b2 = ((w >> 16) & 0xFF).to(torch.uint8)
        return torch.stack([b0, b1, b2], dim=-1).reshape(*lead, (D * 3) // 8).contiguous()
    if bits == 5:
        g = c.reshape(*lead, D // 8, 8).to(torch.int64)
        w = (
            g[..., 0]
            | (g[..., 1] << 5)
            | (g[..., 2] << 10)
            | (g[..., 3] << 15)
            | (g[..., 4] << 20)
            | (g[..., 5] << 25)
            | (g[..., 6] << 30)
            | (g[..., 7] << 35)
        )
        bs = [((w >> (8 * i)) & 0xFF).to(torch.uint8) for i in range(5)]
        return torch.stack(bs, dim=-1).reshape(*lead, (D * 5) // 8).contiguous()
    raise ValueError(f"Unsupported bit-width {bits}; expected one of 2, 3, 4, 5")


def unpack_bits(packed: torch.Tensor, bits: int, D: int) -> torch.Tensor:
    """Unpack ``[..., D * bits // 8]`` uint8 back to ``[..., D]`` long codes."""
    p = packed.to(torch.uint8)
    *lead, _ = p.shape
    if bits == 2:
        c0 = p & 0x03
        c1 = (p >> 2) & 0x03
        c2 = (p >> 4) & 0x03
        c3 = (p >> 6) & 0x03
        return torch.stack([c0, c1, c2, c3], dim=-1).reshape(*lead, D).to(torch.long)
    if bits == 4:
        c0 = p & 0x0F
        c1 = (p >> 4) & 0x0F
        return torch.stack([c0, c1], dim=-1).reshape(*lead, D).to(torch.long)
    if bits == 3:
        g = p.reshape(*lead, D // 8, 3).to(torch.int32)
        w = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
        cs = [(w >> (3 * i)) & 0x07 for i in range(8)]
        return torch.stack(cs, dim=-1).reshape(*lead, D).to(torch.long)
    if bits == 5:
        g = p.reshape(*lead, D // 8, 5).to(torch.int64)
        w = (
            g[..., 0]
            | (g[..., 1] << 8)
            | (g[..., 2] << 16)
            | (g[..., 3] << 24)
            | (g[..., 4] << 32)
        )
        cs = [(w >> (5 * i)) & 0x1F for i in range(8)]
        return torch.stack(cs, dim=-1).reshape(*lead, D).to(torch.long)
    raise ValueError(f"Unsupported bit-width {bits}; expected one of 2, 3, 4, 5")
