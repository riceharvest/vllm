# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV packed paged slot format, exact symmetric Lloyd-Max codebooks, and bit-packing.

Per-head per-position slot layout in ``kv_cache`` of shape
``(num_blocks, block_size, num_kv_heads, slot_size)`` (``uint8``):

    [ k_codes (D * k_bits // 8 B)
    | k_sc    (2 B fp16)
    | v_codes (D * v_bits // 8 B)
    | v_sc    (2 B fp16)
    | pad     (0..3 B to 4-byte alignment) ]

Effective compression vs BF16/FP16 (4*D B/head/tok):
  - ``manifold_2b2b``:       68 B (D=128, 7.53x) / 132 B (D=256, 7.76x)
  - ``manifold_4b4b``:      132 B (D=128, 3.88x) / 260 B (D=256, 3.94x)
  - ``manifold_5b5b_fp16``: 164 B (D=128, 3.12x) / 324 B (D=256, 3.16x)

Bit-packing is LSB-first planar (zero wasted bits):
  - 2-bit: 4 codes -> 1 byte
  - 4-bit: 2 codes -> 1 byte
  - 5-bit: 8 codes -> 5 bytes
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

# Exact optimal N(0, 1) Lloyd-Max distortion delta_b = E[(Z - Q_b(Z))^2]
# Used for ManifoldKV-v2 Bussgang unbiased K and V scaling: s_unbiased = s_OLS / (1 - delta_b)
LM_DELTA: dict[int, float] = {
    2: 0.11748021,
    4: 0.00949700,
    5: 0.00250467,
}

# Exact symmetric N(0, 1) Lloyd-Max centroids (Max 1960 / Panter-Dite)
_SYMMETRIC_CB_2: tuple[float, ...] = (
    -1.5104176, -0.4527800, 0.4527800, 1.5104176,
)
_SYMMETRIC_CB_4: tuple[float, ...] = (
    -2.7325926, -2.0690169, -1.6180494, -1.2561598,
    -0.9423438, -0.6567580, -0.3880492, -0.1283978,
     0.1283978,  0.3880492,  0.6567580,  0.9423438,
     1.2561598,  1.6180494,  2.0690169,  2.7325926,
)
_SYMMETRIC_CB_5: tuple[float, ...] = (
    -3.0311265, -2.4289942, -2.0356550, -1.7348763,
    -1.4887539, -1.2799169, -1.0984281, -0.9381536,
    -0.7947544, -0.6649221, -0.5460368, -0.4358759,
    -0.3326081, -0.2343940, -0.1394603, -0.0463043,
     0.0463043,  0.1394603,  0.2343940,  0.3326081,
     0.4358759,  0.5460368,  0.6649221,  0.7947544,
     0.9381536,  1.0984281,  1.2799169,  1.4887539,
     1.7348763,  2.0356550,  2.4289942,  3.0311265,
)

_LM_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


@dataclass(frozen=True)
class ManifoldPreset:
    name: str
    k_bits: int
    v_bits: int
    fp16_scales: bool = True
    k_unbiased: bool = True
    v_unbiased: bool = True

    @property
    def scale_bytes(self) -> int:
        return 2

    @property
    def scale_dtype(self) -> torch.dtype:
        return torch.float16


MANIFOLD_PRESETS: dict[str, ManifoldPreset] = {
    "manifold_2b2b": ManifoldPreset("manifold_2b2b", k_bits=2, v_bits=2, fp16_scales=True),
    "manifold_4b4b": ManifoldPreset("manifold_4b4b", k_bits=4, v_bits=4, fp16_scales=True),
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
        ("k_sc", sb),
        ("v_codes", v_cb),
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


def get_lloyd_max_codebook(
    bits: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact symmetric ``(centroids[2^b], thresholds[2^b - 1])`` for N(0, 1)."""
    dev = torch.device(device)
    key = (bits, str(dev))
    if key in _LM_CACHE:
        return _LM_CACHE[key]
    if bits == 2:
        c = torch.tensor(_SYMMETRIC_CB_2, device=dev, dtype=torch.float32)
    elif bits == 4:
        c = torch.tensor(_SYMMETRIC_CB_4, device=dev, dtype=torch.float32)
    elif bits == 5:
        c = torch.tensor(_SYMMETRIC_CB_5, device=dev, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported ManifoldKV bit-width {bits}; expected 2, 4, or 5")
    t = 0.5 * (c[:-1] + c[1:])
    res = (c, t)
    _LM_CACHE[key] = res
    return res


def build_rht_matrix(head_dim: int, device: torch.device | str, seed: int = 1337) -> torch.Tensor:
    """Build orthonormal Randomized Hadamard Transform matrix ``R = diag(xi) @ H_D``.

    Applying ``x @ R`` flips input signs by deterministic Rademacher ``xi in {-1, +1}^D``
    before the orthonormal Sylvester Hadamard transform ``H_D``, preventing DC or periodic
    channel outliers from piling into Walsh coordinate 0.
    Inverse transform is ``y @ R.T``.
    """
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"ManifoldKV requires power-of-two head_dim, got {head_dim}")
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < head_dim:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    H = H * (head_dim ** -0.5)
    g = torch.Generator(device="cpu").manual_seed(seed + head_dim)
    xi = torch.randint(0, 2, (head_dim,), generator=g, dtype=torch.float32) * 2.0 - 1.0
    R = xi.unsqueeze(1) * H
    return R.to(device=torch.device(device), dtype=torch.float32).contiguous()


def get_lloyd_max_5b_pos(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 16 positive magnitudes and 15 positive thresholds for 4+1 bit-sliced 5-bit LM."""
    cb, _ = get_lloyd_max_codebook(5, device)
    cb_pos = cb[16:].contiguous()
    thr_pos = (0.5 * (cb_pos[:-1] + cb_pos[1:])).contiguous()
    return cb_pos, thr_pos


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes ``[..., D]`` (``D % 8 == 0``) into ``[..., D * bits // 8]`` uint8.

    5-bit uses 4+1 sign-magnitude bit-sliced layout (0 extra bytes):
      bytes [0 .. D//2 - 1]         : mag4 (2x 4-bit magnitude indices 0..15 per byte)
      bytes [D//2 .. 5*D//8 - 1]    : sgn1 (8x 1-bit sign flags per byte, 1 = negative)
    """
    c = codes.to(torch.uint8)
    *lead, D = c.shape
    if bits == 2:
        g = c.reshape(*lead, D // 4, 4)
        return (g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)).contiguous()
    if bits == 4:
        g = c.reshape(*lead, D // 2, 2)
        return (g[..., 0] | (g[..., 1] << 4)).contiguous()
    if bits == 5:
        is_neg = c < 16
        mag = torch.where(is_neg, (15 - c), (c - 16)).to(torch.uint8)
        mg = mag.reshape(*lead, D // 2, 2)
        mag4 = (mg[..., 0] | (mg[..., 1] << 4)).contiguous()
        sg = is_neg.to(torch.uint8).reshape(*lead, D // 8, 8)
        sgn1 = (
            sg[..., 0]
            | (sg[..., 1] << 1)
            | (sg[..., 2] << 2)
            | (sg[..., 3] << 3)
            | (sg[..., 4] << 4)
            | (sg[..., 5] << 5)
            | (sg[..., 6] << 6)
            | (sg[..., 7] << 7)
        ).contiguous()
        return torch.cat([mag4, sgn1], dim=-1).contiguous()
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 4, or 5")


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
    if bits == 5:
        half_d = D // 2
        mag4 = p[..., :half_d]
        sgn1 = p[..., half_d : half_d + (D // 8)]
        m0 = mag4 & 0x0F
        m1 = (mag4 >> 4) & 0x0F
        mag = torch.stack([m0, m1], dim=-1).reshape(*lead, D).to(torch.long)
        sbits = [((sgn1 >> i) & 1) for i in range(8)]
        is_neg = torch.stack(sbits, dim=-1).reshape(*lead, D).to(torch.bool)
        return torch.where(is_neg, 15 - mag, 16 + mag)
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 4, or 5")
