// SPDX-License-Identifier: Apache-2.0
// Intel Xe2 (Arc Pro B70 / BMG-G31) high-bandwidth fused decode kernels for Inkling2:
//   1. inkling2_fused_route_xe2         : Multi-WG BF16 gate GEMV + 1-WG top-8 + log-sigmoid
//   2. inkling2_nvfp4_w13_swiglu_xe2    : T=1 direct NVFP4 (gs=16) w13 + interleaved softcapped SwiGLU
//   3. inkling2_nvfp4_w2_combine_xe2    : T=1 direct NVFP4 (gs=16) w2 + FP32 top-k combine
//   4. inkling2_nvfp4_moe_grouped_xe2   : T=2..16 expert-grouped NVFP4 MoE (single weight read per unique expert!)
//   5. inkling2_mxfp8_w13_swiglu_xe2    : T=1 direct MXFP8 (gs=32) w13 + interleaved softcapped SwiGLU
//   6. inkling2_mxfp8_w2_combine_xe2    : T=1 direct MXFP8 (gs=32) w2 + FP32 top-k combine
//   7. inkling2_mxfp8_moe_grouped_xe2   : T=2..16 expert-grouped MXFP8 MoE
//   8. inkling2_bf16_gemv_xe2           : High-bandwidth BF16 small-M GEMV
//   9. inkling2_conv_mix_xe2            : Fused short_conv + attn_res + rms_norm in 1 launch (D=2304)

#define __SYCL_DISABLE_PARALLEL_FOR_RANGE_ROUNDING__ 1

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdint>
#include <cmath>
#include <limits>

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

namespace {

static inline float bf16_to_f32(uint16_t b) {
  return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

static inline uint16_t f32_to_bf16_rn(float x) {
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

static inline float e2m1_to_f32_scalar(uint32_t c) {
  uint32_t mag = c & 7u;
  if (mag == 0u) return 0.0f;
  uint32_t bits = ((c & 8u) << 28) | ((mag + (mag > 1u ? 252u : 251u)) << 22);
  return sycl::bit_cast<float>(bits);
}

static inline float e4m3fn_to_f32_scalar(uint8_t b) {
  uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  uint32_t exp = (b >> 3) & 0xFu;
  uint32_t mant = b & 0x7u;
  if (exp != 0u) {
    uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return sycl::bit_cast<float>(bits);
  }
  float v = static_cast<float>(mant) * (1.0f / 512.0f);
  return (b & 0x80u) ? -v : v;
}

static inline float ue8m0_to_f32(uint8_t e) {
  uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
  return sycl::bit_cast<float>(bits);
}

static inline float dot16_bf16_e2m1_lut(
    const sycl::float2* lut,
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    uint64_t w_packed) {
  uint32_t wlo = static_cast<uint32_t>(w_packed);
  uint32_t whi = static_cast<uint32_t>(w_packed >> 32);
  sycl::float2 p0 = lut[wlo & 0xFFu];
  sycl::float2 p1 = lut[(wlo >> 8) & 0xFFu];
  sycl::float2 p2 = lut[(wlo >> 16) & 0xFFu];
  sycl::float2 p3 = lut[(wlo >> 24) & 0xFFu];
  sycl::float2 p4 = lut[whi & 0xFFu];
  sycl::float2 p5 = lut[(whi >> 8) & 0xFFu];
  sycl::float2 p6 = lut[(whi >> 16) & 0xFFu];
  sycl::float2 p7 = lut[(whi >> 24) & 0xFFu];

  float s0 = bf16_to_f32(static_cast<uint16_t>(x0))       * p0.x();
  float s1 = bf16_to_f32(static_cast<uint16_t>(x0 >> 16)) * p0.y();
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x0 >> 32)), p1.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x0 >> 48)), p1.y(), s1);

  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x1)),       p2.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x1 >> 16)), p2.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x1 >> 32)), p3.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x1 >> 48)), p3.y(), s1);

  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x2)),       p4.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x2 >> 16)), p4.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x2 >> 32)), p5.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x2 >> 48)), p5.y(), s1);

  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x3)),       p6.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x3 >> 16)), p6.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x3 >> 32)), p7.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x3 >> 48)), p7.y(), s1);
  return s0 + s1;
}

static inline uint64_t selection_key(float logit, float bias, int expert, int E) {
  float sig = 1.0f / (1.0f + sycl::exp(-logit));
  float sel = sig + bias;
  uint32_t bits = sycl::bit_cast<uint32_t>(sel);
  bits ^= (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return (static_cast<uint64_t>(bits) << 16) | static_cast<uint64_t>(E - expert);
}

static inline float log_sigmoid(float x) {
  float m = x < 0.0f ? x : 0.0f;
  return m - sycl::log1p(sycl::exp(-sycl::fabs(x)));
}

class RouteGemvPartTag;
class RouteTopkTag;
class Nvfp4W13SwigluTag;
class Nvfp4W2CombineTag;
class GroupMapTag;
class Nvfp4W13GroupedTag;
class Nvfp4W2GroupedTag;
class Mxfp8W13SwigluTag;
class Mxfp8W2CombineTag;
class Mxfp8W13GroupedTag;
class Mxfp8W2GroupedTag;
class FastCombineTag;
template <int TM>
class Bf16GemvTag;
class ConvMixTag;
class PairRmsNormTag;
class BlendRmsNormTag;

// Helper: 16-elem BF16 x NVFP4 dot using pre-decoded float2 LUT entries (reused across C_TILE tokens!)
static inline float dot16_with_p(
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    sycl::float2 p0, sycl::float2 p1, sycl::float2 p2, sycl::float2 p3,
    sycl::float2 p4, sycl::float2 p5, sycl::float2 p6, sycl::float2 p7) {
  float s0 = bf16_to_f32(static_cast<uint16_t>(x0))       * p0.x();
  float s1 = bf16_to_f32(static_cast<uint16_t>(x0 >> 16)) * p0.y();
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x0 >> 32)), p1.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x0 >> 48)), p1.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x1)),       p2.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x1 >> 16)), p2.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x1 >> 32)), p3.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x1 >> 48)), p3.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x2)),       p4.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x2 >> 16)), p4.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x2 >> 32)), p5.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x2 >> 48)), p5.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x3)),       p6.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x3 >> 16)), p6.y(), s1);
  s0 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x3 >> 32)), p7.x(), s0);
  s1 = sycl::fma(bf16_to_f32(static_cast<uint16_t>(x3 >> 48)), p7.y(), s1);
  return s0 + s1;
}

template <int CTILE, int SG>
static inline void nvfp4_w13_tile(
    sycl::sub_group sg,
    int lane,
    int c_count,
    const int32_t* slots_s,
    int c_base,
    int TOPK_i,
    int G13,
    int H4,
    int I_i,
    int n,
    const uint64_t* __restrict__ x_ptr,
    const uint64_t* __restrict__ wg_row,
    const uint64_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const sycl::float2* lut2,
    const float* lut_sc,
    float outer,
    float gcap,
    float ucap,
    float inv_gcap,
    float inv_ucap,
    const float* __restrict__ gamma_ptr,
    uint16_t* __restrict__ act_ptr) {
  int r_arr[CTILE];
  int t_arr[CTILE];
  float acc_g[CTILE];
  float acc_u[CTILE];
#pragma unroll
  for (int c = 0; c < CTILE; ++c) {
    int r = (c < c_count) ? slots_s[c_base + c] : slots_s[c_base];
    r_arr[c] = r;
    t_arr[c] = r / TOPK_i;
    acc_g[c] = 0.0f;
    acc_u[c] = 0.0f;
  }

  for (int g = lane; g < G13; g += SG) {
    uint64_t wg_p = wg_row[g];
    uint64_t wu_p = wu_row[g];
    float sc_g = lut_sc[sg_row[g]];
    float sc_u = lut_sc[su_row[g]];
    uint32_t wg_lo = static_cast<uint32_t>(wg_p), wg_hi = static_cast<uint32_t>(wg_p >> 32);
    uint32_t wu_lo = static_cast<uint32_t>(wu_p), wu_hi = static_cast<uint32_t>(wu_p >> 32);
    sycl::float2 g0 = lut2[wg_lo & 0xFFu], g1 = lut2[(wg_lo >> 8) & 0xFFu];
    sycl::float2 g2 = lut2[(wg_lo >> 16) & 0xFFu], g3 = lut2[(wg_lo >> 24) & 0xFFu];
    sycl::float2 g4 = lut2[wg_hi & 0xFFu], g5 = lut2[(wg_hi >> 8) & 0xFFu];
    sycl::float2 g6 = lut2[(wg_hi >> 16) & 0xFFu], g7 = lut2[(wg_hi >> 24) & 0xFFu];
    sycl::float2 u0 = lut2[wu_lo & 0xFFu], u1 = lut2[(wu_lo >> 8) & 0xFFu];
    sycl::float2 u2 = lut2[(wu_lo >> 16) & 0xFFu], u3 = lut2[(wu_lo >> 24) & 0xFFu];
    sycl::float2 u4 = lut2[wu_hi & 0xFFu], u5 = lut2[(wu_hi >> 8) & 0xFFu];
    sycl::float2 u6 = lut2[(wu_hi >> 16) & 0xFFu], u7 = lut2[(wu_hi >> 24) & 0xFFu];
    const int xoff = g * 4;
#pragma unroll
    for (int c = 0; c < CTILE; ++c) {
      if (c < c_count) {
        const uint64_t* xr = x_ptr + static_cast<int64_t>(t_arr[c]) * H4 + xoff;
        uint64_t x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
        acc_g[c] = sycl::fma(dot16_with_p(x0, x1, x2, x3, g0, g1, g2, g3, g4, g5, g6, g7), sc_g, acc_g[c]);
        acc_u[c] = sycl::fma(dot16_with_p(x0, x1, x2, x3, u0, u1, u2, u3, u4, u5, u6, u7), sc_u, acc_u[c]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < CTILE; ++c) {
    if (c < c_count) {
      float sum_g = sycl::reduce_over_group(sg, acc_g[c], sycl::plus<float>());
      float sum_u = sycl::reduce_over_group(sg, acc_u[c], sycl::plus<float>());
      if (lane == 0) {
        int r = r_arr[c];
        float gv = bf16_to_f32(f32_to_bf16_rn(sum_g * outer));
        float uv = bf16_to_f32(f32_to_bf16_rn(sum_u * outer));
        float sig = 1.0f / (1.0f + sycl::exp(-gv));
        if (gcap > 0.0f) gv = gcap * sycl::tanh(gv * inv_gcap);
        if (ucap > 0.0f) uv = ucap * sycl::tanh(uv * inv_ucap);
        float y = ((gv * sig) * uv) * gamma_ptr[r];
        act_ptr[static_cast<int64_t>(r) * I_i + n] = f32_to_bf16_rn(y);
      }
    }
  }
}

template <int CTILE, int SG>
static inline void nvfp4_w2_tile(
    sycl::sub_group sg,
    int lane,
    int c_count,
    const int32_t* slots_s,
    int c_base,
    int G2,
    int I4,
    int H_i,
    int h,
    const uint64_t* __restrict__ act64_ptr,
    const uint64_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const sycl::float2* lut2,
    const float* lut_sc,
    float outer,
    uint16_t* __restrict__ down_ptr) {
  int r_arr[CTILE];
  float acc[CTILE];
#pragma unroll
  for (int c = 0; c < CTILE; ++c) {
    r_arr[c] = (c < c_count) ? slots_s[c_base + c] : slots_s[c_base];
    acc[c] = 0.0f;
  }

  for (int g = lane; g < G2; g += SG) {
    uint64_t wp = w_row[g];
    float sc = lut_sc[s_row[g]];
    uint32_t wlo = static_cast<uint32_t>(wp), whi = static_cast<uint32_t>(wp >> 32);
    sycl::float2 p0 = lut2[wlo & 0xFFu], p1 = lut2[(wlo >> 8) & 0xFFu];
    sycl::float2 p2 = lut2[(wlo >> 16) & 0xFFu], p3 = lut2[(wlo >> 24) & 0xFFu];
    sycl::float2 p4 = lut2[whi & 0xFFu], p5 = lut2[(whi >> 8) & 0xFFu];
    sycl::float2 p6 = lut2[(whi >> 16) & 0xFFu], p7 = lut2[(whi >> 24) & 0xFFu];
    const int xoff = g * 4;
#pragma unroll
    for (int c = 0; c < CTILE; ++c) {
      if (c < c_count) {
        const uint64_t* ar = act64_ptr + static_cast<int64_t>(r_arr[c]) * I4 + xoff;
        acc[c] = sycl::fma(dot16_with_p(ar[0], ar[1], ar[2], ar[3], p0, p1, p2, p3, p4, p5, p6, p7), sc, acc[c]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < CTILE; ++c) {
    if (c < c_count) {
      float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
      if (lane == 0) {
        down_ptr[static_cast<int64_t>(r_arr[c]) * H_i + h] = f32_to_bf16_rn(sum * outer);
      }
    }
  }
}

template <int CTILE>
static inline void mxfp8_w13_tile(
    sycl::sub_group sg,
    int lane,
    int c_count,
    const int32_t* slots_s,
    int c_base,
    int TOPK_i,
    int G13,
    int H2,
    int I_i,
    int n,
    const uint32_t* __restrict__ x_ptr,
    const uint16_t* __restrict__ wg_row,
    const uint16_t* __restrict__ wu_row,
    const uint8_t* __restrict__ sg_row,
    const uint8_t* __restrict__ su_row,
    const float* lut,
    float gcap,
    float ucap,
    float inv_gcap,
    float inv_ucap,
    const float* __restrict__ gamma_ptr,
    uint16_t* __restrict__ act_ptr) {
  int r_arr[CTILE];
  int t_arr[CTILE];
  float acc_g[CTILE];
  float acc_u[CTILE];
#pragma unroll
  for (int c = 0; c < CTILE; ++c) {
    int r = (c < c_count) ? slots_s[c_base + c] : slots_s[c_base];
    r_arr[c] = r;
    t_arr[c] = r / TOPK_i;
    acc_g[c] = 0.0f;
    acc_u[c] = 0.0f;
  }

  for (int g = 0; g < G13; ++g) {
    const int xoff = g * 16 + lane;
    uint16_t wgp = wg_row[xoff];
    uint16_t wup = wu_row[xoff];
    float sc_g = ue8m0_to_f32(sg_row[g]);
    float sc_u = ue8m0_to_f32(su_row[g]);
    float wg0 = lut[wgp & 0xFFu] * sc_g, wg1 = lut[wgp >> 8] * sc_g;
    float wu0 = lut[wup & 0xFFu] * sc_u, wu1 = lut[wup >> 8] * sc_u;
#pragma unroll
    for (int c = 0; c < CTILE; ++c) {
      if (c < c_count) {
        uint32_t xpair = x_ptr[static_cast<int64_t>(t_arr[c]) * H2 + xoff];
        float x0 = bf16_to_f32(static_cast<uint16_t>(xpair));
        float x1 = bf16_to_f32(static_cast<uint16_t>(xpair >> 16));
        acc_g[c] = sycl::fma(x0, wg0, sycl::fma(x1, wg1, acc_g[c]));
        acc_u[c] = sycl::fma(x0, wu0, sycl::fma(x1, wu1, acc_u[c]));
      }
    }
  }

#pragma unroll
  for (int c = 0; c < CTILE; ++c) {
    if (c < c_count) {
      float sum_g = sycl::reduce_over_group(sg, acc_g[c], sycl::plus<float>());
      float sum_u = sycl::reduce_over_group(sg, acc_u[c], sycl::plus<float>());
      if (lane == 0) {
        int r = r_arr[c];
        float gv = bf16_to_f32(f32_to_bf16_rn(sum_g));
        float uv = bf16_to_f32(f32_to_bf16_rn(sum_u));
        float sig = 1.0f / (1.0f + sycl::exp(-gv));
        if (gcap > 0.0f) gv = gcap * sycl::tanh(gv * inv_gcap);
        if (ucap > 0.0f) uv = ucap * sycl::tanh(uv * inv_ucap);
        float y = ((gv * sig) * uv) * gamma_ptr[r];
        act_ptr[static_cast<int64_t>(r) * I_i + n] = f32_to_bf16_rn(y);
      }
    }
  }
}

template <int CTILE>
static inline void mxfp8_w2_tile(
    sycl::sub_group sg,
    int lane,
    int c_count,
    const int32_t* slots_s,
    int c_base,
    int G2,
    int I2,
    int H_i,
    int h,
    const uint32_t* __restrict__ act32_ptr,
    const uint16_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float* lut,
    uint16_t* __restrict__ down_ptr) {
  int r_arr[CTILE];
  float acc[CTILE];
#pragma unroll
  for (int c = 0; c < CTILE; ++c) {
    r_arr[c] = (c < c_count) ? slots_s[c_base + c] : slots_s[c_base];
    acc[c] = 0.0f;
  }

  for (int g = 0; g < G2; ++g) {
    const int xoff = g * 16 + lane;
    uint16_t wp = w_row[xoff];
    float sc = ue8m0_to_f32(s_row[g]);
    float w0 = lut[wp & 0xFFu] * sc, w1 = lut[wp >> 8] * sc;
#pragma unroll
    for (int c = 0; c < CTILE; ++c) {
      if (c < c_count) {
        uint32_t apair = act32_ptr[static_cast<int64_t>(r_arr[c]) * I2 + xoff];
        float a0 = bf16_to_f32(static_cast<uint16_t>(apair));
        float a1 = bf16_to_f32(static_cast<uint16_t>(apair >> 16));
        acc[c] = sycl::fma(a0, w0, sycl::fma(a1, w1, acc[c]));
      }
    }
  }

#pragma unroll
  for (int c = 0; c < CTILE; ++c) {
    if (c < c_count) {
      float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
      if (lane == 0) {
        down_ptr[static_cast<int64_t>(r_arr[c]) * H_i + h] = f32_to_bf16_rn(sum);
      }
    }
  }
}

}  // namespace

// ============================================================================
// 1. Multi-WG Fused Router: Stage 1 spreads E=128 across 16 WGs (8 experts/WG),
//    Stage 2 does exact top-8 + log-sigmoid in 1 WG/token (~12-15 us total!).
// ============================================================================
std::tuple<at::Tensor, at::Tensor> inkling2_fused_route_xe2(
    const at::Tensor& x,
    const at::Tensor& gate_weight,
    const at::Tensor& bias,
    int64_t topk,
    double route_scale,
    int64_t expert_lo,
    int64_t expert_hi,
    const c10::optional<at::Tensor>& is_padding) {
  const int64_t T = x.size(0);
  const int64_t H = x.size(1);
  const int64_t E = gate_weight.size(0);
  TORCH_CHECK(H % 64 == 0 && E <= 256 && topk == 8);

  auto opts_i32 = x.options().dtype(at::kInt);
  auto opts_f32 = x.options().dtype(at::kFloat);
  at::Tensor ids = at::empty({T, topk}, opts_i32);
  at::Tensor weights = at::empty({T * topk}, opts_f32);
  if (T == 0) return {ids, weights};

  at::Tensor logits = at::empty({T, E}, opts_f32);

  const uint64_t* __restrict__ x_ptr = reinterpret_cast<const uint64_t*>(x.data_ptr());
  const uint64_t* __restrict__ w_ptr = reinterpret_cast<const uint64_t*>(gate_weight.data_ptr());
  float* __restrict__ logits_ptr = logits.data_ptr<float>();
  const float* __restrict__ b_ptr = bias.data_ptr<float>();
  const bool* pad_ptr = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
  int32_t* __restrict__ ids_ptr = ids.data_ptr<int32_t>();
  float* __restrict__ wts_ptr = weights.data_ptr<float>();

  constexpr int SG = 16;
  constexpr int SGS_PER_WG = 8;
  constexpr int WG = SG * SGS_PER_WG;  // 128 threads/WG -> 16 WGs for E=128!
  const int H4 = static_cast<int>(H / 4);
  const int E_i = static_cast<int>(E);
  const int num_e_wgs = (E_i + SGS_PER_WG - 1) / SGS_PER_WG;
  const float rscale = static_cast<float>(route_scale);
  const int elo = static_cast<int>(expert_lo);
  const int ehi = static_cast<int>(expert_hi);

  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();

  // Stage 1: spread across 16*T WGs for full B70 bandwidth (~5-8 us)
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<RouteGemvPartTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(num_e_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int t = static_cast<int>(item.get_group(0));
          const int wg_e = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int e = wg_e * SGS_PER_WG + sg_id;
          if (e >= E_i) return;

          const uint64_t* x_row = x_ptr + static_cast<int64_t>(t) * H4;
          const uint64_t* w_row = w_ptr + static_cast<int64_t>(e) * H4;
          float acc = 0.0f;
          for (int k = lane; k < H4; k += SG) {
            uint64_t xv = x_row[k];
            uint64_t wv = w_row[k];
            acc = sycl::fma(bf16_to_f32(static_cast<uint16_t>(xv)),       bf16_to_f32(static_cast<uint16_t>(wv)),       acc);
            acc = sycl::fma(bf16_to_f32(static_cast<uint16_t>(xv >> 16)), bf16_to_f32(static_cast<uint16_t>(wv >> 16)), acc);
            acc = sycl::fma(bf16_to_f32(static_cast<uint16_t>(xv >> 32)), bf16_to_f32(static_cast<uint16_t>(wv >> 32)), acc);
            acc = sycl::fma(bf16_to_f32(static_cast<uint16_t>(xv >> 48)), bf16_to_f32(static_cast<uint16_t>(wv >> 48)), acc);
          }
          float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          if (lane == 0) {
            logits_ptr[static_cast<int64_t>(t) * E_i + e] = sum;
          }
        });
  });

  // Stage 2: 1 SG per token does exact top-8 + log-sigmoid weights (~4 us)
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> l_slm(sycl::range<1>(256), cgh);
    sycl::local_accessor<uint64_t, 1> k_slm(sycl::range<1>(256), cgh);
    cgh.parallel_for<RouteTopkTag>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(T) * SG), sycl::range<1>(SG)),
        syclex::properties{syclex::sub_group_size<SG>},
        [=](sycl::nd_item<1> item) {
          const int t = static_cast<int>(item.get_group(0));
          auto sg = item.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const float* l_row = logits_ptr + static_cast<int64_t>(t) * E_i;
          for (int e = lane; e < E_i; e += SG) {
            float v = l_row[e];
            l_slm[e] = v;
            k_slm[e] = selection_key(v, b_ptr[e], e, E_i);
          }
          sycl::group_barrier(sg);

          bool is_pad = (pad_ptr != nullptr) ? pad_ptr[t] : false;
          int sel_ids[8];
          float sel_logits[8];
          for (int k = 0; k < 8; ++k) {
            uint64_t best_k = 0;
            for (int e = lane; e < E_i; e += SG) {
              uint64_t kv = k_slm[e];
              if (kv > best_k) best_k = kv;
            }
            uint64_t gbest = sycl::reduce_over_group(sg, best_k, sycl::maximum<uint64_t>());
            int best_e = E_i - static_cast<int>(gbest & 0xFFFFu);
            if (lane == 0) {
              sel_ids[k] = best_e;
              sel_logits[k] = l_slm[best_e];
              k_slm[best_e] = 0;
            }
            sycl::group_barrier(sg);
          }
          if (lane == 0) {
            float lp[8];
            float max_lp = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < 8; ++k) {
              lp[k] = log_sigmoid(sel_logits[k]);
              if (lp[k] > max_lp) max_lp = lp[k];
            }
            float s[8];
            for (int k = 0; k < 8; ++k) s[k] = sycl::exp(lp[k] - max_lp);
            float total = ((s[0] + s[2]) + (s[1] + s[3])) + ((s[4] + s[6]) + (s[5] + s[7]));
            float lse = max_lp + sycl::log(total);
            for (int k = 0; k < 8; ++k) {
              int e = sel_ids[k];
              int loc = (!is_pad && e >= elo && e < ehi) ? (e - elo) : -1;
              ids_ptr[t * 8 + k] = loc;
              wts_ptr[t * 8 + k] = sycl::exp(lp[k] - lse) * rscale;
            }
          }
        });
  });

  return {ids, weights};
}

// ============================================================================
// 2. T=1 Direct NVFP4 w13 + Interleaved Softcapped SwiGLU
// ============================================================================
at::Tensor inkling2_nvfp4_w13_swiglu_xe2(
    const at::Tensor& x,
    const at::Tensor& ids,
    const at::Tensor& weights,
    const at::Tensor& w13_packed,
    const at::Tensor& w13_scale,
    const at::Tensor& w13_outer,
    double gate_cap,
    double up_cap) {
  const int64_t T = x.size(0);
  const int64_t H = x.size(1);
  const int64_t TOPK = ids.size(1);
  const int64_t two_I = w13_packed.size(1);
  const int64_t I = two_I / 2;
  const int64_t R = T * TOPK;
  TORCH_CHECK(H % 16 == 0 && two_I % 2 == 0);

  at::Tensor act = at::empty({R, I}, x.options());
  if (R == 0) return act;

  const uint64_t* __restrict__ x_ptr = reinterpret_cast<const uint64_t*>(x.data_ptr());
  const int32_t* __restrict__ ids_ptr = ids.data_ptr<int32_t>();
  const float* __restrict__ gamma_ptr = weights.data_ptr<float>();
  const uint64_t* __restrict__ w_ptr = reinterpret_cast<const uint64_t*>(w13_packed.data_ptr());
  const uint8_t* __restrict__ ws_ptr = reinterpret_cast<const uint8_t*>(w13_scale.data_ptr());
  const float* __restrict__ wo_ptr = w13_outer.data_ptr<float>();
  uint16_t* __restrict__ act_ptr = reinterpret_cast<uint16_t*>(act.data_ptr());

  constexpr int SG = 16;
  constexpr int SGS_PER_WG = 16;
  constexpr int WG = SG * SGS_PER_WG;
  const int G = static_cast<int>(H / 16);
  const int H4 = G * 4;
  const int num_n_wgs = static_cast<int>((I + SGS_PER_WG - 1) / SGS_PER_WG);
  const float gcap = static_cast<float>(gate_cap);
  const float ucap = static_cast<float>(up_cap);
  const float inv_gcap = (gcap > 0.0f) ? (1.0f / gcap) : 0.0f;
  const float inv_ucap = (ucap > 0.0f) ? (1.0f / ucap) : 0.0f;
  const int I_i = static_cast<int>(I);
  const int TOPK_i = static_cast<int>(TOPK);

  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<sycl::float2, 1> e2m1_lut(sycl::range<1>(256), cgh);
    sycl::local_accessor<float, 1> e4m3_lut(sycl::range<1>(256), cgh);
    cgh.parallel_for<Nvfp4W13SwigluTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(R), static_cast<size_t>(num_n_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int lid = static_cast<int>(item.get_local_id(1));
          e2m1_lut[lid] = sycl::float2(
              e2m1_to_f32_scalar(static_cast<uint32_t>(lid) & 0xFu),
              e2m1_to_f32_scalar((static_cast<uint32_t>(lid) >> 4) & 0xFu));
          e4m3_lut[lid] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(lid));
          sycl::group_barrier(item.get_group());

          const int r = static_cast<int>(item.get_group(0));
          const int e = ids_ptr[r];
          const int wg_n = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int n = wg_n * SGS_PER_WG + sg_id;

          if (n >= I_i) return;
          if (e < 0) {
            if (lane == 0) act_ptr[static_cast<int64_t>(r) * I_i + n] = 0;
            return;
          }

          const int t = r / TOPK_i;
          const uint64_t* x_row = x_ptr + static_cast<int64_t>(t) * H4;
          const int64_t row_gate = static_cast<int64_t>(e) * two_I + (2 * n);
          const int64_t row_up = row_gate + 1;
          const uint64_t* wg_row = w_ptr + row_gate * G;
          const uint64_t* wu_row = w_ptr + row_up * G;
          const uint8_t* sg_row = ws_ptr + row_gate * G;
          const uint8_t* su_row = ws_ptr + row_up * G;
          const sycl::float2* lut2 = e2m1_lut.get_multi_ptr<sycl::access::decorated::no>().get();
          const float* lut_sc = e4m3_lut.get_multi_ptr<sycl::access::decorated::no>().get();

          float acc_g = 0.0f;
          float acc_u = 0.0f;
          for (int g = lane; g < G; g += SG) {
            const int xoff = g * 4;
            uint64_t x0 = x_row[xoff];
            uint64_t x1 = x_row[xoff + 1];
            uint64_t x2 = x_row[xoff + 2];
            uint64_t x3 = x_row[xoff + 3];
            uint64_t wg_p = wg_row[g];
            uint64_t wu_p = wu_row[g];
            float sc_g = lut_sc[sg_row[g]];
            float sc_u = lut_sc[su_row[g]];
            acc_g = sycl::fma(dot16_bf16_e2m1_lut(lut2, x0, x1, x2, x3, wg_p), sc_g, acc_g);
            acc_u = sycl::fma(dot16_bf16_e2m1_lut(lut2, x0, x1, x2, x3, wu_p), sc_u, acc_u);
          }

          float sum_g = sycl::reduce_over_group(sg, acc_g, sycl::plus<float>());
          float sum_u = sycl::reduce_over_group(sg, acc_u, sycl::plus<float>());

          if (lane == 0) {
            float outer = wo_ptr[e];
            float gv = bf16_to_f32(f32_to_bf16_rn(sum_g * outer));
            float uv = bf16_to_f32(f32_to_bf16_rn(sum_u * outer));
            float sig = 1.0f / (1.0f + sycl::exp(-gv));
            if (gcap > 0.0f) gv = gcap * sycl::tanh(gv * inv_gcap);
            if (ucap > 0.0f) uv = ucap * sycl::tanh(uv * inv_ucap);
            float y = ((gv * sig) * uv) * gamma_ptr[r];
            act_ptr[static_cast<int64_t>(r) * I_i + n] = f32_to_bf16_rn(y);
          }
        });
  });

  return act;
}

// ============================================================================
// 3. T=1 Direct NVFP4 w2 + FP32 Top-K Combine
// ============================================================================
at::Tensor inkling2_nvfp4_w2_combine_xe2(
    const at::Tensor& act,
    const at::Tensor& ids,
    const at::Tensor& w2_packed,
    const at::Tensor& w2_scale,
    const at::Tensor& w2_outer) {
  const int64_t T = ids.size(0);
  const int64_t TOPK = ids.size(1);
  const int64_t H = w2_packed.size(1);
  const int64_t I = act.size(1);
  TORCH_CHECK(I % 16 == 0 && TOPK <= 16);

  at::Tensor out = at::empty({T, H}, act.options());
  if (T == 0) return out;

  const uint64_t* __restrict__ act_ptr = reinterpret_cast<const uint64_t*>(act.data_ptr());
  const int32_t* __restrict__ ids_ptr = ids.data_ptr<int32_t>();
  const uint64_t* __restrict__ w_ptr = reinterpret_cast<const uint64_t*>(w2_packed.data_ptr());
  const uint8_t* __restrict__ ws_ptr = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());
  const float* __restrict__ wo_ptr = w2_outer.data_ptr<float>();
  uint16_t* __restrict__ out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

  constexpr int SG = 16;
  constexpr int SGS_PER_WG = 8;
  constexpr int WG = SG * SGS_PER_WG;  // 128 threads -> 288 WGs at T=1 for full Xe2 occupancy!
  const int G = static_cast<int>(I / 16);
  const int I4 = G * 4;
  const int num_h_wgs = static_cast<int>((H + SGS_PER_WG - 1) / SGS_PER_WG);
  const int H_i = static_cast<int>(H);
  const int TOPK_i = static_cast<int>(TOPK);

  auto& q = at::xpu::getCurrentXPUStream(act.device().index()).queue();
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<sycl::float2, 1> e2m1_lut(sycl::range<1>(256), cgh);
    sycl::local_accessor<float, 1> e4m3_lut(sycl::range<1>(256), cgh);
    cgh.parallel_for<Nvfp4W2CombineTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(num_h_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int lid = static_cast<int>(item.get_local_id(1));
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            int idx = lid + k * WG;
            e2m1_lut[idx] = sycl::float2(
                e2m1_to_f32_scalar(static_cast<uint32_t>(idx) & 0xFu),
                e2m1_to_f32_scalar((static_cast<uint32_t>(idx) >> 4) & 0xFu));
            e4m3_lut[idx] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(idx));
          }
          sycl::group_barrier(item.get_group());

          const int t = static_cast<int>(item.get_group(0));
          const int wg_h = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int h = wg_h * SGS_PER_WG + sg_id;
          if (h >= H_i) return;

          const sycl::float2* lut2 = e2m1_lut.get_multi_ptr<sycl::access::decorated::no>().get();
          const float* lut_sc = e4m3_lut.get_multi_ptr<sycl::access::decorated::no>().get();

          float combined = 0.0f;
          for (int s = 0; s < TOPK_i; ++s) {
            const int e = ids_ptr[t * TOPK_i + s];
            if (e < 0) continue;
            const int64_t row = static_cast<int64_t>(e) * H_i + h;
            const uint64_t* w_row = w_ptr + row * G;
            const uint8_t* s_row = ws_ptr + row * G;
            const uint64_t* a_row = act_ptr + static_cast<int64_t>(t * TOPK_i + s) * I4;
            float acc = 0.0f;
            for (int g = lane; g < G; g += SG) {
              const int xoff = g * 4;
              uint64_t a0 = a_row[xoff];
              uint64_t a1 = a_row[xoff + 1];
              uint64_t a2 = a_row[xoff + 2];
              uint64_t a3 = a_row[xoff + 3];
              float sc = lut_sc[s_row[g]];
              acc = sycl::fma(dot16_bf16_e2m1_lut(lut2, a0, a1, a2, a3, w_row[g]), sc, acc);
            }
            float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
              combined += bf16_to_f32(f32_to_bf16_rn(sum * wo_ptr[e]));
            }
          }
          if (lane == 0) {
            out_ptr[static_cast<int64_t>(t) * H_i + h] = f32_to_bf16_rn(combined);
          }
        });
  });

  return out;
}

// ============================================================================
// Helper: 1-WG Expert Group Map for T = 2..16 (R = T * 8 <= 128).
// Finds all unique active experts U and for each u in [0, U) lists its slots!
// Zero host syncs (100% XPU-graph capturable).
// ============================================================================
static constexpr int MAX_GRP_T = 16;

static void launch_group_map(
    sycl::queue& q,
    const int32_t* ids_ptr,
    int R,
    int E,
    int32_t* uniq_expert,
    int32_t* uniq_cnt,
    int32_t* uniq_slots,  // [MAX_U, MAX_GRP_T]
    int32_t* num_uniq) {
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int32_t, 1> ids_s(sycl::range<1>(128), cgh);
    sycl::local_accessor<int32_t, 1> ue_s(sycl::range<1>(128), cgh);
    sycl::local_accessor<int32_t, 1> uc_s(sycl::range<1>(128), cgh);
    cgh.parallel_for<GroupMapTag>(
        sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
        syclex::properties{syclex::sub_group_size<16>},
        [=](sycl::nd_item<1> item) {
          const int lid = static_cast<int>(item.get_local_id(0));
          if (lid < R) ids_s[lid] = ids_ptr[lid];
          sycl::group_barrier(item.get_group());
          if (lid == 0) {
            int u = 0;
            for (int r = 0; r < R; ++r) {
              int e = ids_s[r];
              if (e < 0 || e >= E) continue;
              int found = -1;
              for (int j = 0; j < u; ++j) {
                if (ue_s[j] == e) { found = j; break; }
              }
              if (found < 0) {
                ue_s[u] = e;
                uc_s[u] = 1;
                uniq_slots[u * MAX_GRP_T] = r;
                ++u;
              } else {
                int c = uc_s[found];
                if (c < MAX_GRP_T) {
                  uniq_slots[found * MAX_GRP_T + c] = r;
                  uc_s[found] = c + 1;
                }
              }
            }
            num_uniq[0] = u;
          }
          sycl::group_barrier(item.get_group());
          int u_tot = num_uniq[0];
          if (lid < u_tot) {
            uniq_expert[lid] = ue_s[lid];
            uniq_cnt[lid] = uc_s[lid];
          }
        });
  });
}

// Fast SYCL combine: out[t, h] = sum_{s=0..TOPK-1} down[t*TOPK+s, h] (if ids[t,s]>=0)
static void launch_fast_combine(
    sycl::queue& q,
    const uint16_t* __restrict__ down_ptr,
    const int32_t* __restrict__ ids_ptr,
    uint16_t* __restrict__ out_ptr,
    int T, int H, int TOPK) {
  constexpr int WG = 256;
  const int num_h_wgs = (H + WG - 1) / WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<FastCombineTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(num_h_wgs) * WG),
            sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> item) {
          const int t = static_cast<int>(item.get_group(0));
          const int h = static_cast<int>(item.get_global_id(1));
          if (h >= H) return;
          float acc = 0.0f;
          for (int s = 0; s < TOPK; ++s) {
            if (ids_ptr[t * TOPK + s] >= 0) {
              acc += bf16_to_f32(down_ptr[static_cast<int64_t>(t * TOPK + s) * H + h]);
            }
          }
          out_ptr[static_cast<int64_t>(t) * H + h] = f32_to_bf16_rn(acc);
        });
  });
}

// ============================================================================
// 4. Expert-Grouped NVFP4 MoE for T=2..16 (DSpark verify & batch decode!):
//    Loads each shared expert's weights ONLY ONCE across all tokens hitting it!
// ============================================================================
at::Tensor inkling2_nvfp4_moe_grouped_xe2(
    const at::Tensor& x,
    const at::Tensor& ids,
    const at::Tensor& weights,
    const at::Tensor& w13_packed,
    const at::Tensor& w13_scale,
    const at::Tensor& w13_outer,
    const at::Tensor& w2_packed,
    const at::Tensor& w2_scale,
    const at::Tensor& w2_outer,
    double gate_cap,
    double up_cap) {
  const int64_t T = x.size(0);
  const int64_t H = x.size(1);
  const int64_t TOPK = ids.size(1);
  const int64_t E = w13_packed.size(0);
  const int64_t two_I = w13_packed.size(1);
  const int64_t I = two_I / 2;
  const int64_t R = T * TOPK;
  TORCH_CHECK(T >= 1 && T <= MAX_GRP_T && R <= 128 && H % 16 == 0 && I % 16 == 0);

  at::Tensor out = at::empty({T, H}, x.options());
  if (T == 0) return out;

  const int max_u = static_cast<int>(std::min<int64_t>(R, E));
  auto opts_i32 = x.options().dtype(at::kInt);
  at::Tensor uniq_expert = at::empty({max_u}, opts_i32);
  at::Tensor uniq_cnt = at::empty({max_u}, opts_i32);
  at::Tensor uniq_slots = at::empty({max_u, MAX_GRP_T}, opts_i32);
  at::Tensor num_uniq = at::empty({1}, opts_i32);
  at::Tensor act = at::empty({R, I}, x.options());
  at::Tensor down = at::empty({R, H}, x.options());

  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();

  const int32_t* ids_ptr = ids.data_ptr<int32_t>();
  int32_t* ue_ptr = uniq_expert.data_ptr<int32_t>();
  int32_t* uc_ptr = uniq_cnt.data_ptr<int32_t>();
  int32_t* us_ptr = uniq_slots.data_ptr<int32_t>();
  int32_t* nu_ptr = num_uniq.data_ptr<int32_t>();

  launch_group_map(q, ids_ptr, static_cast<int>(R), static_cast<int>(E), ue_ptr, uc_ptr, us_ptr, nu_ptr);

  const uint64_t* __restrict__ x_ptr = reinterpret_cast<const uint64_t*>(x.data_ptr());
  const float* __restrict__ gamma_ptr = weights.data_ptr<float>();
  const uint64_t* __restrict__ w13_ptr = reinterpret_cast<const uint64_t*>(w13_packed.data_ptr());
  const uint8_t* __restrict__ ws13_ptr = reinterpret_cast<const uint8_t*>(w13_scale.data_ptr());
  const float* __restrict__ wo13_ptr = w13_outer.data_ptr<float>();
  uint16_t* __restrict__ act_ptr = reinterpret_cast<uint16_t*>(act.data_ptr());

  constexpr int SG = 16;
  constexpr int SGS_PER_WG = 16;
  constexpr int WG = SG * SGS_PER_WG;
  const int G13 = static_cast<int>(H / 16);
  const int H4 = G13 * 4;
  const int num_i_wgs = static_cast<int>((I + SGS_PER_WG - 1) / SGS_PER_WG);
  const float gcap = static_cast<float>(gate_cap);
  const float ucap = static_cast<float>(up_cap);
  const float inv_gcap = (gcap > 0.0f) ? (1.0f / gcap) : 0.0f;
  const float inv_ucap = (ucap > 0.0f) ? (1.0f / ucap) : 0.0f;
  const int I_i = static_cast<int>(I);
  const int TOPK_i = static_cast<int>(TOPK);

  // Stage 1: Unique-expert w13 + SwiGLU (single weight read per unique expert!)
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<sycl::float2, 1> e2m1_lut(sycl::range<1>(256), cgh);
    sycl::local_accessor<float, 1> e4m3_lut(sycl::range<1>(256), cgh);
    sycl::local_accessor<int32_t, 1> slots_s(sycl::range<1>(MAX_GRP_T), cgh);
    cgh.parallel_for<Nvfp4W13GroupedTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(num_i_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int u = static_cast<int>(item.get_group(0));
          if (u >= nu_ptr[0]) return;
          const int lid = static_cast<int>(item.get_local_id(1));
          e2m1_lut[lid] = sycl::float2(
              e2m1_to_f32_scalar(static_cast<uint32_t>(lid) & 0xFu),
              e2m1_to_f32_scalar((static_cast<uint32_t>(lid) >> 4) & 0xFu));
          e4m3_lut[lid] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(lid));
          const int cnt = uc_ptr[u];
          if (lid < cnt) slots_s[lid] = us_ptr[u * MAX_GRP_T + lid];
          sycl::group_barrier(item.get_group());

          const int wg_n = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int n = wg_n * SGS_PER_WG + sg_id;
          if (n >= I_i) return;

          const int e = ue_ptr[u];
          const int64_t row_gate = static_cast<int64_t>(e) * two_I + (2 * n);
          const int64_t row_up = row_gate + 1;
          const uint64_t* wg_row = w13_ptr + row_gate * G13;
          const uint64_t* wu_row = w13_ptr + row_up * G13;
          const uint8_t* sg_row = ws13_ptr + row_gate * G13;
          const uint8_t* su_row = ws13_ptr + row_up * G13;
          const sycl::float2* lut2 = e2m1_lut.get_multi_ptr<sycl::access::decorated::no>().get();
          const float* lut_sc = e4m3_lut.get_multi_ptr<sycl::access::decorated::no>().get();
          const int32_t* slp = slots_s.get_multi_ptr<sycl::access::decorated::no>().get();
          const float outer = wo13_ptr[e];

          if (cnt == 1) {
            nvfp4_w13_tile<1, SG>(sg, lane, 1, slp, 0, TOPK_i, G13, H4, I_i, n,
                x_ptr, wg_row, wu_row, sg_row, su_row, lut2, lut_sc,
                outer, gcap, ucap, inv_gcap, inv_ucap, gamma_ptr, act_ptr);
          } else if (cnt <= 4) {
            nvfp4_w13_tile<4, SG>(sg, lane, cnt, slp, 0, TOPK_i, G13, H4, I_i, n,
                x_ptr, wg_row, wu_row, sg_row, su_row, lut2, lut_sc,
                outer, gcap, ucap, inv_gcap, inv_ucap, gamma_ptr, act_ptr);
          } else {
            for (int c_base = 0; c_base < cnt; c_base += 8) {
              int cc = cnt - c_base;
              if (cc > 8) cc = 8;
              nvfp4_w13_tile<8, SG>(sg, lane, cc, slp, c_base, TOPK_i, G13, H4, I_i, n,
                  x_ptr, wg_row, wu_row, sg_row, su_row, lut2, lut_sc,
                  outer, gcap, ucap, inv_gcap, inv_ucap, gamma_ptr, act_ptr);
            }
          }
        });
  });

  // Stage 2: Unique-expert w2 (single weight read per unique expert!)
  const uint64_t* __restrict__ act64_ptr = reinterpret_cast<const uint64_t*>(act.data_ptr());
  const uint64_t* __restrict__ w2_ptr = reinterpret_cast<const uint64_t*>(w2_packed.data_ptr());
  const uint8_t* __restrict__ ws2_ptr = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());
  const float* __restrict__ wo2_ptr = w2_outer.data_ptr<float>();
  uint16_t* __restrict__ down_ptr = reinterpret_cast<uint16_t*>(down.data_ptr());

  const int G2 = static_cast<int>(I / 16);
  const int I4 = G2 * 4;
  const int num_h_wgs = static_cast<int>((H + SGS_PER_WG - 1) / SGS_PER_WG);
  const int H_i = static_cast<int>(H);

  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<sycl::float2, 1> e2m1_lut(sycl::range<1>(256), cgh);
    sycl::local_accessor<float, 1> e4m3_lut(sycl::range<1>(256), cgh);
    sycl::local_accessor<int32_t, 1> slots_s(sycl::range<1>(MAX_GRP_T), cgh);
    cgh.parallel_for<Nvfp4W2GroupedTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(num_h_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int u = static_cast<int>(item.get_group(0));
          if (u >= nu_ptr[0]) return;
          const int lid = static_cast<int>(item.get_local_id(1));
          e2m1_lut[lid] = sycl::float2(
              e2m1_to_f32_scalar(static_cast<uint32_t>(lid) & 0xFu),
              e2m1_to_f32_scalar((static_cast<uint32_t>(lid) >> 4) & 0xFu));
          e4m3_lut[lid] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(lid));
          const int cnt = uc_ptr[u];
          if (lid < cnt) slots_s[lid] = us_ptr[u * MAX_GRP_T + lid];
          sycl::group_barrier(item.get_group());

          const int wg_h = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int h = wg_h * SGS_PER_WG + sg_id;
          if (h >= H_i) return;

          const int e = ue_ptr[u];
          const int64_t row = static_cast<int64_t>(e) * H_i + h;
          const uint64_t* w_row = w2_ptr + row * G2;
          const uint8_t* s_row = ws2_ptr + row * G2;
          const sycl::float2* lut2 = e2m1_lut.get_multi_ptr<sycl::access::decorated::no>().get();
          const float* lut_sc = e4m3_lut.get_multi_ptr<sycl::access::decorated::no>().get();
          const int32_t* slp = slots_s.get_multi_ptr<sycl::access::decorated::no>().get();
          const float outer = wo2_ptr[e];

          if (cnt == 1) {
            nvfp4_w2_tile<1, SG>(sg, lane, 1, slp, 0, G2, I4, H_i, h,
                act64_ptr, w_row, s_row, lut2, lut_sc, outer, down_ptr);
          } else if (cnt <= 4) {
            nvfp4_w2_tile<4, SG>(sg, lane, cnt, slp, 0, G2, I4, H_i, h,
                act64_ptr, w_row, s_row, lut2, lut_sc, outer, down_ptr);
          } else {
            for (int c_base = 0; c_base < cnt; c_base += 8) {
              int cc = cnt - c_base;
              if (cc > 8) cc = 8;
              nvfp4_w2_tile<8, SG>(sg, lane, cc, slp, c_base, G2, I4, H_i, h,
                  act64_ptr, w_row, s_row, lut2, lut_sc, outer, down_ptr);
            }
          }
        });
  });

  // Stage 3: Fast SYCL combine
  launch_fast_combine(q, down_ptr, ids_ptr, reinterpret_cast<uint16_t*>(out.data_ptr()),
                      static_cast<int>(T), H_i, TOPK_i);
  return out;
}

// ============================================================================
// 5 & 6. T=1 Direct MXFP8 w13 + SwiGLU and w2 + Combine
// ============================================================================
at::Tensor inkling2_mxfp8_w13_swiglu_xe2(
    const at::Tensor& x,
    const at::Tensor& ids,
    const at::Tensor& weights,
    const at::Tensor& w13_fp8,
    const at::Tensor& w13_scale,
    double gate_cap,
    double up_cap) {
  const int64_t T = x.size(0);
  const int64_t H = x.size(1);
  const int64_t TOPK = ids.size(1);
  const int64_t two_I = w13_fp8.size(1);
  const int64_t I = two_I / 2;
  const int64_t R = T * TOPK;
  TORCH_CHECK(H % 32 == 0 && two_I % 2 == 0);

  at::Tensor act = at::empty({R, I}, x.options());
  if (R == 0) return act;

  const uint32_t* __restrict__ x_ptr = reinterpret_cast<const uint32_t*>(x.data_ptr());
  const int32_t* __restrict__ ids_ptr = ids.data_ptr<int32_t>();
  const float* __restrict__ gamma_ptr = weights.data_ptr<float>();
  const uint8_t* __restrict__ w_ptr = reinterpret_cast<const uint8_t*>(w13_fp8.data_ptr());
  const uint8_t* __restrict__ ws_ptr = reinterpret_cast<const uint8_t*>(w13_scale.data_ptr());
  uint16_t* __restrict__ act_ptr = reinterpret_cast<uint16_t*>(act.data_ptr());

  constexpr int SG = 16;
  constexpr int SGS_PER_WG = 16;
  constexpr int WG = SG * SGS_PER_WG;
  const int G = static_cast<int>(H / 32);
  const int H2 = G * 16;
  const int num_n_wgs = static_cast<int>((I + SGS_PER_WG - 1) / SGS_PER_WG);
  const float gcap = static_cast<float>(gate_cap);
  const float ucap = static_cast<float>(up_cap);
  const float inv_gcap = (gcap > 0.0f) ? (1.0f / gcap) : 0.0f;
  const float inv_ucap = (ucap > 0.0f) ? (1.0f / ucap) : 0.0f;
  const int I_i = static_cast<int>(I);
  const int TOPK_i = static_cast<int>(TOPK);

  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> e4m3_lut(sycl::range<1>(256), cgh);
    cgh.parallel_for<Mxfp8W13SwigluTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(R), static_cast<size_t>(num_n_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int lid = static_cast<int>(item.get_local_id(1));
          e4m3_lut[lid] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(lid));
          sycl::group_barrier(item.get_group());

          const int r = static_cast<int>(item.get_group(0));
          const int e = ids_ptr[r];
          const int wg_n = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int n = wg_n * SGS_PER_WG + sg_id;
          if (n >= I_i) return;
          if (e < 0) {
            if (lane == 0) act_ptr[static_cast<int64_t>(r) * I_i + n] = 0;
            return;
          }

          const int t = r / TOPK_i;
          const uint32_t* x_row = x_ptr + static_cast<int64_t>(t) * H2;
          const int64_t row_gate = static_cast<int64_t>(e) * two_I + (2 * n);
          const int64_t row_up = row_gate + 1;
          const uint16_t* wg_row = reinterpret_cast<const uint16_t*>(w_ptr + row_gate * H);
          const uint16_t* wu_row = reinterpret_cast<const uint16_t*>(w_ptr + row_up * H);
          const uint8_t* sg_row = ws_ptr + row_gate * G;
          const uint8_t* su_row = ws_ptr + row_up * G;
          const float* lut = e4m3_lut.get_multi_ptr<sycl::access::decorated::no>().get();

          float acc_g = 0.0f;
          float acc_u = 0.0f;
          for (int g = 0; g < G; ++g) {
            uint32_t xpair = x_row[g * 16 + lane];
            float x0 = bf16_to_f32(static_cast<uint16_t>(xpair));
            float x1 = bf16_to_f32(static_cast<uint16_t>(xpair >> 16));
            uint16_t wgp = wg_row[g * 16 + lane];
            uint16_t wup = wu_row[g * 16 + lane];
            float sc_g = ue8m0_to_f32(sg_row[g]);
            float sc_u = ue8m0_to_f32(su_row[g]);
            float dg = sycl::fma(x0, lut[wgp & 0xFFu], x1 * lut[wgp >> 8]);
            float du = sycl::fma(x0, lut[wup & 0xFFu], x1 * lut[wup >> 8]);
            acc_g = sycl::fma(dg, sc_g, acc_g);
            acc_u = sycl::fma(du, sc_u, acc_u);
          }

          float sum_g = sycl::reduce_over_group(sg, acc_g, sycl::plus<float>());
          float sum_u = sycl::reduce_over_group(sg, acc_u, sycl::plus<float>());

          if (lane == 0) {
            float gv = bf16_to_f32(f32_to_bf16_rn(sum_g));
            float uv = bf16_to_f32(f32_to_bf16_rn(sum_u));
            float sig = 1.0f / (1.0f + sycl::exp(-gv));
            if (gcap > 0.0f) gv = gcap * sycl::tanh(gv * inv_gcap);
            if (ucap > 0.0f) uv = ucap * sycl::tanh(uv * inv_ucap);
            float y = ((gv * sig) * uv) * gamma_ptr[r];
            act_ptr[static_cast<int64_t>(r) * I_i + n] = f32_to_bf16_rn(y);
          }
        });
  });

  return act;
}

at::Tensor inkling2_mxfp8_w2_combine_xe2(
    const at::Tensor& act,
    const at::Tensor& ids,
    const at::Tensor& w2_fp8,
    const at::Tensor& w2_scale) {
  const int64_t T = ids.size(0);
  const int64_t TOPK = ids.size(1);
  const int64_t H = w2_fp8.size(1);
  const int64_t I = act.size(1);
  TORCH_CHECK(I % 32 == 0 && TOPK <= 16);

  at::Tensor out = at::empty({T, H}, act.options());
  if (T == 0) return out;

  const uint32_t* __restrict__ act_ptr = reinterpret_cast<const uint32_t*>(act.data_ptr());
  const int32_t* __restrict__ ids_ptr = ids.data_ptr<int32_t>();
  const uint8_t* __restrict__ w_ptr = reinterpret_cast<const uint8_t*>(w2_fp8.data_ptr());
  const uint8_t* __restrict__ ws_ptr = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());
  uint16_t* __restrict__ out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

  constexpr int SG = 16;
  constexpr int SGS_PER_WG = 8;
  constexpr int WG = SG * SGS_PER_WG;
  const int G = static_cast<int>(I / 32);
  const int I2 = G * 16;
  const int num_h_wgs = static_cast<int>((H + SGS_PER_WG - 1) / SGS_PER_WG);
  const int H_i = static_cast<int>(H);
  const int TOPK_i = static_cast<int>(TOPK);

  auto& q = at::xpu::getCurrentXPUStream(act.device().index()).queue();
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> e4m3_lut(sycl::range<1>(256), cgh);
    cgh.parallel_for<Mxfp8W2CombineTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(num_h_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int lid = static_cast<int>(item.get_local_id(1));
          e4m3_lut[lid] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(lid));
          e4m3_lut[lid + WG] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(lid + WG));
          sycl::group_barrier(item.get_group());

          const int t = static_cast<int>(item.get_group(0));
          const int wg_h = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int h = wg_h * SGS_PER_WG + sg_id;
          if (h >= H_i) return;

          const float* lut = e4m3_lut.get_multi_ptr<sycl::access::decorated::no>().get();

          float combined = 0.0f;
          for (int s = 0; s < TOPK_i; ++s) {
            const int e = ids_ptr[t * TOPK_i + s];
            if (e < 0) continue;
            const int64_t row = static_cast<int64_t>(e) * H_i + h;
            const uint16_t* w_row = reinterpret_cast<const uint16_t*>(w_ptr + row * I);
            const uint8_t* s_row = ws_ptr + row * G;
            const uint32_t* a_row = act_ptr + static_cast<int64_t>(t * TOPK_i + s) * I2;
            float acc = 0.0f;
            for (int g = 0; g < G; ++g) {
              uint32_t apair = a_row[g * 16 + lane];
              float a0 = bf16_to_f32(static_cast<uint16_t>(apair));
              float a1 = bf16_to_f32(static_cast<uint16_t>(apair >> 16));
              uint16_t wp = w_row[g * 16 + lane];
              float sc = ue8m0_to_f32(s_row[g]);
              float d = sycl::fma(a0, lut[wp & 0xFFu], a1 * lut[wp >> 8]);
              acc = sycl::fma(d, sc, acc);
            }
            float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
              combined += bf16_to_f32(f32_to_bf16_rn(sum));
            }
          }
          if (lane == 0) {
            out_ptr[static_cast<int64_t>(t) * H_i + h] = f32_to_bf16_rn(combined);
          }
        });
  });

  return out;
}

// ============================================================================
// 7. Expert-Grouped MXFP8 MoE for T=2..16
// ============================================================================
at::Tensor inkling2_mxfp8_moe_grouped_xe2(
    const at::Tensor& x,
    const at::Tensor& ids,
    const at::Tensor& weights,
    const at::Tensor& w13_fp8,
    const at::Tensor& w13_scale,
    const at::Tensor& w2_fp8,
    const at::Tensor& w2_scale,
    double gate_cap,
    double up_cap) {
  const int64_t T = x.size(0);
  const int64_t H = x.size(1);
  const int64_t TOPK = ids.size(1);
  const int64_t E = w13_fp8.size(0);
  const int64_t two_I = w13_fp8.size(1);
  const int64_t I = two_I / 2;
  const int64_t R = T * TOPK;
  TORCH_CHECK(T >= 1 && T <= MAX_GRP_T && R <= 128 && H % 32 == 0 && I % 32 == 0);

  at::Tensor out = at::empty({T, H}, x.options());
  if (T == 0) return out;

  const int max_u = static_cast<int>(std::min<int64_t>(R, E));
  auto opts_i32 = x.options().dtype(at::kInt);
  at::Tensor uniq_expert = at::empty({max_u}, opts_i32);
  at::Tensor uniq_cnt = at::empty({max_u}, opts_i32);
  at::Tensor uniq_slots = at::empty({max_u, MAX_GRP_T}, opts_i32);
  at::Tensor num_uniq = at::empty({1}, opts_i32);
  at::Tensor act = at::empty({R, I}, x.options());
  at::Tensor down = at::empty({R, H}, x.options());

  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  const int32_t* ids_ptr = ids.data_ptr<int32_t>();
  int32_t* ue_ptr = uniq_expert.data_ptr<int32_t>();
  int32_t* uc_ptr = uniq_cnt.data_ptr<int32_t>();
  int32_t* us_ptr = uniq_slots.data_ptr<int32_t>();
  int32_t* nu_ptr = num_uniq.data_ptr<int32_t>();

  launch_group_map(q, ids_ptr, static_cast<int>(R), static_cast<int>(E), ue_ptr, uc_ptr, us_ptr, nu_ptr);

  const uint32_t* __restrict__ x_ptr = reinterpret_cast<const uint32_t*>(x.data_ptr());
  const float* __restrict__ gamma_ptr = weights.data_ptr<float>();
  const uint8_t* __restrict__ w13_ptr = reinterpret_cast<const uint8_t*>(w13_fp8.data_ptr());
  const uint8_t* __restrict__ ws13_ptr = reinterpret_cast<const uint8_t*>(w13_scale.data_ptr());
  uint16_t* __restrict__ act_ptr = reinterpret_cast<uint16_t*>(act.data_ptr());

  constexpr int SG = 16;
  constexpr int SGS_PER_WG = 16;
  constexpr int WG = SG * SGS_PER_WG;
  const int G13 = static_cast<int>(H / 32);
  const int H2 = G13 * 16;
  const int num_i_wgs = static_cast<int>((I + SGS_PER_WG - 1) / SGS_PER_WG);
  const float gcap = static_cast<float>(gate_cap);
  const float ucap = static_cast<float>(up_cap);
  const float inv_gcap = (gcap > 0.0f) ? (1.0f / gcap) : 0.0f;
  const float inv_ucap = (ucap > 0.0f) ? (1.0f / ucap) : 0.0f;
  const int I_i = static_cast<int>(I);
  const int TOPK_i = static_cast<int>(TOPK);

  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> e4m3_lut(sycl::range<1>(256), cgh);
    sycl::local_accessor<int32_t, 1> slots_s(sycl::range<1>(MAX_GRP_T), cgh);
    cgh.parallel_for<Mxfp8W13GroupedTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(num_i_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int u = static_cast<int>(item.get_group(0));
          if (u >= nu_ptr[0]) return;
          const int lid = static_cast<int>(item.get_local_id(1));
          e4m3_lut[lid] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(lid));
          const int cnt = uc_ptr[u];
          if (lid < cnt) slots_s[lid] = us_ptr[u * MAX_GRP_T + lid];
          sycl::group_barrier(item.get_group());

          const int wg_n = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int n = wg_n * SGS_PER_WG + sg_id;
          if (n >= I_i) return;

          const int e = ue_ptr[u];
          const int64_t row_gate = static_cast<int64_t>(e) * two_I + (2 * n);
          const int64_t row_up = row_gate + 1;
          const uint16_t* wg_row = reinterpret_cast<const uint16_t*>(w13_ptr + row_gate * H);
          const uint16_t* wu_row = reinterpret_cast<const uint16_t*>(w13_ptr + row_up * H);
          const uint8_t* sg_row = ws13_ptr + row_gate * G13;
          const uint8_t* su_row = ws13_ptr + row_up * G13;
          const float* lut = e4m3_lut.get_multi_ptr<sycl::access::decorated::no>().get();
          const int32_t* slp = slots_s.get_multi_ptr<sycl::access::decorated::no>().get();

          if (cnt == 1) {
            mxfp8_w13_tile<1>(sg, lane, 1, slp, 0, TOPK_i, G13, H2, I_i, n,
                x_ptr, wg_row, wu_row, sg_row, su_row, lut,
                gcap, ucap, inv_gcap, inv_ucap, gamma_ptr, act_ptr);
          } else if (cnt <= 4) {
            mxfp8_w13_tile<4>(sg, lane, cnt, slp, 0, TOPK_i, G13, H2, I_i, n,
                x_ptr, wg_row, wu_row, sg_row, su_row, lut,
                gcap, ucap, inv_gcap, inv_ucap, gamma_ptr, act_ptr);
          } else {
            for (int c_base = 0; c_base < cnt; c_base += 8) {
              int cc = cnt - c_base;
              if (cc > 8) cc = 8;
              mxfp8_w13_tile<8>(sg, lane, cc, slp, c_base, TOPK_i, G13, H2, I_i, n,
                  x_ptr, wg_row, wu_row, sg_row, su_row, lut,
                  gcap, ucap, inv_gcap, inv_ucap, gamma_ptr, act_ptr);
            }
          }
        });
  });

  const uint32_t* __restrict__ act32_ptr = reinterpret_cast<const uint32_t*>(act.data_ptr());
  const uint8_t* __restrict__ w2_ptr = reinterpret_cast<const uint8_t*>(w2_fp8.data_ptr());
  const uint8_t* __restrict__ ws2_ptr = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());
  uint16_t* __restrict__ down_ptr = reinterpret_cast<uint16_t*>(down.data_ptr());

  const int G2 = static_cast<int>(I / 32);
  const int I2 = G2 * 16;
  const int num_h_wgs = static_cast<int>((H + SGS_PER_WG - 1) / SGS_PER_WG);
  const int H_i = static_cast<int>(H);

  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> e4m3_lut(sycl::range<1>(256), cgh);
    sycl::local_accessor<int32_t, 1> slots_s(sycl::range<1>(MAX_GRP_T), cgh);
    cgh.parallel_for<Mxfp8W2GroupedTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(num_h_wgs) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int u = static_cast<int>(item.get_group(0));
          if (u >= nu_ptr[0]) return;
          const int lid = static_cast<int>(item.get_local_id(1));
          e4m3_lut[lid] = e4m3fn_to_f32_scalar(static_cast<uint8_t>(lid));
          const int cnt = uc_ptr[u];
          if (lid < cnt) slots_s[lid] = us_ptr[u * MAX_GRP_T + lid];
          sycl::group_barrier(item.get_group());

          const int wg_h = static_cast<int>(item.get_group(1));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int h = wg_h * SGS_PER_WG + sg_id;
          if (h >= H_i) return;

          const int e = ue_ptr[u];
          const int64_t row = static_cast<int64_t>(e) * H_i + h;
          const uint16_t* w_row = reinterpret_cast<const uint16_t*>(w2_ptr + row * I);
          const uint8_t* s_row = ws2_ptr + row * G2;
          const float* lut = e4m3_lut.get_multi_ptr<sycl::access::decorated::no>().get();
          const int32_t* slp = slots_s.get_multi_ptr<sycl::access::decorated::no>().get();

          if (cnt == 1) {
            mxfp8_w2_tile<1>(sg, lane, 1, slp, 0, G2, I2, H_i, h,
                act32_ptr, w_row, s_row, lut, down_ptr);
          } else if (cnt <= 4) {
            mxfp8_w2_tile<4>(sg, lane, cnt, slp, 0, G2, I2, H_i, h,
                act32_ptr, w_row, s_row, lut, down_ptr);
          } else {
            for (int c_base = 0; c_base < cnt; c_base += 8) {
              int cc = cnt - c_base;
              if (cc > 8) cc = 8;
              mxfp8_w2_tile<8>(sg, lane, cc, slp, c_base, G2, I2, H_i, h,
                  act32_ptr, w_row, s_row, lut, down_ptr);
            }
          }
        });
  });

  launch_fast_combine(q, down_ptr, ids_ptr, reinterpret_cast<uint16_t*>(out.data_ptr()),
                      static_cast<int>(T), H_i, TOPK_i);
  return out;
}

// ============================================================================
// 8. High-bandwidth BF16 small-M GEMV
// ============================================================================
template <int TM>
static void launch_bf16_gemv(
    sycl::queue& q,
    const uint64_t* __restrict__ x_ptr,
    const uint64_t* __restrict__ w_ptr,
    uint16_t* __restrict__ y_ptr,
    int T_i, int N_i, int K4) {
  constexpr int SG = 16;
  constexpr int SGS_PER_WG = 8;
  constexpr int WG = SG * SGS_PER_WG;
  const int num_n_wgs = (N_i + SGS_PER_WG - 1) / SGS_PER_WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<Bf16GemvTag<TM>>(
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(num_n_wgs) * WG),
            sycl::range<1>(WG)),
        syclex::properties{syclex::sub_group_size<SG>, intelex::grf_size<128>},
        [=](sycl::nd_item<1> item) {
          const int wg_n = static_cast<int>(item.get_group(0));
          auto sg = item.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int n = wg_n * SGS_PER_WG + sg_id;
          if (n >= N_i) return;

          const uint64_t* w_row = w_ptr + static_cast<int64_t>(n) * K4;
          float acc[TM];
#pragma unroll
          for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

          for (int k = lane; k < K4; k += SG) {
            uint64_t wv = w_row[k];
            float w0 = bf16_to_f32(static_cast<uint16_t>(wv));
            float w1 = bf16_to_f32(static_cast<uint16_t>(wv >> 16));
            float w2 = bf16_to_f32(static_cast<uint16_t>(wv >> 32));
            float w3 = bf16_to_f32(static_cast<uint16_t>(wv >> 48));
#pragma unroll
            for (int t = 0; t < TM; ++t) {
              if (t < T_i) {
                uint64_t xv = x_ptr[static_cast<int64_t>(t) * K4 + k];
                acc[t] = sycl::fma(bf16_to_f32(static_cast<uint16_t>(xv)),       w0, acc[t]);
                acc[t] = sycl::fma(bf16_to_f32(static_cast<uint16_t>(xv >> 16)), w1, acc[t]);
                acc[t] = sycl::fma(bf16_to_f32(static_cast<uint16_t>(xv >> 32)), w2, acc[t]);
                acc[t] = sycl::fma(bf16_to_f32(static_cast<uint16_t>(xv >> 48)), w3, acc[t]);
              }
            }
          }
#pragma unroll
          for (int t = 0; t < TM; ++t) {
            if (t < T_i) {
              float sum = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
              if (lane == 0) {
                y_ptr[static_cast<int64_t>(t) * N_i + n] = f32_to_bf16_rn(sum);
              }
            }
          }
        });
  });
}

at::Tensor inkling2_bf16_gemv_xe2(const at::Tensor& x, const at::Tensor& w) {
  const int64_t T = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  TORCH_CHECK(K % 64 == 0 && T <= 8);
  at::Tensor y = at::empty({T, N}, x.options());
  if (T == 0) return y;

  const uint64_t* x_ptr = reinterpret_cast<const uint64_t*>(x.data_ptr());
  const uint64_t* w_ptr = reinterpret_cast<const uint64_t*>(w.data_ptr());
  uint16_t* y_ptr = reinterpret_cast<uint16_t*>(y.data_ptr());
  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  const int K4 = static_cast<int>(K / 4);
  if (T == 1) launch_bf16_gemv<1>(q, x_ptr, w_ptr, y_ptr, 1, static_cast<int>(N), K4);
  else if (T <= 4) launch_bf16_gemv<4>(q, x_ptr, w_ptr, y_ptr, static_cast<int>(T), static_cast<int>(N), K4);
  else launch_bf16_gemv<8>(q, x_ptr, w_ptr, y_ptr, static_cast<int>(T), static_cast<int>(N), K4);
  return y;
}

// ============================================================================
// 9. Fused short_conv + attn_res + rms_norm in ONE launch (D=2304, W=4, Q<=4)
//    1 WG of 256 threads per token (9 channels/thread = 2304 exact!).
// ============================================================================
at::Tensor inkling2_conv_mix_xe2(
    const at::Tensor& x,            // [T, D] bf16
    const at::Tensor& conv_weight,  // [D, 4] bf16
    at::Tensor& cache,              // [num_blocks, H, N, C_D] bf16
    const at::Tensor& positions,    // [T] i64
    const at::Tensor& block_table,  // [num_reqs, max_blocks] i32
    const at::Tensor& seq_idx,      // [T] i32
    const at::Tensor& slot_mapping, // [T] i64
    const at::Tensor& query_start,  // [T] i32
    int64_t stream_offset,
    int64_t stream_width,
    at::Tensor& conv_out,           // [T, D] bf16 (written)
    const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& addend,
    const at::Tensor& stack,        // [N_STACK, T, D] bf16
    const c10::optional<at::Tensor>& last,
    const at::Tensor& queries,      // [Q, D] f32
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps,
    double eps) {
  const int64_t T = conv_out.size(0);
  const int64_t D = conv_out.size(1);
  const int64_t N_STACK = stack.size(0);
  const int64_t Q = queries.size(0);
  const bool apply_norm = norm_weight.has_value();
  TORCH_CHECK(D == 2304 && conv_weight.size(1) == 4 && Q <= 4 && N_STACK <= 12);

  at::Tensor out = at::empty(
      {Q, T, D},
      x.options().dtype(apply_norm ? conv_out.scalar_type() : at::kFloat));
  if (T == 0) return out;

  const uint16_t* __restrict__ x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const uint16_t* __restrict__ cw_ptr = reinterpret_cast<const uint16_t*>(conv_weight.data_ptr());
  uint16_t* __restrict__ cache_ptr = reinterpret_cast<uint16_t*>(cache.data_ptr());
  const int64_t* __restrict__ pos_ptr = positions.data_ptr<int64_t>();
  const int32_t* __restrict__ bt_ptr = block_table.data_ptr<int32_t>();
  const int32_t* __restrict__ req_ptr = seq_idx.data_ptr<int32_t>();
  const int64_t* __restrict__ slot_ptr = slot_mapping.data_ptr<int64_t>();
  const int32_t* __restrict__ qstart_ptr = query_start.data_ptr<int32_t>();
  uint16_t* __restrict__ cout_ptr = reinterpret_cast<uint16_t*>(conv_out.data_ptr());
  const uint16_t* __restrict__ res_ptr = residual.has_value() ? reinterpret_cast<const uint16_t*>(residual->data_ptr()) : nullptr;
  const uint16_t* __restrict__ add_ptr = addend.has_value() ? reinterpret_cast<const uint16_t*>(addend->data_ptr()) : nullptr;
  const uint16_t* __restrict__ stack_ptr = reinterpret_cast<const uint16_t*>(stack.data_ptr());
  const uint16_t* __restrict__ last_ptr = last.has_value() ? reinterpret_cast<const uint16_t*>(last->data_ptr()) : nullptr;
  const float* __restrict__ q_ptr = queries.data_ptr<float>();
  const uint16_t* __restrict__ nw_ptr = apply_norm ? reinterpret_cast<const uint16_t*>(norm_weight->data_ptr()) : nullptr;
  void* out_ptr = out.data_ptr();

  const int64_t sx = x.stride(0);
  const int64_t sw0 = conv_weight.stride(0), sw1 = conv_weight.stride(1);
  const int64_t sc_blk = cache.stride(0), sc_h = cache.stride(1), sc_n = cache.stride(2);
  const int64_t sbt = block_table.stride(0);
  const int64_t sstack = stack.stride(0);
  const int max_blocks = static_cast<int>(block_table.size(1));
  const int N_blk = static_cast<int>(cache.size(2));
  const int H_c = static_cast<int>(cache.size(1));
  const int off_i = static_cast<int>(stream_offset);
  const int ws_i = static_cast<int>(stream_width);
  const float cscale = 0.44721359549995793f;  // 5^-0.5
  const float neps = static_cast<float>(norm_eps);
  const float aeps = static_cast<float>(eps);
  const int nstack_i = static_cast<int>(N_STACK);
  const int Q_i = static_cast<int>(Q);
  const int T_i = static_cast<int>(T);

  constexpr int WG = 256;
  constexpr int EPT = 9;  // 9 * 256 = 2304!

  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> inv_rms_s(sycl::range<1>(13), cgh);
    sycl::local_accessor<float, 1> logits_s(sycl::range<1>(52), cgh);
    sycl::local_accessor<float, 1> probs_s(sycl::range<1>(13), cgh);
    cgh.parallel_for<ConvMixTag>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(T) * WG), sycl::range<1>(WG)),
        syclex::properties{syclex::sub_group_size<16>, intelex::grf_size<128>},
        [=](sycl::nd_item<1> item) {
          const int t = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(0));
          auto grp = item.get_group();

          const int64_t slot = slot_ptr[t];
          const bool valid = slot >= 0;
          const int64_t pos = pos_ptr[t];
          const int req = req_ptr[t];
          const int qstart = qstart_ptr[t];
          const int64_t safe_slot = valid ? slot : 0;
          const int64_t dst_blk_off = (safe_slot / N_blk) * sc_blk + (safe_slot % N_blk) * sc_n;

          // Precompute block IDs for cached taps lag=1,2,3 (uniform across WG!)
          int64_t tap_blk_off[4];
          int tap_mode[4];  // 0=zero, 1=intra(x), 2=cache
          int tap_row[4];
          for (int k = 0; k < 4; ++k) {
            int lag = 3 - k;
            int64_t src = pos - lag;
            int row = t - lag;
            if (!valid || src < 0) {
              tap_mode[k] = 0; tap_row[k] = 0; tap_blk_off[k] = 0;
            } else if (row >= qstart) {
              tap_mode[k] = 1; tap_row[k] = row; tap_blk_off[k] = 0;
            } else {
              int lblk = static_cast<int>(src / N_blk);
              if (lblk >= max_blocks) lblk = max_blocks - 1;
              int64_t blk = bt_ptr[static_cast<int64_t>(req) * sbt + lblk];
              tap_mode[k] = 2; tap_row[k] = 0;
              tap_blk_off[k] = blk * sc_blk + (src % N_blk) * sc_n;
            }
          }

          // Step 1: short_conv + residual/addend update into conv_out AND keep source N_STACK in regs!
          float cur_src[EPT];
#pragma unroll
          for (int j = 0; j < EPT; ++j) {
            const int c = j * WG + lid;
            const int head = c / ws_i;
            const int ccol = (head < H_c ? head : H_c - 1) * sc_h + off_i + (c % ws_i);
            const uint16_t cur_bf16 = x_ptr[static_cast<int64_t>(t) * sx + c];
            if (valid) cache_ptr[dst_blk_off + ccol] = cur_bf16;

            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              float tv = 0.0f;
              if (tap_mode[k] == 1) {
                tv = bf16_to_f32(x_ptr[static_cast<int64_t>(tap_row[k]) * sx + c]);
              } else if (tap_mode[k] == 2) {
                tv = bf16_to_f32(cache_ptr[tap_blk_off[k] + ccol]);
              }
              float wv = bf16_to_f32(cw_ptr[static_cast<int64_t>(c) * sw0 + k * sw1]);
              acc = sycl::fma(tv, wv, acc);
            }
            uint16_t y_bf16 = f32_to_bf16_rn((acc + bf16_to_f32(cur_bf16)) * cscale);
            if (add_ptr != nullptr) {
              float a = bf16_to_f32(add_ptr[static_cast<int64_t>(t) * 2304 + c]);
              if (res_ptr != nullptr) {
                a = bf16_to_f32(res_ptr[static_cast<int64_t>(t) * 2304 + c]) + a;
              }
              y_bf16 = f32_to_bf16_rn(a + bf16_to_f32(y_bf16));
            }
            cout_ptr[static_cast<int64_t>(t) * 2304 + c] = y_bf16;
            float src_val = bf16_to_f32(y_bf16);
            if (last_ptr != nullptr) {
              src_val = bf16_to_f32(last_ptr[static_cast<int64_t>(t) * 2304 + c]) + src_val;
            }
            cur_src[j] = src_val;
          }

          // Step 2: AttnRes Pass 1 - inv_rms & dot products (stored in SLM -> 0 spills!)
          const int64_t row_off = static_cast<int64_t>(t) * 2304;
          for (int n = 0; n <= nstack_i; ++n) {
            float l_ss = 0.0f;
            float l_dot0 = 0.f, l_dot1 = 0.f, l_dot2 = 0.f, l_dot3 = 0.f;
            const uint16_t* sp = (n < nstack_i) ? (stack_ptr + static_cast<int64_t>(n) * sstack + row_off) : nullptr;
#pragma unroll
            for (int j = 0; j < EPT; ++j) {
              const int c = j * WG + lid;
              float xv = (n < nstack_i) ? bf16_to_f32(sp[c]) : cur_src[j];
              l_ss = sycl::fma(xv, xv, l_ss);
              l_dot0 = sycl::fma(q_ptr[c], xv, l_dot0);
              if (Q_i > 1) l_dot1 = sycl::fma(q_ptr[2304 + c], xv, l_dot1);
              if (Q_i > 2) l_dot2 = sycl::fma(q_ptr[4608 + c], xv, l_dot2);
              if (Q_i > 3) l_dot3 = sycl::fma(q_ptr[6912 + c], xv, l_dot3);
            }
            float g_ss = sycl::reduce_over_group(grp, l_ss, sycl::plus<float>());
            float rstd = sycl::rsqrt(sycl::fma(g_ss, 1.0f / 2304.0f, aeps));
            if (lid == 0) inv_rms_s[n] = rstd;
            float gd0 = sycl::reduce_over_group(grp, l_dot0, sycl::plus<float>());
            if (lid == 0) logits_s[n] = gd0 * rstd;
            if (Q_i > 1) {
              float gd1 = sycl::reduce_over_group(grp, l_dot1, sycl::plus<float>());
              if (lid == 0) logits_s[13 + n] = gd1 * rstd;
            }
            if (Q_i > 2) {
              float gd2 = sycl::reduce_over_group(grp, l_dot2, sycl::plus<float>());
              if (lid == 0) logits_s[26 + n] = gd2 * rstd;
            }
            if (Q_i > 3) {
              float gd3 = sycl::reduce_over_group(grp, l_dot3, sycl::plus<float>());
              if (lid == 0) logits_s[39 + n] = gd3 * rstd;
            }
          }
          sycl::group_barrier(grp);

          // Step 3: Softmax (in SLM by lid==0) + weighted mix + optional RMSNorm for each query qi
          for (int qi = 0; qi < Q_i; ++qi) {
            if (lid == 0) {
              float lmax = -std::numeric_limits<float>::infinity();
              for (int n = 0; n <= nstack_i; ++n) {
                float v = logits_s[qi * 13 + n];
                if (v > lmax) lmax = v;
              }
              float psum = 0.0f;
              for (int n = 0; n <= nstack_i; ++n) {
                float p = sycl::exp(logits_s[qi * 13 + n] - lmax);
                probs_s[n] = p;
                psum += p;
              }
              float inv_sum = 1.0f / psum;
              for (int n = 0; n <= nstack_i; ++n) {
                probs_s[n] = (probs_s[n] * inv_rms_s[n]) * inv_sum;
              }
            }
            sycl::group_barrier(grp);

            float mix[EPT];
            const float p_last = probs_s[nstack_i];
#pragma unroll
            for (int j = 0; j < EPT; ++j) mix[j] = p_last * cur_src[j];
            for (int n = 0; n < nstack_i; ++n) {
              const float pn = probs_s[n];
              const uint16_t* sp = stack_ptr + static_cast<int64_t>(n) * sstack + row_off;
#pragma unroll
              for (int j = 0; j < EPT; ++j) {
                mix[j] = sycl::fma(pn, bf16_to_f32(sp[j * WG + lid]), mix[j]);
              }
            }

            const int64_t out_base = static_cast<int64_t>(qi) * T_i * 2304 + row_off;
            if (apply_norm) {
              float l_ss = 0.0f;
#pragma unroll
              for (int j = 0; j < EPT; ++j) l_ss = sycl::fma(mix[j], mix[j], l_ss);
              float g_ss = sycl::reduce_over_group(grp, l_ss, sycl::plus<float>());
              float orstd = sycl::rsqrt(g_ss * (1.0f / 2304.0f) + neps);
              uint16_t* dst = reinterpret_cast<uint16_t*>(out_ptr) + out_base;
              const uint16_t* nw = nw_ptr + qi * 2304;
#pragma unroll
              for (int j = 0; j < EPT; ++j) {
                const int c = j * WG + lid;
                dst[c] = f32_to_bf16_rn(mix[j] * orstd * bf16_to_f32(nw[c]));
              }
            } else {
              float* dst = reinterpret_cast<float*>(out_ptr) + out_base;
#pragma unroll
              for (int j = 0; j < EPT; ++j) {
                dst[j * WG + lid] = mix[j];
              }
            }
          }
        });
  });

  return out;
}

// ============================================================================
// 10 & 11. Fused SYCL pair_rms_norm & blend_rms_norm for D=2304 (exact 256x9)
// ============================================================================
at::Tensor inkling2_pair_rms_norm_xe2(const at::Tensor& dest, const at::Tensor& message, double eps) {
  const int64_t S = message.size(0);
  const int64_t T = message.size(1);
  const int64_t D = message.size(2);
  TORCH_CHECK(D == 2304 && dest.scalar_type() == at::kFloat && message.scalar_type() == at::kFloat);
  at::Tensor out = at::empty({S, T, 2 * D}, message.options().dtype(at::kBFloat16));
  if (T == 0 || S == 0) return out;

  const float* __restrict__ d_ptr = dest.data_ptr<float>();
  const float* __restrict__ m_ptr = message.data_ptr<float>();
  uint16_t* __restrict__ o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  const int64_t s_dest = dest.stride(0);
  const int T_i = static_cast<int>(T);
  const float eps_f = static_cast<float>(eps);
  constexpr int WG = 256;
  constexpr int EPT = 9;

  auto& q = at::xpu::getCurrentXPUStream(message.device().index()).queue();
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<PairRmsNormTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(S), static_cast<size_t>(T) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<16>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int s = static_cast<int>(item.get_group(0));
          const int t = static_cast<int>(item.get_group(1));
          const int lid = static_cast<int>(item.get_local_id(1));
          auto grp = item.get_group();

          const float* dp = d_ptr + static_cast<int64_t>(s) * s_dest + static_cast<int64_t>(t) * 2304;
          const float* mp = m_ptr + (static_cast<int64_t>(s) * T_i + t) * 2304;
          float dv[EPT], mv[EPT];
          float ds = 0.0f, ms = 0.0f;
#pragma unroll
          for (int j = 0; j < EPT; ++j) {
            int c = j * WG + lid;
            float a = dp[c], b = mp[c];
            dv[j] = a; mv[j] = b;
            ds = sycl::fma(a, a, ds);
            ms = sycl::fma(b, b, ms);
          }
          float g_ds = sycl::reduce_over_group(grp, ds, sycl::plus<float>());
          float g_ms = sycl::reduce_over_group(grp, ms, sycl::plus<float>());
          float d_rstd = sycl::rsqrt(g_ds * (1.0f / 2304.0f) + eps_f);
          float m_rstd = sycl::rsqrt(g_ms * (1.0f / 2304.0f) + eps_f);
          uint16_t* op = o_ptr + (static_cast<int64_t>(s) * T_i + t) * 4608;
#pragma unroll
          for (int j = 0; j < EPT; ++j) {
            int c = j * WG + lid;
            op[c] = f32_to_bf16_rn(dv[j] * d_rstd);
            op[2304 + c] = f32_to_bf16_rn(mv[j] * m_rstd);
          }
        });
  });
  return out;
}

at::Tensor inkling2_blend_rms_norm_xe2(
    const at::Tensor& dest,
    const at::Tensor& message,
    const at::Tensor& gain_forget,
    const at::Tensor& norm_weight,
    double norm_eps) {
  const int64_t S = message.size(0);
  const int64_t T = message.size(1);
  const int64_t D = message.size(2);
  TORCH_CHECK(D == 2304 && dest.scalar_type() == at::kFloat && message.scalar_type() == at::kFloat);
  at::Tensor out = at::empty({S, T, D}, message.options().dtype(at::kBFloat16));
  if (T == 0 || S == 0) return out;

  const float* __restrict__ d_ptr = dest.data_ptr<float>();
  const float* __restrict__ m_ptr = message.data_ptr<float>();
  const float* __restrict__ gf_ptr = gain_forget.data_ptr<float>();
  const uint16_t* __restrict__ nw_ptr = reinterpret_cast<const uint16_t*>(norm_weight.data_ptr());
  uint16_t* __restrict__ o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  const int64_t s_dest = dest.stride(0);
  const int64_t s_nw = norm_weight.stride(0);
  const int T_i = static_cast<int>(T);
  const float eps_f = static_cast<float>(norm_eps);
  constexpr int WG = 256;
  constexpr int EPT = 9;

  auto& q = at::xpu::getCurrentXPUStream(message.device().index()).queue();
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<BlendRmsNormTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(S), static_cast<size_t>(T) * WG),
            sycl::range<2>(1, WG)),
        syclex::properties{syclex::sub_group_size<16>, intelex::grf_size<128>},
        [=](sycl::nd_item<2> item) {
          const int s = static_cast<int>(item.get_group(0));
          const int t = static_cast<int>(item.get_group(1));
          const int lid = static_cast<int>(item.get_local_id(1));
          auto grp = item.get_group();

          const int64_t row = static_cast<int64_t>(s) * T_i + t;
          const float* dp = d_ptr + static_cast<int64_t>(s) * s_dest + static_cast<int64_t>(t) * 2304;
          const float* mp = m_ptr + row * 2304;
          const float* gfp = gf_ptr + row * 4608;
          const uint16_t* nwp = nw_ptr + static_cast<int64_t>(s) * s_nw;
          float xv[EPT];
          float ss = 0.0f;
#pragma unroll
          for (int j = 0; j < EPT; ++j) {
            int c = j * WG + lid;
            float g = sycl::tanh(gfp[c]);
            float f = sycl::tanh(gfp[2304 + c]);
            float x = (1.0f - f) * dp[c] + g * mp[c];
            xv[j] = x;
            ss = sycl::fma(x, x, ss);
          }
          float g_ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
          float rstd = sycl::rsqrt(g_ss * (1.0f / 2304.0f) + eps_f);
          uint16_t* op = o_ptr + row * 2304;
#pragma unroll
          for (int j = 0; j < EPT; ++j) {
            int c = j * WG + lid;
            op[c] = f32_to_bf16_rn((xv[j] * rstd) * bf16_to_f32(nwp[c]));
          }
        });
  });
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_route", &inkling2_fused_route_xe2);
  m.def("nvfp4_w13_swiglu", &inkling2_nvfp4_w13_swiglu_xe2);
  m.def("nvfp4_w2_combine", &inkling2_nvfp4_w2_combine_xe2);
  m.def("nvfp4_moe_grouped", &inkling2_nvfp4_moe_grouped_xe2);
  m.def("mxfp8_w13_swiglu", &inkling2_mxfp8_w13_swiglu_xe2);
  m.def("mxfp8_w2_combine", &inkling2_mxfp8_w2_combine_xe2);
  m.def("mxfp8_moe_grouped", &inkling2_mxfp8_moe_grouped_xe2);
  m.def("bf16_gemv", &inkling2_bf16_gemv_xe2);
  m.def("conv_mix", &inkling2_conv_mix_xe2);
  m.def("pair_rms_norm", &inkling2_pair_rms_norm_xe2);
  m.def("blend_rms_norm", &inkling2_blend_rms_norm_xe2);
}
