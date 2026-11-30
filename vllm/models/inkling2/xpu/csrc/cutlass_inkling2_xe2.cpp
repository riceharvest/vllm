// SPDX-License-Identifier: Apache-2.0
// Intel Xe2 (BMG-G31 / Arc Pro B70) CUTLASS DPAS XMX Grouped GEMM for NVFP4 (gs=16)
// and MXFP8 (gs=32, row-major [E, N, K]) with optional per-expert outer_scale.

#define __SYCL_DISABLE_PARALLEL_FOR_RANGE_ROUNDING__ 1

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cute/tensor.hpp>
#include <cute/util/compat.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/numeric_types.h"
#include "cutlass/platform/platform.h"

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace InklingCutlassXe2 {

using namespace cute;

enum class BQuantKind {
  NVFP4_GS16,   // float_e2m1_t weights [E, N, K/2], float8_e4m3fn scales [E, N, K/16], float32 outer [E]
  MXFP8_GS32,   // float_e4m3_t weights [E, N, K],   uint8 UE8M0 scales [E, N, K/32]
};

static inline float e4m3fn_u8_to_f32(uint8_t sb) {
  uint32_t sign = static_cast<uint32_t>(sb & 0x80u) << 24;
  uint32_t exp = (sb >> 3) & 0xFu;
  uint32_t mant = sb & 0x7u;
  if (exp != 0u) {
    uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return sycl::bit_cast<float>(bits);
  }
  float v = static_cast<float>(mant) * (1.0f / 512.0f);
  return (sb & 0x80u) ? -v : v;
}

static inline float ue8m0_u8_to_f32(uint8_t e) {
  uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
  return sycl::bit_cast<float>(bits);
}

template <typename TB>
CUTE_DEVICE TB apply_scale(TB& x, float& y) {
  uint16_t z = sycl::bit_cast<uint16_t>(x);
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm("{\n"
      ".decl Z_BF16 v_type=G type=BF num_elts=16 alias=<%0,0>\n"
      ".decl Y_FP32 v_type=G type=F num_elts=16 alias=<%1,0>\n"
      "mul (M1, 16) Z_BF16(0,0)<1> Z_BF16(0,0)<1;1,0> Y_FP32(0,0)<1;1,0>\n"
      "}\n"
      : "+rw"(z)
      : "rw"(y));
#else
  (void)y;
#endif
  return sycl::bit_cast<TB>(z);
}

struct PolicyM8 {
  using WGTile = Shape<_8, _64, _32>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
  using GmemTiledCopyA = void;
  using GmemTiledCopyB = void;
  using GmemTiledCopyD = void;
};

struct PolicyM16 {
  using WGTile = Shape<_16, _64, _32>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
  using GmemTiledCopyA = void;
  using GmemTiledCopyB = void;
  using GmemTiledCopyD = void;
};

struct PolicyM32 {
  using WGTile = Shape<_32, _64, _32>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
  using GmemTiledCopyA = void;
  using GmemTiledCopyB = void;
  using GmemTiledCopyD = void;
};

struct PolicyLargeW4 {
  using WGTile = Shape<_128, _256, _32>;
  using SGLayout = Layout<Shape<_4, _8, _1>, Stride<_8, _1, _0>>;
  using GmemTiledCopyA = void;
  using GmemTiledCopyB = void;
  using GmemTiledCopyD = XE_STORE_2D<16, 8, 32>;
};

struct PolicyLargeW8 {
  using WGTile = Shape<_128, _128, _32>;
  using SGLayout = Layout<Shape<_4, _4, _1>, Stride<_4, _1, _0>>;
  using GmemTiledCopyA = void;
  using GmemTiledCopyB = void;
  using GmemTiledCopyD = XE_STORE_2D<16, 8, 32>;
};

template <typename T>
CUTE_DEVICE auto make_rm_tensor(T* ptr, int r, int c) {
  return make_tensor(
      make_gmem_ptr(ptr), make_layout(make_shape(r, c), make_stride(c, _1{})));
}

template <
    class GmemTiledCopyA,
    class GmemTiledCopyB,
    class GmemTiledCopyD,
    BQuantKind QKIND,
    class ATensor,
    class BTensor,
    class DTensor,
    class TiledMMA>
CUTE_DEVICE void xe2_blockscaled_tile(
    ATensor const& A,       // (M, K) bf16 row-major
    BTensor const& B,       // (N, K) e2m1 or e4m3 row-major
    const uint8_t* Scales,  // (N, K/gs) uint8
    const float* e4m3_lut,  // 256-entry SLM LUT for NVFP4 (nullptr for MXFP8)
    float outer_scale,
    DTensor& C,             // (M, N) bf16 row-major
    Coord<int, int, cute::Underscore, int> blk_coord,
    TiledMMA const& mma) {
  static constexpr int group_size = (QKIND == BQuantKind::NVFP4_GS16) ? 16 : 32;
  static constexpr int sg_local_range = 16;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto wg_m = get<0>(blk_coord);
  auto wg_n = get<1>(blk_coord);
  int local_id = item.get_local_linear_id();

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor cC = make_identity_tensor(C.shape());

  auto wg_tile = mma.tile_mnk();
  auto wg_coord = make_coord(wg_m, wg_n, 0);

  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gC = local_tile(cC, wg_tile, wg_coord, Step<_1, _1, X>{});

  auto copy_a = get_block_2d_copy_A<GmemTiledCopyA>(mma, A);
  auto copy_b = get_block_2d_copy_B<GmemTiledCopyB>(mma, B);
  auto copy_c = get_block_2d_copy_D<GmemTiledCopyD>(mma, C);

  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);
  auto thr_copy_c = copy_c.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB = thr_copy_b.partition_S(gB);

  auto tCrC = thr_mma.partition_sg_fragment_C(gC);
  auto tCrC_out = thr_copy_c.partition_sg_fragment_S(gC);
  auto tCgC = thr_copy_c.partition_D(gC);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b = make_block_2d_prefetch(copy_b);

  auto thr_prefetch_A = prefetch_a.get_slice(local_id);
  auto thr_prefetch_B = prefetch_b.get_slice(local_id);

  auto pAgA = thr_prefetch_A.partition_S(gA);
  auto pBgB = thr_prefetch_B.partition_S(gB);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  static constexpr int prefetch_dist = 6;

  static constexpr auto ATOM_N = get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto tile_n = get<1>(wg_tile);
  static constexpr auto tile_k = get<2>(wg_tile);  // 32
  static constexpr auto SG_N = tile_n / ATOM_N;

  static constexpr auto thr_N = get<1>(tCrB.shape());
  static constexpr auto thr_K = get<2>(tCrB.shape());  // 2 for tile_k=32, DPAS K=16
  static constexpr auto channel_num = get<0>(get<0>(tCrB.shape()));

  int k_tile_count = ceil_div(shape<1>(A), tile_k);
  int k_tile_prefetch = 0;

  int n_tile_start = wg_n * tile_n;
  int sg_local_n_coord = cutlass::get_sub_group_id() % ATOM_N;
  int sg_local_id = cutlass::get_sub_group_local_id();
  int n_sg_start = sg_local_n_coord * SG_N;
  int group_num = get<1>(A.shape()) / group_size;
  int x_idx = sg_local_id / channel_num;

  float scales0[thr_N * channel_num];
  float scales1[thr_N * channel_num];

  clear(tCrC);

  CUTE_UNROLL
  for (; k_tile_prefetch < prefetch_dist; k_tile_prefetch++) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
  }

  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
    barrier_arrive(barrier_scope);

    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);

    if constexpr (QKIND == BQuantKind::NVFP4_GS16) {
      // tile_k=32 spans two gs=16 groups: single uint16 load + SLM E4M3 LUT!
      int g0 = k_tile * 2;
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < thr_N; ++n) {
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < channel_num; ++c) {
          int real_idx = x_idx + c * (sg_local_range / channel_num);
          int sg_local_n = n * sg_local_range + real_idx;
          int64_t soff = static_cast<int64_t>(n_tile_start + n_sg_start + sg_local_n) * group_num + g0;
          uint16_t spair = *reinterpret_cast<const uint16_t*>(Scales + soff);
          scales0[n * channel_num + c] = e4m3_lut[spair & 0xFFu];
          scales1[n * channel_num + c] = e4m3_lut[spair >> 8];
        }
      }
    } else {
      // MXFP8 gs=32: one group per k_tile
      int g0 = k_tile;
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < thr_N; ++n) {
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < channel_num; ++c) {
          int real_idx = x_idx + c * (sg_local_range / channel_num);
          int sg_local_n = n * sg_local_range + real_idx;
          int64_t soff = static_cast<int64_t>(n_tile_start + n_sg_start + sg_local_n) * group_num + g0;
          scales0[n * channel_num + c] = ue8m0_u8_to_f32(Scales[soff]);
        }
      }
    }

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }

    reorder(tArA, tCrA);
    reorder(tBrB, tCrB);

    if constexpr (QKIND == BQuantKind::NVFP4_GS16) {
      static_assert(thr_K == 2, "NVFP4_GS16 with tile_k=32 expects thr_K == 2");
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < thr_N; ++n) {
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < channel_num; ++c) {
          auto sub0 = tCrB(cute::tuple(c, _), n, 0);
          auto sub1 = tCrB(cute::tuple(c, _), n, 1);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < sub0.size(); ++i) {
            sub0[i] = apply_scale(sub0[i], scales0[n * channel_num + c]);
            sub1[i] = apply_scale(sub1[i], scales1[n * channel_num + c]);
          }
        }
      }
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < thr_N; ++n) {
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < channel_num; ++c) {
          auto sub = tCrB(cute::tuple(c, _), n, _);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < sub.size(); ++i) {
            sub[i] = apply_scale(sub[i], scales0[n * channel_num + c]);
          }
        }
      }
    }

    cute::gemm(mma, tCrA, tCrB, tCrC);
    barrier_wait(barrier_scope);
  }

  if constexpr (QKIND == BQuantKind::NVFP4_GS16) {
    if (outer_scale != 1.0f) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tCrC.size(); ++i) {
        tCrC(i) *= outer_scale;
      }
    }
  }

  reorder(tCrC, tCrC_out);
  copy(copy_c, tCrC_out, tCgC);
}

template <class Policy, BQuantKind QKIND>
class Ink2CutlassTag;
class FastSortSmallTag;
class FastGatherXTag;
class FastSwigluTag;
class FastCombineSrc2DstTag;

static inline float bf16_to_f32_s(uint16_t b) {
  return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}
static inline uint16_t f32_to_bf16_s(float x) {
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

static void launch_fast_sort_small(
    sycl::queue& q,
    const int32_t* ids_ptr,
    const float* wts_ptr,
    int32_t* rpe_ptr,
    int32_t* perm_ptr,
    int32_t* src2dst_ptr,
    float* sgam_ptr,
    int32_t* atomics_ptr,
    int R,
    int E) {
  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int32_t, 1> ids_s(sycl::range<1>(128), cgh);
    sycl::local_accessor<float, 1> wts_s(sycl::range<1>(128), cgh);
    sycl::local_accessor<int32_t, 1> cnt_s(sycl::range<1>(256), cgh);
    sycl::local_accessor<int32_t, 1> cur_s(sycl::range<1>(256), cgh);
    sycl::local_accessor<int32_t, 1> perm_s(sycl::range<1>(128), cgh);
    sycl::local_accessor<int32_t, 1> s2d_s(sycl::range<1>(128), cgh);
    sycl::local_accessor<float, 1> sg_s(sycl::range<1>(128), cgh);
    cgh.parallel_for<FastSortSmallTag>(
        sycl::nd_range<1>(sycl::range<1>(128), sycl::range<1>(128)),
        [=](sycl::nd_item<1> item) {
          const int lid = static_cast<int>(item.get_local_id(0));
          for (int e = lid; e < E; e += 128) cnt_s[e] = 0;
          if (lid < R) {
            ids_s[lid] = ids_ptr[lid];
            wts_s[lid] = wts_ptr[lid];
            perm_s[lid] = 0;
            sg_s[lid] = 0.0f;
          }
          if (lid < 2) atomics_ptr[lid] = 0;
          sycl::group_barrier(item.get_group());
          if (lid == 0) {
            for (int r = 0; r < R; ++r) {
              int e = ids_s[r];
              if (e >= 0 && e < E) cnt_s[e] += 1;
            }
            int acc = 0;
            for (int e = 0; e < E; ++e) {
              cur_s[e] = acc;
              acc += cnt_s[e];
            }
            for (int r = 0; r < R; ++r) {
              int e = ids_s[r];
              if (e >= 0 && e < E) {
                int dst = cur_s[e]++;
                perm_s[dst] = r;
                s2d_s[r] = dst;
                sg_s[dst] = wts_s[r];
              } else {
                s2d_s[r] = -1;
              }
            }
          }
          sycl::group_barrier(item.get_group());
          for (int e = lid; e < E; e += 128) rpe_ptr[e] = cnt_s[e];
          if (lid < R) {
            perm_ptr[lid] = perm_s[lid];
            src2dst_ptr[lid] = s2d_s[lid];
            sgam_ptr[lid] = sg_s[lid];
          }
        });
  });
}

static void launch_fast_gather_x(
    sycl::queue& q,
    const uint64_t* __restrict__ x_ptr,
    const int32_t* __restrict__ perm_ptr,
    uint64_t* __restrict__ x_sorted_ptr,
    int R,
    int H4,
    int TOPK) {
  constexpr int WG = 256;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<FastGatherXTag>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(R), WG), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> item) {
          const int r = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(1));
          const int t = perm_ptr[r] / TOPK;
          const uint64_t* src = x_ptr + static_cast<int64_t>(t) * H4;
          uint64_t* dst = x_sorted_ptr + static_cast<int64_t>(r) * H4;
          for (int k = lid; k < H4; k += WG) dst[k] = src[k];
        });
  });
}

static void launch_fast_swiglu(
    sycl::queue& q,
    const uint32_t* __restrict__ gu_ptr,  // pairs of (gate, up) bf16
    const float* __restrict__ sgam_ptr,
    uint16_t* __restrict__ act_ptr,
    int R,
    int I,
    float gcap,
    float ucap) {
  constexpr int WG = 256;
  const float inv_g = (gcap > 0.0f) ? (1.0f / gcap) : 0.0f;
  const float inv_u = (ucap > 0.0f) ? (1.0f / ucap) : 0.0f;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<FastSwigluTag>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(R), WG), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> item) {
          const int r = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(1));
          const float gam = sgam_ptr[r];
          const uint32_t* src = gu_ptr + static_cast<int64_t>(r) * I;
          uint16_t* dst = act_ptr + static_cast<int64_t>(r) * I;
          for (int i = lid; i < I; i += WG) {
            uint32_t p = src[i];
            float gv = bf16_to_f32_s(static_cast<uint16_t>(p));
            float uv = bf16_to_f32_s(static_cast<uint16_t>(p >> 16));
            float sig = 1.0f / (1.0f + sycl::exp(-gv));
            if (gcap > 0.0f) gv = gcap * sycl::tanh(gv * inv_g);
            if (ucap > 0.0f) uv = ucap * sycl::tanh(uv * inv_u);
            dst[i] = f32_to_bf16_s(((gv * sig) * uv) * gam);
          }
        });
  });
}

static void launch_fast_combine_s2d(
    sycl::queue& q,
    const uint16_t* __restrict__ down_ptr,
    const int32_t* __restrict__ src2dst_ptr,
    uint16_t* __restrict__ out_ptr,
    int T,
    int H,
    int TOPK) {
  constexpr int WG = 256;
  const int num_h_wgs = (H + WG - 1) / WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<FastCombineSrc2DstTag>(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(num_h_wgs) * WG),
            sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> item) {
          const int t = static_cast<int>(item.get_group(0));
          const int h = static_cast<int>(item.get_global_id(1));
          if (h >= H) return;
          float acc = 0.0f;
          for (int s = 0; s < TOPK; ++s) {
            int dst = src2dst_ptr[t * TOPK + s];
            if (dst >= 0) {
              acc += bf16_to_f32_s(down_ptr[static_cast<int64_t>(dst) * H + h]);
            }
          }
          out_ptr[static_cast<int64_t>(t) * H + h] = f32_to_bf16_s(acc);
        });
  });
}

template <class Policy, BQuantKind QKIND>
void launch_grouped_gemm(
    sycl::queue& stream,
    const bfloat16_t* activations,
    const uint8_t* weights,
    const uint8_t* scales,
    const float* outer_scales,
    bfloat16_t* outputs,
    const int* rows_per_expert,
    int num_experts,
    int gemm_n,
    int gemm_k,
    int32_t* atomic_buffer) {
  auto op = XE_DPAS_TT<8, float, bfloat16_t>{};
  using WGTile = typename Policy::WGTile;
  using SGLayout = typename Policy::SGLayout;
  using MMA = typename TiledMMAHelper<MMA_Atom<decltype(op)>, Layout<WGTile>, SGLayout>::TiledMMA;
  auto mma = MMA{};

  int sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  auto MaxThreadsPerWorkgroup = size(mma);
  static constexpr int MaxThreadsPerSM = 512;

  sycl::range<3> local(1, 1, MaxThreadsPerWorkgroup);
  sycl::range<3> global(1, sm_count * MaxThreadsPerSM / MaxThreadsPerWorkgroup, 1);

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties kernel_props{syclex::sub_group_size<16>, intelex::grf_size<256>};

  using GmemTiledCopyA = typename Policy::GmemTiledCopyA;
  using GmemTiledCopyB = typename Policy::GmemTiledCopyB;
  using GmemTiledCopyD = typename Policy::GmemTiledCopyD;

  stream.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int32_t, 1> slm_mem_const(sycl::range<1>(1), cgh);
    sycl::local_accessor<float, 1> e4m3_lut_acc(sycl::range<1>(256), cgh);
    cgh.parallel_for<Ink2CutlassTag<Policy, QKIND>>(
        sycl::nd_range<3>{global * local, local},
        kernel_props,
        [=](auto) {
          auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
          auto wg_tile = mma.tile_mnk();
          int wg_tile_m = get<0>(wg_tile);
          int wg_tile_n = get<1>(wg_tile);

          int group_id = item.get_group_linear_id();
          int gemm_n_pad = (gemm_n + wg_tile_n - 1) / wg_tile_n * wg_tile_n;
          int group_m_id = (group_id * wg_tile_n) / gemm_n_pad;
          int group_range = item.get_group_range(1);
          int local_id = item.get_local_linear_id();
          int wg_size = static_cast<int>(item.get_local_range().size());

          int32_t* slm_mem = slm_mem_const.template get_multi_ptr<sycl::access::decorated::no>().get();
          float* e4m3_lut = e4m3_lut_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
          if constexpr (QKIND == BQuantKind::NVFP4_GS16) {
            for (int idx = local_id; idx < 256; idx += wg_size) {
              e4m3_lut[idx] = e4m3fn_u8_to_f32(static_cast<uint8_t>(idx));
            }
            sycl::group_barrier(item.get_group());
          }

          int pre_rows = 0;
          int pre_tiles = 0;
          constexpr int group_size = (QKIND == BQuantKind::NVFP4_GS16) ? 16 : 32;

          for (int i = 0; i < num_experts; ++i) {
            int gemm_m = rows_per_expert[i];
            int cumsum_rows = pre_rows + gemm_m;
            int cumsum_tiles = (gemm_m + wg_tile_m - 1) / wg_tile_m + pre_tiles;
            if (group_m_id >= cumsum_tiles) {
              pre_rows = cumsum_rows;
              pre_tiles = cumsum_tiles;
              continue;
            }

            int64_t nk = static_cast<int64_t>(gemm_n) * static_cast<int64_t>(gemm_k);
            int64_t b_off = (QKIND == BQuantKind::NVFP4_GS16) ? (static_cast<int64_t>(i) * nk / 2) : (static_cast<int64_t>(i) * nk);
            int64_t s_off = static_cast<int64_t>(i) * nk / group_size;

            const bfloat16_t* ptr_A = activations + static_cast<int64_t>(pre_rows) * gemm_k;
            const uint8_t* ptr_B = weights + b_off;
            const uint8_t* ptr_S = scales + s_off;
            bfloat16_t* ptr_D = outputs + static_cast<int64_t>(pre_rows) * gemm_n;
            float outer = (outer_scales != nullptr) ? outer_scales[i] : 1.0f;

            auto A_tensor = make_rm_tensor<const bfloat16_t>(ptr_A, gemm_m, gemm_k);
            auto B_tensor = [&]() {
              if constexpr (QKIND == BQuantKind::NVFP4_GS16) {
                return make_rm_tensor<float_e2m1_t>(
                    reinterpret_cast<float_e2m1_t*>(const_cast<uint8_t*>(ptr_B)), gemm_n, gemm_k);
              } else {
                return make_rm_tensor<float_e4m3_t>(
                    reinterpret_cast<float_e4m3_t*>(const_cast<uint8_t*>(ptr_B)), gemm_n, gemm_k);
              }
            }();
            auto D_tensor = make_rm_tensor<bfloat16_t>(ptr_D, gemm_m, gemm_n);

            while (group_m_id < cumsum_tiles) {
              int n_coord = (group_id * wg_tile_n) % gemm_n_pad / wg_tile_n;
              int m_coord = group_m_id - pre_tiles;
              auto tile_coord = make_coord(m_coord, n_coord, _, 0);

              xe2_blockscaled_tile<GmemTiledCopyA, GmemTiledCopyB, GmemTiledCopyD, QKIND>(
                  A_tensor, B_tensor, ptr_S, e4m3_lut, outer, D_tensor, tile_coord, mma);

              if (local_id == 0) {
                slm_mem[0] = cutlass::atomicAdd(atomic_buffer, 1);
              }
              sycl::group_barrier(item.get_group());
              group_id = group_range + slm_mem[0];
              group_m_id = (group_id * wg_tile_n) / gemm_n_pad;
            }
            pre_rows = cumsum_rows;
            pre_tiles = cumsum_tiles;
          }
        });
  });
}

}  // namespace InklingCutlassXe2

at::Tensor cutlass_nvfp4_grouped_gemm(
    const at::Tensor& A,
    const at::Tensor& B_packed,
    const at::Tensor& B_scale,
    const at::Tensor& B_outer,
    const at::Tensor& rows_per_expert) {
  const int64_t M = A.size(0);
  const int64_t K = A.size(1);
  const int64_t E = B_packed.size(0);
  const int64_t N = B_packed.size(1);
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 && A.is_contiguous());
  TORCH_CHECK(B_packed.is_contiguous() && B_scale.is_contiguous() && B_outer.is_contiguous());
  TORCH_CHECK(K % 32 == 0 && N % 16 == 0);

  at::Tensor D = at::empty({M, N}, A.options());
  if (M == 0) return D;

  at::Tensor atomic_buf = at::zeros({1}, A.options().dtype(at::kInt));
  auto& q = at::xpu::getCurrentXPUStream(A.device().index()).queue();
  const int avg_m = static_cast<int>(M / E);

  auto* a_p = reinterpret_cast<const cutlass::bfloat16_t*>(A.data_ptr());
  auto* b_p = reinterpret_cast<const uint8_t*>(B_packed.data_ptr());
  auto* s_p = reinterpret_cast<const uint8_t*>(B_scale.data_ptr());
  auto* o_p = B_outer.data_ptr<float>();
  auto* d_p = reinterpret_cast<cutlass::bfloat16_t*>(D.data_ptr());
  auto* rpe = rows_per_expert.data_ptr<int>();
  auto* ab = atomic_buf.data_ptr<int32_t>();

  using namespace InklingCutlassXe2;
  if (avg_m <= 4) {
    launch_grouped_gemm<PolicyM8, BQuantKind::NVFP4_GS16>(q, a_p, b_p, s_p, o_p, d_p, rpe, E, N, K, ab);
  } else if (avg_m <= 8) {
    launch_grouped_gemm<PolicyM16, BQuantKind::NVFP4_GS16>(q, a_p, b_p, s_p, o_p, d_p, rpe, E, N, K, ab);
  } else if (avg_m <= 32) {
    launch_grouped_gemm<PolicyM32, BQuantKind::NVFP4_GS16>(q, a_p, b_p, s_p, o_p, d_p, rpe, E, N, K, ab);
  } else {
    launch_grouped_gemm<PolicyLargeW8, BQuantKind::NVFP4_GS16>(q, a_p, b_p, s_p, o_p, d_p, rpe, E, N, K, ab);
  }
  return D;
}

at::Tensor cutlass_mxfp8_grouped_gemm(
    const at::Tensor& A,
    const at::Tensor& B_fp8,
    const at::Tensor& B_scale,
    const at::Tensor& rows_per_expert) {
  const int64_t M = A.size(0);
  const int64_t K = A.size(1);
  const int64_t E = B_fp8.size(0);
  const int64_t N = B_fp8.size(1);
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 && A.is_contiguous());
  TORCH_CHECK(B_fp8.is_contiguous() && B_scale.is_contiguous());
  TORCH_CHECK(K % 32 == 0 && N % 16 == 0);

  at::Tensor D = at::empty({M, N}, A.options());
  if (M == 0) return D;

  at::Tensor atomic_buf = at::zeros({1}, A.options().dtype(at::kInt));
  auto& q = at::xpu::getCurrentXPUStream(A.device().index()).queue();
  const int avg_m = static_cast<int>(M / E);

  auto* a_p = reinterpret_cast<const cutlass::bfloat16_t*>(A.data_ptr());
  auto* b_p = reinterpret_cast<const uint8_t*>(B_fp8.data_ptr());
  auto* s_p = reinterpret_cast<const uint8_t*>(B_scale.data_ptr());
  auto* d_p = reinterpret_cast<cutlass::bfloat16_t*>(D.data_ptr());
  auto* rpe = rows_per_expert.data_ptr<int>();
  auto* ab = atomic_buf.data_ptr<int32_t>();

  using namespace InklingCutlassXe2;
  if (avg_m <= 4) {
    launch_grouped_gemm<PolicyM8, BQuantKind::MXFP8_GS32>(q, a_p, b_p, s_p, nullptr, d_p, rpe, E, N, K, ab);
  } else if (avg_m <= 8) {
    launch_grouped_gemm<PolicyM16, BQuantKind::MXFP8_GS32>(q, a_p, b_p, s_p, nullptr, d_p, rpe, E, N, K, ab);
  } else if (avg_m <= 32) {
    launch_grouped_gemm<PolicyM32, BQuantKind::MXFP8_GS32>(q, a_p, b_p, s_p, nullptr, d_p, rpe, E, N, K, ab);
  } else {
    launch_grouped_gemm<PolicyLargeW8, BQuantKind::MXFP8_GS32>(q, a_p, b_p, s_p, nullptr, d_p, rpe, E, N, K, ab);
  }
  return D;
}

at::Tensor cutlass_nvfp4_moe_decode(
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
  TORCH_CHECK(R <= 128 && E <= 256 && H % 32 == 0 && I % 32 == 0);

  at::Tensor out = at::empty({T, H}, x.options());
  if (T == 0) return out;

  auto opts_i32 = x.options().dtype(at::kInt);
  auto opts_f32 = x.options().dtype(at::kFloat);
  at::Tensor rpe = at::empty({E}, opts_i32);
  at::Tensor perm = at::empty({R}, opts_i32);
  at::Tensor src2dst = at::empty({R}, opts_i32);
  at::Tensor sgam = at::empty({R}, opts_f32);
  at::Tensor x_sorted = at::empty({R, H}, x.options());
  at::Tensor gate_up = at::empty({R, two_I}, x.options());
  at::Tensor act = at::empty({R, I}, x.options());
  at::Tensor down = at::empty({R, H}, x.options());
  at::Tensor atomics = at::empty({2}, opts_i32);

  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  using namespace InklingCutlassXe2;

  launch_fast_sort_small(
      q, ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
      rpe.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),
      src2dst.data_ptr<int32_t>(), sgam.data_ptr<float>(),
      atomics.data_ptr<int32_t>(),
      static_cast<int>(R), static_cast<int>(E));

  launch_fast_gather_x(
      q, reinterpret_cast<const uint64_t*>(x.data_ptr()),
      perm.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(x_sorted.data_ptr()),
      static_cast<int>(R), static_cast<int>(H / 4), static_cast<int>(TOPK));

  launch_grouped_gemm<PolicyM8, BQuantKind::NVFP4_GS16>(
      q,
      reinterpret_cast<const cutlass::bfloat16_t*>(x_sorted.data_ptr()),
      reinterpret_cast<const uint8_t*>(w13_packed.data_ptr()),
      reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
      w13_outer.data_ptr<float>(),
      reinterpret_cast<cutlass::bfloat16_t*>(gate_up.data_ptr()),
      rpe.data_ptr<int>(), E, two_I, H, atomics.data_ptr<int32_t>());

  launch_fast_swiglu(
      q, reinterpret_cast<const uint32_t*>(gate_up.data_ptr()),
      sgam.data_ptr<float>(), reinterpret_cast<uint16_t*>(act.data_ptr()),
      static_cast<int>(R), static_cast<int>(I),
      static_cast<float>(gate_cap), static_cast<float>(up_cap));

  launch_grouped_gemm<PolicyM8, BQuantKind::NVFP4_GS16>(
      q,
      reinterpret_cast<const cutlass::bfloat16_t*>(act.data_ptr()),
      reinterpret_cast<const uint8_t*>(w2_packed.data_ptr()),
      reinterpret_cast<const uint8_t*>(w2_scale.data_ptr()),
      w2_outer.data_ptr<float>(),
      reinterpret_cast<cutlass::bfloat16_t*>(down.data_ptr()),
      rpe.data_ptr<int>(), E, H, I, atomics.data_ptr<int32_t>() + 1);

  launch_fast_combine_s2d(
      q, reinterpret_cast<const uint16_t*>(down.data_ptr()),
      src2dst.data_ptr<int32_t>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
      static_cast<int>(T), static_cast<int>(H), static_cast<int>(TOPK));

  return out;
}

at::Tensor cutlass_mxfp8_moe_decode(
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
  TORCH_CHECK(R <= 128 && E <= 256 && H % 32 == 0 && I % 32 == 0);

  at::Tensor out = at::empty({T, H}, x.options());
  if (T == 0) return out;

  auto opts_i32 = x.options().dtype(at::kInt);
  auto opts_f32 = x.options().dtype(at::kFloat);
  at::Tensor rpe = at::empty({E}, opts_i32);
  at::Tensor perm = at::empty({R}, opts_i32);
  at::Tensor src2dst = at::empty({R}, opts_i32);
  at::Tensor sgam = at::empty({R}, opts_f32);
  at::Tensor x_sorted = at::empty({R, H}, x.options());
  at::Tensor gate_up = at::empty({R, two_I}, x.options());
  at::Tensor act = at::empty({R, I}, x.options());
  at::Tensor down = at::empty({R, H}, x.options());
  at::Tensor atomics = at::empty({2}, opts_i32);

  auto& q = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  using namespace InklingCutlassXe2;

  launch_fast_sort_small(
      q, ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
      rpe.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),
      src2dst.data_ptr<int32_t>(), sgam.data_ptr<float>(),
      atomics.data_ptr<int32_t>(),
      static_cast<int>(R), static_cast<int>(E));

  launch_fast_gather_x(
      q, reinterpret_cast<const uint64_t*>(x.data_ptr()),
      perm.data_ptr<int32_t>(), reinterpret_cast<uint64_t*>(x_sorted.data_ptr()),
      static_cast<int>(R), static_cast<int>(H / 4), static_cast<int>(TOPK));

  launch_grouped_gemm<PolicyM8, BQuantKind::MXFP8_GS32>(
      q,
      reinterpret_cast<const cutlass::bfloat16_t*>(x_sorted.data_ptr()),
      reinterpret_cast<const uint8_t*>(w13_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
      nullptr,
      reinterpret_cast<cutlass::bfloat16_t*>(gate_up.data_ptr()),
      rpe.data_ptr<int>(), E, two_I, H, atomics.data_ptr<int32_t>());

  launch_fast_swiglu(
      q, reinterpret_cast<const uint32_t*>(gate_up.data_ptr()),
      sgam.data_ptr<float>(), reinterpret_cast<uint16_t*>(act.data_ptr()),
      static_cast<int>(R), static_cast<int>(I),
      static_cast<float>(gate_cap), static_cast<float>(up_cap));

  launch_grouped_gemm<PolicyM8, BQuantKind::MXFP8_GS32>(
      q,
      reinterpret_cast<const cutlass::bfloat16_t*>(act.data_ptr()),
      reinterpret_cast<const uint8_t*>(w2_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(w2_scale.data_ptr()),
      nullptr,
      reinterpret_cast<cutlass::bfloat16_t*>(down.data_ptr()),
      rpe.data_ptr<int>(), E, H, I, atomics.data_ptr<int32_t>() + 1);

  launch_fast_combine_s2d(
      q, reinterpret_cast<const uint16_t*>(down.data_ptr()),
      src2dst.data_ptr<int32_t>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
      static_cast<int>(T), static_cast<int>(H), static_cast<int>(TOPK));

  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nvfp4_grouped_gemm", &cutlass_nvfp4_grouped_gemm);
  m.def("mxfp8_grouped_gemm", &cutlass_mxfp8_grouped_gemm);
  m.def("nvfp4_moe_decode", &cutlass_nvfp4_moe_decode);
  m.def("mxfp8_moe_decode", &cutlass_mxfp8_moe_decode);
}
