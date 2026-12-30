#pragma once

#include <cstring>

namespace tl {

// SM80+. Reduce absolute values without unpacking to FP32. Intermediate
// signs are unspecified. Both lanes must be finalized before integer REDUX.
// Inputs may include signed zero and infinities but must be non-NaN.
template <bool BF16>
__device__ __forceinline__ unsigned amax_pair(unsigned a, unsigned b) {
  unsigned r;
#if __CUDA_ARCH__ >= 860
  if constexpr (BF16) {
    asm("max.xorsign.abs.bf16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b));
  } else {
    asm("max.xorsign.abs.f16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b));
  }
#else
  a &= 0x7fff7fffu;
  b &= 0x7fff7fffu;
  if constexpr (BF16) {
    asm("max.bf16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b));
  } else {
    asm("max.f16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b));
  }
#endif
  return r;
}

template <bool BF16>
__device__ __forceinline__ unsigned amax8(uint4 v) {
  return amax_pair<BF16>(amax_pair<BF16>(v.x, v.y), amax_pair<BF16>(v.z, v.w));
}

__device__ __forceinline__ unsigned amax_bits(unsigned pair) {
  return ::max(pair & 0x7fffu, (pair >> 16) & 0x7fffu);
}

template <int Count, bool BF16, int Chains>
__device__ __forceinline__ float local_absmax(const void *values) {
  static_assert(Count > 0 && Count % 2 == 0);
  static_assert(Chains > 0 && Chains <= Count / 2 && !(Chains & (Chains - 1)));
  // Collapse all four words of one aligned global load together so
  // its four destination registers can die before the next strip.
  constexpr bool packs = Count % 8 == 0 && Count / 8 >= Chains;
  constexpr int width = packs ? 16 : 4;
  unsigned acc[Chains];
#pragma unroll
  for (int i = 0; i < Count * 2 / width; ++i) {
    const char *ptr = static_cast<const char *>(values) + width * i;
    unsigned v;
    if constexpr (packs) {
      uint4 pack;
      std::memcpy(&pack, ptr, 16);
      v = amax8<BF16>(pack);
    } else {
      std::memcpy(&v, ptr, 4);
    }
    if (i < Chains) {
      acc[i] = v;
    } else {
      acc[i % Chains] = amax_pair<BF16>(acc[i % Chains], v);
    }
  }
#pragma unroll
  for (int step = Chains / 2; step; step >>= 1) {
#pragma unroll
    for (int i = 0; i < step; ++i) {
      acc[i] = amax_pair<BF16>(acc[i], acc[i + step]);
    }
  }
  unsigned bits = amax_bits(acc[0]);
  if constexpr (BF16) {
    return __uint_as_float(bits << 16);
  }
  float r;
  asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(static_cast<unsigned short>(bits)));
  return r;
}

// A full CTA, one nondivergent call per reduction. Magnitude bits order
// FP32 numerically. Any NaN propagates, including a signaling NaN.
template <int Threads, bool SingleUse = false, bool Flat = false>
__device__ __forceinline__ float block_absmax_f32(float x) {
  static_assert(Threads >= 32 && Threads <= 1024 && Threads % 32 == 0);
#if __CUDA_ARCH__ >= 800
  constexpr unsigned warps = Threads / 32;
  unsigned w = __reduce_max_sync(~0u, __float_as_uint(x) & 0x7fffffffu);
  if constexpr (warps == 1) {
    return __uint_as_float(w);
  }
  unsigned t =
      Flat ? threadIdx.x
           : threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  __shared__ unsigned partial[warps];
  if ((t & 31) == 0) {
    partial[t >> 5] = w;
  }
  __syncthreads();
  unsigned v = partial[(t & 31) % warps];
  if constexpr (!SingleUse) {
    __syncthreads();
  }
  return __uint_as_float(__reduce_max_sync(~0u, v));
#else
  static_assert(Threads == 0, "block_absmax_f32 needs SM80+");
  return x;
#endif
}

}  // namespace tl
