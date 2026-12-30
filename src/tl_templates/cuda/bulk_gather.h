#pragma once

#include <cstring>

namespace tl {

namespace detail {

#if __CUDA_ARCH__ >= 800
template <int Policy>
__device__ __forceinline__ unsigned long long bulk_gather_l2_policy() {
  static_assert(Policy == 1 || Policy == 2);
  unsigned long long result;
  if constexpr (Policy == 1) {
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(result));
  } else {
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(result));
  }
  return result;
}
#endif

template <int Policy>
__device__ __forceinline__ uint4 bulk_gather_load128(const void *src) {
  uint4 v;
#if __CUDA_ARCH__ >= 800
  if constexpr (Policy != 0) {
    asm volatile(
        "ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(src), "l"(bulk_gather_l2_policy<Policy>())
        : "memory");
    return v;
  }
#endif
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src)
               : "memory");
  return v;
}

}  // namespace detail

// SM90+. A single producer gathers full rows into contiguous shared storage
// and submits a single bulk output. No tensor maps. Call once per CTA as
// the terminal operation of a 1D grid. Inputs and output must be disjoint,
// with 16-byte aligned payloads. IDs are valid signed indices in [-rows, rows).
// VectorIds additionally promises 16-byte ID alignment. Only full groups use
// wide ID loads; a trailing short group reads valid IDs only.
template <int RowBytes, int Group, int Policy = 0, bool VectorIds = false,
          class Index>
__device__ __forceinline__ void bulk_gather_rows(const Index *ids,
                                                 const void *table, void *out,
                                                 long long rows,
                                                 unsigned long long count) {
  static_assert(RowBytes > 0 && RowBytes % 16 == 0);
  static_assert(Group > 0 && Group <= (48 * 1024 - 128) / RowBytes);
  static_assert(Policy >= 0 && Policy <= 2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  static_assert(Group == 0, "bulk_gather_rows requires SM90+");
#else
  __shared__ __align__(128) unsigned char stage[RowBytes * Group];
  __shared__ unsigned long long barrier;
  unsigned long long first = static_cast<unsigned long long>(blockIdx.x) * Group;
  if (threadIdx.x || threadIdx.y || threadIdx.z || first >= count) {
    return;
  }
  unsigned n = Group;
  if (count % Group && count - first < Group) {
    n = static_cast<unsigned>(count - first);
  }
  const auto *src = static_cast<const unsigned char *>(table);
  auto *dst = static_cast<unsigned char *>(out) + first * RowBytes;
  static_assert(sizeof(Index) == 4 || sizeof(Index) == 8);
  constexpr int pack = 16 / sizeof(Index);
  Index raw[Group];
  if constexpr (VectorIds) {
    static_assert(Group % pack == 0,
                  "ID group must consist of complete 16-byte packs");
    if (n == Group) {
#pragma unroll
      for (int j = 0; j < Group; j += pack) {
        uint4 v = detail::bulk_gather_load128<Policy>(ids + first + j);
        std::memcpy(raw + j, &v, sizeof(v));
      }
    }
  }
  long long indices[Group];
#pragma unroll
  for (int j = 0; j < Group; ++j) {
    if (j < n) {
      long long id = (VectorIds && n == Group) ? raw[j] : ids[first + j];
      indices[j] = id < 0 ? id + rows : id;
    }
  }
  unsigned sm = __cvta_generic_to_shared(stage);
  unsigned mb = __cvta_generic_to_shared(&barrier);
  unsigned bytes = n * RowBytes;
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], 1;\n"
      "fence.proxy.async.shared::cta;\n"
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
      :
      : "r"(mb), "r"(bytes)
      : "memory");
#pragma unroll
  for (int j = 0; j < Group; ++j) {
    if (j < n) {
      auto p = src + indices[j] * RowBytes;
      if constexpr (Policy == 0) {
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
            "[%0], [%1], %2, [%3];"
            :
            : "r"(sm + j * RowBytes), "l"(p), "n"(RowBytes), "r"(mb)
            : "memory");
      } else {
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes."
            "L2::cache_hint [%0], [%1], %2, [%3], %4;"
            :
            : "r"(sm + j * RowBytes), "l"(p), "n"(RowBytes), "r"(mb),
              "l"(detail::bulk_gather_l2_policy<Policy>())
            : "memory");
      }
    }
  }
  // Both bulk operations access stage through the async proxy.
  asm volatile(
      "{ .reg .pred done;\n"
      "tl_gather_wait: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0;\n"
      "@!done bra tl_gather_wait;\n"
      "cp.async.bulk.global.shared::cta.bulk_group [%1], [%2], %3;\n"
      "cp.async.bulk.commit_group; cp.async.bulk.wait_group 0; }"
      :
      : "r"(mb), "l"(dst), "r"(sm), "r"(bytes)
      : "memory");
#endif
}

}  // namespace tl
