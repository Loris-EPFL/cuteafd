#include <cuda_runtime.h>
#include <math_constants.h>
#include <cooperative_groups.h>
#include <cub/block/block_radix_sort.cuh>
#include <stdint.h>
#include "cuteafd_v41_index_topk.h"

namespace {
namespace cg = cooperative_groups;

bool valid(const void* p, uint64_t n, uint64_t alignment) {
  const auto a = reinterpret_cast<uintptr_t>(p);
  return a && a % alignment == 0 && a <= UINTPTR_MAX - n;
}
bool disjoint(const void* a, uint64_t na, const void* b, uint64_t nb) {
  const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x + na <= y || y + nb <= x;
}

constexpr uint32_t FLAG_IMPLICIT = 1u;
constexpr uint32_t FLAG_PARTIAL = 2u;
constexpr uint32_t FLAG_ROW_BOUND = 4u;
constexpr uint32_t FLAG_BLOCKS = 8u;
constexpr uint32_t FLAG_FUSED = 16u;

// Ordered-float image matching the original encode(): 0 marks an excluded
// entry (position outside the limit, NaN or -inf). Both signed zeros compare
// equal; +inf and finite negatives/subnormals order bijectively.
__device__ __forceinline__ uint32_t image_of(float score) {
  if (isnan(score) || score == -CUDART_INF_F) return 0;
  const uint32_t bits = score == 0.f ? 0u : __float_as_uint(score);
  const uint32_t ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
  return ordered;
}

template <uint64_t Limit>
__device__ __forceinline__ uint64_t encode(float score, uint64_t pos) {
  if (pos >= Limit) return 0;
  const uint32_t image = image_of(score);
  if (!image) return 0;
  return (uint64_t(image) << 32) | uint32_t(~uint32_t(pos));
}

struct PosSource {
  const uint64_t* positions;
  const uint64_t* lengths;
  uint64_t begin;
  int width;
  uint32_t flags;
  __device__ uint64_t get(int row, int col) const {
    if (flags & FLAG_BLOCKS) {
      const int32_t* blocks = reinterpret_cast<const int32_t*>(positions);
      const uint64_t end = lengths ? lengths[row] : 0;
      const int32_t block = blocks[uint64_t(row) * 2048u + (col >> 3)];
      const uint64_t pos = uint64_t(uint32_t(block)) * 8u + uint64_t(col & 7);
      if (block < 0 || block >= 131072 || end > 1048576 || pos >= end) return UINT64_MAX;
      return pos;
    }
    if (flags & FLAG_IMPLICIT) {
      const uint64_t pos = begin + uint64_t(col);
      if ((flags & FLAG_ROW_BOUND) && lengths && pos >= lengths[row]) return UINT64_MAX;
      return pos;
    }
    const uint64_t pos = positions[uint64_t(row) * width + col];
    if ((flags & FLAG_ROW_BOUND) && lengths && pos >= lengths[row]) return UINT64_MAX;
    return pos;
  }
};

__device__ __forceinline__ int resolve_token_count(const uint64_t* lengths, int queries,
    uint64_t begin, int width, uint32_t flags) {
  if ((flags & FLAG_PARTIAL) && !(flags & FLAG_BLOCKS) && lengths) {
    const uint64_t max_length = lengths[queries];
    const uint64_t c = max_length > begin ? max_length - begin : 0;
    return int(c > uint64_t(width) ? uint64_t(width) : c);
  }
  return width;
}
__device__ __forceinline__ int resolve_block_count(const uint64_t* lengths, int queries,
    uint64_t begin, int blocks, uint32_t flags) {
  if ((flags & FLAG_PARTIAL) && lengths) {
    const uint64_t max_length = lengths[queries];
    const uint64_t c = max_length > begin ? max_length - begin : 0;
    const uint64_t cap = uint64_t(blocks) * 8u;
    const uint64_t clamped = c > cap ? cap : c;
    const uint64_t b = (clamped + 7u) >> 3;
    return int(b > uint64_t(blocks) ? uint64_t(blocks) : b);
  }
  return blocks;
}

template <int K> using Sort = cub::BlockRadixSort<uint64_t, 256, K / 128>;
template <int K, uint64_t Limit, bool BlocksCount>
__global__ void tiles(const float* scores, const uint64_t* positions, uint64_t* out,
    const uint64_t* lengths, int queries, int width, int blocks, uint64_t begin, uint32_t flags) {
  __shared__ typename Sort<K>::TempStorage storage;
  uint64_t keys[K / 128];
  const uint64_t row = blockIdx.y;
  const int count = BlocksCount ? resolve_block_count(lengths, queries, begin, width, flags)
                                : resolve_token_count(lengths, queries, begin, width, flags);
  const PosSource src{positions, lengths, begin, width, flags};
  #pragma unroll
  for (int i = 0; i < K / 128; ++i) {
    const int col = blockIdx.x * (2 * K) + threadIdx.x * (K / 128) + i;
    uint64_t key = 0;
    if (col < count) {
      const uint64_t pos = src.get(int(row), col);
      key = encode<Limit>(scores[row * uint64_t(width) + col], pos);
    }
    keys[i] = key;
  }
  Sort<K>(storage).SortDescending(keys);
  #pragma unroll
  for (int i = 0; i < K / 128; ++i) {
    const int rank = threadIdx.x * (K / 128) + i;
    if (rank < K) out[(row * uint64_t(blocks) + blockIdx.x) * uint64_t(K) + rank] = keys[i];
  }
}
template <int K>
__global__ void merge(const uint64_t* in, uint64_t* out, int in_blocks, int out_blocks) {
  // Each input run is already descending. Partition the merge at each
  // requested rank rather than sorting all 2K keys again. An unpaired
  // last run has no right input.
  const size_t left = 2 * blockIdx.x;
  const auto* src = in + (size_t(blockIdx.y) * in_blocks + left) * K;
  auto* dst = out + (size_t(blockIdx.y) * out_blocks + blockIdx.x) * K;
  if (left + 1 == in_blocks) {
    for (int i = threadIdx.x; i < K; i += blockDim.x) dst[i] = src[i];
    return;
  }
  __shared__ uint64_t runs[2 * K];
  for (int i = threadIdx.x; i < 2 * K; i += blockDim.x) runs[i] = src[i];
  __syncthreads();
  for (int rank = threadIdx.x; rank < K; rank += blockDim.x) {
    int lo = 0, hi = rank;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (runs[mid] >= runs[K + rank - mid - 1]) lo = mid + 1;
      else hi = mid;
    }
    const uint64_t a = runs[lo], b = runs[K + rank - lo];
    dst[rank] = a > b ? a : b;
  }
}
template <int K, uint64_t Limit, bool Direct, bool BlocksCount>
__global__ void finish(const uint64_t* selected, uint64_t* carry, int32_t* output, int reset,
    const float* scores, const uint64_t* positions, const uint64_t* lengths,
    int queries, int width, uint64_t begin, uint32_t flags) {
  __shared__ typename Sort<K>::TempStorage storage;
  uint64_t keys[K / 128];
  const uint64_t row = blockIdx.x;
  const int count = BlocksCount ? resolve_block_count(lengths, queries, begin, width, flags)
                                : resolve_token_count(lengths, queries, begin, width, flags);
  const PosSource src{positions, lengths, begin, width, flags};
  #pragma unroll
  for (int i = 0; i < K / 128; ++i) {
    const int col = threadIdx.x * (K / 128) + i;
    if constexpr (Direct) {
      if (col < count) {
        const uint64_t pos = src.get(int(row), col);
        keys[i] = encode<Limit>(scores[row * uint64_t(width) + col], pos);
      } else {
        keys[i] = (reset || col < K) ? 0 : carry[row * uint64_t(K) + col - K];
      }
    } else {
      keys[i] = col < K ? selected[row * uint64_t(K) + col]
                        : (reset ? 0 : carry[row * uint64_t(K) + col - K]);
    }
  }
  // Reduced tiles are already sorted. Only a continuation has a second run.
  if (Direct || !reset) Sort<K>(storage).SortDescending(keys);
  #pragma unroll
  for (int i = 0; i < K / 128; ++i) {
    const int rank = threadIdx.x * (K / 128) + i;
    if (rank < K) carry[row * uint64_t(K) + rank] = keys[i];
    // Rank-sort the selected logical positions with the same storage. Unselected
    // entries are UINT64_MAX, so only the first K outputs need publishing.
    keys[i] = rank < K && keys[i] != 0 ? uint32_t(~uint32_t(keys[i])) : UINT64_MAX;
  }
  __syncthreads();
  // Logical positions use only 20 (token) or 17 (block) bits. Include
  // one sentinel bit so UINT64_MAX sorts after every valid position.
  static_assert(Limit == 1048576 || Limit == 131072);
  Sort<K>(storage).Sort(keys, 0, Limit == 1048576 ? 21 : 18);
  #pragma unroll
  for (int i = 0; i < K / 128; ++i) {
    const int rank = threadIdx.x * (K / 128) + i;
    if (rank < K) output[row * uint64_t(K) + rank] = keys[i] == UINT64_MAX ? -1 : int32_t(keys[i]);
  }
}

template <int K, uint64_t Limit, bool BlocksCount>
int32_t select_cub(const float* scores, const uint64_t* positions,
    uint64_t* carry, void* scratch, uint64_t scratch_bytes, int32_t* output,
    const uint64_t* lengths, int32_t queries, int32_t candidates, int32_t stride,
    uint64_t begin, int32_t reset, uint32_t flags, void* stream) {
  if (queries < 1 || queries > 4096 || candidates < 1 || candidates > 16384 ||
      stride < 1 || stride > 16384 || candidates > stride || (reset != 0 && reset != 1))
    return cudaErrorInvalidValue;
  if (!BlocksCount && (flags & ~(FLAG_IMPLICIT | FLAG_PARTIAL | FLAG_ROW_BOUND | FLAG_BLOCKS)))
    return cudaErrorInvalidValue;
  if (BlocksCount && (flags & ~FLAG_PARTIAL))
    return cudaErrorInvalidValue;
  if ((flags & FLAG_IMPLICIT) && (flags & FLAG_BLOCKS)) return cudaErrorInvalidValue;
  const bool need_positions = !(flags & FLAG_IMPLICIT);
  const bool need_lengths = (flags & (FLAG_PARTIAL | FLAG_ROW_BOUND | FLAG_BLOCKS)) != 0;
  const int blocks = (candidates + 2 * K - 1) / (2 * K);
  const uint64_t count = uint64_t(queries) * uint64_t(stride);
  const uint64_t pos_elems = (flags & FLAG_BLOCKS) ? uint64_t(queries) * 2048u : count;
  const uint64_t pos_bytes = (flags & FLAG_BLOCKS) ? pos_elems * 4 : pos_elems * 8;
  const uint64_t half = uint64_t(queries) * blocks * K;
  const uint64_t bytes[] = {count * 4, pos_bytes, uint64_t(queries) * K * 8, half * 16,
      uint64_t(queries) * K * 4, uint64_t(queries) * 8 + ((flags & FLAG_PARTIAL) ? 8u : 0u)};
  const void* ptrs[] = {scores, positions, carry, scratch, output, lengths};
  const int alignment[] = {4, (flags & FLAG_BLOCKS) ? 4 : 8, 8, 8, 4, 8};
  if (scratch_bytes < bytes[3]) return cudaErrorInvalidValue;
  for (int i = 0; i < 6; ++i) {
    if (i == 1 && !need_positions) continue;
    if (i == 5 && !need_lengths) continue;
    if (!valid(ptrs[i], bytes[i], alignment[i])) return cudaErrorInvalidValue;
    for (int j = 0; j < i; ++j) {
      if (j == 1 && !need_positions) continue;
      if (j == 5 && !need_lengths) continue;
      if (!disjoint(ptrs[i], bytes[i], ptrs[j], bytes[j])) return cudaErrorInvalidValue;
    }
  }
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  // Fold a fitting tile directly into the publish sort. A continuation
  // reserves the second K keys for the carry from previous tiles.
  if (candidates <= K || (reset && candidates <= 2 * K)) {
    if constexpr (BlocksCount) {
      finish<K, Limit, true, true><<<queries, 256, 0, cuda_stream>>>(nullptr, carry, output, reset,
          scores, positions, lengths, queries, stride, begin, flags);
    } else {
      finish<K, Limit, true, false><<<queries, 256, 0, cuda_stream>>>(nullptr, carry, output, reset,
          scores, positions, lengths, queries, stride, begin, flags);
    }
    return cudaGetLastError();
  }
  auto* a = static_cast<uint64_t*>(scratch);
  auto* b = a + half;
  if constexpr (BlocksCount) {
    tiles<K, Limit, true><<<dim3(blocks, queries), 256, 0, cuda_stream>>>(scores, positions, a,
        lengths, queries, stride, blocks, begin, flags);
  } else {
    tiles<K, Limit, false><<<dim3(blocks, queries), 256, 0, cuda_stream>>>(scores, positions, a,
        lengths, queries, stride, blocks, begin, flags);
  }
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  for (int current = blocks; current > 1;) {
    const int next = (current + 1) / 2;
    merge<K><<<dim3(next, queries), 256, 0, cuda_stream>>>(a, b, current, next);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    auto* tmp = a; a = b; b = tmp; current = next;
  }
  if constexpr (BlocksCount) {
    finish<K, Limit, false, true><<<queries, 256, 0, cuda_stream>>>(a, carry, output, reset,
        nullptr, nullptr, lengths, queries, stride, begin, flags);
  } else {
    finish<K, Limit, false, false><<<queries, 256, 0, cuda_stream>>>(a, carry, output, reset,
        nullptr, nullptr, lengths, queries, stride, begin, flags);
  }
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Single-launch cluster radix select (F2/F3).
// ---------------------------------------------------------------------------
constexpr int NT = 512;
constexpr int NW = NT / 32;
constexpr unsigned FULL = 0xffffffffu;

struct RadixArgs {
  const float* scores;
  const uint64_t* positions;
  uint64_t* carry;
  int32_t* output;
  const uint64_t* lengths;
  uint64_t begin;
  int width;
  int queries;
  int k;
  int pos_bits;
  int ept;
  int reset;
  uint32_t flags;  // external FLAG_* bits plus FLAG_FUSED
};

__device__ int block_scan(int v, int* ws, int* total) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int x = v;
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(FULL, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) ws[w] = x;
  __syncthreads();
  if (w == 0) {
    int z = lane < NW ? ws[lane] : 0;
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(FULL, z, o);
      if (lane >= o) z += y;
    }
    if (lane < NW) ws[NW + lane] = z;
  }
  __syncthreads();
  const int pre = (w ? ws[NW + w - 1] : 0) + x - v;
  *total = ws[2 * NW - 1];
  __syncthreads();
  return pre;
}

__device__ __forceinline__ uint64_t sort_pos(uint64_t key, uint32_t mask) {
  return key ? ((~key) & mask) : UINT64_MAX;
}

__global__ void __launch_bounds__(NT, 1) radix_select_kernel(RadixArgs a) {
  cg::cluster_group cluster = cg::this_cluster();
  const int CL = int(cluster.num_blocks());
  const int rank = int(cluster.block_rank());
  const int row = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const int lane = tid & 31;
  const int K = a.k;
  const int SL = NT * a.ept;
  const int lo = rank * SL;
  const bool fused = (a.flags & FLAG_FUSED) != 0;
  const uint64_t limit = uint64_t(1) << a.pos_bits;
  const uint32_t pos_mask = (uint32_t(1) << a.pos_bits) - 1u;
  const int cap = fused ? ((a.width + 7) >> 3) : a.width;
  const int ncap = K + cap;
  const bool needs_end = fused || (a.flags & (FLAG_ROW_BOUND | FLAG_BLOCKS)) != 0;
  const uint64_t row_end = (needs_end && a.lengths) ? a.lengths[row] : UINT64_MAX;

  extern __shared__ uint64_t shared_u64[];
  uint64_t* keys = shared_u64;
  uint64_t* sel = shared_u64 + SL;
  __shared__ int hist[2][256];
  __shared__ int tot[256];
  __shared__ int ws[2 * NW];
  __shared__ int ex[4];
  __shared__ int dec[4];

  int count_t = cap;
  if (fused) {
    if ((a.flags & FLAG_PARTIAL) && a.lengths) {
      const uint64_t max_length = a.lengths[a.queries];
      const uint64_t c = max_length > a.begin ? max_length - a.begin : 0;
      const uint64_t clamped = c > uint64_t(a.width) ? uint64_t(a.width) : c;
      const uint64_t b = (clamped + 7u) >> 3;
      count_t = int(b > uint64_t(cap) ? uint64_t(cap) : b);
    }
  } else if ((a.flags & FLAG_PARTIAL) && !(a.flags & FLAG_BLOCKS) && a.lengths) {
    const uint64_t max_length = a.lengths[a.queries];
    const uint64_t c = max_length > a.begin ? max_length - a.begin : 0;
    count_t = int(c > uint64_t(a.width) ? uint64_t(a.width) : c);
  }

  for (int i = tid; i < SL; i += NT) {
    const int e = lo + i;
    uint64_t key = 0;
    if (e < ncap) {
      if (e < K) {
        if (!a.reset) key = a.carry[uint64_t(row) * uint64_t(K) + e];
      } else {
        const int c = e - K;
        if (c < count_t) {
          if (fused) {
            float maximum = -CUDART_INF_F;
            const bool meta = a.begin < 1048576 && (a.begin & 7) == 0 && row_end <= 1048576;
            const uint64_t pos = a.begin + uint64_t(c) * 8u;
            if (meta && pos < row_end && pos < 1048576) {
              const uint64_t id = pos / 8u;
              #pragma unroll
              for (int j = 0; j < 8; ++j) {
                const uint64_t p = pos + j;
                const int col = c * 8 + j;
                if (p < row_end && p < 1048576 && col < a.width)
                  maximum = fmaxf(maximum, a.scores[uint64_t(row) * uint64_t(a.width) + col]);
              }
              if (id == (row_end - 1) / 8u) maximum = CUDART_INF_F;
              const uint32_t image = image_of(maximum);
              if (image)
                key = (uint64_t(image) << a.pos_bits) |
                    (uint32_t(~uint32_t(id)) & pos_mask);
            }
          } else {
            uint64_t pos;
            if (a.flags & FLAG_BLOCKS) {
              const int32_t* blocks = reinterpret_cast<const int32_t*>(a.positions);
              const int32_t block = blocks[uint64_t(row) * 2048u + (c >> 3)];
              const uint64_t bp = uint64_t(uint32_t(block)) * 8u + uint64_t(c & 7);
              pos = (block >= 0 && block < 131072 && row_end <= 1048576 && bp < row_end)
                  ? bp : UINT64_MAX;
            } else if (a.flags & FLAG_IMPLICIT) {
              pos = a.begin + uint64_t(c);
            } else {
              pos = a.positions[uint64_t(row) * uint64_t(a.width) + c];
            }
            if (pos < limit && !((a.flags & FLAG_ROW_BOUND) && pos >= row_end)) {
              const uint32_t image = image_of(a.scores[uint64_t(row) * uint64_t(a.width) + c]);
              if (image)
                key = (uint64_t(image) << a.pos_bits) |
                    (uint32_t(~uint32_t(pos)) & pos_mask);
            }
          }
        }
      }
    }
    keys[i] = key;
  }
  __syncthreads();

  uint64_t prefix = 0, pmask = 0;
  int above = 0, quota_mode = 0;
  for (int p = 0; p < 7; ++p) {
    int* h = hist[p & 1];
    if (tid < 256) h[tid] = 0;
    __syncthreads();
    const int shift = 48 - 8 * p;
    for (int i0 = 0; i0 < SL; i0 += NT) {
      const uint64_t v = keys[i0 + tid];
      const bool m = v != 0 && (v & pmask) == prefix;
      const unsigned act = __ballot_sync(FULL, m);
      if (m) {
        const int d = int((v >> shift) & 255ull);
        const unsigned peers = __match_any_sync(act, d);
        if (lane == __ffs(peers) - 1) atomicAdd(&h[d], __popc(peers));
      }
    }
    cluster.sync();
    if (tid < 256) {
      int sum = 0;
      for (int x = 0; x < CL; ++x) sum += cluster.map_shared_rank(h, x)[tid];
      tot[tid] = sum;
    }
    __syncthreads();
    if (tid < 32) {
      int loc[8], run = 0;
      for (int x = 7; x >= 0; --x) { run += tot[tid * 8 + x]; loc[x] = run; }
      int suf = run;
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(FULL, suf, o);
        if (tid + o < 32) suf += y;
      }
      const int after = suf - run;
      int best = -1, bge = 0;
      for (int x = 7; x >= 0; --x)
        if (best < 0 && above + after + loc[x] >= K) { best = tid * 8 + x; bge = after + loc[x]; }
      const unsigned has = __ballot_sync(FULL, best >= 0);
      const int src = has ? 31 - __clz(has) : 0;
      const int dg = __shfl_sync(FULL, best, src);
      const int ge = __shfl_sync(FULL, bge, src);
      const int all = __shfl_sync(FULL, suf, 0);
      if (tid == 0) { dec[0] = dg; dec[1] = ge; dec[2] = all; }
    }
    __syncthreads();
    const int dg = dec[0], ge = dec[1], all = dec[2];
    if (p == 0 && all <= K) break;
    if (dg < 0) break;
    const int hd = tot[dg];
    above += ge - hd;
    prefix |= uint64_t(uint32_t(dg)) << shift;
    pmask |= uint64_t(255u) << shift;
    if (above + hd == K) break;
    if (p == 6) quota_mode = 1;
  }

  const int e0 = tid * a.ept;
  int eq = 0;
  for (int x = 0; x < a.ept; ++x) {
    const uint64_t v = keys[e0 + x];
    if (v != 0 && (v & pmask) == prefix) ++eq;
  }
  int teq = 0;
  const int pre_eq = block_scan(eq, ws, &teq);
  if (tid == 0) ex[0] = teq;
  cluster.sync();
  int eq_before = 0;
  for (int x = 0; x < rank; ++x) eq_before += cluster.map_shared_rank(ex, x)[0];
  int cta_quota = teq;
  if (quota_mode) {
    const int need = K - above;
    int rem = need - eq_before;
    if (rem < 0) rem = 0;
    cta_quota = rem < teq ? rem : teq;
  }
  int thread_quota = eq;
  if (quota_mode) {
    int rem = cta_quota - pre_eq;
    if (rem < 0) rem = 0;
    thread_quota = rem < eq ? rem : eq;
  }
  int sel_count = 0;
  {
    int er = 0;
    for (int x = 0; x < a.ept; ++x) {
      const uint64_t v = keys[e0 + x];
      if (v == 0) continue;
      const uint64_t mv = v & pmask;
      if (mv > prefix) ++sel_count;
      else if (mv == prefix) {
        if (er < thread_quota) ++sel_count;
        ++er;
      }
    }
  }
  int tsel = 0;
  const int pre_sel = block_scan(sel_count, ws, &tsel);
  if (tid == 0) ex[1] = tsel;
  cluster.sync();
  int base = 0, total = 0;
  for (int x = 0; x < CL; ++x) {
    const int t = cluster.map_shared_rank(ex, x)[1];
    if (x < rank) base += t;
    total += t;
  }
  uint64_t* sel0 = cluster.map_shared_rank(sel, 0);
  {
    int er = 0;
    int idx = base + pre_sel;
    for (int x = 0; x < a.ept; ++x) {
      const uint64_t v = keys[e0 + x];
      if (v == 0) continue;
      const uint64_t mv = v & pmask;
      bool take = mv > prefix;
      if (!take && mv == prefix) {
        take = er < thread_quota;
        ++er;
      }
      if (take) sel0[idx++] = v;
    }
  }
  cluster.sync();
  if (rank == 0) {
    for (int i = total + tid; i < K; i += NT) sel[i] = 0;
    __syncthreads();
    bool bad = false;
    for (int i = tid; i + 1 < total; i += NT) {
      const uint64_t pa = sort_pos(sel[i], pos_mask);
      const uint64_t pb = sort_pos(sel[i + 1], pos_mask);
      if (pa >= pb) bad = true;
    }
    if (__syncthreads_or(bad ? 1 : 0)) {
      // General explicit positions are not scan-ordered: sort by ascending
      // position with zero padding at the tail. Bitonic network over K (both
      // K values are powers of two).
      for (int kk = 2; kk <= K; kk <<= 1) {
        for (int j = kk >> 1; j > 0; j >>= 1) {
          for (int i = tid; i < K; i += NT) {
            const int ixj = i ^ j;
            if (ixj > i) {
              const bool dir = (i & kk) == 0;
              const uint64_t a = sel[i], b = sel[ixj];
              const uint64_t pa = sort_pos(a, pos_mask);
              const uint64_t pb = sort_pos(b, pos_mask);
              const bool lt_ab = pa < pb || (pa == pb && a < b);
              const bool lt_ba = pb < pa || (pb == pa && b < a);
              const bool swap = dir ? lt_ba : lt_ab;
              if (swap) { sel[i] = b; sel[ixj] = a; }
            }
          }
          __syncthreads();
        }
      }
    }
    int32_t* outrow = a.output + uint64_t(row) * uint64_t(K);
    uint64_t* carryrow = a.carry + uint64_t(row) * uint64_t(K);
    for (int i = tid; i < K; i += NT) {
      const uint64_t v = sel[i];
      outrow[i] = v ? int32_t((~v) & pos_mask) : -1;
      carryrow[i] = v;
    }
  }
  cluster.sync();
}

int32_t launch_radix(const RadixArgs& args, void* stream) {
  const bool fused = (args.flags & FLAG_FUSED) != 0;
  const int cap = fused ? ((args.width + 7) >> 3) : args.width;
  const int ncap = args.k + cap;
  int CL = 1;
  while (CL < 8 && (ncap + CL * NT * 4 - 1) / (CL * NT) > 4) CL <<= 1;
  const int ept = (ncap + CL * NT - 1) / (CL * NT);
  if (ept < 1 || ept > 8) return cudaErrorInvalidValue;
  RadixArgs a = args;
  a.ept = ept;
  const size_t smem = size_t(NT * ept + args.k) * sizeof(uint64_t);
  if (smem > 48 * 1024) return cudaErrorInvalidValue;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CL, args.queries, 1);
  cfg.blockDim = dim3(NT, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, radix_select_kernel, a);
}
}  // namespace

template <int K, uint64_t Limit>
static int32_t select(const float* scores, const uint64_t* positions,
    uint64_t* carry, void* scratch, uint64_t scratch_bytes, int32_t* output,
    int32_t queries, int32_t candidates, int32_t reset, void* stream) {
  if (queries < 1 || queries > 4096 || candidates < 1 || candidates > 16384 || (reset != 0 && reset != 1))
    return cudaErrorInvalidValue;
  const int blocks = (candidates + 2 * K - 1) / (2 * K);
  const uint64_t count = uint64_t(queries) * candidates, half = uint64_t(queries) * blocks * K;
  const uint64_t bytes[] = {count * 4, count * 8, uint64_t(queries) * K * 8, half * 16, uint64_t(queries) * K * 4};
  const void* ptrs[] = {scores, positions, carry, scratch, output};
  const int alignment[] = {4, 8, 8, 8, 4};
  if (scratch_bytes < bytes[3]) return cudaErrorInvalidValue;
  for (int i = 0; i < 5; ++i) {
    if (!valid(ptrs[i], bytes[i], alignment[i])) return cudaErrorInvalidValue;
    for (int j = 0; j < i; ++j) if (!disjoint(ptrs[i], bytes[i], ptrs[j], bytes[j])) return cudaErrorInvalidValue;
  }
  return select_cub<K, Limit, false>(scores, positions, carry, scratch, scratch_bytes, output,
      nullptr, queries, candidates, candidates, 0, reset, 0, stream);
}

extern "C" int32_t cuteafd_v41_index_top512(const float* scores, const uint64_t* positions,
    uint64_t* carry, void* scratch, uint64_t scratch_bytes, int32_t* output,
    int32_t queries, int32_t candidates, int32_t reset, void* stream) {
  return select<512, 1048576>(scores, positions, carry, scratch, scratch_bytes, output,
      queries, candidates, reset, stream);
}
extern "C" int32_t cuteafd_v41_index_top2048_blocks(const float* scores, const uint64_t* positions,
    uint64_t* carry, void* scratch, uint64_t scratch_bytes, int32_t* output,
    int32_t queries, int32_t candidates, int32_t reset, void* stream) {
  return select<2048, 131072>(scores, positions, carry, scratch, scratch_bytes, output,
      queries, candidates, reset, stream);
}

extern "C" int32_t cuteafd_v41_index_top512_ext(const float* scores, const uint64_t* positions,
    uint64_t* carry, void* scratch, uint64_t scratch_bytes, int32_t* output,
    const uint64_t* lengths, int32_t queries, int32_t width, uint64_t begin,
    int32_t reset, uint32_t flags, void* stream) {
  if (width < 1 || width > 16384) return cudaErrorInvalidValue;
  return select_cub<512, 1048576, false>(scores, positions, carry, scratch, scratch_bytes,
      output, lengths, queries, width, width, begin, reset, flags, stream);
}

extern "C" int32_t cuteafd_v41_index_top2048_blocks_ext(const float* scores, const uint64_t* positions,
    uint64_t* carry, void* scratch, uint64_t scratch_bytes, int32_t* output,
    const uint64_t* lengths, int32_t queries, int32_t blocks, uint64_t begin,
    int32_t reset, uint32_t flags, void* stream) {
  // Blocks always use explicit U64 ids; only partial counts are extended.
  if (blocks < 1 || blocks > 4096) return cudaErrorInvalidValue;
  return select_cub<2048, 131072, true>(scores, positions, carry, scratch, scratch_bytes,
      output, lengths, queries, blocks, blocks, begin, reset, flags, stream);
}

extern "C" int32_t cuteafd_v41_index_top512_radix(const float* scores, const uint64_t* positions,
    uint64_t* carry, int32_t* output, const uint64_t* lengths,
    int32_t queries, int32_t width, uint64_t begin, int32_t reset, uint32_t flags, void* stream) {
  if (queries < 1 || queries > 4096 || width < 1 || width > 16384 || (reset != 0 && reset != 1))
    return cudaErrorInvalidValue;
  if (flags & ~(FLAG_IMPLICIT | FLAG_PARTIAL | FLAG_ROW_BOUND | FLAG_BLOCKS))
    return cudaErrorInvalidValue;
  if ((flags & FLAG_IMPLICIT) && (flags & FLAG_BLOCKS)) return cudaErrorInvalidValue;
  if ((flags & FLAG_BLOCKS) && width > 16384) return cudaErrorInvalidValue;
  const bool need_positions = !(flags & FLAG_IMPLICIT);
  const bool need_lengths = (flags & (FLAG_PARTIAL | FLAG_ROW_BOUND | FLAG_BLOCKS)) != 0;
  const uint64_t count = uint64_t(queries) * uint64_t(width);
  const uint64_t pos_elems = (flags & FLAG_BLOCKS) ? uint64_t(queries) * 2048u : count;
  const uint64_t pos_bytes = (flags & FLAG_BLOCKS) ? pos_elems * 4 : pos_elems * 8;
  const uint64_t bytes[] = {count * 4, pos_bytes, uint64_t(queries) * 512u * 8,
      uint64_t(queries) * 512u * 4, uint64_t(queries) * 8 + ((flags & FLAG_PARTIAL) ? 8u : 0u)};
  const void* ptrs[] = {scores, positions, carry, output, lengths};
  const int alignment[] = {4, (flags & FLAG_BLOCKS) ? 4 : 8, 8, 4, 8};
  for (int i = 0; i < 5; ++i) {
    if (i == 1 && !need_positions) continue;
    if (i == 4 && !need_lengths) continue;
    if (!valid(ptrs[i], bytes[i], alignment[i])) return cudaErrorInvalidValue;
    for (int j = 0; j < i; ++j) {
      if (j == 1 && !need_positions) continue;
      if (j == 4 && !need_lengths) continue;
      if (!disjoint(ptrs[i], bytes[i], ptrs[j], bytes[j])) return cudaErrorInvalidValue;
    }
  }
  RadixArgs args{};
  args.scores = scores;
  args.positions = positions;
  args.carry = carry;
  args.output = output;
  args.lengths = lengths;
  args.begin = begin;
  args.width = width;
  args.queries = queries;
  args.k = 512;
  args.pos_bits = 20;
  args.reset = reset;
  args.flags = flags;
  return launch_radix(args, stream);
}

extern "C" int32_t cuteafd_v41_index_top2048_blocks_fused(const float* scores,
    const uint64_t* lengths, uint64_t* carry, int32_t* output,
    int32_t queries, int32_t width, uint64_t begin, int32_t reset, uint32_t flags, void* stream) {
  if (queries < 1 || queries > 4096 || width < 1 || width > 16384 || (reset != 0 && reset != 1))
    return cudaErrorInvalidValue;
  if (flags & ~(FLAG_PARTIAL | FLAG_ROW_BOUND)) return cudaErrorInvalidValue;
  const uint64_t count = uint64_t(queries) * uint64_t(width);
  const uint64_t bytes[] = {count * 4, uint64_t(queries) * 2048u * 8, uint64_t(queries) * 2048u * 4,
      uint64_t(queries) * 8 + ((flags & FLAG_PARTIAL) ? 8u : 0u)};
  const void* ptrs[] = {scores, carry, output, lengths};
  const int alignment[] = {4, 8, 4, 8};
  for (int i = 0; i < 4; ++i) {
    if (!valid(ptrs[i], bytes[i], alignment[i])) return cudaErrorInvalidValue;
    for (int j = 0; j < i; ++j)
      if (!disjoint(ptrs[i], bytes[i], ptrs[j], bytes[j])) return cudaErrorInvalidValue;
  }
  RadixArgs args{};
  args.scores = scores;
  args.positions = nullptr;
  args.carry = carry;
  args.output = output;
  args.lengths = lengths;
  args.begin = begin;
  args.width = width;
  args.queries = queries;
  args.k = 2048;
  args.pos_bits = 17;
  args.reset = reset;
  args.flags = flags | FLAG_FUSED;
  return launch_radix(args, stream);
}
