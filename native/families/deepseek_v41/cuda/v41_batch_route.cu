// Batch-aware expert re-routing (OEA-style): see cuteafd_v41_batch_route.h.
//
// One CTA per wave. Pass 1 collects the wave's core (the union of every row's
// top `keep` picks by biased score) into a shared 384-bit mask; pass 2 walks
// each row's top `pool` in rank order and fills the slots after `keep` with
// core members first, then with the row's own natural ranks. Warp-per-row:
// each lane owns 12 consecutive experts (384 = 32 x 12) kept in registers, so
// both passes cost one L2 read of the row's scores. The rule and its
// parameters (K0,KP,MINROWS) follow pico-dgx-ds4's DSGB10_OEA
// (engine/kernels/common.cuh router_row_oea); the weight sum keeps this
// engine's router order (rank order, then routed scale).
#include "cuteafd_v41_batch_route.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
constexpr int kExperts = 384;
constexpr int kPerLane = kExperts / 32;
constexpr int kWords = kExperts / 32;
constexpr int kTopK = 6;
constexpr int kMaxPool = 12;

// Ranked top-`count` of one row by biased activated score, lowest expert id on
// ties, exactly as the router's select kernels rank. `ids`/`scs` are broadcast
// to every lane; `scs` is the uncorrected activated score.
__device__ __forceinline__ void select_top(const float* scores, const float* correction,
    int row, int count, uint32_t* ids, float* scs) {
  const int lane = threadIdx.x & 31;
  float sc[kPerLane], key[kPerLane];
#pragma unroll
  for (int j = 0; j < kPerLane; ++j) {
    const int expert = lane + 32 * j;
    sc[j] = scores[(size_t)row * kExperts + expert];
    key[j] = sc[j] + correction[expert];
  }
  for (int rank = 0; rank < count; ++rank) {
    float best = -CUDART_INF_F;
    int best_j = 0;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j)
      if (key[j] > best) best = key[j], best_j = j;
    uint32_t best_id = best == -CUDART_INF_F ? UINT32_MAX : uint32_t(lane + 32 * best_j);
    for (int offset = 16; offset; offset >>= 1) {
      const float other = __shfl_down_sync(0xffffffffu, best, offset);
      const uint32_t other_id = __shfl_down_sync(0xffffffffu, best_id, offset);
      if (other > best || (other == best && other_id < best_id)) best = other, best_id = other_id;
    }
    best_id = __shfl_sync(0xffffffffu, best_id, 0);
    float selected = 0.f;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j)
      if (uint32_t(lane + 32 * j) == best_id) selected = sc[j], key[j] = -CUDART_INF_F;
    ids[rank] = best_id;
    scs[rank] = __shfl_sync(0xffffffffu, selected, best_id & 31);
  }
}

__global__ void __launch_bounds__(512) batch_route_kernel(float* scores, const float* bias,
    const float* bias_vl, const uint8_t* image_mask, uint32_t* ids, float* routing,
    int rows, int keep, int pool, float scale) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  __shared__ uint32_t core[kWords];
  if (tid < kWords) core[tid] = 0;
  __syncthreads();
  // Pass 1: every row's top `keep` joins the wave's core.
  for (int row = warp; row < rows; row += warps) {
    const float* correction = image_mask && image_mask[row] ? bias_vl : bias;
    uint32_t top[kMaxPool];
    float scs[kMaxPool];
    select_top(scores, correction, row, keep, top, scs);
    if (lane < keep && top[lane] < kExperts)
      atomicOr(&core[top[lane] >> 5], 1u << (top[lane] & 31));
  }
  __syncthreads();
  // Pass 2: keep the top `keep`, then prefer the core within the row's top
  // `pool`, then fall back to the row's ranked picks.
  for (int row = warp; row < rows; row += warps) {
    const float* correction = image_mask && image_mask[row] ? bias_vl : bias;
    uint32_t top[kMaxPool];
    float scs[kMaxPool];
    select_top(scores, correction, row, pool, top, scs);
    uint32_t chosen[kTopK] = {};
    float weight[kTopK] = {};
    int count = 0;
    for (int rank = 0; rank < keep; ++rank)
      chosen[count] = top[rank], weight[count] = scs[rank], ++count;
    if (lane == 0) {
      uint32_t used = 0;
      for (int rank = keep; rank < pool && count < kTopK; ++rank) {
        const uint32_t expert = top[rank];
        if (expert < kExperts && (core[expert >> 5] >> (expert & 31) & 1u)) {
          chosen[count] = expert, weight[count] = scs[rank], ++count;
          used |= 1u << rank;
        }
      }
      for (int rank = keep; rank < pool && count < kTopK; ++rank)
        if (!(used >> rank & 1u) && top[rank] < kExperts)
          chosen[count] = top[rank], weight[count] = scs[rank], ++count;
      // Unreachable with 384 finite keys (pool >= 6 fills all six slots); if a
      // row ever cannot be completed, keep its natural selection instead of
      // emitting a malformed one.
      if (count < kTopK) {
        for (int slot = 0; slot < kTopK; ++slot)
          chosen[slot] = top[slot], weight[slot] = scs[slot];
      }
      const float total = (((((weight[0] + weight[1]) + weight[2]) + weight[3])
          + weight[4]) + weight[5]) + 1e-20f;
      for (int slot = 0; slot < kTopK; ++slot) {
        ids[(size_t)row * kTopK + slot] = chosen[slot];
        routing[(size_t)row * kTopK + slot] = weight[slot] / total * scale;
      }
    }
    __syncwarp();
  }
}
}  // namespace

extern "C" int32_t cuteafd_v41_batch_route(float* scores, const float* bias,
    const float* bias_vl, const uint8_t* image_mask, uint32_t* ids, float* routing,
    int32_t rows, int32_t keep, int32_t pool, float scale, void* stream) {
  if (rows < 2 || rows > 4096 || keep < 1 || keep >= kTopK || pool < kTopK
      || pool > kMaxPool || !(scale > 0.f)) return cudaErrorInvalidValue;
  const void* planes[] = {scores, bias, bias_vl, ids, routing};
  for (const void* plane : planes)
    if (!plane || reinterpret_cast<uintptr_t>(plane) % 4) return cudaErrorInvalidValue;
  batch_route_kernel<<<1, 512, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      scores, bias, bias_vl, image_mask, ids, routing, rows, keep, pool, scale);
  return cudaGetLastError();
}
