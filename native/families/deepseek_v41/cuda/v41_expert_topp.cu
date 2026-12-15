// Row-local routed-expert top-p pruning: see cuteafd_v41_expert_topp.h.
//
// One thread per row. The six routed weights of a row are visited in
// descending weight order (lower slot first on ties) until their running sum
// reaches `p` of the row's total; every later slot becomes a masked route
// (id UINT32_MAX, weight exactly 0), which the Spark route pack reads no
// weights for. The result depends only on the row's own weights, never on the
// wave, so a speculative verify row and the same row decoded alone prune
// identically.
#include "cuteafd_v41_expert_topp.h"
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kTopK = 6;

__global__ void expert_topp_kernel(uint32_t* ids, float* routing, int rows, float p, int renorm) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float w[kTopK];
  float total = 0.f;
#pragma unroll
  for (int slot = 0; slot < kTopK; ++slot) {
    w[slot] = routing[(size_t)row * kTopK + slot];
    total += w[slot];
  }
  if (!(total > 0.f)) return;
  int order[kTopK] = {0, 1, 2, 3, 4, 5};
#pragma unroll
  for (int i = 1; i < kTopK; ++i) {
    const int cur = order[i];
    int j = i - 1;
    while (j >= 0 && w[order[j]] < w[cur]) order[j + 1] = order[j], --j;
    order[j + 1] = cur;
  }
  const float target = p * total;
  bool keep[kTopK] = {};
  float kept = 0.f;
#pragma unroll
  for (int i = 0; i < kTopK; ++i) {
    keep[order[i]] = true;
    kept += w[order[i]];
    if (kept >= target) break;
  }
  const float factor = renorm ? total / kept : 1.f;
#pragma unroll
  for (int slot = 0; slot < kTopK; ++slot) {
    const size_t at = (size_t)row * kTopK + slot;
    if (keep[slot]) {
      routing[at] = w[slot] * factor;
    } else {
      ids[at] = UINT32_MAX;
      routing[at] = 0.f;
    }
  }
}
}  // namespace

extern "C" int32_t cuteafd_v41_expert_topp(uint32_t* ids, float* routing, int32_t rows,
    float p, int32_t renorm, void* stream) {
  if (rows < 1 || rows > 4096 || !(p > 0.f && p < 1.f) || (renorm != 0 && renorm != 1))
    return cudaErrorInvalidValue;
  if (!ids || !routing || reinterpret_cast<uintptr_t>(ids) % 4 || reinterpret_cast<uintptr_t>(routing) % 4)
    return cudaErrorInvalidValue;
  expert_topp_kernel<<<(rows + 127) / 128, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      ids, routing, rows, p, renorm);
  return cudaGetLastError();
}
