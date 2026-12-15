// Row-local routed-expert top-p pruning: see cuteafd_v41_expert_topp.h.
//
// Mia's TensorFold semantics (router_gemv.cu prune_row, TF_DSV41_EXPERT_TOPP,
// backbone min_k=3, min_w=0, orig=0): one thread per row. The row's routed
// weights are ranked by weight fraction (lower slot first on ties); slot i is
// kept when the sum of the fractions ranked before it is below p, or when its
// rank is below three. A row that keeps every slot is returned untouched. The
// kept weights are renormalised to the routed scaling factor whose total the
// router writes (`scale`), and the dropped slots become masked routes (id
// UINT32_MAX, weight exactly 0), which the Spark route pack reads no weights
// for. The result depends only on the row's own weights, never on the wave, so
// a speculative verify row and the same row decoded alone prune identically.
#include "cuteafd_v41_expert_topp.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <cmath>

namespace {
constexpr int kTopK = 6;
constexpr int kMinK = 3;

__global__ void expert_topp_kernel(uint32_t* ids, float* routing, int rows, float p, float scale) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float w[kTopK];
  float total = 0.f;
#pragma unroll
  for (int slot = 0; slot < kTopK; ++slot) {
    w[slot] = routing[(size_t)row * kTopK + slot];
    total = __fadd_rn(total, w[slot]);
  }
  if (!(total > 0.f)) return;
  float f[kTopK];
#pragma unroll
  for (int i = 0; i < kTopK; ++i) f[i] = __fdiv_rn(w[i], total);
  int rank[kTopK];
#pragma unroll
  for (int i = 0; i < kTopK; ++i) {
    rank[i] = 0;
#pragma unroll
    for (int j = 0; j < kTopK; ++j)
      if (f[j] > f[i] || (f[j] == f[i] && j < i)) ++rank[i];
  }
  float excl[kTopK];
  float acc = 0.f;
#pragma unroll
  for (int r = 0; r < kTopK; ++r)
#pragma unroll
    for (int i = 0; i < kTopK; ++i)
      if (rank[i] == r) {
        excl[i] = acc;
        acc = __fadd_rn(acc, f[i]);
      }
  bool keep[kTopK];
  int live = 0;
  float kept = 0.f;
#pragma unroll
  for (int i = 0; i < kTopK; ++i) {
    keep[i] = excl[i] < p || rank[i] < kMinK;
    live += keep[i] ? 1 : 0;
    if (keep[i]) kept = __fadd_rn(kept, w[i]);
  }
  if (live >= kTopK) return;
#pragma unroll
  for (int slot = 0; slot < kTopK; ++slot) {
    const size_t at = (size_t)row * kTopK + slot;
    if (keep[slot]) {
      routing[at] = __fmul_rn(scale, __fdiv_rn(w[slot], kept));
    } else {
      ids[at] = UINT32_MAX;
      routing[at] = 0.f;
    }
  }
}
}  // namespace

extern "C" int32_t cuteafd_v41_expert_topp(uint32_t* ids, float* routing, int32_t rows,
    float p, float scale, void* stream) {
  if (rows < 1 || rows > 4096 || !(p > 0.f && p < 1.f) || !(scale > 0.f) || !std::isfinite(scale))
    return cudaErrorInvalidValue;
  if (!ids || !routing || reinterpret_cast<uintptr_t>(ids) % 4 || reinterpret_cast<uintptr_t>(routing) % 4)
    return cudaErrorInvalidValue;
  expert_topp_kernel<<<(rows + 127) / 128, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      ids, routing, rows, p, scale);
  return cudaGetLastError();
}
