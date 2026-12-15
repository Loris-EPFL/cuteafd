// Self-test for the opt-in row-local expert top-p pruning kernel: the device
// result must match an independent host model of the contract, prune a row
// from its own weights only (never the wave), keep at least one expert, keep
// the row total with renormalisation and mask the rest as UINT32_MAX / 0.0.
#include "cuteafd_v41_expert_topp.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {
constexpr int kTopK = 6;

void check(bool value, const char* what) {
  if (!value) { std::fprintf(stderr, "FAIL %s\n", what); std::abort(); }
}
void ok(cudaError_t value, const char* what) { check(value == cudaSuccess, what); }

// Host model: descending weight, lower slot first on ties; keep until the
// running sum reaches p of the total.
void reference(std::vector<uint32_t>& ids, std::vector<float>& w, int rows, float p, bool renorm) {
  for (int row = 0; row < rows; ++row) {
    float* x = &w[(size_t)row * kTopK];
    uint32_t* id = &ids[(size_t)row * kTopK];
    float total = 0.f;
    for (int s = 0; s < kTopK; ++s) total += x[s];
    int order[kTopK];
    std::iota(order, order + kTopK, 0);
    std::stable_sort(order, order + kTopK, [&](int a, int b) { return x[a] > x[b]; });
    bool keep[kTopK] = {};
    float kept = 0.f;
    for (int i = 0; i < kTopK; ++i) {
      keep[order[i]] = true;
      kept += x[order[i]];
      if (kept >= p * total) break;
    }
    const float factor = renorm ? total / kept : 1.f;
    for (int s = 0; s < kTopK; ++s) {
      if (keep[s]) x[s] *= factor;
      else id[s] = UINT32_MAX, x[s] = 0.f;
    }
  }
}

struct Wave {
  std::vector<uint32_t> ids;
  std::vector<float> weights;
};

// Router-shaped rows: six distinct ids, weights normalised to the 1.5 scale,
// some rows deliberately flat or tied.
Wave make_wave(int rows, uint32_t seed) {
  Wave wave;
  wave.ids.resize((size_t)rows * kTopK);
  wave.weights.resize((size_t)rows * kTopK);
  uint32_t state = seed;
  auto next = [&state] { state = state * 1664525u + 1013904223u; return (state >> 8) / float(1 << 24); };
  for (int row = 0; row < rows; ++row) {
    float raw[kTopK], total = 0.f;
    for (int s = 0; s < kTopK; ++s) {
      wave.ids[(size_t)row * kTopK + s] = uint32_t(row * 7 + s * 61) % 384;
      raw[s] = row % 5 == 0 ? 1.f : (row % 7 == 0 && s < 3 ? 2.f : 0.05f + next() * next() * 2.f);
      total += raw[s];
    }
    for (int s = 0; s < kTopK; ++s) wave.weights[(size_t)row * kTopK + s] = raw[s] / total * 1.5f;
  }
  return wave;
}

Wave run_device(const Wave& in, int rows, float p, int renorm, int32_t* status) {
  uint32_t* ids = nullptr;
  float* w = nullptr;
  ok(cudaMalloc(&ids, in.ids.size() * 4), "alloc ids");
  ok(cudaMalloc(&w, in.weights.size() * 4), "alloc weights");
  ok(cudaMemcpy(ids, in.ids.data(), in.ids.size() * 4, cudaMemcpyHostToDevice), "h2d ids");
  ok(cudaMemcpy(w, in.weights.data(), in.weights.size() * 4, cudaMemcpyHostToDevice), "h2d weights");
  *status = cuteafd_v41_expert_topp(ids, w, rows, p, renorm, nullptr);
  Wave out = in;
  ok(cudaDeviceSynchronize(), "sync");
  ok(cudaMemcpy(out.ids.data(), ids, out.ids.size() * 4, cudaMemcpyDeviceToHost), "d2h ids");
  ok(cudaMemcpy(out.weights.data(), w, out.weights.size() * 4, cudaMemcpyDeviceToHost), "d2h weights");
  cudaFree(ids);
  cudaFree(w);
  return out;
}

void run_case(int rows, float p, bool renorm) {
  const Wave in = make_wave(rows, 4242u + rows);
  int32_t status = 0;
  const Wave got = run_device(in, rows, p, renorm, &status);
  check(status == 0, "launch");
  Wave expect = in;
  reference(expect.ids, expect.weights, rows, p, renorm);
  int masked = 0;
  for (int row = 0; row < rows; ++row) {
    float sum = 0.f;
    int live = 0;
    for (int s = 0; s < kTopK; ++s) {
      const size_t at = (size_t)row * kTopK + s;
      check(got.ids[at] == expect.ids[at], "ids match the host model");
      check(std::fabs(got.weights[at] - expect.weights[at]) <= 1e-6f * 1.5f, "weights match the host model");
      if (got.ids[at] == UINT32_MAX) { check(got.weights[at] == 0.f, "masked weight is exactly zero"); ++masked; }
      else { ++live; sum += got.weights[at]; }
    }
    check(live >= 1, "at least one expert survives");
    if (renorm) check(std::fabs(sum - 1.5f) < 1e-4f, "renormalised total is unchanged");
    // The same row alone prunes identically: the rule never reads the wave.
    Wave one;
    one.ids.assign(in.ids.begin() + (size_t)row * kTopK, in.ids.begin() + (size_t)(row + 1) * kTopK);
    one.weights.assign(in.weights.begin() + (size_t)row * kTopK, in.weights.begin() + (size_t)(row + 1) * kTopK);
    const Wave alone = run_device(one, 1, p, renorm, &status);
    check(status == 0, "single-row launch");
    for (int s = 0; s < kTopK; ++s) {
      check(alone.ids[s] == got.ids[(size_t)row * kTopK + s], "row prunes the same alone");
      check(alone.weights[s] == got.weights[(size_t)row * kTopK + s], "row weights match alone");
    }
  }
  if (rows > 1 || p < 0.8f) check(masked > 0, "this fixture prunes something");
}
}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("SKIP expert-top-p self-test: no CUDA device\n");
    return 77;
  }
  for (int rows : {1, 7, 64}) {
    run_case(rows, 0.85f, true);
    run_case(rows, 0.70f, true);
    run_case(rows, 0.85f, false);
  }
  Wave in = make_wave(4, 1u);
  int32_t status = 0;
  run_device(in, 4, 1.0f, 1, &status);
  check(status == cudaErrorInvalidValue, "rejects p == 1");
  run_device(in, 4, 0.0f, 1, &status);
  check(status == cudaErrorInvalidValue, "rejects p == 0");
  run_device(in, 0, 0.85f, 1, &status);
  check(status == cudaErrorInvalidValue, "rejects zero rows");
  run_device(in, 4, 0.85f, 2, &status);
  check(status == cudaErrorInvalidValue, "rejects a bad renorm flag");
  std::printf("PASS expert top-p matches the host model, stays row-local, keeps the row total\n");
  return 0;
}
