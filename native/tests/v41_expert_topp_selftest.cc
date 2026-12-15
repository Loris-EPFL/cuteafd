// Self-test for the row-local expert top-p pruning kernel: the device result
// must match an independent host model of Mia's TensorFold prune_row semantics
// (backbone EXPERT_TOPP: min_k=3, renormalise to the routed scaling factor, an
// all-kept row untouched), prune a row from its own weights only (never the
// wave), and mask the rest as UINT32_MAX / 0.0.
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
constexpr int kMinK = 3;
constexpr float kScale = 1.5f;

void check(bool value, const char* what) {
  if (!value) { std::fprintf(stderr, "FAIL %s\n", what); std::abort(); }
}
void ok(cudaError_t value, const char* what) { check(value == cudaSuccess, what); }

// Host model of TensorFold's prune_row with min_w=0, orig=0, drop=UINT32_MAX.
void reference(std::vector<uint32_t>& ids, std::vector<float>& w, int rows, float p) {
  for (int row = 0; row < rows; ++row) {
    float* x = &w[(size_t)row * kTopK];
    uint32_t* id = &ids[(size_t)row * kTopK];
    float total = 0.f;
    for (int s = 0; s < kTopK; ++s) total += x[s];
    if (!(total > 0.f)) continue;
    float f[kTopK], excl[kTopK];
    int rank[kTopK];
    for (int i = 0; i < kTopK; ++i) f[i] = x[i] / total;
    for (int i = 0; i < kTopK; ++i) {
      rank[i] = 0;
      for (int j = 0; j < kTopK; ++j)
        if (f[j] > f[i] || (f[j] == f[i] && j < i)) ++rank[i];
    }
    float acc = 0.f;
    for (int r = 0; r < kTopK; ++r)
      for (int i = 0; i < kTopK; ++i)
        if (rank[i] == r) { excl[i] = acc; acc += f[i]; }
    bool keep[kTopK];
    int live = 0;
    float ks = 0.f;
    for (int i = 0; i < kTopK; ++i) {
      keep[i] = excl[i] < p || rank[i] < kMinK;
      if (keep[i]) { ++live; ks += x[i]; }
    }
    if (live >= kTopK) continue;
    for (int s = 0; s < kTopK; ++s) {
      if (keep[s]) x[s] = kScale * (x[s] / ks);
      else id[s] = UINT32_MAX, x[s] = 0.f;
    }
  }
}

struct Wave {
  std::vector<uint32_t> ids;
  std::vector<float> weights;
};

// Router-shaped rows: six distinct ids, weights normalised to the routed scale,
// some rows deliberately concentrated, flat or tied.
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
      if (s == 0) raw[s] = row % 4 == 0 ? 8.f : 0.2f + next();
      else raw[s] = row % 5 == 0 ? 1.f : (row % 7 == 0 && s < 3 ? 2.f : 0.05f + next() * next() * 2.f);
      total += raw[s];
    }
    for (int s = 0; s < kTopK; ++s) wave.weights[(size_t)row * kTopK + s] = raw[s] / total * kScale;
  }
  return wave;
}

Wave run_device(const Wave& in, int rows, float p, float scale, int32_t* status) {
  uint32_t* ids = nullptr;
  float* w = nullptr;
  ok(cudaMalloc(&ids, in.ids.size() * 4), "alloc ids");
  ok(cudaMalloc(&w, in.weights.size() * 4), "alloc weights");
  ok(cudaMemcpy(ids, in.ids.data(), in.ids.size() * 4, cudaMemcpyHostToDevice), "h2d ids");
  ok(cudaMemcpy(w, in.weights.data(), in.weights.size() * 4, cudaMemcpyHostToDevice), "h2d weights");
  *status = cuteafd_v41_expert_topp(ids, w, rows, p, scale, nullptr);
  Wave out = in;
  ok(cudaDeviceSynchronize(), "sync");
  ok(cudaMemcpy(out.ids.data(), ids, out.ids.size() * 4, cudaMemcpyDeviceToHost), "d2h ids");
  ok(cudaMemcpy(out.weights.data(), w, out.weights.size() * 4, cudaMemcpyDeviceToHost), "d2h weights");
  cudaFree(ids);
  cudaFree(w);
  return out;
}

void run_case(int rows, float p) {
  const Wave in = make_wave(rows, 4242u + rows);
  int32_t status = 0;
  const Wave got = run_device(in, rows, p, kScale, &status);
  check(status == 0, "launch");
  Wave expect = in;
  reference(expect.ids, expect.weights, rows, p);
  int masked = 0, kept_all = 0;
  for (int row = 0; row < rows; ++row) {
    float sum = 0.f;
    int live = 0;
    for (int s = 0; s < kTopK; ++s) {
      const size_t at = (size_t)row * kTopK + s;
      check(got.ids[at] == expect.ids[at], "ids match the host model");
      check(std::fabs(got.weights[at] - expect.weights[at]) <= 1e-5f * kScale, "weights match the host model");
      if (got.ids[at] == UINT32_MAX) { check(got.weights[at] == 0.f, "masked weight is exactly zero"); ++masked; }
      else { ++live; sum += got.weights[at]; }
    }
    check(live >= kMinK, "min-k three always survives");
    if (live == kTopK) {
      ++kept_all;
      for (int s = 0; s < kTopK; ++s) {
        const size_t at = (size_t)row * kTopK + s;
        check(got.ids[at] == in.ids[at] && got.weights[at] == in.weights[at],
            "a row keeping every slot is untouched");
      }
    } else {
      check(std::fabs(sum - kScale) < 1e-4f, "renormalised total is the routed scale");
    }
    // The same row alone prunes identically: the rule never reads the wave.
    Wave one;
    one.ids.assign(in.ids.begin() + (size_t)row * kTopK, in.ids.begin() + (size_t)(row + 1) * kTopK);
    one.weights.assign(in.weights.begin() + (size_t)row * kTopK, in.weights.begin() + (size_t)(row + 1) * kTopK);
    const Wave alone = run_device(one, 1, p, kScale, &status);
    check(status == 0, "single-row launch");
    for (int s = 0; s < kTopK; ++s) {
      check(alone.ids[s] == got.ids[(size_t)row * kTopK + s], "row prunes the same alone");
      check(alone.weights[s] == got.weights[(size_t)row * kTopK + s], "row weights match alone");
    }
  }
  if (rows > 1 || p < 0.8f) check(masked > 0, "this fixture prunes something");
  if (p > 0.9f) check(kept_all > 0, "a high threshold leaves some rows untouched");
}

// min_k=3: even top-heavy rows keep at least three experts, and rank 3+ are
// dropped only when the mass ranked before them has reached p.
void run_min_k_case() {
  Wave in;
  in.ids = {10, 11, 12, 13, 14, 15};
  in.weights = {1.2f, 0.15f, 0.05f, 0.04f, 0.03f, 0.03f};
  int32_t status = 0;
  const Wave got = run_device(in, 1, 0.85f, kScale, &status);
  check(status == 0, "min-k launch");
  Wave expect = in;
  reference(expect.ids, expect.weights, 1, 0.85f);
  for (int s = 0; s < kTopK; ++s) {
    check(got.ids[s] == expect.ids[s], "min-k ids");
    check(std::fabs(got.weights[s] - expect.weights[s]) <= 1e-5f * kScale, "min-k weights");
  }
  check(got.ids[0] == 10 && got.ids[1] == 11 && got.ids[2] == 12, "three heaviest kept");
  check(got.ids[3] == UINT32_MAX && got.ids[4] == UINT32_MAX && got.ids[5] == UINT32_MAX, "tail masked");
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("SKIP expert-top-p self-test: no CUDA device\n");
    return 77;
  }
  for (int rows : {1, 7, 64}) {
    run_case(rows, 0.85f);
    run_case(rows, 0.70f);
    run_case(rows, 0.95f);
  }
  run_min_k_case();
  Wave in = make_wave(4, 1u);
  int32_t status = 0;
  run_device(in, 4, 1.0f, kScale, &status);
  check(status == cudaErrorInvalidValue, "rejects p == 1");
  run_device(in, 4, 0.0f, kScale, &status);
  check(status == cudaErrorInvalidValue, "rejects p == 0");
  run_device(in, 4, 0.85f, 0.0f, &status);
  check(status == cudaErrorInvalidValue, "rejects zero scale");
  run_device(in, 0, 0.85f, kScale, &status);
  check(status == cudaErrorInvalidValue, "rejects zero rows");
  std::printf("PASS expert top-p matches Mia's prune_row, stays row-local, keeps min-k and the routed scale\n");
  return 0;
}
