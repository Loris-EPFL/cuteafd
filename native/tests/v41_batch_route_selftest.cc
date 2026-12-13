// Self-test for the opt-in batch-aware re-routing kernel (OEA-style): the
// device rule must match an independent host model of the same contract,
// shrink the wave's expert union, never move the top `keep` picks, keep every
// row's six ids distinct and renormalise the weights to `scale`.
#include "cuteafd_native.h"
#include "cuteafd_v41_batch_route.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {
constexpr int kExperts = 384;
constexpr int kTopK = 6;

void check(bool value, const char* what) {
  if (!value) { std::fprintf(stderr, "FAIL %s\n", what); std::abort(); }
}
void ok(cuteafd_status_t value, const char* what) {
  check(value == CUTEAFD_STATUS_OK, what);
}

// Deterministic synthetic wave: a few hot experts carry most of the mass (the
// measured V4.1 decode skew), the rest is uniform noise.
struct Wave {
  int rows;
  std::vector<float> scores;  // [rows][experts], activated
  std::vector<float> bias;    // [experts]
  std::vector<uint32_t> ids;  // [rows][topk]
  std::vector<float> weights;
};

Wave make_wave(int rows, uint32_t seed) {
  Wave wave;
  wave.rows = rows;
  wave.bias.assign(kExperts, 0.f);
  wave.scores.assign((size_t)rows * kExperts, 0.f);
  wave.ids.assign((size_t)rows * kTopK, 0);
  wave.weights.assign((size_t)rows * kTopK, 0.f);
  uint32_t state = seed;
  auto next = [&state] {
    state = state * 1664525u + 1013904223u;
    return (state >> 8) / float(1 << 24);
  };
  const int hot = 24;
  for (int expert = 0; expert < kExperts; ++expert)
    wave.bias[expert] = (next() - 0.5f) * 0.05f;
  for (int row = 0; row < rows; ++row) {
    for (int expert = 0; expert < kExperts; ++expert) {
      const float hot_mass = expert < hot ? 2.5f * (1.f - expert / float(hot)) : 0.f;
      wave.scores[(size_t)row * kExperts + expert] = hot_mass + next();
    }
    // The router's own selection: top-6 by biased score, lowest id on ties.
    std::vector<int> order(kExperts);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const float ka = wave.scores[(size_t)row * kExperts + a] + wave.bias[a];
      const float kb = wave.scores[(size_t)row * kExperts + b] + wave.bias[b];
      return ka > kb || (ka == kb && a < b);
    });
    float selected[kTopK];
    for (int slot = 0; slot < kTopK; ++slot) {
      wave.ids[(size_t)row * kTopK + slot] = (uint32_t)order[slot];
      selected[slot] = wave.scores[(size_t)row * kExperts + order[slot]];
    }
    float total = 0.f;
    for (float value : selected) total += value;
    for (int slot = 0; slot < kTopK; ++slot)
      wave.weights[(size_t)row * kTopK + slot] = selected[slot] / (total + 1e-20f) * 1.5f;
  }
  return wave;
}

// Independent host model of the kernel contract (OEA rule).
void reference(Wave& wave, int keep, int pool, float scale) {
  std::vector<uint32_t> core;
  for (int row = 0; row < wave.rows; ++row) {
    std::vector<int> order(kExperts);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const float ka = wave.scores[(size_t)row * kExperts + a] + wave.bias[a];
      const float kb = wave.scores[(size_t)row * kExperts + b] + wave.bias[b];
      return ka > kb || (ka == kb && a < b);
    });
    for (int rank = 0; rank < keep; ++rank) core.push_back((uint32_t)order[rank]);
  }
  std::sort(core.begin(), core.end());
  core.erase(std::unique(core.begin(), core.end()), core.end());
  for (int row = 0; row < wave.rows; ++row) {
    std::vector<int> order(kExperts);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const float ka = wave.scores[(size_t)row * kExperts + a] + wave.bias[a];
      const float kb = wave.scores[(size_t)row * kExperts + b] + wave.bias[b];
      return ka > kb || (ka == kb && a < b);
    });
    uint32_t chosen[kTopK];
    float weight[kTopK];
    int count = 0;
    for (int rank = 0; rank < keep; ++rank) {
      chosen[count] = (uint32_t)order[rank];
      weight[count] = wave.scores[(size_t)row * kExperts + order[rank]];
      ++count;
    }
    std::vector<bool> used(pool, false);
    for (int rank = keep; rank < pool && count < kTopK; ++rank) {
      const uint32_t expert = (uint32_t)order[rank];
      if (std::binary_search(core.begin(), core.end(), expert)) {
        chosen[count] = expert;
        weight[count] = wave.scores[(size_t)row * kExperts + expert];
        ++count;
        used[rank] = true;
      }
    }
    for (int rank = keep; rank < pool && count < kTopK; ++rank) {
      if (used[rank]) continue;
      chosen[count] = (uint32_t)order[rank];
      weight[count] = wave.scores[(size_t)row * kExperts + order[rank]];
      ++count;
    }
    float total = 0.f;
    for (float value : weight) total += value;
    for (int slot = 0; slot < kTopK; ++slot) {
      wave.ids[(size_t)row * kTopK + slot] = chosen[slot];
      wave.weights[(size_t)row * kTopK + slot] = weight[slot] / (total + 1e-20f) * scale;
    }
  }
}

struct Device {
  cuteafd_device_buffer_t scores{}, bias{}, ids{}, weights{};
  void* stream = nullptr;
  explicit Device(const Wave& wave) {
    ok(cuteafd_alloc_device_buffer(wave.scores.size() * 4, &scores,
        CUTEAFD_MEMORY_KIND_WORKSPACE, "batch-route-selftest"), "scores alloc");
    ok(cuteafd_alloc_device_buffer(wave.bias.size() * 4, &bias,
        CUTEAFD_MEMORY_KIND_WORKSPACE, "batch-route-selftest"), "bias alloc");
    ok(cuteafd_alloc_device_buffer(wave.ids.size() * 4, &ids,
        CUTEAFD_MEMORY_KIND_WORKSPACE, "batch-route-selftest"), "ids alloc");
    ok(cuteafd_alloc_device_buffer(wave.weights.size() * 4, &weights,
        CUTEAFD_MEMORY_KIND_WORKSPACE, "batch-route-selftest"), "weights alloc");
    ok(cuteafd_cuda_stream_create(&stream), "stream create");
  }
  void upload(const Wave& wave) {
    ok(cuteafd_copy_h2d_async(scores, wave.scores.data(), wave.scores.size() * 4, stream), "scores h2d");
    ok(cuteafd_copy_h2d_async(bias, wave.bias.data(), wave.bias.size() * 4, stream), "bias h2d");
    ok(cuteafd_copy_h2d_async(ids, wave.ids.data(), wave.ids.size() * 4, stream), "ids h2d");
    ok(cuteafd_copy_h2d_async(weights, wave.weights.data(), wave.weights.size() * 4, stream), "weights h2d");
  }
  void download(Wave& wave) {
    ok(cuteafd_cuda_stream_synchronize(stream), "sync");
    ok(cuteafd_copy_d2h(wave.ids.data(), ids, wave.ids.size() * 4, stream), "ids d2h");
    ok(cuteafd_copy_d2h(wave.weights.data(), weights, wave.weights.size() * 4, stream), "weights d2h");
  }
  ~Device() {
    if (stream) ok(cuteafd_cuda_stream_destroy(stream), "stream destroy");
    for (auto* buffer : {&scores, &bias, &ids, &weights})
      if (buffer->ptr) ok(cuteafd_free_device_buffer(buffer), "free");
  }
};

int union_size(const std::vector<uint32_t>& ids) {
  std::vector<uint32_t> sorted = ids;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  return (int)sorted.size();
}

void compare_rows(const Wave& actual, const Wave& expected, int rows, const char* tag) {
  for (int row = 0; row < rows; ++row) {
    for (int slot = 0; slot < kTopK; ++slot) {
      const size_t i = (size_t)row * kTopK + slot;
      if (actual.ids[i] != expected.ids[i]) {
        std::fprintf(stderr, "FAIL %s row %d slot %d: id %u != %u\n", tag, row, slot,
            actual.ids[i], expected.ids[i]);
        std::abort();
      }
      if (std::fabs(actual.weights[i] - expected.weights[i]) > 1e-6f) {
        std::fprintf(stderr, "FAIL %s row %d slot %d: weight %.9g != %.9g\n", tag, row, slot,
            actual.weights[i], expected.weights[i]);
        std::abort();
      }
    }
  }
}

void run_case(const Wave& original, int keep, int pool, float scale, const char* tag) {
  Wave host = original;
  const int before = union_size(host.ids);
  reference(host, keep, pool, scale);
  Wave device = original;
  Device gpu(device);
  gpu.upload(original);
  const int32_t status = cuteafd_v41_batch_route(
      static_cast<float*>(gpu.scores.ptr), static_cast<const float*>(gpu.bias.ptr),
      static_cast<const float*>(gpu.bias.ptr), nullptr,
      static_cast<uint32_t*>(gpu.ids.ptr), static_cast<float*>(gpu.weights.ptr),
      original.rows, keep, pool, scale, gpu.stream);
  check(status == 0, tag);
  gpu.download(device);
  compare_rows(device, host, original.rows, tag);
  const int after = union_size(device.ids);
  check(after < before, "rerouting shrinks the wave union");
  for (int row = 0; row < original.rows; ++row) {
    float total = 0.f;
    for (int slot = 0; slot < kTopK; ++slot) {
      const size_t i = (size_t)row * kTopK + slot;
      for (int other = 0; other < slot; ++other)
        check(device.ids[(size_t)row * kTopK + other] != device.ids[i], "ids stay distinct");
      total += device.weights[i];
    }
    check(std::fabs(total - scale) <= 1e-5f, "weights renormalise to the routed scale");
  }
  std::printf("PASS %s rows=%d keep=%d pool=%d union %d -> %d\n", tag, original.rows,
      keep, pool, before, after);
}
}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("SKIP batch-route self-test: no CUDA device\n");
    return 77;
  }
  const float scale = 1.5f;
  for (int rows : {9, 12, 24}) {
    const Wave wave = make_wave(rows, 12345u + rows);
    run_case(wave, 4, 12, scale, "keep4-pool12");
    run_case(wave, 3, 8, scale, "keep3-pool8");
    run_case(wave, 5, 12, scale, "keep5-pool12");
  }
  // Identical rows: every row's top-pool inside the core is already in rank
  // order, so the selection (and its rank-order weight sum) cannot move. This
  // is the property a single request's duplicated rows rely on.
  Wave single = make_wave(2, 999u);
  {
    Wave second = make_wave(2, 999u);
    check(single.ids == second.ids, "deterministic fixture");
    for (int slot = 0; slot < kTopK; ++slot)
      check(single.ids[slot] == single.ids[kTopK + slot], "identical rows share a selection");
  }
  Wave identical = single;
  reference(identical, 4, 12, scale);
  compare_rows(identical, single, 2, "identical rows keep their routes");
  // Repeated invocations are deterministic.
  Device gpu(single);
  Wave first = single, twin = single;
  for (Wave* wave : {&first, &twin}) {
    gpu.upload(single);
    check(cuteafd_v41_batch_route(static_cast<float*>(gpu.scores.ptr),
        static_cast<const float*>(gpu.bias.ptr), static_cast<const float*>(gpu.bias.ptr), nullptr,
        static_cast<uint32_t*>(gpu.ids.ptr), static_cast<float*>(gpu.weights.ptr),
        single.rows, 4, 12, scale, gpu.stream) == 0, "deterministic launch");
    gpu.download(*wave);
  }
  check(first.ids == twin.ids && first.weights == twin.weights, "deterministic across launches");
  // Rejections.
  check(cuteafd_v41_batch_route(static_cast<float*>(gpu.scores.ptr),
      static_cast<const float*>(gpu.bias.ptr), static_cast<const float*>(gpu.bias.ptr), nullptr,
      static_cast<uint32_t*>(gpu.ids.ptr), static_cast<float*>(gpu.weights.ptr),
      1, 4, 12, scale, gpu.stream) == cudaErrorInvalidValue, "rejects a one-row wave");
  check(cuteafd_v41_batch_route(static_cast<float*>(gpu.scores.ptr),
      static_cast<const float*>(gpu.bias.ptr), static_cast<const float*>(gpu.bias.ptr), nullptr,
      static_cast<uint32_t*>(gpu.ids.ptr), static_cast<float*>(gpu.weights.ptr),
      2, 6, 12, scale, gpu.stream) == cudaErrorInvalidValue, "rejects keep == topk");
  check(cuteafd_v41_batch_route(static_cast<float*>(gpu.scores.ptr),
      static_cast<const float*>(gpu.bias.ptr), static_cast<const float*>(gpu.bias.ptr), nullptr,
      static_cast<uint32_t*>(gpu.ids.ptr), static_cast<float*>(gpu.weights.ptr),
      2, 4, 13, scale, gpu.stream) == cudaErrorInvalidValue, "rejects pool > 12");
  std::printf("PASS batch-route rule matches the host model, shrinks unions, keeps weights\n");
  return 0;
}
