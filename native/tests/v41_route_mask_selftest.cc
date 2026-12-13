// Exact-reference check for the coordinator's decode hot-route mask.
//
// A route whose expert id is in the hot map becomes id -1 / weight 0; every
// other id and weight is copied bit-identically. The host reference below is
// independent of the kernel. Requires a CUDA device; exits 77 (ctest SKIP)
// when none is present.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int32_t cuteafd_v41_hot_route_mask(const int32_t* ids,
    const float* routing, const int32_t* hot_map, int32_t* remote_ids,
    float* remote_routing, int32_t routes, int32_t experts,
    cudaStream_t stream);

namespace {
void require(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "v41 route mask selftest: %s\n", message);
    std::exit(1);
  }
}

void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "v41 route mask selftest: %s failed: %s\n", what,
                 cudaGetErrorString(status));
    std::exit(1);
  }
}
}  // namespace

int main() {
  int devices = 0;
  check_cuda(cudaGetDeviceCount(&devices), "device count");
  if (devices == 0) {
    std::fprintf(stderr, "v41 route mask selftest: no CUDA device\n");
    return 77;
  }
  check_cuda(cudaSetDevice(0), "set device");
  constexpr int32_t kRoutes = 6 * 80;  // a decode-capacity wave
  constexpr int32_t kExperts = 384;
  std::vector<int32_t> hot(kExperts, -1);
  for (int32_t expert : {0, 7, 200, 383}) hot[expert] = 1;
  std::vector<int32_t> ids(kRoutes);
  std::vector<float> routing(kRoutes);
  for (int32_t i = 0; i < kRoutes; ++i) {
    ids[i] = (i * 37) % kExperts;
    if (i % 11 == 0) ids[i] = -1;   // a skipped route stays skipped
    if (i % 13 == 0) ids[i] = kExperts + i;  // out-of-range is never hot
    routing[i] = float(i % 97) / 97.0f - 0.5f;
  }
  std::vector<int32_t> expected_ids(kRoutes);
  std::vector<float> expected_routing(kRoutes);
  for (int32_t i = 0; i < kRoutes; ++i) {
    const bool in_range = ids[i] >= 0 && ids[i] < kExperts;
    const bool is_hot = in_range && hot[ids[i]] >= 0;
    expected_ids[i] = is_hot ? -1 : ids[i];
    expected_routing[i] = is_hot ? 0.0f : routing[i];
  }
  int32_t* device_ids = nullptr;
  int32_t* device_hot = nullptr;
  int32_t* device_out = nullptr;
  float* device_routing = nullptr;
  float* device_out_routing = nullptr;
  check_cuda(cudaMalloc(&device_ids, kRoutes * sizeof(int32_t)), "ids");
  check_cuda(cudaMalloc(&device_out, kRoutes * sizeof(int32_t)), "out ids");
  check_cuda(cudaMalloc(&device_hot, kExperts * sizeof(int32_t)), "hot");
  check_cuda(cudaMalloc(&device_routing, kRoutes * sizeof(float)), "routing");
  check_cuda(cudaMalloc(&device_out_routing, kRoutes * sizeof(float)), "out routing");
  check_cuda(cudaMemcpy(device_ids, ids.data(), kRoutes * sizeof(int32_t), cudaMemcpyHostToDevice), "ids copy");
  check_cuda(cudaMemcpy(device_routing, routing.data(), kRoutes * sizeof(float), cudaMemcpyHostToDevice), "routing copy");
  check_cuda(cudaMemcpy(device_hot, hot.data(), kExperts * sizeof(int32_t), cudaMemcpyHostToDevice), "hot copy");
  check_cuda(static_cast<cudaError_t>(cuteafd_v41_hot_route_mask(device_ids,
      device_routing, device_hot, device_out, device_out_routing, kRoutes,
      kExperts, nullptr)), "mask");
  std::vector<int32_t> out_ids(kRoutes);
  std::vector<float> out_routing(kRoutes);
  check_cuda(cudaMemcpy(out_ids.data(), device_out, kRoutes * sizeof(int32_t), cudaMemcpyDeviceToHost), "ids read");
  check_cuda(cudaMemcpy(out_routing.data(), device_out_routing, kRoutes * sizeof(float), cudaMemcpyDeviceToHost), "routing read");
  for (int32_t i = 0; i < kRoutes; ++i) {
    require(out_ids[i] == expected_ids[i], "id mismatch");
    require(std::memcmp(&out_routing[i], &expected_routing[i], sizeof(float)) == 0,
            "routing mismatch");
  }
  // A malformed shape/pointer is refused without touching the outputs.
  require(cuteafd_v41_hot_route_mask(nullptr, device_routing, device_hot,
      device_out, device_out_routing, kRoutes, kExperts, nullptr) != 0,
      "null id accepted");
  require(cuteafd_v41_hot_route_mask(device_ids, device_routing, device_hot,
      device_out, device_out_routing, kRoutes, kExperts + 1024, nullptr) != 0,
      "oversized expert map accepted");
  check_cuda(cudaFree(device_ids), "free ids");
  check_cuda(cudaFree(device_out), "free out ids");
  check_cuda(cudaFree(device_hot), "free hot");
  check_cuda(cudaFree(device_routing), "free routing");
  check_cuda(cudaFree(device_out_routing), "free out routing");
  return 0;
}
