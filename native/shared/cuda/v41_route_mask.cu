// Decode-only hot-expert route split.
//
// The coordinator keeps a set of routed experts resident on the RTX. For a
// decode wave it must remove exactly those routes from the Spark request while
// keeping the Wave's (rows, top-k) shape unchanged, so the b12x route pack
// skips them (it already treats an id below zero as invalid and never reads
// that expert's weights). The local EXL3 wave consumes the original ids and
// its own global-to-local map.
//
// This kernel is the whole split: for every route slot it writes a remote copy
// of the router's ids/routing with hot routes replaced by id = -1 and a zero
// gate weight. It is a fixed-shape elementwise launch (graph-capture safe) and
// leaves non-hot ids bit-identical.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__global__ void hot_route_mask(const int32_t* ids, const float* routing,
    const int32_t* hot_map, int32_t* remote_ids, float* remote_routing,
    int32_t routes, int32_t experts) {
  const int32_t route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const int32_t id = ids[route];
  const bool hot = id >= 0 && id < experts && hot_map[id] >= 0;
  remote_ids[route] = hot ? -1 : id;
  remote_routing[route] = hot ? 0.0f : routing[route];
}

bool overlaps(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) {
  const auto av = reinterpret_cast<uintptr_t>(a);
  const auto bv = reinterpret_cast<uintptr_t>(b);
  return av <= bv ? bv - av < a_bytes : av - bv < b_bytes;
}
}  // namespace

// ids/routing: the router output of `routes` slots; hot_map: `experts` words,
// non-negative for a resident expert; remote_ids/remote_routing: disjoint
// outputs of the same extent. Any device, any stream, 1 <= routes <= 24576.
extern "C" int32_t cuteafd_v41_hot_route_mask(const int32_t* ids,
    const float* routing, const int32_t* hot_map, int32_t* remote_ids,
    float* remote_routing, int32_t routes, int32_t experts,
    cudaStream_t stream) {
  if (!ids || !routing || !hot_map || !remote_ids || !remote_routing)
    return static_cast<int32_t>(cudaErrorInvalidValue);
  if (routes < 0 || routes > 24576 || experts < 1 || experts > 1024)
    return static_cast<int32_t>(cudaErrorInvalidValue);
  if (overlaps(ids, uint64_t(routes) * 4, remote_ids, uint64_t(routes) * 4) ||
      overlaps(routing, uint64_t(routes) * 4, remote_routing, uint64_t(routes) * 4))
    return static_cast<int32_t>(cudaErrorInvalidValue);
  if (routes == 0) return static_cast<int32_t>(cudaSuccess);
  constexpr int32_t kThreads = 256;
  const int32_t blocks = (routes + kThreads - 1) / kThreads;
  hot_route_mask<<<blocks, kThreads, 0, stream>>>(ids, routing, hot_map,
      remote_ids, remote_routing, routes, experts);
  return static_cast<int32_t>(cudaGetLastError());
}
