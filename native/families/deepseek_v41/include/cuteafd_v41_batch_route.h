#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Batch-aware expert re-routing (OEA-style, opt-in and lossy) over one decode
// wave's router selection. Rewrites `ids` and `routing` in place for every row:
// the row's top `keep` picks stay, the remaining slots prefer experts of the
// wave's core (the union of every row's top `keep`) among the row's top `pool`
// by biased score, in the row's rank order, and fall back to the row's own
// natural ranks; weights are the activated scores renormalised exactly as
// `cuteafd_v41_router` does (rank-order sum, times `scale`).
//
// scores: FP32 [rows,384] activated sqrtsoftplus scores, bias excluded (the
//   router's scores plane after selection). bias/bias_vl: FP32 [384] gate
//   biases; image_mask: bytes [rows] (0 text, 1 image) or NULL.
// ids: U32 [rows,6] in, out; routing: FP32 [rows,6] in, out. All output planes
// are disjoint from the inputs, every id is < 384 and the six ids of a row are
// distinct. `keep` in 1..5, `pool` in 6..12, `rows` in 2..4096. The caller
// gates on wave width, phase and request count; this entry point always
// re-routes. One CTA, one launch, deterministic for a given wave.
int32_t cuteafd_v41_batch_route(float* scores, const float* bias, const float* bias_vl,
    const uint8_t* image_mask, uint32_t* ids, float* routing, int32_t rows,
    int32_t keep, int32_t pool, float scale, void* stream);
#ifdef __cplusplus
}
#endif
