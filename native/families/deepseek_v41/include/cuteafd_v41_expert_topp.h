#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Row-local routed-expert top-p pruning (opt-in and lossy) over decode/verify
// rows' router selection. For every row, keeps the heaviest routed experts
// until their weights reach `p` of the row's total (at least one) and masks the
// rest in place: id UINT32_MAX with an exact zero weight. With `renorm` the
// kept weights are scaled so the row's total is unchanged. Depends only on the
// row's own six weights (ties keep the lower slot), never on the wave.
//
// ids: U32 [rows,6] in, out; routing: FP32 [rows,6] in, out (the router's
// planes after selection, weights already normalised and scaled). `rows` in
// 1..4096, `p` in (0,1), `renorm` 0 or 1. The caller gates on phase: masked
// routes are only valid on decode and verify rows.
int32_t cuteafd_v41_expert_topp(uint32_t* ids, float* routing, int32_t rows, float p,
    int32_t renorm, void* stream);
#ifdef __cplusplus
}
#endif
