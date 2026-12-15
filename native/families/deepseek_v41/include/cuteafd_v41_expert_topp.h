#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Row-local routed-expert top-p pruning (lossy; the V4.1 EXPERT_TOPP default is
// 0.85) over decode/verify rows' router selection, matching Mia's TensorFold
// prune_row (backbone EXPERT_TOPP): ranked by weight fraction, lower slot first
// on ties; a slot stays when the fraction sum ranked before it is below `p` or
// its rank is below 3 (min_k=3, min_w=0). A row keeping every slot is returned
// untouched; kept weights are renormalised to `scale` (the router's routed
// scaling factor, 1.5) and the rest are masked in place: id UINT32_MAX with an
// exact zero weight. Depends only on the row's own six weights, never on the
// wave, so a verify row prunes exactly as it would decoded alone.
//
// ids: U32 [rows,6] in, out; routing: FP32 [rows,6] in, out (the router's
// planes after selection, weights already normalised and scaled). `rows` in
// 1..4096, `p` in (0,1), `scale` finite and > 0. The caller gates on phase:
// masked routes are only valid on decode and verify rows.
int32_t cuteafd_v41_expert_topp(uint32_t* ids, float* routing, int32_t rows, float p,
    float scale, void* stream);
#ifdef __cplusplus
}
#endif
