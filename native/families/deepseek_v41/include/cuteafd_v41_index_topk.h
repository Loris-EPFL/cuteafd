#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Merge FP32 scores/U64 logical positions [queries,candidates] into an opaque
// U64 carry [queries,512]; reset=1 starts a new search without reading old carry.
// Positions must be unique across this tile AND all previously merged tiles.
// Invalid IDs >= 1048576, NaN scores and -inf scores are ignored. +inf is allowed.
// Descending score, then ascending logical position breaks ties deterministically.
// Output I32 [queries,512] is in ascending position order, trailing -1 padding.
// Carry is request/wave-owned state, not persistent model cache. Keep it private
// to one selection and reset when its query bindings change.
// Scratch bytes = queries * ceil(candidates/1024) * 512 * 8 * 2.
// All five buffer spans are disjoint; current stream device owns each span.
int32_t cuteafd_v41_index_top512(const float* scores,const uint64_t* positions,
    uint64_t* carry,void* scratch,uint64_t scratch_bytes,int32_t* output,
    int32_t queries,int32_t candidates,int32_t reset,void* stream);
// Same reduction for candidate blocks: carry/output width 2048, valid IDs
// below 131072, scratch = queries * ceil(candidates/4096) * 2048 * 8 * 2.
int32_t cuteafd_v41_index_top2048_blocks(const float* scores,const uint64_t* positions,
    uint64_t* carry,void* scratch,uint64_t scratch_bytes,int32_t* output,
    int32_t queries,int32_t candidates,int32_t reset,void* stream);

// Top-k extended flags shared by ext/radix/fused entry points:
//   bit0 (1): implicit dense positions, logical position of column col is
//             begin+col (values >= limit are invalid); positions may be null.
//   bit1 (2): partial tile count from device memory: count = clamp(
//             lengths[queries] - begin, 0, width). lengths layout is
//             [queries] per-row causal bounds followed by [queries] max_length.
//   bit2 (4): row bound: entries with pos >= lengths[row] are excluded
//             (top-512 ext/radix only; top2048_blocks_ext rejects bit2).
//   bit3 (8): positions argument is int32 blocks[queries,2048] from the layer-20
//             candidate list; pos = block*8+col%8 valid iff block in
//             [0,131072), lengths[row] <= 1048576 and pos < lengths[row].
#define CUTEAFD_V41_TOPK_IMPLICIT 1u
#define CUTEAFD_V41_TOPK_PARTIAL 2u
#define CUTEAFD_V41_TOPK_ROW_BOUND 4u
#define CUTEAFD_V41_TOPK_BLOCKS 8u

// Original CUB chain with implicit positions, device partial count and row
// bound. Row stride is width; partial counts are resolved on device from
// lengths[queries] so captured graphs replay with changing context lengths.
// Carry/scratch/output keep the original CUB layout. Scratch is sized for the
// full width (same formula as top512). lengths is required for flags bits 1,2,3
// and must hold [queries] bounds (+ max_length word for bit1).
int32_t cuteafd_v41_index_top512_ext(const float* scores,const uint64_t* positions,
    uint64_t* carry,void* scratch,uint64_t scratch_bytes,int32_t* output,
    const uint64_t* lengths,int32_t queries,int32_t width,uint64_t begin,
    int32_t reset,uint32_t flags,void* stream);
// Original CUB block chain with device partial count (flags bit1 only; row
// bound is inherent in the block-max causal end). positions are U64 block ids
// [queries,blocks]; row stride/width is blocks. Scratch formula uses blocks.
int32_t cuteafd_v41_index_top2048_blocks_ext(const float* scores,const uint64_t* positions,
    uint64_t* carry,void* scratch,uint64_t scratch_bytes,int32_t* output,
    const uint64_t* lengths,int32_t queries,int32_t blocks,uint64_t begin,
    int32_t reset,uint32_t flags,void* stream);

// Single-launch cluster radix select (K=512 tokens, valid positions < 1048576).
// Carry is K packed U64 keys {(ordered_image << 20) | (~pos & 0xfffff)} sorted
// ascending position with zero padding; output is ascending I32 positions with
// -1 padding. Selection order is descending ordered image, then ascending
// position (identical to the CUB oracle). No global scratch is used.
int32_t cuteafd_v41_index_top512_radix(const float* scores,const uint64_t* positions,
    uint64_t* carry,int32_t* output,const uint64_t* lengths,
    int32_t queries,int32_t width,uint64_t begin,int32_t reset,uint32_t flags,void* stream);

// Fused layer-20 block max + top-2048 block radix select (single launch).
// Computes each block's max over the current tile (newest reachable block
// pinned to +inf) and selects top-2048 blocks by descending max, ascending
// block id. Carry is K=2048 packed U64 keys {(image << 17) | (~id & 0x1ffff)}
// sorted ascending block id, zero padded; output ascending I32 block ids with
// -1 padding. lengths[queries] per-row causal bound is always required; bit1
// resolves the partial tile block count from lengths[queries] max_length.
int32_t cuteafd_v41_index_top2048_blocks_fused(const float* scores,
    const uint64_t* lengths,uint64_t* carry,int32_t* output,
    int32_t queries,int32_t width,uint64_t begin,int32_t reset,uint32_t flags,void* stream);
#undef CUTEAFD_V41_TOPK_IMPLICIT
#undef CUTEAFD_V41_TOPK_PARTIAL
#undef CUTEAFD_V41_TOPK_ROW_BOUND
#undef CUTEAFD_V41_TOPK_BLOCKS
#ifdef __cplusplus
}
#endif
