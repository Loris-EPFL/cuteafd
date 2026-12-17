#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Optional coordinator AOT entry point: prewarm on the serving CUDA device
// before graph capture. Direct scoring callers must prewarm their first launch.
int32_t cuteafd_v41_index_scores_initialize(void);

// Q: E2M1 [queries,32,64] / E8M0 [queries,32,4]; weights BF16 [queries,32].
// Keys: E2M1 [capacity,64] / E8M0 [capacity,4]. Pages U32 [slots,stride],
// committed lengths U64 [slots], query metadata U64 [queries,2]=(slot,causal_rows).
// Candidate logical row IDs U64 [queries,candidates]; UINT64_MAX skips.
// Output FP32 [queries,candidates], with BF16 rounding at dot, weighted product
// and final head sum, matching reference BF16 einsum/relu/multiply/sum semantics.
// Invalid or unreachable addressing yields -inf without reading a key/query.
// Finite inputs/scales and disjoint output are required. No allocation or mutation
// of cache state. Caller validates request leases and serializes cache publication.
int32_t cuteafd_v41_index_scores(const uint8_t* q,const uint8_t* qs,const uint16_t* weights,
    const uint8_t* keys,const uint8_t* ks,const uint32_t* pages,const uint64_t* lengths,
    const uint64_t* metadata,const uint64_t* positions,float* output,
    int32_t queries,int32_t candidates,int32_t slots,int32_t stride,uint64_t capacity,void* stream);
// Append-only proposal view. Metadata [queries,6] is
// (slot,causal_rows,committed_start,proposal_count,proposal_offset,proposal_step).
// Proposal step is 1 or 2, preserving completed rows in ratio-one/two waves.
// Proposal values/scales [proposal_capacity,64/4] remain immutable and uncommitted.
// The descriptor must match the slot's committed length. Malformed descriptors
// mask the entire query; causal and physical bounds are checked before reads.
// Proposal rows may extend beyond the currently allocated committed page table.
// Caller validates proposal owner/version/row mapping against the request lease.
int32_t cuteafd_v41_index_scores_overlay(const uint8_t* q,const uint8_t* qs,const uint16_t* weights,
    const uint8_t* keys,const uint8_t* ks,const uint32_t* pages,const uint64_t* lengths,
    const uint64_t* metadata,const uint64_t* positions,float* output,
    const uint8_t* proposals,const uint8_t* proposal_scales,
    int32_t queries,int32_t candidates,int32_t slots,int32_t stride,uint64_t capacity,
    uint64_t proposal_capacity,void* stream);
// Extended overlay scorer. Output is always [rows,width] with masked columns -inf.
// flags:
//   bit0 (1): implicit positions; positions is not read and column col has
//             logical position begin+col.
//   bit1 (2): partial tile; active count = min(count,
//             clamp(*max_length-begin, 0, width)). CTAs wholly beyond the
//             active count write -inf and skip decode/MMA.
//   bit2 (4): row bound (requires bit0 and !bit3; rejected otherwise); a CTA
//             starting at cta_start with begin+cta_start >= selection_lengths[row]
//             writes -inf for that row and skips decode/MMA.
//   bit3 (8): implicit candidate blocks; positions is int32 blocks[rows,2048],
//             end=selection_lengths[row], pos=block*8+col%8, valid iff block in
//             [0,131072), end<=1048576 and pos<end. Active count is width
//             (bit1 ignored), bit2 is ignored, and row_group must be 1.
//   bit4 (16): q_bf16 is a decoded BF16 query [rows,32,128].
// selection_lengths is [rows] U64 per-row causal bounds, required by bits 2|3.
// max_length is a single device U64 scalar, required by bit1.
// row_group is 1, 2, 4 or 8 and shares
// one CTA key decode across rows with identical candidate positions, slot and
// descriptor (causal bounds may differ); reindex layers must use row_group=1.
// Alignment for v2: keys and proposals 16 B, ks and proposal_scales 4 B,
// q_bf16 and output 4 B, positions/blocks, selection_lengths and max_length 8 B.
int32_t cuteafd_v41_index_scores_overlay_v2(const uint8_t* q,const uint8_t* qs,
    const uint16_t* q_bf16,const uint16_t* weights,const uint8_t* keys,const uint8_t* ks,
    const uint32_t* pages,const uint64_t* lengths,const uint64_t* metadata,
    const uint64_t* positions,const uint64_t* selection_lengths,const uint64_t* max_length,
    float* output,const uint8_t* proposals,const uint8_t* proposal_scales,
    int32_t rows,int32_t width,int32_t count,int32_t slots,int32_t stride,
    uint64_t capacity,uint64_t proposal_capacity,int32_t row_group,int32_t flags,
    uint64_t begin,void* stream);
#ifdef __cplusplus
}
#endif
