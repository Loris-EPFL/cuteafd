#include "v41_capacity.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "cuteafd_v41_index_scores.h"
#if CUTEAFD_HAVE_V41_HC_AOT
extern "C" int32_t cuteafd_v41_index_scores_overlay_aot(const uint8_t* q,const uint8_t* qs,const uint16_t* weights,
    const uint8_t* keys,const uint8_t* ks,const uint32_t* pages,const uint64_t* lengths,
    const uint64_t* metadata,const uint64_t* positions,float* output,
    const uint8_t* proposals,const uint8_t* proposal_scales,
    int32_t queries,int32_t candidates,int32_t slots,int32_t stride,uint64_t capacity,
    uint64_t proposal_capacity,void* stream);
extern "C" int32_t cuteafd_v41_index_scores_overlay_v2_aot(const uint8_t* q,const uint8_t* qs,
    const uint16_t* q_bf16,const uint16_t* weights,const uint8_t* keys,const uint8_t* ks,
    const uint32_t* pages,const uint64_t* lengths,const uint64_t* metadata,
    const uint64_t* positions,const uint64_t* selection_lengths,const uint64_t* max_length,
    float* output,const uint8_t* proposals,const uint8_t* proposal_scales,
    int32_t rows,int32_t width,int32_t count,int32_t slots,int32_t stride,
    uint64_t capacity,uint64_t proposal_capacity,int32_t row_group,int32_t flags,
    uint64_t begin,void* stream);
#endif
namespace {
bool valid(const void* p,uint64_t bytes,uint64_t alignment) {
  const auto a=reinterpret_cast<uintptr_t>(p);
  return a && a%alignment==0 && a<=UINTPTR_MAX-bytes;
}
bool disjoint(const void* a,uint64_t na,const void* b,uint64_t nb) {
  const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
  return x+na<=y || y+nb<=x;
}
__device__ float bf(float x) {return __bfloat162float(__float2bfloat16_rn(x));}
__device__ float value(uint8_t packed,int high,uint8_t scale) {
  const unsigned code=(packed>>(high*4))&15;
  const float level=code%8<4?float(code%8)*0.5f:
      (code%8==4?2.f:(code%8==5?3.f:(code%8==6?4.f:6.f)));
  const float s=scale==0?0x1p-127f:__uint_as_float(uint32_t(scale)<<23);
  return bf(__fmul_rn(code&8?-level:level,s));
}
__device__ float warp_sum(float x) {
  #pragma unroll
  for(int d=16;d;d>>=1)x=__fadd_rn(x,__shfl_down_sync(0xffffffffu,x,d));
  return x;
}
template<bool Overlay>
__global__ void scores_kernel(const uint8_t* q,const uint8_t* qs,const __nv_bfloat16* weights,
    const uint8_t* keys,const uint8_t* ks,const uint32_t* pages,const uint64_t* lengths,
    const uint64_t* metadata,const uint64_t* positions,float* output,int candidates,
    int slots,int stride,uint64_t capacity,const uint8_t* proposals,const uint8_t* proposal_scales,
    uint64_t proposal_capacity) {
  const uint64_t row=blockIdx.y,index=row*candidates+blockIdx.x;
  constexpr int width=Overlay?6:2;
  const uint64_t slot=metadata[row*width],causal=metadata[row*width+1],pos=positions[index];
  if(slot>=uint64_t(slots) || pos>=causal) {
    if(threadIdx.x==0)output[index]=-CUDART_INF_F;return;
  }
  const uint64_t committed=lengths[slot];
  uint64_t physical=0;
  const uint8_t* values=keys;const uint8_t* scales=ks;
  if constexpr(Overlay) {
    const uint64_t start=metadata[row*6+2],count=metadata[row*6+3],offset=metadata[row*6+4],step=metadata[row*6+5];
    // A proposal is an append-only view, never an overwrite of committed keys.
    // Validate the full descriptor before reading either source. Use subtraction
    // bounds to avoid wrapping attacker/stale U64 metadata.
    if(start!=committed || start>1048576 || count>1048576-start ||
        (step!=1 && step!=2) || offset>proposal_capacity ||
        (count && (offset>=proposal_capacity || count-1>(proposal_capacity-1-offset)/step))) {
      if(threadIdx.x==0)output[index]=-CUDART_INF_F;return;
    }
    if(pos>=committed) {
      if(pos-committed>=count) {if(threadIdx.x==0)output[index]=-CUDART_INF_F;return;}
      physical=offset+(pos-committed)*step;values=proposals;scales=proposal_scales;
    }
  }
  if(pos<committed) {
    if(pos>=uint64_t(stride)*256) {if(threadIdx.x==0)output[index]=-CUDART_INF_F;return;}
    physical=uint64_t(pages[slot*stride+pos/256])*256+pos%256;
    if(physical>=capacity) {if(threadIdx.x==0)output[index]=-CUDART_INF_F;return;}
  } else if constexpr(!Overlay) {
    if(threadIdx.x==0)output[index]=-CUDART_INF_F;return;
  }
  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
  float key[4];
  #pragma unroll
  for(int j=0;j<4;++j) {
    const int col=lane+j*32;
    key[j]=value(values[physical*64+col/2],col%2,scales[physical*4+j]);
  }
  __shared__ float partial[32];
  #pragma unroll
  for(int i=0;i<4;++i) {
    const int head=warp+i*8;
    const uint64_t qb=(row*32+head)*64,sb=(row*32+head)*4;
    float dot=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
      const int col=lane+j*32;
      const float query=value(q[qb+col/2],col%2,qs[sb+j]);
      dot=__fadd_rn(dot,__fmul_rn(query,key[j]));
    }
    dot=warp_sum(dot);
    if(lane==0) {
      const float rounded=bf(dot);
      partial[head]=bf(__fmul_rn(rounded<0.f?0.f:rounded,__bfloat162float(weights[row*32+head])));
    }
  }
  __syncthreads();
  if(warp==0) {
    const float sum=warp_sum(partial[lane]);
    if(lane==0)output[index]=bf(sum);
  }
}
__global__ void overlay_v2_kernel(const uint8_t* q,const uint8_t* qs,const uint16_t* q_bf16,
    const __nv_bfloat16* weights,const uint8_t* keys,const uint8_t* ks,const uint32_t* pages,
    const uint64_t* lengths,const uint64_t* metadata,const uint64_t* positions,
    const uint64_t* selection_lengths,const uint64_t* max_length,float* output,
    const uint8_t* proposals,const uint8_t* proposal_scales,int rows,int width,int count,
    int slots,int stride,
    uint64_t capacity,uint64_t proposal_capacity,int row_group,int flags,uint64_t begin) {
  const uint64_t row_base=uint64_t(blockIdx.y)*uint64_t(row_group);
  const int col=blockIdx.x;
  const bool implicit=(flags&1)!=0,partial=(flags&2)!=0,row_bound=(flags&4)!=0;
  const bool blocks=(flags&8)!=0,qbf=(flags&16)!=0;
  int active_count=blocks?width:count;
  if(partial && !blocks) {
    const uint64_t max_length_value=max_length[0];
    if(max_length_value>begin) {
      const uint64_t remaining=max_length_value-begin;
      if(remaining<uint64_t(width) && remaining<uint64_t(active_count))active_count=int(remaining);
    } else active_count=0;
  }
  const uint64_t slot=metadata[row_base*6];
  const uint64_t start=metadata[row_base*6+2],proposal_count=metadata[row_base*6+3];
  const uint64_t offset=metadata[row_base*6+4],step=metadata[row_base*6+5];
  uint64_t committed=0;
  bool descriptor=false;
  if(slot<uint64_t(slots)) {
    committed=lengths[slot];
    descriptor=(start==committed && start<=1048576 && proposal_count<=1048576-start &&
        (step==1 || step==2) && offset<=proposal_capacity &&
        (!proposal_count || (offset<proposal_capacity && proposal_count-1<=(proposal_capacity-1-offset)/step)));
  }
  uint64_t pos=0;
  bool pos_ok=false;
  if(col<width && col<active_count && descriptor) {
    if(blocks) {
      const int32_t block=reinterpret_cast<const int32_t*>(positions)[row_base*2048+col/8];
      const uint64_t end=selection_lengths[row_base];
      if(block>=0 && block<131072 && end<=1048576) {
        const uint64_t candidate=uint64_t(block)*8+uint64_t(col%8);
        if(candidate<end) { pos=candidate; pos_ok=true; }
      }
    } else if(implicit) {
      pos=begin+uint64_t(col); pos_ok=true;
    } else {
      const uint64_t candidate=positions[row_base*uint64_t(width)+uint64_t(col)];
      if(int64_t(candidate)>=0) { pos=candidate; pos_ok=true; }
    }
  }
  uint64_t physical=0;
  bool proposed=false,shared_valid=false;
  if(pos_ok) {
    if(pos<committed) {
      if(pos<uint64_t(stride)*256) {
        physical=uint64_t(pages[slot*uint64_t(stride)+pos/256])*256+pos%256;
        if(physical<capacity)shared_valid=true;
      }
    } else if(pos-committed<proposal_count) {
      physical=offset+(pos-committed)*step;
      proposed=true;
      shared_valid=true;
    }
  }
  float key[4];
  if(shared_valid) {
    const uint8_t* values=proposed?proposals:keys;
    const uint8_t* scales=proposed?proposal_scales:ks;
    #pragma unroll
    for(int j=0;j<4;++j) {
      const int key_col=int(threadIdx.x%32)+j*32;
      key[j]=value(values[physical*64+key_col/2],key_col%2,scales[physical*4+j]);
    }
  }
  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
  __shared__ float partial_values[32];
  for(int r=0;r<row_group;++r) {
    const uint64_t row=row_base+uint64_t(r);
    if(row>=uint64_t(rows))break;
    bool row_valid=shared_valid;
    if(row_valid && row_bound && implicit && !blocks) {
      const uint64_t cta_start=uint64_t(col&~63);
      if(begin+cta_start>=selection_lengths[row])row_valid=false;
    }
    if(row_valid) {
      const uint64_t causal=metadata[row*6+1];
      if(pos>=causal)row_valid=false;
    }
    const uint64_t index=row*uint64_t(width)+uint64_t(col);
    if(!row_valid) {
      if(threadIdx.x==0)output[index]=-CUDART_INF_F;
      continue;
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
      const int head=warp+i*8;
      float dot=0;
      #pragma unroll
      for(int j=0;j<4;++j) {
        const int key_col=lane+j*32;
        const float query=qbf?__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(q_bf16)[(row*32+head)*128+key_col]):
            value(q[(row*32+head)*64+key_col/2],key_col%2,qs[(row*32+head)*4+j]);
        dot=__fadd_rn(dot,__fmul_rn(query,key[j]));
      }
      dot=warp_sum(dot);
      if(lane==0) {
        const float rounded=bf(dot);
        partial_values[head]=bf(__fmul_rn(rounded<0.f?0.f:rounded,__bfloat162float(weights[row*32+head])));
      }
    }
    __syncthreads();
    if(warp==0) {
      const float sum=warp_sum(partial_values[lane]);
      if(lane==0)output[index]=bf(sum);
    }
    __syncthreads();
  }
}
}
extern "C" int32_t cuteafd_v41_index_scores(const uint8_t* q,const uint8_t* qs,const uint16_t* weights,
    const uint8_t* keys,const uint8_t* ks,const uint32_t* pages,const uint64_t* lengths,
    const uint64_t* metadata,const uint64_t* positions,float* output,
    int32_t queries,int32_t candidates,int32_t slots,int32_t stride,uint64_t capacity,void* stream) {
  if(queries<1 || queries>4096 || candidates<1 || candidates>16384 || slots<1 || slots>CUTEAFD_V41_MAX_REQUESTS ||
      stride<1 || stride>4096 || capacity<1 || capacity>67108864ull)return cudaErrorInvalidValue;
  const uint64_t rows=queries,count=rows*candidates,out=count*4;
  if(!valid(output,out,4))return cudaErrorInvalidValue;
  const void* ptrs[]={q,qs,weights,keys,ks,pages,lengths,metadata,positions};
  const uint64_t bytes[]={rows*2048,rows*128,rows*64,capacity*64,capacity*4,
      uint64_t(slots)*stride*4,uint64_t(slots)*8,rows*16,count*8};
  const int align[]={1,1,2,1,1,4,8,8,8};
  for(int i=0;i<9;++i)if(!valid(ptrs[i],bytes[i],align[i]) || !disjoint(ptrs[i],bytes[i],output,out))return cudaErrorInvalidValue;
  scores_kernel<false><<<dim3(candidates,queries),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      q,qs,reinterpret_cast<const __nv_bfloat16*>(weights),keys,ks,pages,lengths,
      metadata,positions,output,candidates,slots,stride,capacity,nullptr,nullptr,0);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_v41_index_scores_overlay(const uint8_t* q,const uint8_t* qs,const uint16_t* weights,
    const uint8_t* keys,const uint8_t* ks,const uint32_t* pages,const uint64_t* lengths,
    const uint64_t* metadata,const uint64_t* positions,float* output,
    const uint8_t* proposals,const uint8_t* proposal_scales,
    int32_t queries,int32_t candidates,int32_t slots,int32_t stride,uint64_t capacity,
    uint64_t proposal_capacity,void* stream) {
  if(queries<1 || queries>4096 || candidates<1 || candidates>16384 || slots<1 || slots>CUTEAFD_V41_MAX_REQUESTS ||
      stride<1 || stride>4096 || capacity<1 || capacity>67108864ull ||
      proposal_capacity<1 || proposal_capacity>4096)return cudaErrorInvalidValue;
  const uint64_t rows=queries,count=rows*candidates,out=count*4;
  if(!valid(output,out,4))return cudaErrorInvalidValue;
  const void* ptrs[]={q,qs,weights,keys,ks,pages,lengths,metadata,positions,proposals,proposal_scales};
  const uint64_t bytes[]={rows*2048,rows*128,rows*64,capacity*64,capacity*4,
      uint64_t(slots)*stride*4,uint64_t(slots)*8,rows*48,count*8,proposal_capacity*64,proposal_capacity*4};
  const int align[]={1,1,2,1,1,4,8,8,8,1,1};
  for(int i=0;i<11;++i)if(!valid(ptrs[i],bytes[i],align[i]) || !disjoint(ptrs[i],bytes[i],output,out))return cudaErrorInvalidValue;
#if CUTEAFD_HAVE_V41_HC_AOT
  return cuteafd_v41_index_scores_overlay_aot(q,qs,weights,keys,ks,pages,lengths,
      metadata,positions,output,proposals,proposal_scales,queries,candidates,slots,
      stride,capacity,proposal_capacity,stream);
#else
  scores_kernel<true><<<dim3(candidates,queries),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      q,qs,reinterpret_cast<const __nv_bfloat16*>(weights),keys,ks,pages,lengths,
      metadata,positions,output,candidates,slots,stride,capacity,proposals,proposal_scales,proposal_capacity);
  return cudaGetLastError();
#endif
}

extern "C" int32_t cuteafd_v41_index_scores_overlay_v2(const uint8_t* q,const uint8_t* qs,
    const uint16_t* q_bf16,const uint16_t* weights,const uint8_t* keys,const uint8_t* ks,
    const uint32_t* pages,const uint64_t* lengths,const uint64_t* metadata,
    const uint64_t* positions,const uint64_t* selection_lengths,const uint64_t* max_length,
    float* output,const uint8_t* proposals,const uint8_t* proposal_scales,
    int32_t rows,int32_t width,int32_t count,int32_t slots,int32_t stride,
    uint64_t capacity,uint64_t proposal_capacity,int32_t row_group,int32_t flags,
    uint64_t begin,void* stream) {
  if(rows<1 || rows>4096 || width<1 || width>16384 || count<1 || count>width ||
      slots<1 || slots>CUTEAFD_V41_MAX_REQUESTS || stride<1 || stride>4096 ||
      capacity<1 || capacity>67108864ull || proposal_capacity<1 || proposal_capacity>4096 ||
      (row_group!=1 && row_group!=2 && row_group!=4 && row_group!=8) ||
      flags<0 || (flags&~31)!=0 || ((flags&8) && row_group!=1) ||
      ((flags&4) && ((flags&1)==0 || (flags&8)!=0)) ||
      (!(flags&8) && (flags&1) && begin>1048576))return cudaErrorInvalidValue;
  const uint64_t rows_u=rows,out=rows_u*uint64_t(width)*4;
  if(!valid(output,out,4))return cudaErrorInvalidValue;
  const void* ptrs[16];
  uint64_t bytes[16];
  int align[16];
  int n=0;
  auto add=[&](const void* p,uint64_t size,int alignment) {
    ptrs[n]=p;bytes[n]=size;align[n]=alignment;++n;
  };
  add(q,rows_u*2048,1);
  add(qs,rows_u*128,1);
  add(weights,rows_u*64,2);
  add(keys,capacity*64,16);
  add(ks,capacity*4,4);
  add(pages,uint64_t(slots)*stride*4,4);
  add(lengths,uint64_t(slots)*8,8);
  add(metadata,rows_u*48,8);
  add(proposals,proposal_capacity*64,16);
  add(proposal_scales,proposal_capacity*4,4);
  if(flags&16)add(q_bf16,rows_u*8192,4);
  if(flags&8)add(positions,rows_u*8192,8);
  else if(!(flags&1))add(positions,rows_u*uint64_t(width)*8,8);
  if(flags&(4|8))add(selection_lengths,rows_u*8,8);
  if((flags&2) && !(flags&8))add(max_length,8,8);
  for(int i=0;i<n;++i)if(!valid(ptrs[i],bytes[i],align[i]) || !disjoint(ptrs[i],bytes[i],output,out))
    return cudaErrorInvalidValue;
#if CUTEAFD_HAVE_V41_HC_AOT
  const uint16_t* qbf=(flags&16)?q_bf16:reinterpret_cast<const uint16_t*>(weights);
  const uint64_t* pos_arg=positions?positions:lengths;
  const uint64_t* lengths_arg=selection_lengths?selection_lengths:lengths;
  const uint64_t* max_arg=max_length?max_length:lengths;
  return cuteafd_v41_index_scores_overlay_v2_aot(q,qs,qbf,weights,keys,ks,pages,lengths,
      metadata,pos_arg,lengths_arg,max_arg,output,proposals,proposal_scales,rows,width,count,slots,
      stride,capacity,proposal_capacity,row_group,flags,begin,stream);
#else
  overlay_v2_kernel<<<dim3(width,(rows+row_group-1)/row_group),256,0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      q,qs,q_bf16,reinterpret_cast<const __nv_bfloat16*>(weights),keys,ks,pages,lengths,
      metadata,positions,selection_lengths,max_length,output,proposals,proposal_scales,rows,
      width,count,slots,stride,capacity,proposal_capacity,row_group,flags,begin);
  return cudaGetLastError();
#endif
}
