#include "memory_failure.h"
#include "blas_owner.h"
#include "v41_capacity.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cublasLt.h>
#include <stdint.h>
#include <new>
#include <initializer_list>
#include "cuteafd_v41_compressor.h"
namespace {
constexpr uint64_t workspace_bytes=4*1024*1024;
bool valid(const void* p,uint64_t bytes,uint64_t alignment) {
  const auto a=reinterpret_cast<uintptr_t>(p);
  return a && a%alignment==0 && a<=UINTPTR_MAX-bytes;
}
bool disjoint(const void* a,uint64_t na,const void* b,uint64_t nb) {
  const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
  return x+na<=y || y+nb<=x;
}
int32_t bs(cublasStatus_t s){return s==CUBLAS_STATUS_SUCCESS?0:-int32_t(s);}
struct ProjectionPlan {
  cublasLtMatmulDesc_t operation=nullptr;
  cublasLtMatrixLayout_t weight=nullptr,input=nullptr,output=nullptr;
  cublasLtMatmulAlgo_t algorithm{};
  ~ProjectionPlan() {
    if(output)cublasLtMatrixLayoutDestroy(output);
    if(input)cublasLtMatrixLayoutDestroy(input);
    if(weight)cublasLtMatrixLayoutDestroy(weight);
    if(operation)cublasLtMatmulDescDestroy(operation);
  }
};
struct Handle {
  std::shared_ptr<cuteafd::BlasOwner> owner;
  cublasLtHandle_t blas=nullptr;
  void* workspace=nullptr;
  int device=0;
  ProjectionPlan plans[4];

};
cublasStatus_t set_rows(ProjectionPlan& plan,uint64_t rows) {
  auto status=cublasLtMatrixLayoutSetAttribute(plan.input,CUBLASLT_MATRIX_LAYOUT_COLS,&rows,sizeof(rows));
  if(status!=CUBLAS_STATUS_SUCCESS)return status;
  return cublasLtMatrixLayoutSetAttribute(plan.output,CUBLASLT_MATRIX_LAYOUT_COLS,&rows,sizeof(rows));
}
cublasStatus_t create_plan(Handle* h,ProjectionPlan& plan,int n,int k,cudaDataType_t dtype) {
  auto status=cublasLtMatmulDescCreate(&plan.operation,CUBLAS_COMPUTE_32F,CUDA_R_32F);
  if(status!=CUBLAS_STATUS_SUCCESS)return status;
  const cublasOperation_t transpose=CUBLAS_OP_T;
  status=cublasLtMatmulDescSetAttribute(plan.operation,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose));
  if(status!=CUBLAS_STATUS_SUCCESS)return status;
  status=cublasLtMatrixLayoutCreate(&plan.weight,CUDA_R_16BF,k,n,k);
  if(status!=CUBLAS_STATUS_SUCCESS)return status;
  status=cublasLtMatrixLayoutCreate(&plan.input,CUDA_R_16BF,k,16,k);
  if(status!=CUBLAS_STATUS_SUCCESS)return status;
  status=cublasLtMatrixLayoutCreate(&plan.output,dtype,n,16,n);
  if(status!=CUBLAS_STATUS_SUCCESS)return status;
  cublasLtMatmulPreference_t preference=nullptr;
  status=cublasLtMatmulPreferenceCreate(&preference);
  if(status!=CUBLAS_STATUS_SUCCESS)return status;
  const size_t bytes=workspace_bytes;
  status=cublasLtMatmulPreferenceSetAttribute(preference,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes));
  // Serving allocations and every projection row stride preserve 16-byte alignment.
  // Requiring it keeps tensor-core plans eligible; unaligned calls fail closed.
  const uint32_t alignment=16;
  for(auto attribute:{CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
    if(status==CUBLAS_STATUS_SUCCESS)
      status=cublasLtMatmulPreferenceSetAttribute(preference,attribute,&alignment,sizeof(alignment));
  }
  cublasLtMatmulHeuristicResult_t candidates[32]{};
  int count=0;
  if(status==CUBLAS_STATUS_SUCCESS)
    status=cublasLtMatmulAlgoGetHeuristic(h->blas,plan.operation,plan.weight,plan.input,plan.output,
                                         plan.output,preference,32,candidates,&count);
  cublasLtMatmulPreferenceDestroy(preference);
  if(status!=CUBLAS_STATUS_SUCCESS)return status;
  // Select at the same canonical M16 for every handle; never reselect on live M.
  for(int i=0;i<count;++i) {
    if(candidates[i].state!=CUBLAS_STATUS_SUCCESS)continue;
    auto algorithm=candidates[i].algo;
    const uint32_t split=0,reduction=CUBLASLT_REDUCTION_SCHEME_NONE;
    if(cublasLtMatmulAlgoConfigSetAttribute(&algorithm,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&split,sizeof(split))!=CUBLAS_STATUS_SUCCESS ||
       cublasLtMatmulAlgoConfigSetAttribute(&algorithm,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&reduction,sizeof(reduction))!=CUBLAS_STATUS_SUCCESS)continue;
    bool supported=true;
    for(uint64_t rows:{1,2,3,4,5,6,15,16,17,38,64,80,128,256,1024,4096}) {
      status=set_rows(plan,rows);
      if(status!=CUBLAS_STATUS_SUCCESS)return status;
      cublasLtMatmulHeuristicResult_t checked{};
      status=cublasLtMatmulAlgoCheck(h->blas,plan.operation,plan.weight,plan.input,plan.output,plan.output,&algorithm,&checked);
      if(status!=CUBLAS_STATUS_SUCCESS || checked.state!=CUBLAS_STATUS_SUCCESS || checked.workspaceSize>workspace_bytes) {
        supported=false;break;
      }
    }
    if(supported){plan.algorithm=algorithm;return set_rows(plan,16);}
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}
__global__ void index_store_kernel(const uint8_t* packed,const uint8_t* scales,
    const uint64_t* destinations,uint8_t* cache,uint8_t* cache_scales,uint64_t capacity) {
  const uint64_t row=blockIdx.x,dst=destinations[row];
  if(dst>=capacity)return;
  const int t=threadIdx.x;
  if(t<64)cache[dst*64+t]=packed[row*64+t];
  if(t<4)cache_scales[dst*4+t]=scales[row*4+t];
}
__device__ uint8_t index_pack_pair_values(float a,float b,uint64_t pair,uint8_t* packed,
    uint8_t* scales,uint32_t& exponent_out) {
  float maximum=fmaxf(fabsf(a),fabsf(b));
  const unsigned mask=__activemask();
  #pragma unroll
  for(int delta=8;delta;delta>>=1)
    maximum=fmaxf(maximum,__shfl_xor_sync(mask,maximum,delta,16));
  maximum=fmaxf(maximum,6.0f*0x1p-126f);
  const uint32_t bits=__float_as_uint(__fmul_rn(maximum,1.0f/6.0f));
  const uint32_t exponent=(bits>>23)+((bits&0x7fffffu)!=0);
  const float scale=__uint_as_float(exponent<<23);
  if(pair%16==0)scales[pair/16]=uint8_t(exponent);
  // Division by an exact power of two; the native conversion is saturating RNE.
  const uint8_t packed_byte=__nv_cvt_float2_to_fp4x2(
      make_float2(__fdiv_rn(a,scale),__fdiv_rn(b,scale)),__NV_E2M1,cudaRoundNearest);
  packed[pair]=packed_byte;
  exponent_out=exponent;
  return packed_byte;
}
__device__ void index_pack_pair(float a,float b,uint64_t pair,uint8_t* packed,uint8_t* scales) {
  uint32_t exponent=0;
  (void)index_pack_pair_values(a,b,pair,packed,scales,exponent);
}
// Same E2M1/E8M0 decode and BF16 RNE as the overlay score kernel's _pair.
__device__ uint16_t index_decode_fp4_bf16(uint8_t packed,unsigned high,uint8_t scale_byte) {
  const unsigned code=(unsigned(packed)>>(high*4))&15u;
  const unsigned magnitude=code&7u;
  float level=magnitude<4u?float(magnitude)*0.5f:
      (magnitude==4u?2.f:(magnitude==5u?3.f:(magnitude==6u?4.f:6.f)));
  if(code&8u)level=-level;
  const float scale=scale_byte==0?0x1p-127f:__uint_as_float(uint32_t(scale_byte)<<23);
  return __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(level,scale)));
}
__global__ void index_pack_kernel(const __nv_bfloat16* input,uint8_t* packed,
    uint8_t* scales,uint64_t groups) {
  const uint64_t pair=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(pair/16>=groups)return;
  index_pack_pair(__bfloat162float(input[pair*2]),__bfloat162float(input[pair*2+1]),pair,packed,scales);
}
__global__ void index_query_prepare_kernel(const __nv_bfloat16* input,const float* frequencies,
    const __nv_bfloat16* weights,uint8_t* packed,uint8_t* scales,__nv_bfloat16* scaled_weights,
    __nv_bfloat16* q_bf16) {
  const uint64_t pair=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const uint64_t head=pair/64,row=head/32;
  const int col=(pair%64)*2;
  float a=__bfloat162float(input[pair*2]),b=__bfloat162float(input[pair*2+1]);
  if(col>=64) {
    const uint64_t f=row*64+col-64;
    const float c=frequencies[f],s=frequencies[f+1];
    const float x=__bfloat162float(__float2bfloat16_rn(fmaf(a,c,-__fmul_rn(b,s))));
    const float y=__bfloat162float(__float2bfloat16_rn(fmaf(b,c,__fmul_rn(a,s))));
    a=x;b=y;
  }
  uint32_t exponent=0;
  const uint8_t packed_byte=index_pack_pair_values(a,b,pair,packed,scales,exponent);
  if(q_bf16) {
    // May alias input in place: every thread rewrites only the pair it read.
    uint16_t* decoded=reinterpret_cast<uint16_t*>(q_bf16);
    const uint8_t scale_byte=uint8_t(exponent);
    decoded[pair*2]=index_decode_fp4_bf16(packed_byte,0,scale_byte);
    decoded[pair*2+1]=index_decode_fp4_bf16(packed_byte,1,scale_byte);
  }
  if(col==0)scaled_weights[head]=__float2bfloat16_rn(__fmul_rn(__bfloat162float(weights[head]),0.015625f));
}
__device__ float sum_warp(float x) {
  for(int step=16;step;step>>=1)x=__fadd_rn(x,__shfl_down_sync(0xffffffffu,x,step));
  return x;
}
__global__ void pool_kernel(const float* kv,const float* scores,const float* pending_kv,
    const float* pending_scores,const uint64_t* predecessors,const __nv_bfloat16* weight,
    __nv_bfloat16* output,int slots) {
  const uint64_t row=blockIdx.x,previous=predecessors[row],base=row*512;
  const int t=threadIdx.x;
  // A source in the projection batch must precede this row. UINT64_MAX is the
  // normal no-output sentinel; all other invalid descriptors also fail closed.
  if(previous>=uint64_t(slots)+row) {
    output[base+t]=__float2bfloat16_rn(0);
    output[base+t+256]=__float2bfloat16_rn(0);
    return;
  }
  const float* old_kv=previous<uint64_t(slots)?pending_kv+previous*512:kv+(previous-slots)*512;
  const float* old_scores=previous<uint64_t(slots)?pending_scores+previous*512:scores+(previous-slots)*512;
  float pooled[2],square=0;
  #pragma unroll
  for(int j=0;j<2;++j) {
    const int col=t+j*256;
    const float a=old_scores[col],b=scores[base+col],maximum=fmaxf(a,b);
    const float ea=expf(a-maximum),eb=expf(b-maximum),sum=__fadd_rn(ea,eb);
    const float wa=__fdiv_rn(ea,sum),wb=__fdiv_rn(eb,sum);
    const float value=__fadd_rn(__fmul_rn(old_kv[col],wa),__fmul_rn(kv[base+col],wb));
    pooled[j]=__bfloat162float(__float2bfloat16_rn(value));
    square=__fadd_rn(square,__fmul_rn(pooled[j],pooled[j]));
  }
  __shared__ float partial[8],inverse;
  square=sum_warp(square);
  if(t%32==0)partial[t/32]=square;
  __syncthreads();
  if(t<32) {
    square=sum_warp(t<8?partial[t]:0);
    if(t==0)inverse=rsqrtf(__fadd_rn(square/512.0f,1e-20f));
  }
  __syncthreads();
  #pragma unroll
  for(int j=0;j<2;++j) {
    const int col=t+j*256;
    output[base+col]=__float2bfloat16_rn(__fmul_rn(__fmul_rn(pooled[j],inverse),__bfloat162float(weight[col])));
  }
}
}
extern "C" int32_t cuteafd_v41_compressor_create(void* workspace,uint64_t bytes,void** output) {
  if(!output)return cudaErrorInvalidValue;
  *output=nullptr;
  if(bytes<workspace_bytes || !valid(workspace,workspace_bytes,256))return cudaErrorInvalidValue;
  auto* h=new(std::nothrow)Handle{};
  if(!h)return cudaErrorMemoryAllocation;
  auto cuda=cudaGetDevice(&h->device);
  if(cuda!=cudaSuccess){delete h;return cuda;}
  auto status=cuteafd::borrow_blas(true,h->owner,"v41/blas/serving");
  if(status==CUBLAS_STATUS_SUCCESS)h->blas=h->owner->lt;
  if(status!=CUBLAS_STATUS_SUCCESS){delete h;return bs(status);}
  const int n[]={512,512,128,32},k[]={5120,5120,512,5120};
  for(int i=0;i<4;++i) {
    status=create_plan(h,h->plans[i],n[i],k[i],i==0?CUDA_R_32F:CUDA_R_16BF);
    if(status!=CUBLAS_STATUS_SUCCESS){delete h;return bs(status);}
  }
  h->workspace=workspace;*output=h;return 0;
}
extern "C" int32_t cuteafd_v41_compressor_destroy(void* opaque) {
  if(!opaque)return cudaErrorInvalidValue;
  delete static_cast<Handle*>(opaque);return 0;
}
static int32_t project(void* opaque,const uint16_t* input,
    const uint16_t* weight,void* output,int32_t rows,int32_t ratio,void* stream,int n,int k) {
  if(!opaque || rows<1 || rows>4096 || (ratio!=1 && ratio!=2))return cudaErrorInvalidValue;
  auto* h=static_cast<Handle*>(opaque);int device;auto cuda=cudaGetDevice(&device);
  if(cuda!=cudaSuccess)return cuda;
  if(device!=h->device)return cudaErrorInvalidDevice;
  const auto owner_status=cuteafd::check_blas_owner(h->owner);
  if(owner_status!=CUBLAS_STATUS_SUCCESS)return bs(owner_status);
  const uint64_t x=uint64_t(rows)*k*2,w=uint64_t(n)*k*2,o=uint64_t(rows)*n*(ratio==2?4:2);
  if(!valid(input,x,16)||!valid(weight,w,16)||!valid(output,o,16)||
      !disjoint(input,x,output,o)||!disjoint(weight,w,output,o)||
      !disjoint(h->workspace,workspace_bytes,input,x)||!disjoint(h->workspace,workspace_bytes,weight,w)||
      !disjoint(h->workspace,workspace_bytes,output,o))return cudaErrorInvalidValue;
  if(n!=512 && ratio!=1)return cudaErrorInvalidValue;
  auto& plan=h->plans[n==512?(ratio==2?0:1):(n==128?2:3)];
  auto status=set_rows(plan,uint64_t(rows));
  if(status!=CUBLAS_STATUS_SUCCESS)return bs(status);
  const float alpha=1,beta=0;
  return bs(cublasLtMatmul(h->blas,plan.operation,&alpha,weight,plan.weight,input,plan.input,
      &beta,output,plan.output,output,plan.output,&plan.algorithm,h->workspace,workspace_bytes,
      reinterpret_cast<cudaStream_t>(stream)));
}
extern "C" int32_t cuteafd_v41_compressor_project(void* handle,const uint16_t* input,
    const uint16_t* weight,void* output,int32_t rows,int32_t ratio,void* stream) {
  return project(handle,input,weight,output,rows,ratio,stream,512,5120);
}
extern "C" int32_t cuteafd_v41_index_key_project(void* handle,const uint16_t* input,
    const uint16_t* weight,uint16_t* output,int32_t rows,void* stream) {
  return project(handle,input,weight,output,rows,1,stream,128,512);
}
extern "C" int32_t cuteafd_v41_index_pack(const uint16_t* input,uint8_t* packed,
    uint8_t* scales,int32_t rows,void* stream) {
  if(rows<1 || rows>131072)return cudaErrorInvalidValue;
  const uint64_t x=uint64_t(rows)*256,p=uint64_t(rows)*64,s=uint64_t(rows)*4;
  if(!valid(input,x,2)||!valid(packed,p,1)||!valid(scales,s,1)||
      !disjoint(input,x,packed,p)||!disjoint(input,x,scales,s)||
      !disjoint(packed,p,scales,s))return cudaErrorInvalidValue;
  index_pack_kernel<<<(p+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const __nv_bfloat16*>(input),packed,scales,uint64_t(rows)*4);
  return cudaGetLastError();
}
extern "C" int32_t cuteafd_v41_index_store(const uint8_t* packed,const uint8_t* scales,
    const uint64_t* destinations,uint8_t* cache,uint8_t* cache_scales,
    int32_t rows,uint64_t capacity,void* stream) {
  if(rows<1 || rows>4096 || capacity<1 || capacity>64*1048576ull)return cudaErrorInvalidValue;
  const void* ptrs[]={packed,scales,destinations,cache,cache_scales};
  const uint64_t bytes[]={uint64_t(rows)*64,uint64_t(rows)*4,uint64_t(rows)*8,capacity*64,capacity*4};
  for(int i=0;i<5;++i) {
    if(!valid(ptrs[i],bytes[i],i==2?8:1))return cudaErrorInvalidValue;
    for(int j=0;j<i;++j)if(!disjoint(ptrs[i],bytes[i],ptrs[j],bytes[j]))return cudaErrorInvalidValue;
  }
  index_store_kernel<<<rows,64,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      packed,scales,destinations,cache,cache_scales,capacity);
  return cudaGetLastError();
}
extern "C" int32_t cuteafd_v41_compressor_pool(const float* kv,const float* scores,
    const float* pending_kv,const float* pending_scores,const uint64_t* predecessors,
    const uint16_t* norm_weight,uint16_t* output,int32_t rows,int32_t slots,void* stream) {
  if(rows<1 || rows>4096 || slots<1 || slots>CUTEAFD_V41_MAX_REQUESTS)return cudaErrorInvalidValue;
  const void* inputs[]={kv,scores,pending_kv,pending_scores,predecessors,norm_weight};
  const uint64_t sizes[]={uint64_t(rows)*2048,uint64_t(rows)*2048,uint64_t(slots)*2048,
      uint64_t(slots)*2048,uint64_t(rows)*8,1024};
  const uint64_t o=uint64_t(rows)*1024;
  if(!valid(output,o,2))return cudaErrorInvalidValue;
  for(int i=0;i<6;++i)if(!valid(inputs[i],sizes[i],i==4?8:(i==5?2:4))||!disjoint(inputs[i],sizes[i],output,o))return cudaErrorInvalidValue;
  pool_kernel<<<rows,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(kv,scores,pending_kv,pending_scores,
      predecessors,reinterpret_cast<const __nv_bfloat16*>(norm_weight),reinterpret_cast<__nv_bfloat16*>(output),slots);
  return cudaGetLastError();
}

extern "C" int32_t cuteafd_v41_index_weights_project(void* handle,const uint16_t* input,
    const uint16_t* weight,uint16_t* output,int32_t rows,void* stream) {
  return project(handle,input,weight,output,rows,1,stream,32,5120);
}
extern "C" int32_t cuteafd_v41_index_query_prepare(const uint16_t* input,const float* frequencies,
    const uint16_t* weights,uint8_t* packed,uint8_t* scales,uint16_t* scaled_weights,
    uint16_t* q_bf16,int32_t rows,void* stream) {
  if(rows<1 || rows>4096)return cudaErrorInvalidValue;
  const uint64_t r=rows;
  const void* ptrs[]={input,frequencies,weights,packed,scales,scaled_weights};
  const uint64_t bytes[]={r*8192,r*256,r*64,r*2048,r*128,r*64};
  const int alignment[]={2,4,2,1,1,2};
  for(int i=0;i<6;++i) {
    if(!valid(ptrs[i],bytes[i],alignment[i]))return cudaErrorInvalidValue;
    if(i>=3)for(int j=0;j<i;++j)if(!disjoint(ptrs[i],bytes[i],ptrs[j],bytes[j]))return cudaErrorInvalidValue;
  }
  if(q_bf16) {
    if(!valid(q_bf16,r*8192,2))return cudaErrorInvalidValue;
    if(reinterpret_cast<const void*>(q_bf16)!=input) {
      for(int i=0;i<6;++i)if(!disjoint(q_bf16,r*8192,ptrs[i],bytes[i]))return cudaErrorInvalidValue;
    } else if(!disjoint(input,r*8192,frequencies,r*256)||!disjoint(input,r*8192,weights,r*64)) {
      return cudaErrorInvalidValue;
    }
  }
  index_query_prepare_kernel<<<rows*8,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const __nv_bfloat16*>(input),frequencies,reinterpret_cast<const __nv_bfloat16*>(weights),
      packed,scales,reinterpret_cast<__nv_bfloat16*>(scaled_weights),reinterpret_cast<__nv_bfloat16*>(q_bf16));
  return cudaGetLastError();
}
