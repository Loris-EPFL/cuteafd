#include <atomic>
#include <mutex>
#include "v41_index_score.h"
#include "v41_index_scorer.h"
namespace {
cuteafd_v41_index_score_Kernel_Module_t module{};
cuteafd_v41_index_scorer_Kernel_Module_t scorer{};
std::atomic<int> loaded_device[2]{{-1},{-1}};
std::mutex initialization;
using ModuleFn = void (*)(void**);
int load(cudaLibrary_t& library, ModuleFn initialize, ModuleFn load_device, int device) {
  auto* ptr=&library;
  int status=0;
  const bool existing=library!=nullptr;
  void* init[]={&ptr,&status};
  if(!existing)initialize(init);
  if(!status) {void* args[]={&ptr,&device,&status};load_device(args);}
  if(status && !existing) {if(library)cudaLibraryUnload(library);library=nullptr;}
  return status;
}
}
extern "C" int32_t cuteafd_v41_index_scores_initialize() {
  int device=-1;
  auto status=cudaGetDevice(&device); if(status)return status;
  for(auto& owner:loaded_device)if(owner.load(std::memory_order_acquire)==device)return 0;
  std::lock_guard<std::mutex> lock(initialization);
  int slot=-1;
  for(int i=0;i<2;++i) {
    if(loaded_device[i].load()==device)return 0;
    if(slot<0 && loaded_device[i].load()<0)slot=i;
  }
  if(slot<0)return cudaErrorInvalidDevice;
  // Generated launch symbols are process-global. Configure the same CUDA
  // library on both devices rather than overwriting them with a second library.
  int result=load(module.module,_mlir_cuteafd_v41_index_score_cuda_init,
      _mlir_cuteafd_v41_index_score_cuda_load_to_device,device);
  if(!result)result=load(scorer.module,_mlir_cuteafd_v41_index_scorer_cuda_init,
      _mlir_cuteafd_v41_index_scorer_cuda_load_to_device,device);
  if(result)return result;
  loaded_device[slot].store(device,std::memory_order_release);
  return 0;
}
extern "C" int32_t cuteafd_v41_index_scores_overlay_aot(
    const uint8_t* q,const uint8_t* qs,const uint16_t* weights,const uint8_t* keys,
    const uint8_t* ks,const uint32_t* pages,const uint64_t* lengths,
    const uint64_t* metadata,const uint64_t* positions,float* output,
    const uint8_t* proposals,const uint8_t* ps,int32_t rows,int32_t width,
    int32_t slots,int32_t stride,uint64_t capacity,uint64_t proposal_capacity,void* stream) {
  // Normal serving initializes during planning. Direct ABI users must prewarm
  // outside graph capture, as for the existing native projection kernels.
  auto status=cuteafd_v41_index_scores_initialize();if(status)return status;
  return cute_dsl_cuteafd_v41_index_score_wrapper(&module,
      (void*)q,(void*)qs,(void*)weights,(void*)keys,(void*)ks,(void*)pages,
      (void*)lengths,(void*)metadata,(void*)positions,output,(void*)proposals,(void*)ps,
      rows,width,slots,stride,int64_t(capacity),int64_t(proposal_capacity),(cudaStream_t)stream);
}
extern "C" int32_t cuteafd_v41_index_scores_overlay_v2_aot(
    const uint8_t* q,const uint8_t* qs,const uint16_t* q_bf16,const uint16_t* weights,
    const uint8_t* keys,const uint8_t* ks,const uint32_t* pages,const uint64_t* lengths,
    const uint64_t* metadata,const uint64_t* positions,const uint64_t* selection_lengths,
    const uint64_t* max_length,float* output,const uint8_t* proposals,const uint8_t* ps,
    int32_t rows,int32_t width,int32_t count,int32_t slots,int32_t stride,
    uint64_t capacity,uint64_t proposal_capacity,int32_t row_group,int32_t flags,
    uint64_t begin,void* stream) {
  auto status=cuteafd_v41_index_scores_initialize();if(status)return status;
  return cute_dsl_cuteafd_v41_index_scorer_wrapper(&scorer,
      (void*)q,(void*)qs,(void*)q_bf16,(void*)weights,(void*)keys,(void*)ks,(void*)pages,
      (void*)lengths,(void*)metadata,(void*)positions,(void*)selection_lengths,
      (void*)max_length,output,(void*)proposals,(void*)ps,rows,width,count,slots,stride,
      int64_t(capacity),int64_t(proposal_capacity),row_group,flags,int64_t(begin),
      (cudaStream_t)stream);
}
