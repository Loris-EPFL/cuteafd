#!/usr/bin/env python3
"""Export the pointer-only V4.1 FP4 overlay scorers; reject unexpected C ABIs."""

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / _d) for _d in ("lib",)]  # sibling tool dirs
import argparse, hashlib, json, re
from pathlib import Path
import _pinned_sparkinfer  # noqa: F401
from b12x._lib.aot_target import describe_target

describe_target('sm120')
import torch
import cutlass.cute as cute
from cutlass import Uint8, Uint32, Int32, Int64, BFloat16, Float32
from b12x._lib.compiler import compile as compile_kernel, KernelCompileSpec
from b12x._lib.utils import make_ptr, current_cuda_stream
from b12x.attention.dsa_indexer._v41_overlay import V41OverlayScore, V41OverlayScoreR

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output-dir',type=Path,required=True)
a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
normalize=lambda x: re.sub(r'\s+','',x)

def check(node,prefix,leaf,pointers,i32,i64,stream_type='cudaStream_t',extra_types=()):
    h=(a.output_dir/(node+'.h')).read_text()
    expected=[prefix+'_Kernel_Module_t *module']
    expected += ['void *'+x for x in pointers]
    # Caller supplies ordered non-pointer C declarations (i32/i64/etc) after pointers.
    expected += extra_types
    expected += [stream_type+' stream']
    sig=re.search(r'static inline int32_t cute_dsl_'+prefix+r'_wrapper\(([^)]*)\)',h)
    if not sig or normalize(sig[1])!=normalize(','.join(expected)):
        raise ValueError('unexpected V4.1 index generated signature for '+node)
    arg_names=list(pointers)+[decl.split()[-1] for decl in extra_types]+['stream']
    args=re.search(r'void \*args\[(\d+)\] = \{([^}]*)\}',h)
    if not args or int(args[1])!=len(arg_names)+1 or normalize(args[2])!=','.join('&'+x for x in arg_names+['ret']):
        raise ValueError('unexpected V4.1 index generated dispatch order for '+node)
    return h

# Original packed-Q single-row scorer, retained as the bitwise oracle/dispatch.
types=[Uint8,Uint8,BFloat16,Uint8,Uint8,Uint32,Int64,Int64,Int64,Float32,Uint8,Uint8]
raw=compile_kernel(V41OverlayScore(),
    *[make_ptr(t,16,cute.AddressSpace.gmem,assumed_align=1) for t in types],
    Int32(1),Int32(1),Int32(1),Int32(1),Int64(256),Int64(1),current_cuda_stream(),
    compile_spec=KernelCompileSpec.from_key('attention.indexer.v41_overlay',1,()))
raw.export_to_c(str(a.output_dir),'v41_index_score','cuteafd_v41_index_score')
pointers='q qs weights keys ks pages lengths metadata positions output proposals ps'.split()
check('v41_index_score','cuteafd_v41_index_score','v41_index_score',pointers,None,None,
      extra_types=['int32_t rows','int32_t width','int32_t slots','int32_t stride',
                   'int64_t capacity','int64_t proposal_capacity'])

# Extended row-grouped scorer: decoded-BF16 Q, implicit positions/blocks, partial tiles.
types_r=[Uint8,Uint8,BFloat16,BFloat16,Uint8,Uint8,Uint32,Int64,Int64,Int64,Int64,Int64,
         Float32,Uint8,Uint8]
raw_r=compile_kernel(V41OverlayScoreR(),
    *[make_ptr(t,16,cute.AddressSpace.gmem,assumed_align=1) for t in types_r],
    Int32(1),Int32(1),Int32(1),Int32(1),Int32(1),Int64(256),Int64(1),Int32(1),Int32(0),
    Int64(0),current_cuda_stream(),
    compile_spec=KernelCompileSpec.from_key('attention.indexer.v41_overlay_r',1,()))
raw_r.export_to_c(str(a.output_dir),'v41_index_scorer','cuteafd_v41_index_scorer')
pointers_r='q qs q_bf16 weights keys ks pages lengths metadata positions selection_lengths max_length output proposals ps'.split()
check('v41_index_scorer','cuteafd_v41_index_scorer','v41_index_scorer_r',pointers_r,None,None,
      extra_types=['int32_t rows','int32_t width','int32_t count','int32_t slots','int32_t stride',
                   'int64_t capacity','int64_t proposal_capacity','int32_t row_group',
                   'int32_t flags','int64_t begin'])

artifacts=[a.output_dir/(node+ext)
           for node in ('v41_index_score','v41_index_scorer') for ext in ('.h','.o')]
manifest=dict(modules=['v41_index_score','v41_index_scorer'],
    pointers={'v41_index_score':pointers,'v41_index_scorer':pointers_r},
    i32={'v41_index_score':['rows','width','slots','stride'],
         'v41_index_scorer':['rows','width','count','slots','stride','row_group','flags']},
    i64={'v41_index_score':['capacity','proposal_capacity'],
         'v41_index_scorer':['capacity','proposal_capacity','begin']},
    artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts})
(a.output_dir/'v41_index_score.json').write_text(json.dumps(manifest,indent=2)+'\n')
if torch.cuda.is_initialized():
    raise RuntimeError('offline V4.1 index export initialized CUDA')
