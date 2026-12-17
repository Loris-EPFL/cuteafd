#!/usr/bin/env python3
"""Index top-512 selection, deterministic ties and bounded tiled accumulation."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-lib',type=Path,required=True)
    parser.add_argument('--device',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--arm',choices=('cub','radix','both'),default='both',
                        help='selection kernel arm(s) to qualify (cub is the oracle)')
    args=parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.manual_seed(41512)
    lib=C.CDLL(str(args.native_lib))
    top=lib.cuteafd_v41_index_top512
    top.argtypes=[C.c_void_p]*4+[C.c_uint64,C.c_void_p]+[C.c_int32]*3+[C.c_void_p]
    top.restype=C.c_int32
    ext=lib.cuteafd_v41_index_top512_ext
    ext.argtypes=[C.c_void_p]*4+[C.c_uint64,C.c_void_p,C.c_void_p,C.c_int32,C.c_int32,
                  C.c_uint64,C.c_int32,C.c_uint32,C.c_void_p]
    ext.restype=C.c_int32
    radix=lib.cuteafd_v41_index_top512_radix
    radix.argtypes=[C.c_void_p]*4+[C.c_void_p,C.c_int32,C.c_int32,C.c_uint64,C.c_int32,
                    C.c_uint32,C.c_void_p]
    radix.restype=C.c_int32
    arms=('cub','radix') if args.arm=='both' else (args.arm,)
    stream=torch.cuda.Stream()
    results=[]
    with torch.cuda.stream(stream),torch.no_grad():
        def expected(scores,positions):
            valid=(positions>=0)&(positions<1048576)&~torch.isnan(scores)&(scores>-float('inf'))
            masked=scores.masked_fill(~valid,-float('inf'))
            by_id=positions.argsort(dim=-1,stable=True)
            by_score=masked.gather(-1,by_id).argsort(dim=-1,descending=True,stable=True)
            ranks=by_id.gather(-1,by_score)[...,:512]
            ids=positions.gather(-1,ranks).masked_fill(~valid.gather(-1,ranks),1<<62).sort(-1).values
            ids=ids.masked_fill(ids==1<<62,-1).int()
            result=torch.full((scores.shape[0],512),-1,device='cuda',dtype=torch.int32)
            result[:,:ids.shape[1]]=ids
            return result
        def scratch_for(q,count):
            return torch.empty(q*((count+1023)//1024)*512*2,device='cuda',dtype=torch.int64)
        def cub_call(scores,positions,carry,scratch,out,q,count,reset=1,inp=None):
            s=stream.cuda_stream if inp is None else inp
            return top(scores.data_ptr(),positions.data_ptr(),carry.data_ptr(),scratch.data_ptr(),
                       scratch.numel()*8,out.data_ptr(),q,count,reset,s)
        def radix_call(scores,positions,carry,out,q,width,reset=1,flags=0,begin=0,lengths=None,inp=None):
            s=stream.cuda_stream if inp is None else inp
            return radix(scores.data_ptr(),0 if positions is None else positions.data_ptr(),
                         carry.data_ptr(),out.data_ptr(),0 if lengths is None else lengths.data_ptr(),
                         q,width,begin,reset,flags,s)
        def ext_call(scores,positions,carry,scratch,out,lengths,q,width,reset=1,flags=0,begin=0,inp=None):
            s=stream.cuda_stream if inp is None else inp
            return ext(scores.data_ptr(),0 if positions is None else positions.data_ptr(),
                       carry.data_ptr(),scratch.data_ptr(),scratch.numel()*8,out.data_ptr(),
                       0 if lengths is None else lengths.data_ptr(),q,width,begin,reset,flags,s)
        for queries,count in ((1,1),(1,511),(1,512),(1,513),(3,1023),(16,1024),
                              (16,1025),(3,2049),(1,6145),(80,4095),(1,16384),(4096,3)):
            scores=torch.rand(queries,count,device='cuda').argsort(-1).float()-count//2
            positions=torch.rand(queries,count,device='cuda').argsort(-1)
            positions[:,7::79]=-1
            positions[:,11::83]=1048576
            scores[:,9::97]=float('nan')
            scores[:,5::101]=-float('inf')
            scratch=scratch_for(queries,count)
            carries={arm:torch.full((queries,512),-1,device='cuda',dtype=torch.int64) for arm in ('cub','radix')}
            outs={arm:torch.empty(queries,512,device='cuda',dtype=torch.int32) for arm in ('cub','radix')}
            def launch(arm,reset=1):
                if arm=='cub':
                    return cub_call(scores,positions,carries[arm],scratch,outs[arm],queries,count,reset)
                return radix_call(scores,positions,carries[arm],outs[arm],queries,count,reset)
            for arm in ('cub','radix'):
                assert launch(arm)==0
            oracle=outs['cub'].clone()
            for arm in arms:
                assert torch.equal(outs[arm],oracle), f'{arm} differs from cub oracle'
                torch.testing.assert_close(outs[arm],expected(scores,positions),rtol=0,atol=0)
                # With distinct reachable scores, the selected set also matches torch.topk.
                valid=(positions>=0)&(positions<1048576)&~torch.isnan(scores)&(scores>-float('inf'))
                masked=scores.masked_fill(~valid,-float('inf'))
                idx=masked.topk(min(512,count),dim=-1,sorted=False).indices
                ref=positions.gather(-1,idx).masked_fill(~valid.gather(-1,idx),1<<62).sort(-1).values
                ref=ref.masked_fill(ref==1<<62,-1).int()
                assert torch.equal(outs[arm][:,:ref.shape[1]],ref)
            # Graph capture with both arms, then extensive ties, signed zeros,
            # infinities and NaNs replayed without host argument changes.
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                assert launch('cub')==0
                assert launch('radix')==0
            scores.copy_(torch.floor(scores/17))
            scores[:,1::103]=float('inf')
            scores[:,2::107]=-0.
            scores[:,3::109]=0.
            graph.replay()
            oracle=outs['cub']
            for arm in arms:
                assert torch.equal(outs[arm],oracle)
                torch.testing.assert_close(outs[arm],expected(scores,positions),rtol=0,atol=0)
            scores.fill_(-float('inf'))
            graph.replay()
            for arm in arms:
                assert (outs[arm]==-1).all().item() and (carries[arm]==0).all().item()
            # CUB old-API guard checks.
            ptrs=[scores.data_ptr(),positions.data_ptr(),carries['cub'].data_ptr(),
                  scratch.data_ptr(),outs['cub'].data_ptr()]
            def call_cub(p=ptrs,n=count,q=queries,reset=1,size=None):
                return top(*p[:4],scratch.numel()*8 if size is None else size,p[4],q,n,reset,stream.cuda_stream)
            assert call_cub(size=scratch.numel()*8-1)!=0
            for i in range(5):
                bad=ptrs.copy();bad[i]=0;assert call_cub(bad)!=0
                bad[i]=(1<<64)-1;assert call_cub(bad)!=0
                bad=ptrs.copy();bad[i]+=1;assert call_cub(bad)!=0
                for j in range(i):
                    bad=ptrs.copy();bad[i]=ptrs[j];assert call_cub(bad)!=0
            for n,q,r in ((0,queries,1),(16385,queries,1),(count,0,1),(count,4097,1),(count,queries,2)):
                assert call_cub(n=n,q=q,reset=r)!=0
            # Radix guard checks (no scratch argument).
            rptrs=[scores.data_ptr(),positions.data_ptr(),carries['radix'].data_ptr(),
                   outs['radix'].data_ptr()]
            def call_rad(p=rptrs,n=count,q=queries,reset=1,flags=0,lengths=0,begin=0):
                return radix(p[0],p[1],p[2],p[3],lengths,q,n,begin,reset,flags,stream.cuda_stream)
            for i in range(4):
                bad=rptrs.copy();bad[i]=0;assert call_rad(bad)!=0
                bad[i]=(1<<64)-1;assert call_rad(bad)!=0
                bad=rptrs.copy();bad[i]+=1;assert call_rad(bad)!=0
                for j in range(i):
                    bad=rptrs.copy();bad[i]=rptrs[j];assert call_rad(bad)!=0
            for n,q,r in ((0,queries,1),(16385,queries,1),(count,0,1),(count,4097,1),(count,queries,2)):
                assert call_rad(n=n,q=q,reset=r)!=0
            assert call_rad(flags=16)!=0 and call_rad(flags=9)!=0
            assert call_rad(flags=2)!=0, 'partial requires lengths'
            assert radix(rptrs[0],0,rptrs[2],rptrs[3],0,queries,count,0,1,0,stream.cuda_stream)!=0
            assert (outs['cub']==-1).all().item() and (carries['cub']==0).all().item()
            assert (outs['radix']==-1).all().item() and (carries['radix']==0).all().item()
            results.append({'queries':queries,'candidates':count,'oracle_exact':True,
                            'torch_topk_untied_exact':True,'deterministic_ties_exact':True,
                            'changed_reset_graph':True,'all_invalid_empty':True,'guards':True,
                            'scratch_bytes':scratch.numel()*8})
            print(f'PASS queries={queries} candidates={count}',flush=True)
            del graph,scores,positions,scratch,carries,outs
        # Entire official maximum history, streamed through 64 bounded tiles.
        count=1048576;tile=16384
        scores=(torch.randperm(count,device='cuda').float()//64-count//128)[None]
        positions=torch.randperm(count,device='cuda')[None]
        reference=expected(scores,positions)
        tile_scratch=torch.empty(16*512*2,device='cuda',dtype=torch.int64)
        carries={arm:torch.empty(1,512,device='cuda',dtype=torch.int64) for arm in ('cub','radix')}
        outs={arm:torch.empty(1,512,device='cuda',dtype=torch.int32) for arm in ('cub','radix')}
        def tiled(order,arm):
            for i,t in enumerate(order):
                s=scores[:,t*tile:(t+1)*tile];p=positions[:,t*tile:(t+1)*tile]
                if arm=='cub':
                    rc=cub_call(s,p,carries[arm],tile_scratch,outs[arm],1,tile,int(i==0))
                else:
                    rc=radix_call(s,p,carries[arm],outs[arm],1,tile,int(i==0))
                assert rc==0
        for arm in ('cub','radix'):
            tiled(range(64),arm)
            assert torch.equal(outs[arm],reference)
        assert torch.equal(outs['cub'],outs['radix'])
        forward={arm:carries[arm].clone() for arm in ('cub','radix')}
        for arm in ('cub','radix'):
            tiled(reversed(range(64)),arm)
            assert torch.equal(outs[arm],reference) and torch.equal(carries[arm],forward[arm])
        # An uneven partition also changes scratch layout between calls, while
        # preserving the same query accumulator and full candidate set.
        for i,start in enumerate(range(0,count,8191)):
            s=scores[:,start:start+8191];p=positions[:,start:start+8191]
            assert cub_call(s,p,carries['cub'],tile_scratch,outs['cub'],1,s.shape[1],int(i==0))==0
            assert radix_call(s,p,carries['radix'],outs['radix'],1,s.shape[1],int(i==0))==0
        assert torch.equal(outs['cub'],reference) and torch.equal(carries['cub'],forward['cub'])
        assert torch.equal(outs['radix'],reference) and torch.equal(carries['radix'],forward['radix'])
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            tiled(range(64),'cub');tiled(range(64),'radix')
        scores.neg_()
        graph.replay()
        assert torch.equal(outs['cub'],expected(scores,positions))
        assert torch.equal(outs['radix'],expected(scores,positions))
        results.append({'queries':1,'history':count,'tile_candidates':tile,'tiles':64,
                        'forward_reverse_exact':True,'carry_order_independent':True,'uneven_partition_exact':True,
                        'changed_graph_exact':True,'scratch_bytes':tile_scratch.numel()*8})
        print('PASS tiled history=1048576 forward/reverse/graph',flush=True)
        # Extended ABI: implicit positions, device partial count and row bound.
        q,width,begin=3,2048,4096
        scores=torch.rand(q,width,device='cuda').argsort(-1).float()-width//2
        positions=torch.rand(q,width,device='cuda').argsort(-1)
        explicit=positions.contiguous()
        implicit=torch.arange(width,device='cuda')[None].expand(q,width)+begin
        implicit=implicit.masked_fill(implicit>=1048576,-1)
        scratch=scratch_for(q,width)
        out_rad=torch.empty(q,512,device='cuda',dtype=torch.int32)
        carry=torch.full((q,512),-1,device='cuda',dtype=torch.int64)
        out_ext=torch.empty(q,512,device='cuda',dtype=torch.int32)
        assert radix_call(scores,None,carry,out_rad,q,width,reset=1,flags=1,begin=begin)==0
        assert ext_call(scores,None,carry,scratch,out_ext,None,q,width,reset=1,flags=1,begin=begin)==0
        want=expected(scores,implicit)
        assert torch.equal(out_rad,want) and torch.equal(out_ext,want)
        # Near the position limit: tail columns become invalid.
        q2,w2,b2=2,64,1048560
        s2=torch.rand(q2,w2,device='cuda')
        imp2=(torch.arange(w2,device='cuda')[None].expand(q2,w2)+b2).masked_fill(
            torch.arange(w2,device='cuda')[None]+b2>=1048576,-1)
        o2=torch.empty(q2,512,device='cuda',dtype=torch.int32)
        c2=torch.full((q2,512),-1,device='cuda',dtype=torch.int64)
        sc2=scratch_for(q2,w2)
        assert radix_call(s2,None,c2,o2,q2,w2,reset=1,flags=1,begin=b2)==0
        assert torch.equal(o2,expected(s2,imp2))
        assert ext_call(s2,None,c2,sc2,o2,None,q2,w2,reset=1,flags=1,begin=b2)==0
        assert torch.equal(o2,expected(s2,imp2))
        results.append({'kind':'implicit_positions','exact':True})
        print('PASS implicit positions',flush=True)
        # Device partial count: count_t=clamp(max_length-begin,0,width).
        q,width,begin=3,512,16
        max_length=150
        ends=torch.tensor([100,50,max_length],device='cuda',dtype=torch.int64)
        lengths_ext=torch.cat((ends,torch.tensor([max_length],device='cuda',dtype=torch.int64)))
        scores=torch.rand(q,width,device='cuda').argsort(-1).float()
        positions=torch.rand(q,width,device='cuda').argsort(-1)
        count_t=max(0,min(width,max_length-begin))
        masked=scores.clone(); masked[:,count_t:]=-float('inf')
        want=expected(masked,positions)
        scratch=scratch_for(q,width)
        out_r=torch.empty(q,512,device='cuda',dtype=torch.int32)
        out_x=torch.empty(q,512,device='cuda',dtype=torch.int32)
        carry=torch.full((q,512),-1,device='cuda',dtype=torch.int64)
        assert radix_call(scores,positions,carry,out_r,q,width,reset=1,flags=2,begin=begin,
                          lengths=lengths_ext)==0
        assert ext_call(scores,positions,carry,scratch,out_x,lengths_ext,q,width,reset=1,
                        flags=2,begin=begin)==0
        assert torch.equal(out_r,want) and torch.equal(out_x,want)
        # Row bound excludes pos >= lengths[row] even with finite scores.
        rb_masked=masked.clone()
        rb_masked=rb_masked.masked_fill(positions>=ends[:,None],-float('inf'))
        assert radix_call(scores,positions,carry,out_r,q,width,reset=1,flags=6,begin=begin,
                          lengths=lengths_ext)==0
        assert torch.equal(out_r,expected(rb_masked,positions))
        assert ext_call(scores,positions,carry,scratch,out_x,lengths_ext,q,width,reset=1,
                        flags=6,begin=begin)==0
        assert torch.equal(out_x,expected(rb_masked,positions))
        # Implicit positions + partial count together.
        imp=(torch.arange(width,device='cuda')[None].expand(q,width)+begin)
        assert radix_call(scores,None,carry,out_r,q,width,reset=1,flags=3,begin=begin,
                          lengths=lengths_ext)==0
        assert torch.equal(out_r,expected(masked,imp))
        results.append({'kind':'partial_row_bound','exact':True})
        print('PASS partial count and row bound',flush=True)
        # Reindex candidate-block positions (flag bit3) from the sorted list.
        q,width=2,1024
        scores=torch.rand(q,width,device='cuda').argsort(-1).float()
        blocks=torch.full((q,2048),-1,device='cuda',dtype=torch.int32)
        for row in range(q):
            chosen=torch.randperm(131072,device='cuda')[:40].sort().values.int()
            blocks[row,:40]=chosen
        ends=torch.tensor([9000,131072],device='cuda',dtype=torch.int64)
        col=torch.arange(width,device='cuda')
        bidx=blocks[:,col//8].long()
        bpos=bidx*8+(col%8)[None]
        valid=(blocks[:,col//8]>=0)&(blocks[:,col//8]<131072)&(ends[:,None]<=1048576)&(bpos<ends[:,None])
        pos_for_ref=torch.where(valid,bpos,torch.full_like(bpos,-1))
        want=expected(scores,pos_for_ref)
        out_r=torch.empty(q,512,device='cuda',dtype=torch.int32)
        carry=torch.full((q,512),-1,device='cuda',dtype=torch.int64)
        sc=scratch_for(q,width)
        out_x=torch.empty(q,512,device='cuda',dtype=torch.int32)
        assert radix_call(scores,blocks,carry,out_r,q,width,reset=1,flags=8,lengths=ends)==0
        assert ext_call(scores,blocks,carry,sc,out_x,ends,q,width,reset=1,flags=8)==0
        assert torch.equal(out_r,want) and torch.equal(out_x,want)
        results.append({'kind':'implicit_blocks','exact':True})
        print('PASS implicit blocks',flush=True)
        stream.synchronize()
    args.output.write_text(json.dumps({'scope':'Index top-512 selection only; deterministic lowest-position tie break',
        'arm':args.arm,'gpu':torch.cuda.get_device_name(args.device),'device':args.device,
        'native_library_sha256':hashlib.sha256(args.native_lib.read_bytes()).hexdigest(),'cases':results},indent=2)+'\n')


if __name__=='__main__':main()
