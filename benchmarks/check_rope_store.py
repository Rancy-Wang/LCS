"""Bitwise packed RoPE/private-KV equivalence, poison guards and graph timing."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--gpu',type=int,default=5)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from lcs.engines.engine_batch import rope_qk
from lcs.engines.ragged_attention import RaggedLCSAttention

torch.set_num_threads(1);torch.set_grad_enabled(False);torch.manual_seed(1010)
dev,dt='cuda',torch.bfloat16
H,D,W,T=16,128,8,2304
checks=0;records=[]


def bits_equal(x,y):
    assert torch.equal(x.contiguous().view(torch.int16),y.contiguous().view(torch.int16))


def graph_ms(fn):
    for _ in range(3):fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(32):fn()
    for _ in range(5):graph.replay()
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times=[]
    for _ in range(9):
        start.record();graph.replay();end.record();end.synchronize()
        times.append(start.elapsed_time(end)/32)
    return statistics.median(times)


for B in [1,2,4,8,16]:
    mq=RaggedLCSAttention(B,H,D,T,W,dev,False)
    patterns=[[v]*B for v in [0,1,3,7,8]]+[[[0,8,1,3][b%4] for b in range(B)]]
    for widths in patterns:
        width=torch.tensor(widths,device=dev,dtype=torch.long)
        qs=width.cumsum(0)-width
        used=sum(widths)
        for N in sorted({max(1,used),max(B,((used+B-1)//B)*B),B*W}):
            for ut in range(4):
                M=N+B*(ut>0)
                # Non-contiguous row pitch exercises the original QKV view.
                y=torch.randn(M,3*H*D+16,device=dev,dtype=dt)[:,:3*H*D]
                angles=torch.randn(M,D,device=dev)
                cos,sin=angles.cos().to(dt),angles.sin().to(dt)
                # Include signed zeros; old spec store sums one lane and zeros.
                y[:,::17]=-0.0
                y[used:N]=float('nan');cos[used:N]=float('nan');sin[used:N]=float('nan')
                banks=[torch.randn(B,H,Q,D,device=dev,dtype=dt) for Q in [W,W,4,4]]
                refbanks=[x.clone() for x in banks];newbanks=[x.clone() for x in banks]
                q,k=rope_qk(y,cos,sin,H,D)
                v=y.view(M,3,H,D)[:,2]
                mq.store(k,v,*refbanks,qs,width,N,ut)
                out=mq.rope_store(y,cos,sin,*newbanks,qs,width,N,ut)
                bits_equal(q[:used],out[:used])
                if ut:bits_equal(q[N:],out[N:])
                for ref,new in zip(refbanks,newbanks):
                    bits_equal(ref,new)
                    assert torch.isfinite(new).all()
                # All other speculative UT slots must retain their old owner.
                for old,new in zip(banks[2:],newbanks[2:]):
                    for slot in range(4):
                        if not ut or slot!=ut-1:bits_equal(old[:,:,slot],new[:,:,slot])
                checks+=1
    # Actual all-active fixed shapes and a ragged 7-token bucket, both ends of
    # the recurrence. Arithmetic checks above cover inactive/mixed/tight rows.
    for width_value in [8,7]:
        width=torch.full((B,),width_value,device=dev,dtype=torch.long)
        qs=width.cumsum(0)-width;N=B*width_value
        for ut in [0,3]:
            M=N+B*(ut>0)
            y=torch.randn(M,3*H*D,device=dev,dtype=dt)
            angles=torch.randn(M,D,device=dev);cos,sin=angles.cos().to(dt),angles.sin().to(dt)
            banks=[torch.zeros(B,H,Q,D,device=dev,dtype=dt) for Q in [W,W,4,4]]
            def old():
                q,k=rope_qk(y,cos,sin,H,D)
                mq.store(k,y.view(M,3,H,D)[:,2],*banks,qs,width,N,ut)
                return q
            def new():return mq.rope_store(y,cos,sin,*banks,qs,width,N,ut)
            before=graph_ms(old);after=graph_ms(new)
            rec=dict(B=B,N=N,ut=ut,baseline_ms=before,fused_ms=after,speedup=before/after)
            records.append(rec);print(json.dumps(rec),flush=True)
    print('PASS bitwise Q/K/V, zero padding, NaN poison, slot ownership',B,flush=True)

a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(dict(checks=checks,records=records),indent=2)+'\n')
print('PASS fused RoPE/private store',checks,'cases',flush=True)
