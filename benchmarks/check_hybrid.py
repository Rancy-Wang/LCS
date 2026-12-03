"""Full-weight CPU audit and GPU numerical/ownership checks before Gate3."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--cpu',action='store_true');p.add_argument('--gpu',type=int,default=3)
p.add_argument('--base',default='/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash')
p.add_argument('--checkpoint',default='/homes/ruoxi07/experiments/ouro-hybrid-dflash-20261202/checkpoints/B3b_DSparkMarkov/checkpoint.pt')
a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']='' if a.cpu else str(a.gpu)
import torch
from lcs.models.dflash import DFlashWeights,rms
torch.set_num_threads(1);torch.set_grad_enabled(False);torch.manual_seed(71)
if a.cpu:
    for variant in ['dflash','dspark']:
        w=DFlashWeights.load(a.base,variant,a.checkpoint)
        print(json.dumps(w.provenance),flush=True)
        assert all(torch.isfinite(t).all() for t in w.weights.values())
        if w.markov:assert all(torch.isfinite(t).all() for t in w.markov.values())
        del w
    print('PASS CPU full weights/shapes/finiteness/SHA/feature contract',flush=True)
    raise SystemExit(0)
from lcs.engines.lcs_attention import LCSAttention
from lcs.engines.ragged_attention import RaggedLCSAttention
from lcs.engines.hybrid_kernels import DFlashAttention,DFlashRuntime,greedy_confidence
from lcs.engines import fused_gemm as fg
from lcs.models.ouro_min import rope_cos_sin
fg.EXACT_ROUND=1
dev='cuda';dt=torch.bfloat16
rand=lambda *s:torch.randn(*s,device=dev,dtype=dt)*.3
B,H,D,T,W=2,2,128,2304,8
kc,vc,k0,v0=[rand(B,H,T,D) for _ in range(4)]
vk,vv,vk0,vv0=[rand(B,H,W,D) for _ in range(4)]
sk,sv=[rand(B,H,4,D) for _ in range(2)]
width=torch.tensor([8,3],device=dev);qs=width.cumsum(0)-width
for det in [True,False]:
 fixed=LCSAttention(B,H,D,T,W,dev,det);rag=RaggedLCSAttention(B,H,D,T,W,dev,det)
 for L in [0,63,64,127,128,2048]:
  lens=torch.tensor([L,max(0,L-3)],device=dev)
  for ut in range(4):
   R=W+(ut>0);q=rand(B,R,H,D)
   base=torch.tensor([8,2],device=dev);start=torch.tensor([0,max(0,ut-1)],device=dev)
   bk,bv=sk.clone(),sv.clone()
   if ut:
    for b in range(B):
     bk[b,:,:int(start[b])]=float('nan');bv[b,:,:int(start[b])]=float('nan')
     bk[b,:,ut:]=float('nan');bv[b,:,ut:]=float('nan')
   for shallow in ([False] if not ut else [False,True]):
    ref=fixed(q.reshape(B*R,H,D),kc,vc,k0,v0,vk,vv,vk0,vv0,bk,bv,lens,width,base,start,ut,shallow).view(B,R,H,D)
    for N in [11,16]:
     packed=rand(N+B*(ut>0),H,D)
     packed[:8]=q[0,:8];packed[8:11]=q[1,:3]
     if ut:packed[N:]=q[:,W]
     out=rag(packed,kc,vc,k0,v0,vk,vv,vk0,vv0,bk,bv,lens,width,base,start,qs,N,ut,shallow).view(-1,H,D)
     for b in range(B):
      n=int(width[b]);s=int(qs[b]);assert torch.equal(out[s:s+n],ref[b,:n]),('ragged',det,L,ut,shallow,N,b)
     if ut:assert torch.equal(out[N:],ref[:,W]),('branch',det,L,ut,shallow,N)
 # Packed private storage and accepted-only commit.
 N=16;k,v=rand(N+B,H,D),rand(N+B,H,D)
 tk,tv=rand(B,H,W,D),rand(B,H,W,D);sb,sbv=rand(B,H,4,D),rand(B,H,4,D)
 rag.store(k,v,tk,tv,sb,sbv,qs,width,N,2)
 for b in range(B):
  n,s=int(width[b]),int(qs[b]);assert torch.equal(tk[b,:,:n],k[s:s+n].transpose(0,1))
  assert torch.equal(sb[b,:,1],k[N+b])
 count=torch.tensor([0,3],device=dev);lens=torch.tensor([63,2048],device=dev)
 fullk=rand(4,2,B,H,T,D);fullv=rand(4,2,B,H,T,D);origk,origv=fullk.clone(),fullv.clone()
 tailsk,tailsv=rand(4,2,B,H,W,D),rand(4,2,B,H,W,D)
 rag.commit(tailsk,tailsv,fullk,fullv,lens,count)
 origk[:,:,1,:,2048:2051]=tailsk[:,:,1,:,:3];origv[:,:,1,:,2048:2051]=tailsv[:,:,1,:,:3]
 assert torch.equal(fullk,origk) and torch.equal(fullv,origv)
 print('PASS ragged masks/exact fixed equivalence/poison/storage/commit DET',int(det),flush=True)

att=DFlashAttention(B,H,D,T,W,dev)
for L in [0,63,2048]:
 lens=torch.tensor([L,max(0,L-3)],device=dev);q=rand(B*W,H,D)
 hk,hv,nk,nv=[rand(B,H,W,D) for _ in range(4)]
 valid=torch.tensor([[1,1,0,0,0,0,0,0],[1,0,0,0,0,0,0,0]],device=dev,dtype=torch.bool)
 for b in range(B):hk[b,:,~valid[b]]=float('nan');hv[b,:,~valid[b]]=float('nan')
 for active in [torch.tensor([1,1],device=dev,dtype=torch.bool),torch.tensor([1,0],device=dev,dtype=torch.bool)]:
  out=att(q,kc,vc,hk,hv,nk,nv,lens,valid,active).view(B,W,H,D)
  for b in range(B):
   if not active[b]:assert not out[b].any();continue
   keys=torch.cat((kc[b,:,:int(lens[b])],hk[b,:,valid[b]],nk[b]),1)
   vals=torch.cat((vc[b,:,:int(lens[b])],hv[b,:,valid[b]],nv[b]),1)
   ref=torch.nn.functional.scaled_dot_product_attention(q.view(B,W,H,D)[b].transpose(0,1)[None],keys[None],vals[None])[0].transpose(0,1)
   assert torch.isfinite(out[b]).all() and (out[b]-ref).abs().max()<.008
print('PASS DFlash dual context/noncausal/poison/inactive',flush=True)
x,r=rand(16,2048),rand(16,2048);weight=torch.ones(2048,device=dev,dtype=dt)
xo,h=fg.prep(x,r,None,None,weight,1e-6,norm_residual=False)
assert torch.equal(xo,x+r) and (h-rms(x+r,weight,1e-6)).abs().max()<.016
active=torch.tensor([1,0],device=dev,dtype=torch.bool);ww=rand(512,2048)
y=fg.gemm(x,ww,active=active,group=8);ref=fg.gemm(x,ww)
assert not y[8:].any() and torch.equal(y[:8],ref[:8])
print('PASS ordinary residual and masked GEMM',flush=True)
for M in [1,7,16,112]:
 logits=rand(M,49152);logits[:,:2]=20  # exact tie, first ID must win
 ids,conf=greedy_confidence(logits)
 assert torch.equal(ids,logits.argmax(-1))
 assert torch.allclose(conf,logits.float().softmax(-1).amax(-1),rtol=2e-5,atol=1e-7)
print('PASS fused greedy/confidence and tie handling',flush=True)

# Real checkpoint layers with a lightweight deterministic target readout.
# Attention/MLP use all real 10k/full-tuned weights; the token embedding/readout
# fixtures are independent of the target, whose full-model parity is Gate3.
for variant in ['dflash','dspark']:
 bundle=DFlashWeights.load(a.base,variant,a.checkpoint,dev)
 embed=torch.nn.Embedding(49152,2048,device=dev,dtype=dt)
 lm=torch.nn.Linear(2048,49152,bias=False,device=dev,dtype=dt)
 o=SimpleNamespace(device=dev,dtype=dt,embed_tokens=embed,lm_head=lm,
     rope=lambda pos:rope_cos_sin(pos,128,1e6,dt))
 runtime=DFlashRuntime(bundle,o,1,64)
 features=rand(1,17,10240);lens=torch.tensor([17],device=dev)
 runtime.prefill(features,lens)
 ctx=bundle.project_reference(features)
 tokens=torch.arange(8,device=dev)[None]+30;hw=torch.tensor([3],device=dev)
 head=rand(1,8,2048);valid=torch.tensor([[1,1,0,0,0,0,0,0]],device=dev,dtype=torch.bool)
 pred,conf,hidden=runtime.draft(tokens,hw,head,valid,lens,torch.ones(1,device=dev,dtype=torch.bool))
 ids=torch.where(torch.arange(8,device=dev)[None]<hw[:,None],tokens,16)
 reference=bundle.forward_reference(embed(ids),ctx,lens,head,valid)
 rel=(hidden.float()-reference.float()).norm()/reference.float().norm()
 cos=torch.nn.functional.cosine_similarity(hidden.float().flatten(),reference.float().flatten(),dim=0)
 assert torch.isfinite(hidden).all() and rel<.03 and cos>.999,(variant,rel.item(),cos.item())
 assert torch.equal(pred[:,:2],tokens[:,1:3]) and torch.isfinite(conf).all()
 beforek,beforev=runtime.kc.clone(),runtime.vc.clone()
 runtime.append(rand(1,8,10240),lens,torch.tensor([2],device=dev))
 assert torch.equal(beforek[:,:,:,:17],runtime.kc[:,:,:,:17]) and torch.equal(beforek[:,:,:,19:],runtime.kc[:,:,:,19:])
 assert torch.equal(beforev[:,:,:,:17],runtime.vc[:,:,:,:17]) and torch.equal(beforev[:,:,:,19:],runtime.vc[:,:,:,19:])
 # Capture complete draft+append graph; no eager SDPA or host data reads.
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  runtime.draft(tokens,hw,head,valid,lens,torch.ones(1,device=dev,dtype=torch.bool))
 torch.cuda.current_stream().wait_stream(stream)
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  runtime.draft(tokens,hw,head,valid,lens,torch.ones(1,device=dev,dtype=torch.bool))
 graph.replay();torch.cuda.synchronize()
 print('PASS full checkpoint numerical + graph + append',variant,'relative_rms',rel.item(),'cosine',cos.item(),flush=True)
 del runtime,bundle,o,embed,lm,graph
print('PASS all hybrid GPU checks',flush=True)
