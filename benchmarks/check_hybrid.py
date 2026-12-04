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
p.add_argument('--dflash2-base',default='/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2')
p.add_argument('--checkpoint',default='/homes/ruoxi07/experiments/ouro-hybrid-dflash-20261202/checkpoints/B3b_DSparkMarkov/checkpoint.pt')
p.add_argument('--model',default='/homes/ruoxi07/models/Ouro-2.6B-Thinking')
p.add_argument('--fixture',default='/homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json')
a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']='' if a.cpu else str(a.gpu)
import torch
from lcs.models.dflash import DFlashWeights,TAPS,rms
torch.set_num_threads(1);torch.set_grad_enabled(False);torch.manual_seed(71)
if a.cpu:
    for variant in ['dflash','dspark','dflash2']:
        base = a.dflash2_base if variant == 'dflash2' else a.base
        w=DFlashWeights.load(base,variant,a.checkpoint)
        print(json.dumps(w.provenance),flush=True)
        assert all(torch.isfinite(t).all() for t in w.weights.values())
        if w.markov:assert all(torch.isfinite(t).all() for t in w.markov.values())
        if w.selector:assert all(torch.isfinite(t).all() for t in w.selector.values())
        del w
    print('PASS CPU full weights/shapes/finiteness/SHA/feature contract',flush=True)
    raise SystemExit(0)
os.environ.setdefault('PREFILL','eager')
os.environ.setdefault('DET','1')
from lcs.engines.lcs_attention import LCSAttention
from lcs.engines.ragged_attention import RaggedLCSAttention
from lcs.engines.lcsh_engine import LCSHEngine
from lcs.engines.hybrid_kernels import (
    DFlashAttention,DFlashRuntime,dflash2_selector_walk,greedy_confidence,grouped_conv,row_lse,topk_candidates
)
from lcs.engines import fused_gemm as fg
from lcs.models.ouro_min import OuroMin,rope_cos_sin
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
SW=2048;att_sw=DFlashAttention(B,H,D,T,W,dev,sliding_window=SW)
for L in [0,63,2048,2150]:
 lens=torch.tensor([L,max(0,L-3)],device=dev);q=rand(B*W,H,D)
 hk,hv,nk,nv=[rand(B,H,W,D) for _ in range(4)]
 valid=torch.tensor([[1,1,0,0,0,0,0,0],[1,0,0,0,0,0,0,0]],device=dev,dtype=torch.bool)
 kc_p,vc_p=kc.clone(),vc.clone()
 for b in range(B):
  lb=int(lens[b]);win=max(0,lb-SW+1)
  if win>0:kc_p[b,:,:win]=float('nan');vc_p[b,:,:win]=float('nan')
  hk[b,:,~valid[b]]=float('nan');hv[b,:,~valid[b]]=float('nan')
 for active in [torch.tensor([1,1],device=dev,dtype=torch.bool),torch.tensor([1,0],device=dev,dtype=torch.bool)]:
  out=att_sw(q,kc_p,vc_p,hk,hv,nk,nv,lens,valid,active).view(B,W,H,D)
  for b in range(B):
   if not active[b]:assert not out[b].any();continue
   lb=int(lens[b]);qpos=lb+torch.arange(W,device=dev)[:,None]
   kpos=torch.arange(lb,device=dev)[None];c_mask=(qpos-kpos)<SW
   keys=torch.cat((kc_p[b,:,:lb].nan_to_num(0.),hk[b,:,valid[b]],nk[b]),1)
   vals=torch.cat((vc_p[b,:,:lb].nan_to_num(0.),hv[b,:,valid[b]],nv[b]),1)
   full_mask=torch.cat((c_mask,torch.ones(W,int(valid[b].sum())+W,device=dev,dtype=torch.bool)),1)[None]
   ref=torch.nn.functional.scaled_dot_product_attention(q.view(B,W,H,D)[b].transpose(0,1)[None],keys[None],vals[None],attn_mask=full_mask[None])[0].transpose(0,1)
   assert torch.isfinite(out[b]).all() and (out[b]-ref).abs().max()<.008,('sw',L,b,(out[b]-ref).abs().max())
print('PASS DFlash2 sliding_window=2048/boundary/NaN-outside-window',flush=True)
for bc in [1,2,16]:
 x_c=rand(bc*8,2048);coeff_c=rand(bc*8,2*2*128);base_c=rand(2,2,2048)
 act_c=torch.ones(bc,device=dev,dtype=torch.bool)
 if bc>1:act_c[-1]=False
 for side in [0,1]:
  out_c=grouped_conv(x_c,coeff_c,base_c,act_c,bc,8,2048,16,2,side).view(bc,8,2048)
  ref_c=DFlashWeights._conv_reference(x_c.view(bc,8,2048),coeff_c.view(bc,8,2,2,128),base_c,side,16,2)
  for bb in range(bc):
   if not act_c[bb]:assert not out_c[bb].any()
   else:assert (out_c[bb]-ref_c[bb]).abs().max()<.02,(bc,side,bb)
print('PASS DFlash2 grouped dynamic conv kernel (B=1,2,16)',flush=True)

# Real checkpoint layers with a lightweight deterministic target readout.
# Attention/MLP use all real 10k/full-tuned weights; the token embedding/readout
# fixtures are independent of the target, whose full-model parity is Gate3.
for variant in ['dflash','dspark','dflash2']:
 base=a.dflash2_base if variant=='dflash2' else a.base
 bundle=DFlashWeights.load(base,variant,a.checkpoint,dev)
 embed=torch.nn.Embedding(49152,2048,device=dev,dtype=dt)
 lm=torch.nn.Linear(2048,49152,bias=False,device=dev,dtype=dt)
 o=SimpleNamespace(device=dev,dtype=dt,embed_tokens=embed,lm_head=lm,
     rope=lambda pos:rope_cos_sin(pos,128,1e6,dt))
 runtime=DFlashRuntime(bundle,o,1,64)
 features=rand(1,17,10240);lens=torch.tensor([17],device=dev)
 runtime.prefill(features,lens)
 ctx=bundle.project_reference(features)
 tokens=torch.arange(8,device=dev)[None]+30
 for hw_val in ([3] if variant!='dflash2' else [1,3]):
  hw=torch.tensor([hw_val],device=dev)
  head=rand(1,8,2048);valid=torch.zeros(1,8,device=dev,dtype=torch.bool)
  if hw_val>1:valid[0,:hw_val-1]=True
  pred,conf,hidden=runtime.draft(tokens,hw,head,valid,lens,torch.ones(1,device=dev,dtype=torch.bool))
  ids=torch.where(torch.arange(8,device=dev)[None]<hw[:,None],tokens,16)
  reference=bundle.forward_reference(embed(ids),ctx,lens,head,valid)
  rel=(hidden.float()-reference.float()).norm()/reference.float().norm()
  cos=torch.nn.functional.cosine_similarity(hidden.float().flatten(),reference.float().flatten(),dim=0)
  if variant=='dflash2':
   self_ref=bundle.forward_reference((embed(ids).float()*(1+2**-8)).to(dt),ctx,lens,head,valid)
   self_rel=(self_ref.float()-reference.float()).norm()/reference.float().norm()
   tol=max(.03,float(self_rel))
  else:
   tol=.03
  assert torch.isfinite(hidden).all() and rel<tol and cos>.999,(variant,hw_val,rel.item(),cos.item(),tol)
  if hw_val>1:assert torch.equal(pred[:,:hw_val-1],tokens[:,1:hw_val])
  assert torch.isfinite(conf).all()
  if variant=='dflash2':
   ref_pred,ref_conf=bundle.selector_reference(hidden,lm.weight,tokens,hw)
   assert torch.equal(pred,ref_pred),(hw_val,pred,ref_pred)
   assert (conf-ref_conf).abs().max()<1e-3,(hw_val,(conf-ref_conf).abs().max())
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
  out_g=runtime.draft(tokens,hw,head,valid,lens,torch.ones(1,device=dev,dtype=torch.bool))
 graph.replay();torch.cuda.synchronize()
 assert torch.equal(out_g[0],pred)
 print('PASS full checkpoint numerical + graph + append',variant,'relative_rms',rel.item(),'cosine',cos.item(),flush=True)
 del runtime,bundle,o,embed,lm,graph
# Real Ouro-2.6B-Thinking L=2048 step-0 DFlash2 numerical + selector gate.
fg.EXACT_ROUND=1
ouro=OuroMin(a.model)
bundle=DFlashWeights.load(a.dflash2_base,'dflash2',None,ouro.device)
eng=LCSHEngine(ouro,bundle,B=1,tmax=2304)
eng.prepare(1,['plain','fixed'],Lcal=2048)
prompt=json.loads(Path(a.fixture).read_text())['input_ids']['2048'][0]
features={};calls={i:0 for i in TAPS};handles=[]
for i in TAPS:
 def _hook(m,inp,out,i=i):
  calls[i]+=1
  if calls[i]==4:features[i]=out[0]
 handles.append(ouro.layers[i].register_forward_hook(_hook))
try:eng.prefill([prompt],[0])
finally:
 for h in handles:h.remove()
feat=torch.cat([features[i] for i in TAPS],-1)
ctx=bundle.project_reference(feat)
hw=eng.head_width.clone()
pred_rt,conf_rt,hid_rt=eng.df.draft(eng.tokens,hw,eng.head_context,eng.head_valid,eng.Lc,torch.ones(1,device=dev,dtype=torch.bool))
ids=torch.where(torch.arange(8,device=dev)[None]<hw[:,None],eng.tokens,16)
hid_ref=bundle.forward_reference(ouro.embed_tokens(ids),ctx,eng.Lc,eng.head_context,eng.head_valid)
rel=(hid_rt.float()-hid_ref.float()).norm()/hid_ref.float().norm()
cos=torch.nn.functional.cosine_similarity(hid_rt.float().flatten(),hid_ref.float().flatten(),dim=0)
pred_ref,conf_ref=bundle.selector_reference(hid_ref,ouro.lm_head.weight,eng.tokens,hw)
assert torch.isfinite(hid_rt).all() and rel<.03 and cos>.999,(rel.item(),cos.item())
assert torch.equal(pred_rt,pred_ref),(pred_rt,pred_ref)
print('PASS real Ouro L=2048 DFlash2 numerical + selector relative_rms',rel.item(),'cosine',cos.item(),'conf_max_diff',(conf_rt-conf_ref).abs().max().item(),flush=True)
del eng,ouro,bundle,ctx,feat,hid_rt,hid_ref,pred_rt,pred_ref,conf_rt,conf_ref
torch.cuda.empty_cache()
print('PASS all hybrid GPU checks',flush=True)
