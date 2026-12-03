"""Adversarial private-tail attention/commit checks, independent SDPA reference."""
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from lcs.engines.lcs_attention import LCSAttention
from lcs.engines.det_kernels import CacheAttention

torch.set_grad_enabled(False)
torch.manual_seed(71)
B,H,D,T,W=2,2,128,384,4
dev='cuda';dt=torch.bfloat16
att=LCSAttention(B,H,D,T,W,dev,True)
fast=LCSAttention(B,H,D,T,W,dev,False)
rand=lambda *s:torch.randn(*s,device=dev,dtype=dt)*.3
kc,vc,k0,v0=[rand(B,H,T,D) for _ in range(4)]
vk,vv,vk0,vv0=[rand(B,H,W,D) for _ in range(4)]
sk,sv=[rand(B,H,4,D) for _ in range(2)]
for L in [0,1,63,64,127,128,255,256,300]:
 for ut in [0,1,2,3]:
  for shallow in ([False] if ut==0 else [False,True]):
   R=W+(ut>0); q=rand(B*R,H,D)
   lens=torch.tensor([L,max(0,L-3)],device=dev)
   width=torch.tensor([4,2],device=dev)
   base=torch.tensor([4,1],device=dev)
   start=torch.tensor([0,max(0,ut-1)],device=dev)
   # An invalid branch suffix contains NaNs: the mask must prevent all loads.
   badk,badv=sk.clone(),sv.clone()
   if ut:
    for b in range(B):
     badk[b,:,:int(start[b])]=float('nan');badv[b,:,:int(start[b])]=float('nan')
     badk[b,:,ut:]=float('nan');badv[b,:,ut:]=float('nan')
   before=kc.clone()
   out=att(q,kc,vc,k0,v0,vk,vv,vk0,vv0,badk,badv,lens,width,base,start,ut,shallow).view(B,R,H,D)
   ref=torch.empty_like(out)
   for b in range(B):
    lb,wb,bb,st=map(int,[lens[b],width[b],base[b],start[b]])
    for r in range(R):
     spec=r==W
     kk,vvv=(k0,v0) if shallow and spec else (kc,vc)
     tk,tv=(vk0,vv0) if shallow and spec else (vk,vv)
     n=bb if spec else min(r+1,wb)
     keys=torch.cat([kk[b,:,:lb],tk[b,:,:n]],1)
     vals=torch.cat([vvv[b,:,:lb],tv[b,:,:n]],1)
     if spec:
      keys=torch.cat([keys,sk[b,:,st:ut]],1);vals=torch.cat([vals,sv[b,:,st:ut]],1)
     ref[b,r]=torch.nn.functional.scaled_dot_product_attention(q.view(B,R,H,D)[b,r][None,:,None],keys[None],vals[None])[0,:,0]
   error=(out-ref).abs().max().item()
   assert not out.isnan().any() and error<.008,(L,ut,shallow,error)
   assert torch.equal(kc,before),'attention modified committed cache'
   fast_out=fast(q,kc,vc,k0,v0,vk,vv,vk0,vv0,badk,badv,lens,width,base,start,ut,shallow).view(B,R,H,D)
   fast_error=(fast_out-ref).abs().max().item()
   assert not fast_out.isnan().any() and fast_error<.008,(L,ut,shallow,'fast',fast_error)
   assert torch.equal(kc,before),'fast attention modified committed cache'
   # The DET verifier must match upstream CacheAttention bits exactly.
   ck,cv=kc.clone(),vc.clone()
   for b in range(B):
    lb,wb=int(lens[b]),int(width[b]);ck[b,:,lb:lb+wb]=vk[b,:,:wb];cv[b,:,lb:lb+wb]=vv[b,:,:wb]
   ca=CacheAttention(H,D,T,dev)
   packed=torch.cat([q.view(B,R,H,D)[b,:int(width[b])] for b in range(B)])
   qs=width.cumsum(0)-width
   exact=ca(packed,ck,cv,lens,qs,width).view(-1,H,D)
   for b in range(B):
    n=int(width[b]);s=int(qs[b]);assert torch.equal(out[b,:n],exact[s:s+n]),(L,ut,shallow,'DET mismatch')
# Commit counts 0 and 3, multiple recurrence/layer offsets. Rejected tails must
# leave *every* destination outside the accepted range unchanged.
layers=3
vk_all=rand(4,layers,B,H,W,D);vv_all=rand(4,layers,B,H,W,D)
kk=rand(4,layers,B,H,T,D);vvv=rand(4,layers,B,H,T,D)
a,b=kk.clone(),vvv.clone()
lens=torch.tensor([63,255],device=dev);count=torch.tensor([0,3],device=dev)
att.commit(vk_all,vv_all,kk,vvv,lens,count)
for row in range(B):
 l,n=int(lens[row]),int(count[row]);a[:,:,row,:,l:l+n]=vk_all[:,:,row,:,:n];b[:,:,row,:,l:l+n]=vv_all[:,:,row,:,:n]
assert torch.equal(a,kk) and torch.equal(b,vvv),'commit ownership mismatch'
print('PASS: 63 DET + 63 fast attention masks, poisoned rejected branches, exact DET verifier, accepted-only commit',flush=True)
