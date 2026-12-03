"""Graph-native DFlash: fused QK norm/RoPE, dual-context split KV, masked GEMM.

Derived from Floodgates Apache-2.0 split-KV/prep/GEMM arithmetic. No SDPA or
Python attention executes in the decode path. Eager projection is prefill only.
"""
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from lcs.engines import fused_gemm as fg
from lcs.engines.decode_attn import _combine_kernel
from lcs.engines.lcs_attention import _commit
from lcs.engines.engine_batch import mm as base_mm, GCFG
from lcs.models.dflash import rms


@triton.jit
def _norm_rope(Y,COS,SIN,QN,KN,Q,K,V,H:tl.constexpr,D:tl.constexpr,S:tl.constexpr,
               QLEN:tl.constexpr,EPS:tl.constexpr,HAS_Q:tl.constexpr):
    t,h=tl.program_id(0),tl.program_id(1)
    d=tl.arange(0,D);rr=(d+D//2)%D;sign=tl.where(d<D//2,-1.,1.)
    c=tl.load(COS+t*D+d).to(tl.float32);s=tl.load(SIN+t*D+d).to(tl.float32)
    kn=tl.load(KN+d).to(tl.float32)
    k=tl.load(Y+t*S+(H*D if HAS_Q else 0)+h*D+d).to(tl.float32)
    inv=tl.rsqrt(tl.sum(k*k,0)/D+EPS)
    k=fg._bf16r(kn*fg._bf16r(k*inv,1),1)
    kr=tl.gather(k,rr,axis=0)
    b,r=t//QLEN,t%QLEN;off=((b*H+h)*QLEN+r)*D+d
    tl.store(K+off,k*c+sign*kr*s)
    v=tl.load(Y+t*S+(2*H*D if HAS_Q else H*D)+h*D+d)
    tl.store(V+off,v)
    if HAS_Q:
        q=tl.load(Y+t*S+h*D+d).to(tl.float32)
        inv=tl.rsqrt(tl.sum(q*q,0)/D+EPS)
        qn=tl.load(QN+d).to(tl.float32)
        q=fg._bf16r(qn*fg._bf16r(q*inv,1),1)
        qr=tl.gather(q,rr,axis=0)
        tl.store(Q+(t*H+h)*D+d,q*c+sign*qr*s)


def norm_rope(y,cos,sin,qn,kn,B,Q,H,D,eps,has_q=True,kout=None,vout=None):
    q=torch.empty(B*Q,H,D,device=y.device,dtype=y.dtype)
    k=kout if kout is not None else torch.empty(B,H,Q,D,device=y.device,dtype=y.dtype)
    v=vout if vout is not None else torch.empty_like(k)
    _norm_rope[(B*Q,H)](y,cos,sin,qn if qn is not None else kn,kn,q,k,v,H,D,y.stride(0),Q,eps,has_q,num_warps=4)
    return q,k,v


@triton.jit
def _df_split(Q,KC,VC,HK,HV,NK,NV,LENS,HVALID,ACTIVE,OP,MP,LP,
              B:tl.constexpr,H:tl.constexpr,D:tl.constexpr,T:tl.constexpr,W:tl.constexpr,
              CW:tl.constexpr,HS:tl.constexpr,CH:tl.constexpr,BT:tl.constexpr,NS:tl.constexpr):
    h,s,b=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    rq,d=tl.arange(0,16),tl.arange(0,D)
    active=tl.load(ACTIVE+b)
    acc=tl.zeros((16,D),tl.float32)
    m=tl.full((16,),float('-inf'),tl.float32);den=tl.zeros((16,),tl.float32)
    if active:
        L=tl.load(LENS+b).to(tl.int32)
        q=tl.load(Q+((b*W+rq[:,None])*H+h)*D+d[None,:],rq[:,None]<W,0)
        co=(b*H+h)*T*D
        end=tl.minimum((s+1)*CH,L)
        for n0 in range(s*CH,end,BT):
            rn=n0+tl.arange(0,BT);mask=rn<end
            k=tl.load(KC+co+rn[:,None]*D+d[None,:],mask[:,None],0)
            v=tl.load(VC+co+rn[:,None]*D+d[None,:],mask[:,None],0)
            scores=tl.dot(q,tl.trans(k))*(D**-.5)
            scores=tl.where(mask[None,:],scores,float('-inf'))
            nm=tl.maximum(m,tl.max(scores,1));safe=tl.where(nm==float('-inf'),0.,nm)
            alpha=tl.exp(m-safe);p=tl.exp(scores-safe[:,None])
            den=den*alpha+tl.sum(p,1)
            acc=acc*alpha[:,None]+tl.dot(p.to(tl.bfloat16),v);m=nm
        if s==0:
            rn=tl.arange(0,16);noise=rn<W
            head=(rn>=W)&(rn<W+CW)
            hv=tl.load(HVALID+b*HS+rn-W,head,0)
            head=head&hv
            off=(b*H+h)*W*D
            k=tl.load(NK+off+rn[:,None]*D+d[None,:],noise[:,None],0)
            v=tl.load(NV+off+rn[:,None]*D+d[None,:],noise[:,None],0)
            hoff=(b*H+h)*CW*D
            kh=tl.load(HK+hoff+(rn-W)[:,None]*D+d[None,:],head[:,None],0)
            vh=tl.load(HV+hoff+(rn-W)[:,None]*D+d[None,:],head[:,None],0)
            k=tl.where(head[:,None],kh,k);v=tl.where(head[:,None],vh,v)
            scores=tl.dot(q,tl.trans(k))*(D**-.5)
            scores=tl.where((noise|head)[None,:],scores,float('-inf'))
            nm=tl.maximum(m,tl.max(scores,1));safe=tl.where(nm==float('-inf'),0.,nm)
            alpha=tl.exp(m-safe);p=tl.exp(scores-safe[:,None])
            den=den*alpha+tl.sum(p,1)
            acc=acc*alpha[:,None]+tl.dot(p.to(tl.bfloat16),v);m=nm
    else:
        m=tl.zeros((16,),tl.float32);den=tl.full((16,),1.,tl.float32)
    off=(h*NS+s)*(B*W)+b*W+rq
    tl.store(OP+off[:,None]*D+d[None,:],acc,rq[:,None]<W)
    tl.store(MP+off,m,rq<W);tl.store(LP+off,den,rq<W)


class DFlashAttention:
    def __init__(self,B,H,D,tmax,W,device):
        self.B,self.H,self.D,self.T,self.W=B,H,D,tmax,W
        self.NS=math.ceil(tmax/256)
        self.op=torch.empty(H,self.NS,B*W,D,device=device,dtype=torch.float32)
        self.mp=torch.empty(H,self.NS,B*W,device=device)
        self.lp=torch.empty_like(self.mp)

    def __call__(self,q,kc,vc,hk,hv,nk,nv,lens,valid,active):
        B,H,D,W=self.B,self.H,self.D,self.W
        out=torch.empty(B*W,H,D,device=q.device,dtype=q.dtype)
        _df_split[(H,self.NS,B)](q,kc,vc,hk,hv,nk,nv,lens,valid,active,self.op,self.mp,self.lp,
            B,H,D,self.T,W,hk.shape[2],valid.stride(0),256,64,self.NS,num_warps=4,num_stages=2)
        _combine_kernel[(H,B*W)](self.op,self.mp,self.lp,out,self.op.stride(0),self.op.stride(1),self.op.stride(2),
            self.mp.stride(0),self.mp.stride(1),out.stride(1),out.stride(0),NS=self.NS,
            NSP=triton.next_power_of_2(self.NS),D=D,num_warps=4)
        return out.reshape(B*W,H*D)


@triton.jit
def _greedy_confidence(X,IDS,CONF,V:tl.constexpr,P:tl.constexpr):
    row=tl.program_id(0);col=tl.arange(0,P)
    x=tl.load(X+row*V+col,col<V,float('-inf')).to(tl.float32)
    peak=tl.max(x,0)
    token=tl.min(tl.where(x==peak,col,2147483647),0)
    total=tl.sum(tl.exp(x-peak),0)
    tl.store(IDS+row,token);tl.store(CONF+row,1./total)


def greedy_confidence(scores):
    M,V=scores.shape
    ids=torch.empty(M,device=scores.device,dtype=torch.long)
    conf=torch.empty(M,device=scores.device,dtype=torch.float32)
    _greedy_confidence[(M,)](scores,ids,conf,V,triton.next_power_of_2(V),num_warps=16)
    return ids,conf


class DFlashRuntime:
    def __init__(self,weights,ouro,B,tmax,W=8):
        self.bundle,self.o,self.B,self.W,self.T=weights,ouro,B,W,tmax
        c=weights.config;self.H,self.D=c['num_attention_heads'],c['head_dim'];self.eps=c['rms_norm_eps']
        self.hidden=c['hidden_size'];self.layers=c['num_hidden_layers'];self.w=weights.weights
        self.kc=torch.zeros(self.layers,B,self.H,tmax,self.D,device=ouro.device,dtype=ouro.dtype)
        self.vc=torch.zeros_like(self.kc)
        self.tk=torch.zeros(self.layers,B,self.H,W,self.D,device=ouro.device,dtype=ouro.dtype)
        self.tv=torch.zeros_like(self.tk)
        self.att=DFlashAttention(B,self.H,self.D,tmax,W,ouro.device)
        self.linear=[]
        for i in range(self.layers):
            p=f'layers.{i}.';a=p+'self_attn.';m=p+'mlp.';w=self.w
            self.linear.append(dict(qkv=torch.cat([w[a+n+'.weight'] for n in ['q_proj','k_proj','v_proj']]),
                kv=torch.cat([w[a+n+'.weight'] for n in ['k_proj','v_proj']]),o=w[a+'o_proj.weight'],
                gu=torch.cat([w[m+n+'.weight'] for n in ['gate_proj','up_proj']]),d=w[m+'down_proj.weight'],
                qn=w[a+'q_norm.weight'],kn=w[a+'k_norm.weight'],n1=w[p+'input_layernorm.weight'],n2=w[p+'post_attention_layernorm.weight']))

    def mm(self,h,w,active,group,silu=False):
        # Preserve Floodgates' measured Triton/cuBLAS crossover. Large vocab,
        # feature projections, and larger M use that dispatcher; inactive
        # outputs remain private and are masked at attention/commit boundaries.
        M,K=h.shape;N=w.shape[0]//2 if silu else w.shape[0]
        if M>=32 or N>=49152 or K>=10240:
            return base_mm(h,w,silu)
        TP=max(16,triton.next_power_of_2(M))
        cfg=GCFG.get((TP,N,K),(64,128,4))
        return fg.gemm(h,w,silu,cfg,active=active,group=group)

    def project(self,features,active,group):
        z=self.mm(features,self.w['fc.weight'],active,group)
        return fg.prep(z,None,None,None,self.w['hidden_norm.weight'],self.eps)[1]

    def append(self,features,lens,count):
        B,W=self.B,self.W;active=count>0
        z=self.project(features.reshape(B*W,-1),active,W)
        pos=lens[:,None]+torch.arange(W,device=lens.device)[None]
        cos,sin=self.o.rope(pos);cos,sin=cos.reshape(B*W,self.D),sin.reshape(B*W,self.D)
        for i,w in enumerate(self.linear):
            kv=self.mm(z,w['kv'],active,W)
            norm_rope(kv,cos,sin,None,w['kn'],B,W,self.H,self.D,self.eps,False,self.tk[i],self.tv[i])
        _commit[(self.layers,B,self.H)](self.tk,self.tv,self.kc,self.vc,lens,count,B,self.H,self.D,W,self.T,num_warps=4)

    def prefill(self,features,lengths):
        B,L,_=features.shape
        z=rms(F.linear(features,self.w['fc.weight']),self.w['hidden_norm.weight'],self.eps).reshape(B*L,-1)
        pos=torch.arange(L,device=z.device)[None].expand(B,-1)
        cos,sin=self.o.rope(pos);cos,sin=cos.reshape(B*L,self.D),sin.reshape(B*L,self.D)
        for i,w in enumerate(self.linear):
            kv=F.linear(z,w['kv'])
            _,k,v=norm_rope(kv,cos,sin,None,w['kn'],B,L,self.H,self.D,self.eps,False)
            self.kc[i,:,:,:L].copy_(k);self.vc[i,:,:,:L].copy_(v)

    def draft(self,tokens,head_width,head,head_valid,lens,need):
        B,W,H,D=self.B,self.W,self.H,self.D
        cols=torch.arange(W,device=tokens.device)[None]
        ids=torch.where(cols<head_width[:,None],tokens,16)
        res=self.o.embed_tokens(ids).reshape(B*W,-1);dn=None
        pos=lens[:,None]+cols
        cos,sin=self.o.rope(pos);cos,sin=cos.reshape(B*W,D),sin.reshape(B*W,D)
        C=3
        known=head[:,:C].contiguous().view(B*C,-1)
        known_cos=cos.view(B,W,D)[:,:C].contiguous().view(B*C,D)
        known_sin=sin.view(B,W,D)[:,:C].contiguous().view(B*C,D)
        hv=(head_valid[:,:C]&(cols[:,:C]<head_width[:,None]-1)&need[:,None]).contiguous()
        for i,w in enumerate(self.linear):
            xo,h=fg.prep(res,dn,None,None,w['n1'],self.eps,norm_residual=False)
            y=self.mm(h,w['qkv'],need,W)
            q,nk,nv=norm_rope(y,cos,sin,w['qn'],w['kn'],B,W,H,D,self.eps)
            kv=self.mm(known,w['kv'],need,C)
            _,hk,hvv=norm_rope(kv,known_cos,known_sin,None,w['kn'],B,C,H,D,self.eps,False)
            a=self.att(q,self.kc[i],self.vc[i],hk,hvv,nk,nv,lens,hv,need)
            res,h=fg.prep(xo,self.mm(a,w['o'],need,W),None,None,w['n2'],self.eps,norm_residual=False)
            dn=self.mm(self.mm(h,w['gu'],need,W,True),w['d'],need,W)
        hidden=fg.prep(res,dn,None,None,self.w['norm.weight'],self.eps,norm_residual=False)[1].view(B,W,-1)
        logits=self.mm(hidden[:,1:].contiguous().view(B*(W-1),-1),self.o.lm_head.weight,need,W-1).view(B,W-1,-1)
        markov=self.bundle.markov
        if markov is None:
            pred,confidence=greedy_confidence(logits.reshape(B*(W-1),-1))
            pred=pred.view(B,W-1);confidence=confidence.view(B,W-1)
            return torch.where(cols[:,1:]<head_width[:,None],tokens[:,1:],pred),confidence,hidden
        predictions=[];conf=[];previous=tokens[:,0]
        for j in range(W-1):
            scores=logits[:,j]
            if markov is not None:
                pe=F.embedding(previous,markov['markov_w1.weight'])
                gate=(self.mm(torch.cat((hidden[:,j+1],pe),-1),markov['gate_proj.weight'],need,1)+markov['gate_proj.bias']).sigmoid()
                scores=scores+self.mm(gate*pe,markov['markov_w2.weight'],need,1)
            pred,confidence=greedy_confidence(scores.contiguous())
            previous=torch.where(j+1<head_width,tokens[:,j+1],pred)
            predictions.append(previous);conf.append(confidence)
        return torch.stack(predictions,1),torch.stack(conf,1),hidden
