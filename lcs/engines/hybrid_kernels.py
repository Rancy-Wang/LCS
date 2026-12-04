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

try:
    from flashinfer import top_k as _flashinfer_top_k
except ImportError:
    _flashinfer_top_k = None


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
              CW:tl.constexpr,HS:tl.constexpr,CH:tl.constexpr,BT:tl.constexpr,NS:tl.constexpr,
              SW:tl.constexpr=0):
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
        win_start=tl.maximum(0,L-SW+1) if SW>0 else 0
        if (SW==0)|(end>win_start):
            for n0 in range(s*CH,end,BT):
                rn=n0+tl.arange(0,BT)
                if SW>0:
                    if n0+BT>win_start:
                        kmask=(rn<end)&(rn>=win_start)
                        k=tl.load(KC+co+rn[:,None]*D+d[None,:],kmask[:,None],0)
                        v=tl.load(VC+co+rn[:,None]*D+d[None,:],kmask[:,None],0)
                        scores=tl.dot(q,tl.trans(k))*(D**-.5)
                        q_pos=L+rq[:,None]
                        mask=(rn[None,:]<end)&((q_pos-rn[None,:])<SW)
                        scores=tl.where(mask,scores,float('-inf'))
                        nm=tl.maximum(m,tl.max(scores,1));safe=tl.where(nm==float('-inf'),0.,nm)
                        alpha=tl.exp(m-safe);p=tl.exp(scores-safe[:,None])
                        den=den*alpha+tl.sum(p,1)
                        acc=acc*alpha[:,None]+tl.dot(p.to(tl.bfloat16),v);m=nm
                else:
                    mask=rn<end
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
    def __init__(self,B,H,D,tmax,W,device,sliding_window=0):
        self.B,self.H,self.D,self.T,self.W,self.SW=B,H,D,tmax,W,int(sliding_window or 0)
        self.NS=math.ceil(tmax/256)
        self.op=torch.empty(H,self.NS,B*W,D,device=device,dtype=torch.float32)
        self.mp=torch.empty(H,self.NS,B*W,device=device)
        self.lp=torch.empty_like(self.mp)

    def __call__(self,q,kc,vc,hk,hv,nk,nv,lens,valid,active):
        B,H,D,W=self.B,self.H,self.D,self.W
        out=torch.empty(B*W,H,D,device=q.device,dtype=q.dtype)
        _df_split[(H,self.NS,B)](q,kc,vc,hk,hv,nk,nv,lens,valid,active,self.op,self.mp,self.lp,
            B,H,D,self.T,W,hk.shape[2],valid.stride(0),256,64,self.NS,self.SW,num_warps=4,num_stages=2)
        _combine_kernel[(H,B*W)](self.op,self.mp,self.lp,out,self.op.stride(0),self.op.stride(1),self.op.stride(2),
            self.mp.stride(0),self.mp.stride(1),out.stride(1),out.stride(0),NS=self.NS,
            NSP=triton.next_power_of_2(self.NS),D=D,num_warps=4)
        return out.reshape(B*W,H*D)


@triton.jit
def _grouped_conv_kernel(X,COEFF,BASE,OUT,ACTIVE,B:tl.constexpr,W:tl.constexpr,H:tl.constexpr,
                         G:tl.constexpr,NG:tl.constexpr,TAPS:tl.constexpr,SIDE:tl.constexpr,BLOCK_H:tl.constexpr):
    r=tl.program_id(0);b=r//W;pos=r%W
    ch=tl.program_id(1)*BLOCK_H+tl.arange(0,BLOCK_H);g=ch//G
    if tl.load(ACTIVE+b)!=0:
        x0=tl.load(X+r*H+ch).to(tl.float32)
        b0=tl.load(BASE+SIDE*TAPS*H+ch).to(tl.float32)
        d0=tl.load(COEFF+r*(2*TAPS*NG)+SIDE*TAPS*NG+g).to(tl.float32)
        acc=(b0+d0)*x0
        if pos>=1:
            x1=tl.load(X+(r-1)*H+ch).to(tl.float32)
            b1=tl.load(BASE+(SIDE*TAPS+1)*H+ch).to(tl.float32)
            d1=tl.load(COEFF+r*(2*TAPS*NG)+(SIDE*TAPS+1)*NG+g).to(tl.float32)
            acc=acc+(b1+d1)*x1
        tl.store(OUT+r*H+ch,acc.to(tl.bfloat16))
    else:
        tl.store(OUT+r*H+ch,tl.zeros((BLOCK_H,),tl.bfloat16))


def grouped_conv(x,coeff,base,active,B,W,H,G,taps,side):
    assert taps==2 and H%128==0 and H%G==0
    out=torch.empty_like(x)
    _grouped_conv_kernel[(B*W,H//128)](x,coeff,base,out,active,B,W,H,G,H//G,taps,side,128,num_warps=4)
    return out


@triton.jit
def _row_lse_kernel(X,LSE,V:tl.constexpr,P:tl.constexpr):
    row=tl.program_id(0);col=tl.arange(0,P)
    x=tl.load(X+row*V+col,col<V,float('-inf')).to(tl.float32)
    peak=tl.max(x,0)
    total=tl.sum(tl.exp(x-peak),0)
    tl.store(LSE+row,peak+tl.log(total))


def row_lse(scores):
    M,V=scores.shape
    out=torch.empty(M,device=scores.device,dtype=torch.float32)
    _row_lse_kernel[(M,)](scores,out,V,triton.next_power_of_2(V),num_warps=16)
    return out


def topk_candidates(logits,top_k):
    if _flashinfer_top_k is not None:
        return _flashinfer_top_k(logits,top_k,sorted=True,deterministic=True)
    return torch.topk(logits,top_k,dim=-1)


@triton.jit
def _dflash2_selector_walk_kernel(CAND_IDS,UNARY_VALS,LSE_ALL,H_PROJ,PRED_CB,SUCC_CB,
                                  TOKENS,HEAD_WIDTH,ACTIVE,OUT_IDS,OUT_CONF,
                                  W:tl.constexpr,SLOTS:tl.constexpr,TOP_K:tl.constexpr,R:tl.constexpr):
    b=tl.program_id(0)
    if tl.load(ACTIVE+b)==0:
        for j in range(SLOTS):
            tl.store(OUT_IDS+b*SLOTS+j,0)
            tl.store(OUT_CONF+b*SLOTS+j,0.)
        return
    hw=tl.load(HEAD_WIDTH+b)
    prev=tl.load(TOKENS+b*W).to(tl.int64)
    k_off=tl.arange(0,TOP_K);r_off=tl.arange(0,R)
    for j in range(SLOTS):
        slot_off=(b*SLOTS+j)*TOP_K
        cids=tl.load(CAND_IDS+slot_off+k_off).to(tl.int64)
        uvals=tl.load(UNARY_VALS+slot_off+k_off).to(tl.float32)
        lse_all=tl.load(LSE_ALL+b*SLOTS+j).to(tl.float32)
        h_vec=tl.load(H_PROJ+(b*SLOTS+j)*R+r_off)
        a_vec=tl.load(PRED_CB+prev*R+r_off)
        q_vec=(a_vec.to(tl.float32)*h_vec.to(tl.float32)).to(tl.bfloat16)
        b_mat=tl.load(SUCC_CB+cids[:,None]*R+r_off[None,:])
        edge=tl.sum(b_mat.to(tl.float32)*q_vec.to(tl.float32)[None,:],axis=1).to(tl.bfloat16).to(tl.float32)
        scores=uvals+edge
        peak=tl.max(scores,axis=0)
        best_idx=tl.min(tl.where(scores==peak,k_off,TOP_K),axis=0)
        picked=tl.load(CAND_IDS+slot_off+best_idx).to(tl.int64)
        u_max=tl.max(uvals,axis=0)
        lse_u=u_max+tl.log(tl.sum(tl.exp(uvals-u_max),axis=0))
        rest=tl.maximum(tl.exp(lse_all-lse_u)-1.0,0.0)
        m=tl.maximum(peak,lse_u)
        denom=tl.sum(tl.exp(scores-m),axis=0)+rest*tl.exp(lse_u-m)
        conf_j=tl.exp(peak-m)/denom
        head_tok=tl.load(TOKENS+b*W+(j+1)).to(tl.int64)
        out_tok=tl.where(j+1<hw,head_tok,picked)
        tl.store(OUT_IDS+b*SLOTS+j,out_tok)
        tl.store(OUT_CONF+b*SLOTS+j,conf_j)
        prev=out_tok


def dflash2_selector_walk(cand_ids,unary_vals,lse_all,h_proj,pred_cb,succ_cb,tokens,head_width,active):
    B,slots,top_k=cand_ids.shape
    W=tokens.shape[1]
    R=h_proj.shape[-1]
    out_ids=torch.empty((B,slots),device=cand_ids.device,dtype=torch.long)
    out_conf=torch.empty((B,slots),device=cand_ids.device,dtype=torch.float32)
    _dflash2_selector_walk_kernel[(B,)](
        cand_ids.contiguous(),unary_vals.contiguous(),lse_all.contiguous(),h_proj.contiguous(),
        pred_cb,succ_cb,tokens.contiguous(),head_width.contiguous(),active.contiguous(),
        out_ids,out_conf,W=W,SLOTS=slots,TOP_K=top_k,R=R,num_warps=4)
    return out_ids,out_conf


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
        dc=c.get('dflash_config',{})
        self.conv_taps=int(dc.get('conv_kernel_size') or 0)
        self.conv_group=int(dc.get('conv_group_size') or 0)
        self.top_k=int(dc.get('selector_top_k') or 0)
        sw=int(c['sliding_window']) if c.get('use_sliding_window') and c.get('sliding_window') else 0
        self.kc=torch.zeros(self.layers,B,self.H,tmax,self.D,device=ouro.device,dtype=ouro.dtype)
        self.vc=torch.zeros_like(self.kc)
        self.tk=torch.zeros(self.layers,B,self.H,W,self.D,device=ouro.device,dtype=ouro.dtype)
        self.tv=torch.zeros_like(self.tk)
        self.att=DFlashAttention(B,self.H,self.D,tmax,W,ouro.device,sliding_window=sw)
        self.linear=[]
        for i in range(self.layers):
            p=f'layers.{i}.';a=p+'self_attn.';m=p+'mlp.';w=self.w
            entry=dict(qkv=torch.cat([w[a+n+'.weight'] for n in ['q_proj','k_proj','v_proj']]),
                kv=torch.cat([w[a+n+'.weight'] for n in ['k_proj','v_proj']]),o=w[a+'o_proj.weight'],
                gu=torch.cat([w[m+n+'.weight'] for n in ['gate_proj','up_proj']]),d=w[m+'down_proj.weight'],
                qn=w[a+'q_norm.weight'],kn=w[a+'k_norm.weight'],n1=w[p+'input_layernorm.weight'],n2=w[p+'post_attention_layernorm.weight'])
            if (p+'attention_conv.base_kernel') in w:
                entry.update(ac_base=w[p+'attention_conv.base_kernel'],ac_proj=w[p+'attention_conv.kernel_projection.weight'],
                             mc_base=w[p+'mlp_conv.base_kernel'],mc_proj=w[p+'mlp_conv.kernel_projection.weight'])
            self.linear.append(entry)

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
            has_conv='ac_base' in w
            if has_conv:
                ac=self.mm(h,w['ac_proj'],need,W)
                h=grouped_conv(h,ac,w['ac_base'],need,B,W,self.hidden,self.conv_group,self.conv_taps,0)
            y=self.mm(h,w['qkv'],need,W)
            q,nk,nv=norm_rope(y,cos,sin,w['qn'],w['kn'],B,W,H,D,self.eps)
            kv=self.mm(known,w['kv'],need,C)
            _,hk,hvv=norm_rope(kv,known_cos,known_sin,None,w['kn'],B,C,H,D,self.eps,False)
            a=self.att(q,self.kc[i],self.vc[i],hk,hvv,nk,nv,lens,hv,need)
            attn_out=self.mm(a,w['o'],need,W)
            if has_conv:
                attn_out=grouped_conv(attn_out,ac,w['ac_base'],need,B,W,self.hidden,self.conv_group,self.conv_taps,1)
            res,h=fg.prep(xo,attn_out,None,None,w['n2'],self.eps,norm_residual=False)
            if has_conv:
                mc=self.mm(h,w['mc_proj'],need,W)
                h=grouped_conv(h,mc,w['mc_base'],need,B,W,self.hidden,self.conv_group,self.conv_taps,0)
            dn=self.mm(self.mm(h,w['gu'],need,W,True),w['d'],need,W)
            if has_conv:
                dn=grouped_conv(dn,mc,w['mc_base'],need,B,W,self.hidden,self.conv_group,self.conv_taps,1)
        hidden=fg.prep(res,dn,None,None,self.w['norm.weight'],self.eps,norm_residual=False)[1].view(B,W,-1)
        tail_hidden=hidden[:,1:].contiguous().view(B*(W-1),-1)
        logits_2d=self.mm(tail_hidden,self.o.lm_head.weight,need,W-1)
        sel=self.bundle.selector
        if sel is not None:
            vals,cids=topk_candidates(logits_2d,self.top_k)
            lse_all=row_lse(logits_2d)
            h_proj=self.mm(tail_hidden,sel['hidden_projection.weight'],need,W-1).view(B,W-1,-1)
            pred,confidence=dflash2_selector_walk(cids.view(B,W-1,self.top_k),vals.float().view(B,W-1,self.top_k),
                lse_all.view(B,W-1),h_proj,sel['predecessor_codebook'],sel['successor_codebook'],tokens,head_width,need)
            return pred,confidence,hidden
        logits=logits_2d.view(B,W-1,-1)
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
