"""Zero-training Ouro LCS on Floodgates BatchEngine.

Full-depth target verification; three piggyback draft tokens, no draft loop.
The current branch and both early-pivot archives retain proposals only; private
KV is never reused as committed target KV. Derived state semantics from the
project's SGLang CycleGraph, with an independent continuous-cache engine.
"""
import torch
from lcs.engines.engine_batch import BatchEngine, mm, rope_qk
from lcs.engines.det_kernels import det_mm
from lcs.engines import fused_gemm as fg
from lcs.engines.lcs_attention import LCSAttention


class LCSEngine(BatchEngine):
    def __init__(self, ouro, B=1, tmax=2304, width=4, decoupled_layers=2):
        super().__init__(ouro, B=B, tmax=tmax)
        assert self.R == 4 and self.NL == 48 and width == 4
        self.k1, self.k = width, width - 1
        self.decoupled_layers = decoupled_layers
        dev, dt = ouro.device, ouro.dtype
        self.res = torch.zeros(B,width+3,device=dev,dtype=torch.long)
        self.hres = torch.zeros(2,B,width+3,dtype=torch.long).pin_memory()
        self.tokens = torch.zeros(B,width,device=dev,dtype=torch.long)
        self.width = torch.ones(B,device=dev,dtype=torch.long)
        self.remaining = torch.full((B,),128,device=dev,dtype=torch.long)
        self.cols = torch.arange(width,device=dev)
        self.edges = self.cols[:-1]
        self.rows = torch.arange(B,device=dev)
        shape=(4,self.NL,B,self.H,width,self.D)
        self.vk=torch.zeros(shape,device=dev,dtype=dt)
        self.vv=torch.zeros_like(self.vk)
        self.sk=torch.zeros(self.NL,B,self.H,4,self.D,device=dev,dtype=dt)
        self.sv=torch.zeros_like(self.sk)
        self.mq=LCSAttention(B,self.H,self.D,tmax,width,dev,self.det)
        self._max_new=128
        self.last_logits=None
        self.trace_logits=False

    def _state(self):
        return super()._state()+[self.tokens,self.width,self.remaining]

    def keys_for(self,Bs,mode):
        assert Bs==self.B, 'LCS fixed graphs currently require the configured batch'
        return super().keys_for(Bs,mode) if mode=='plain' else [('lcs',Bs)]

    def _body(self,key):
        return self._cycle if key[0]=='lcs' else super()._body(key)

    @torch.no_grad()
    def prefill(self,prompts,rows):
        y=super().prefill(prompts,rows)
        self.tokens.zero_(); self.tokens[:,0].copy_(self.y)
        self.width.fill_(1); self.remaining.fill_(self._max_new-1)
        return y

    @torch.no_grad()
    def run_wave(self,prompts,mode,max_new,stop):
        self._max_new=max_new
        return super().run_wave(prompts,'plain' if mode=='plain' else 'fixed',max_new,stop)

    def _at(self,t,index):
        return t.gather(1,index[:,None]).squeeze(1)

    def _tick(self,ut,hidden,lens,width,base,start,chain,spec_len):
        B,W,H,D=self.B,self.k1,self.H,self.D
        R=W+(ut>0)
        if ut:
            token=self._at(chain,spec_len-1)
            hidden=torch.cat((hidden,self.o.embed_tokens(token)[:,None]),1)
            sp=lens+base+ut-1-start
            pos=torch.cat((lens[:,None]+self.cols[None],sp[:,None]),1)
        else:
            pos=lens[:,None]+self.cols[None]
        cos,sin=self.o.rope(pos)
        cos,sin=cos.reshape(B*R,D),sin.reshape(B*R,D)
        linear=det_mm if self.det else mm
        res,dn,nprev=hidden.reshape(B*R,-1),None,None
        for li in range(self.NL):
            w=self.W[li]
            xo,h=fg.prep(res,dn,nprev,None,w['n1'],self.eps)
            qkv=linear(h,w['qkv'])
            q,k=rope_qk(qkv,cos,sin,H,D)
            v=qkv.view(B*R,3,H,D)[:,2]
            self.mq.store(k,v,self.vk[ut,li],self.vv[ut,li],self.sk[li],self.sv[li],ut)
            a=self.mq(q,self.kc[ut,li],self.vc[ut,li],self.kc[0,li],self.vc[0,li],
                self.vk[ut,li],self.vv[ut,li],self.vk[0,li],self.vv[0,li],self.sk[li],self.sv[li],
                lens,width,base,start,ut,ut>0 and li<self.decoupled_layers)
            x1,h2=fg.prep(xo,linear(a,w['o']),w['n2'],None,w['n3'],self.eps)
            dn=linear(linear(h2,w['gu'],silu=True),w['d'])
            res,nprev=x1,w['n4']
        xf,_=fg.prep(res,dn,nprev,self.o.norm.weight,self.o.norm.weight,self.eps)
        readout = xf.view(B,R,-1)[self.rows,width-1].contiguous() if ut==0 else xf
        logits=self._lm(readout).view(B,1 if ut==0 else R,-1)
        if ut==3 and self.trace_logits:
            self.last_logits=logits
        return xf.view(B,R,-1)[:,:W].contiguous(),logits.argmax(-1)

    def _cycle(self):
        W=self.k1
        tokens=self.tokens.clone()
        lens=self.Lc.clone()
        width=torch.minimum(self.width,self.remaining).clamp_min(1)
        base=width.clone()
        start=torch.zeros_like(width)
        pivot=torch.full_like(width,-1)
        spec_len=torch.ones_like(width)
        chain=torch.zeros_like(tokens)
        archives=[]
        hidden=self.o.embed_tokens(tokens)
        for ut in range(4):
            hidden,pred=self._tick(ut,hidden,lens,width,base,start,chain,spec_len)
            if ut==0:
                chain[:,0]=pred[:,0]
            else:
                chain=chain.scatter(1,spec_len[:,None],pred[:,W,None])
                spec_len=spec_len+1
                if ut<3:
                    bad=(pred[:,:W-1]!=tokens[:,1:]) & (self.edges[None]<width[:,None]-1)
                    j=torch.where(bad,self.edges[None],W).amin(-1)
                    has_pivot=j<W-1
                    new_pivot=torch.where(has_pivot,j,-1)
                    root=torch.where(has_pivot,self._at(pred,j.clamp_max(W-2)),self._at(pred,width-1))
                    reset=(new_pivot!=pivot)|(root!=chain[:,0])
                    archives.append((chain.clone(),base.clone(),spec_len.clone()))
                    chain[:,0]=torch.where(reset,root,chain[:,0])
                    spec_len=torch.where(reset,1,spec_len)
                    start=torch.where(reset,ut,start)
                    base=torch.where(has_pivot,j+1,width)
                    pivot=new_pivot
        bad=(pred[:,:W-1]!=tokens[:,1:]) & (self.edges[None]<width[:,None]-1)
        reject=torch.where(bad,self.edges[None],W).amin(-1)
        count=torch.minimum(reject+1,width)
        count=torch.minimum(count,self.remaining)
        count=torch.where(self.act,count,0)
        correction=self._at(pred,(count-1).clamp_min(0))
        desired=count[:,None]+self.edges[None]+1
        guesses=tokens.gather(1,desired.clamp_max(W-1))
        available=desired<width[:,None]
        # Newer chain proposals override older suffix guesses. A saved chain
        # rooted at the final correction takes precedence over a newer branch.
        for root_only in (False,True):
            for source,source_base,length in [*archives,(chain,base,spec_len)]:
                ix=desired-source_base[:,None]
                valid=(ix>=0)&(ix<length[:,None])
                if root_only:
                    valid&=((source_base==count)&(source[:,0]==correction))[:,None]
                guesses=torch.where(valid,source.gather(1,ix.clamp(0,W-1)),guesses)
                available|=valid
        next_width=1+available.long().cumprod(-1).sum(-1)
        self.mq.commit(self.vk,self.vv,self.kc,self.vc,lens,count)
        active=count>0
        self.tokens.copy_(torch.where(active[:,None],torch.cat((correction[:,None],guesses),1),tokens))
        self.width.copy_(torch.where(active,next_width,self.width))
        self.y.copy_(torch.where(active,correction,self.y))
        self.Lc.copy_(lens+count)
        self.remaining.sub_(count)
        self.res[:,0].copy_(count)
        self.res[:,1:1+W].copy_(pred[:,:W])
        self.res[:,1+W].copy_(torch.where(active,width-1,0))
        self.res[:,2+W].zero_()
