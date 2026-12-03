"""Ouro LCSH: private piggyback heads, full DFlash tails, packed cost graphs."""
import torch
from lcs.engines.engine_batch import BatchEngine,mm,rope_qk
from lcs.engines.det_kernels import det_mm
from lcs.engines import fused_gemm as fg
from lcs.engines.ragged_attention import RaggedLCSAttention
from lcs.engines.hybrid_kernels import DFlashRuntime
from lcs.engines.hybrid_state import reuse_head,allocate_tail,choose_bucket
from lcs.models.dflash import TAPS


class LCSHEngine(BatchEngine):
    def __init__(self,ouro,weights,B=1,tmax=2304):
        super().__init__(ouro,B=B,tmax=tmax)
        assert self.R==4 and self.NL==48
        self.k1,self.k,self.head_cap=8,7,4
        self._max_new=128
        dev,dt=ouro.device,ouro.dtype
        self.tokens=torch.zeros(B,8,device=dev,dtype=torch.long)
        self.width=torch.ones(B,device=dev,dtype=torch.long)
        self.head_width=torch.ones_like(self.width)
        self.remaining=torch.full_like(self.width,127)
        self.head_context=torch.zeros(B,8,ouro.c['hidden_size'],device=dev,dtype=dt)
        self.head_valid=torch.zeros(B,8,device=dev,dtype=torch.bool)
        self.confidence=torch.zeros(B,7,device=dev)
        self.cols=torch.arange(8,device=dev);self.edges=self.cols[:-1];self.rows=torch.arange(B,device=dev)
        self.res=torch.zeros(B,11,device=dev,dtype=torch.long)
        self.hres=torch.zeros(2,B,11,dtype=torch.long).pin_memory()
        self.choice=torch.zeros(1,device=dev,dtype=torch.long)
        self.hchoice=torch.zeros(1,dtype=torch.long).pin_memory();self.evc=torch.cuda.Event()
        self.calib_on=False
        self.vk=torch.zeros(4,self.NL,B,self.H,8,self.D,device=dev,dtype=dt);self.vv=torch.zeros_like(self.vk)
        self.sk=torch.zeros(self.NL,B,self.H,4,self.D,device=dev,dtype=dt);self.sv=torch.zeros_like(self.sk)
        self.mq=RaggedLCSAttention(B,self.H,self.D,tmax,8,dev,self.det)
        self.df=DFlashRuntime(weights,ouro,B,tmax)
        self.df_kc,self.df_vc=self.df.kc,self.df.vc
        # head accepted/verified, tail accepted/verified, reuse, active cycles,
        # verified target tokens, actual tail calls. Ahead completed rows add 0.
        self.stats=torch.zeros(B,8,device=dev,dtype=torch.long)
        self.last_qs=torch.zeros(B,device=dev,dtype=torch.long)
        self.logits_by_N={}
        self.trace_cycles=False;self.cycle_debug={}
        self.total_buckets=torch.arange(1,9,device=dev,dtype=torch.long)*B
        self.bucket_list(B)

    def _state(self):
        return super()._state()+[self.tokens,self.width,self.head_width,self.remaining,
            self.head_context,self.head_valid,self.confidence,self.choice,self.stats,self.last_qs]

    def _calib_reset(self):pass
    def _calibrate(self,mode,rec):pass

    def keys_for(self,Bs,mode):
        assert Bs==self.B
        if mode=='plain':return [('plain',Bs)]
        if mode=='fixed':return [('hybrid',Bs)]
        assert mode=='cost'
        return [('draft',Bs),('pol',Bs,'rag')]+[('ver',Bs,N,'rag') for N,_,_ in self.bucket_list(Bs)]

    def _body(self,key):
        if key[0]=='plain':return super()._body(key)
        if key[0]=='hybrid':return self._fixed
        if key[0]=='draft':return self._draft_tail
        if key[0]=='pol':return self._policy_tail
        if key[0]=='ver':return lambda:self._cycle(key[2],False)
        raise ValueError(key)

    def _fixed(self):
        self._draft_tail();self._cycle(self.B*8,True)

    def _draft_tail(self):
        active=self.act&(self.remaining>0)
        need=active&(self.head_width<torch.minimum(self.remaining,torch.full_like(self.remaining,8)))
        pred,conf,_=self.df.draft(self.tokens,self.head_width,self.head_context,self.head_valid,self.Lc,need)
        take=(self.edges[None]+1>=self.head_width[:,None])&need[:,None]
        self.tokens[:,1:].copy_(torch.where(take,pred,self.tokens[:,1:]))
        self.confidence.copy_(torch.where(active[:,None],conf,0.))
        self.stats[:,7].add_(need.long())

    def _policy_tail(self):
        buckets=self.total_buckets
        self.choice.copy_(choose_bucket(self.head_width,self.remaining,self.act&(self.remaining>0),
                                      self.confidence,buckets,self.Tt[self.B]))

    @torch.no_grad()
    def prefill(self,prompts,rows):
        assert len(prompts)==self.B and rows==list(range(self.B))
        features={};calls={i:0 for i in TAPS};handles=[]
        for i in TAPS:
            def hook(module,args,out,i=i):
                calls[i]+=1
                if calls[i]==4:features[i]=out[0]
            handles.append(self.o.layers[i].register_forward_hook(hook))
        try:y=super().prefill(prompts,rows)
        finally:
            for handle in handles:handle.remove()
        assert len(features)==5,'eager prefill physical taps missing'
        self.df.prefill(torch.cat([features[i] for i in TAPS],-1),self.Lc)
        self.tokens.zero_();self.tokens[:,0].copy_(self.y)
        self.head_width.fill_(1);self.width.fill_(1);self.remaining.fill_(self._max_new-1)
        self.head_context.zero_();self.head_valid.zero_();self.confidence.zero_();self.stats.zero_()
        return y

    @torch.no_grad()
    def run_wave(self,prompts,mode,max_new,stop):
        self._max_new=max_new
        result=BatchEngine.run_wave(self,prompts,mode,max_new,stop)
        s=self.stats.sum(0).tolist()
        result['hybrid_counts']=dict(zip(['accepted_head','verified_head','accepted_tail','verified_tail',
            'reused_heads','active_row_cycles','verified_tokens','tail_calls'],s))
        result['hybrid_metrics']=dict(accept_head=s[0]/s[1] if s[1] else None,
            accept_tail=s[2]/s[3] if s[3] else None,reuse_rate=s[4]/s[5] if s[5] else None,
            avg_verify_len=s[6]/s[5] if s[5] else None,tail_calls=s[7])
        return result

    def get_logits(self,key):
        N=self.B*8 if key[0]=='hybrid' else key[2]
        ix=(self.last_qs[:,None]+self.cols[None]).clamp_max(N-1)
        return self.logits_by_N[N][ix]

    def _tick(self,N,ut,hidden,packed_pos,lens,width,qs,base,start,chain,spec_len):
        B,H,D,W=self.B,self.H,self.D,8
        if ut:
            token=chain.gather(1,(spec_len-1)[:,None]).squeeze(1)
            hidden=torch.cat((hidden,self.o.embed_tokens(token)),0)
            pos=torch.cat((packed_pos,lens+base+ut-1-start))
        else:pos=packed_pos
        M=N+B*(ut>0)
        cos,sin=self.o.rope(pos[None]);cos,sin=cos[0],sin[0]
        linear=det_mm if self.det else mm
        res,dn,nprev=hidden,None,None
        taps=[]
        for li in range(self.NL):
            w=self.W[li]
            xo,h=fg.prep(res,dn,nprev,None,w['n1'],self.eps)
            if li-1 in TAPS:taps.append(xo)
            qkv=linear(h,w['qkv']);q,k=rope_qk(qkv,cos,sin,H,D);v=qkv.view(M,3,H,D)[:,2]
            self.mq.store(k,v,self.vk[ut,li],self.vv[ut,li],self.sk[li],self.sv[li],qs,width,N,ut)
            a=self.mq(q,self.kc[ut,li],self.vc[ut,li],self.kc[0,li],self.vc[0,li],
                self.vk[ut,li],self.vv[ut,li],self.vk[0,li],self.vv[0,li],self.sk[li],self.sv[li],
                lens,width,base,start,qs,N,ut,ut>0 and li<2)
            x1,h2=fg.prep(xo,linear(a,w['o']),w['n2'],None,w['n3'],self.eps)
            dn=linear(linear(h2,w['gu'],silu=True),w['d']);res,nprev=x1,w['n4']
        xf,_=fg.prep(res,dn,nprev,self.o.norm.weight,self.o.norm.weight,self.eps)
        ix=(qs[:,None]+self.cols[None]).clamp_max(N-1)
        if ut==2:
            # Greedy LCSH only extends the spec chain at ut2, no refinement.
            pred=self._lm(xf[N:].contiguous()).argmax(-1)[:,None]
        else:
            logits=self._lm(xf)
            pred=logits[ix].argmax(-1)
            if ut:pred=torch.cat((pred,logits[N:].argmax(-1)[:,None]),1)
            if ut==3:self.logits_by_N[N]=logits
        features=torch.cat(taps,-1) if ut==3 else None
        spec_features=(features[N:] if ut==3 else torch.cat([t[N:] for t in taps],-1)) if ut else None
        return xf[:N].contiguous(),pred,features[:N][ix] if ut==3 else None,spec_features

    def _cycle(self,N,fixed):
        B,W=self.B,8
        active=self.act&(self.remaining>0)
        width=(torch.where(active,torch.minimum(self.remaining,torch.full_like(self.remaining,W)),0)
               if fixed else allocate_tail(self.head_width,self.remaining,active,self.confidence,N))
        self.width.copy_(width)
        qs=width.cumsum(0)-width;self.last_qs.copy_(qs)
        packed=torch.arange(N,device=self.dev)
        row=(packed[:,None]>=(qs+width)[None]).long().sum(-1).clamp_max(B-1)
        col=(packed-qs[row]).clamp(0,W-1)
        tokens=self.tokens.clone();lens=self.Lc.clone()
        trace=[]
        if self.trace_cycles:
            trace_head=self.head_width.clone();trace_valid=self.head_valid.clone()
        packed_pos=lens[row]+col
        hidden=self.o.embed_tokens(tokens[row,col])
        base=width.clone();start=torch.zeros_like(width);pivot=torch.full_like(width,-1)
        spec_len=torch.ones_like(width);chain=torch.zeros_like(tokens)
        context=torch.zeros_like(self.head_context);valid=torch.zeros_like(self.head_valid);archives=[]
        for ut in range(4):
            hidden,pred,features,spec_features=self._tick(N,ut,hidden,packed_pos,lens,width,qs,base,start,chain,spec_len)
            if ut==0:
                bad=(pred[:,:W-1]!=tokens[:,1:])&(self.edges[None]<width[:,None]-1)
                j=torch.where(bad,self.edges[None],W).amin(-1);has=j<W-1
                base=torch.where(has,j+1,width);pivot=torch.where(has,j,-1)
                root_index=torch.where(has,j,(width-1).clamp_min(0))
                chain[:,0]=pred.gather(1,root_index[:,None]).squeeze(1)
            else:
                projected=self.df.project(spec_features.contiguous(),active,1)
                context=context.scatter(1,(spec_len-1)[:,None,None].expand(-1,1,context.shape[-1]),projected[:,None])
                valid=valid.scatter(1,(spec_len-1)[:,None],active[:,None])
                chain=chain.scatter(1,spec_len[:,None],pred[:,0 if ut==2 else W,None]);spec_len=spec_len+1
                if ut==1:
                    bad=(pred[:,:W-1]!=tokens[:,1:])&(self.edges[None]<width[:,None]-1)
                    j=torch.where(bad,self.edges[None],W).amin(-1);has=j<W-1
                    new_pivot=torch.where(has,j,-1)
                    root=torch.where(has,pred.gather(1,j.clamp_max(W-2)[:,None]).squeeze(1),
                        pred.gather(1,(width-1).clamp_min(0)[:,None]).squeeze(1))
                    reset=(new_pivot!=pivot)|(root!=chain[:,0])
                    archives.append((chain.clone(),base.clone(),spec_len.clone(),context.clone(),valid.clone()))
                    chain[:,0]=torch.where(reset,root,chain[:,0]);spec_len=torch.where(reset,1,spec_len)
                    valid=valid&~reset[:,None]
                    start=torch.where(reset,ut,start);base=torch.where(has,j+1,width);pivot=new_pivot
            if self.trace_cycles:
                trace.append(dict(ut=ut,base=base.clone(),pivot=pivot.clone(),start=start.clone(),
                    chain=chain.clone(),chain_length=spec_len.clone(),pred=pred.clone()))
        bad=(pred[:,:W-1]!=tokens[:,1:])&(self.edges[None]<width[:,None]-1)
        reject=torch.where(bad,self.edges[None],W).amin(-1)
        count=torch.minimum(torch.minimum(reject+1,width),self.remaining)
        count=torch.where(active,count,0)
        correction=pred.gather(1,(count-1).clamp_min(0)[:,None]).squeeze(1)
        next_tokens,next_width,next_ctx,next_valid=reuse_head(tokens,width,self.head_context,self.head_valid,count,
            correction,[*archives,(chain,base,spec_len,context,valid)],self.head_cap)
        self.mq.commit(self.vk,self.vv,self.kc,self.vc,lens,count)
        self.df.append(features,lens,count)
        hv=torch.minimum((self.head_width-1).clamp_min(0),(width-1).clamp_min(0))
        ha=torch.minimum((count-1).clamp_min(0),hv)
        tv=(width-1).clamp_min(0)-hv;ta=(count-1).clamp_min(0)-ha
        increments=torch.stack((ha,hv,ta,tv,(next_width>1).long(),torch.ones_like(count),width,torch.zeros_like(count)),1)
        self.stats.add_(torch.where((count>0)[:,None],increments,0))
        self.tokens.copy_(torch.where(active[:,None],next_tokens,tokens))
        self.head_width.copy_(torch.where(active,next_width,self.head_width))
        self.head_context.copy_(torch.where(active[:,None,None],next_ctx,self.head_context))
        self.head_valid.copy_(torch.where(active[:,None],next_valid,self.head_valid))
        self.y.copy_(torch.where(active,correction,self.y));self.Lc.copy_(lens+count);self.remaining.sub_(count)
        self.res[:,0].copy_(count);self.res[:,1:1+W].copy_(pred[:,:W])
        if self.trace_cycles:
            self.cycle_debug[N]=dict(input_tokens=tokens.clone(),lengths=lens.clone(),verify_width=width.clone(),
                head_width=trace_head,head_context_valid=trace_valid,transitions=trace,count=count.clone(),
                correction=correction.clone(),next_tokens=next_tokens.clone(),next_head_width=next_width.clone(),
                next_context_valid=next_valid.clone())
        self.res[:,1+W].copy_(torch.where(active,(width-1).clamp_min(0),0));self.res[:,2+W].zero_()
