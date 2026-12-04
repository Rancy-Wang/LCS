"""CPU tests independent of CUDA imports: allocator, context ownership, actual cycle."""
import ast
from pathlib import Path
from types import SimpleNamespace
import torch
from lcs.engines.hybrid_state import allocate_tail,choose_bucket,reuse_head
from lcs.models.dflash import DFlashWeights,rms

ROOT=Path(__file__).resolve().parents[1]


def test_ragged_allocation_and_choice():
    g=torch.Generator().manual_seed(42)
    for B in [1,2,4,8,16]:
        buckets=torch.arange(1,9)*B
        for _ in range(60):
            head=torch.randint(1,5,(B,),generator=g);remain=torch.randint(0,129,(B,),generator=g)
            active=torch.rand(B,generator=g)>.25;active&=remain>0
            confidence=torch.rand(B,7,generator=g)
            times=torch.rand(8,generator=g)+1
            minimum=torch.where(active,torch.minimum(head,remain),0)
            choice=choose_bucket(head,remain,active,confidence,buckets,times).item()
            assert buckets[choice]>=minimum.sum()
            explicit=[]
            for N in buckets.tolist():
                if N<minimum.sum():explicit.append(-1.);continue
                width=allocate_tail(head,remain,active,confidence,N)
                assert width.sum()<=N and torch.all(width>=minimum)
                assert torch.all(width<=remain) and torch.all(width<=8)
                assert not width[~active].any()
                candidates=[]
                for b in range(B):
                    prob=1.
                    for j in range(int(minimum[b])-1, min(7,int(remain[b])-1)):
                        if not active[b]:break
                        prob*=float(confidence[b,j]);candidates.append((prob,b,j))
                candidates.sort(key=lambda x:(-x[0],x[1],x[2]))
                chosen=candidates[:max(0,N-int(minimum.sum()))]
                oracle=minimum.clone()
                for _,b,_ in chosen:oracle[b]+=1
                assert torch.equal(oracle,width)
                explicit.append((float(minimum.sum())+sum(p for p,_,_ in chosen))/float(times[(buckets==N).nonzero()[0,0]]))
            assert choice==max(range(8),key=lambda i:explicit[i])


def test_reused_feature_matches_token_source():
    tokens=torch.tensor([[10,11,12,13,14,15,16,17]])
    old=tokens.float().unsqueeze(-1)
    a=torch.tensor([[99,100,101,0,0,0,0,0]])
    b=torch.tensor([[55,56,57,58,0,0,0,0]])
    sources=[(a,torch.tensor([2]),torch.tensor([3]),a.float().unsqueeze(-1),torch.tensor([[1,1,0,0,0,0,0,0]],dtype=torch.bool)),
             (b,torch.tensor([2]),torch.tensor([4]),b.float().unsqueeze(-1),torch.tensor([[1,1,1,0,0,0,0,0]],dtype=torch.bool))]
    t,w,c,v=reuse_head(tokens,torch.tensor([8]),old,torch.ones(1,8,dtype=torch.bool),torch.tensor([2]),torch.tensor([99]),sources)
    assert w.item()==3 and t[0,:3].tolist()==[99,100,101]
    assert torch.equal(c.squeeze(-1)[v],t.float()[v])
    assert not v[0,2]  # proposal exists but no fabricated feature for its last slot


def test_actual_cycle_randomized():
    source=ast.parse((ROOT/'lcs/engines/lcsh_engine.py').read_text())
    method=next(n for c in source.body if isinstance(c,ast.ClassDef) for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='_cycle')
    ns={'torch':torch,'allocate_tail':allocate_tail,'reuse_head':reuse_head}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(ROOT/'lcs/engines/lcsh_engine.py'),'exec'),ns)
    oracle=lambda x:(x*13+17)%97
    for seed in range(50):
        torch.manual_seed(seed);B=[1,2,4,8,16][seed%5];W=8
        budget=1+seed%31
        e=SimpleNamespace(B=B,dev='cpu',head_cap=4,trace_cycles=True,cycle_debug={})
        e.cols=torch.arange(W);e.edges=e.cols[:-1];e.rows=torch.arange(B)
        e.tokens=torch.zeros(B,W,dtype=torch.long);e.tokens[:,0]=torch.arange(B)+2
        e.head_width=torch.ones(B,dtype=torch.long);e.width=e.head_width.clone()
        e.remaining=torch.full((B,),budget,dtype=torch.long);e.act=torch.ones(B,dtype=torch.bool)
        e.Lc=torch.arange(B)*3+2048;e.last_qs=torch.zeros(B,dtype=torch.long)
        e.y=e.tokens[:,0].clone();e.res=torch.zeros(B,11,dtype=torch.long);e.stats=torch.zeros(B,8,dtype=torch.long)
        e.head_context=torch.zeros(B,W,1);e.head_valid=torch.zeros(B,W,dtype=torch.bool)
        e.confidence=torch.ones(B,7)*.7;e.o=SimpleNamespace(embed_tokens=lambda t:t.float().unsqueeze(-1))
        e.vk=e.vv=e.kc=e.vc=None
        history=[]
        def commit(vk,vv,kc,vc,lens,count):
            assert torch.all(count>=0) and torch.all(count<=e.remaining)
            history.append((lens.clone(),count.clone()))
        e.mq=SimpleNamespace(commit=commit)
        e.df=SimpleNamespace(project=lambda f,active,group:f,append=lambda f,lens,count:None)
        def tick(N,ut,hidden,pos,lens,width,qs,base,start,chain,spec_len):
            pred=oracle(e.tokens)
            if ut<3:
                pred=torch.where((e.tokens+ut+seed)%5==0,(pred+1)%97,pred)
            if ut==0:
                p=pred;sp=None
            else:
                st=chain.gather(1,(spec_len-1)[:,None]).squeeze(1)
                sp=st.float()[:,None];p=oracle(st)[:,None] if ut==2 else torch.cat((pred,oracle(st)[:,None]),1)
            return hidden,p,e.tokens.float().unsqueeze(-1),sp
        e._tick=tick
        outs=[[] for _ in range(B)];expected=[]
        for x in e.y.tolist():
            row=[]
            for _ in range(budget):x=int(oracle(x));row.append(x)
            expected.append(row)
        for cycle in range(budget+1):
            # Simulated external drafter, intentionally wrong proposals.
            for b in range(B):
                x=int(e.tokens[b,e.head_width[b]-1])
                for j in range(int(e.head_width[b]),W):
                    x=int(oracle(x))
                    if (cycle+j+seed)%4==0:x=(x+1)%97
                    e.tokens[b,j]=x
            valid_buckets=[N for N in range(B,8*B+1,B) if N>=int(torch.where(e.act,torch.minimum(e.head_width,e.remaining),0).sum())]
            N=valid_buckets[cycle%len(valid_buckets)] if seed%2 else 8*B
            before=e.Lc.clone();ns['_cycle'](e,N,seed%2==0)
            assert torch.equal(e.Lc,before+e.res[:,0])
            tr=e.cycle_debug[N]['transitions']
            assert len(tr)==4 and tr[2]['pred'].shape==(B,1)
            assert torch.equal(tr[2]['base'],tr[1]['base']) and torch.equal(tr[2]['pivot'],tr[1]['pivot'])
            assert torch.equal(tr[2]['chain_length'],tr[1]['chain_length']+1), 'ut2 reset chain'
            for b in range(B):outs[b]+=e.res[b,1:1+int(e.res[b,0])].tolist()
            if not e.remaining.any():break
        assert outs==expected,(seed,outs,expected)
        last=e.Lc.clone();ns['_cycle'](e,8*B,True)
        assert torch.equal(last,e.Lc) and not e.res[:,0].any(),'ahead inactive rows changed prefix'


def test_strict_weight_shapes_and_markov_reference():
    c=dict(hidden_size=16,intermediate_size=24,head_dim=8,num_attention_heads=2,num_key_value_heads=2,num_hidden_layers=5,vocab_size=32,rms_norm_eps=1e-6,rope_theta=1e6)
    w={'fc.weight':torch.randn(16,80)*.02,'hidden_norm.weight':torch.ones(16),'norm.weight':torch.ones(16)}
    for i in range(5):
        p=f'layers.{i}.'
        for n in ['q_proj','k_proj','v_proj','o_proj']:w[p+'self_attn.'+n+'.weight']=torch.randn(16,16)*.02
        for n in ['q_norm','k_norm']:w[p+'self_attn.'+n+'.weight']=torch.ones(8)
        for n in ['input_layernorm','post_attention_layernorm']:w[p+n+'.weight']=torch.ones(16)
        for n in ['gate_proj','up_proj']:w[p+'mlp.'+n+'.weight']=torch.randn(24,16)*.02
        w[p+'mlp.down_proj.weight']=torch.randn(16,24)*.02
    m={'markov_w1.weight':torch.randn(32,4),'markov_w2.weight':torch.randn(32,4),
       'gate_proj.weight':torch.randn(4,20),'gate_proj.bias':torch.randn(4)}
    obj=DFlashWeights(c,w,m,{})
    obj.validate()
    x=torch.randn(2,8,16);ctx=torch.randn(2,7,16);head=torch.randn(2,8,16)
    out=obj.forward_reference(x,ctx,torch.tensor([7,3]),head,torch.tensor([[1,1,0,0,0,0,0,0],[0]*8],dtype=torch.bool))
    assert out.shape==x.shape and torch.isfinite(out).all()
    head[:,2:]=float('nan')
    # Reference uses dense matmul and therefore cannot be used to prove poison
    # isolation; that property is checked by the masked GPU kernels.
    ids=torch.tensor([1,2]);h=torch.randn(2,16)
    pe=m['markov_w1.weight'][ids]
    expected=(torch.sigmoid(torch.cat((h,pe),-1)@m['gate_proj.weight'].T+m['gate_proj.bias'])*pe)@m['markov_w2.weight'].T
    assert torch.equal(obj.markov_reference(ids,h),expected)
    bad=dict(w);bad.pop('norm.weight')
    try:DFlashWeights(c,bad,m,{}).validate()
    except AssertionError:pass
    else:raise AssertionError('missing weight accepted')


def test_dflash2_weights_conv_sliding_and_selector_reference():
    c=dict(hidden_size=16,intermediate_size=24,head_dim=8,num_attention_heads=2,num_key_value_heads=2,
           num_hidden_layers=5,vocab_size=32,rms_norm_eps=1e-6,rope_theta=1e6,
           sliding_window=4,use_sliding_window=True,is_causal=False,
           dflash_config=dict(conv_kernel_size=2,conv_group_size=4,selector_rank=6,selector_top_k=4))
    w={'fc.weight':torch.randn(16,80)*.02,'hidden_norm.weight':torch.ones(16),'norm.weight':torch.ones(16)}
    for i in range(5):
        p=f'layers.{i}.'
        for n in ['q_proj','k_proj','v_proj','o_proj']:w[p+'self_attn.'+n+'.weight']=torch.randn(16,16)*.02
        for n in ['q_norm','k_norm']:w[p+'self_attn.'+n+'.weight']=torch.ones(8)
        for n in ['input_layernorm','post_attention_layernorm']:w[p+n+'.weight']=torch.ones(16)
        for n in ['gate_proj','up_proj']:w[p+'mlp.'+n+'.weight']=torch.randn(24,16)*.02
        w[p+'mlp.down_proj.weight']=torch.randn(16,24)*.02
        for kind in ['attention_conv','mlp_conv']:
            bk=torch.zeros(2,2,16);bk[:,0]=1.0
            w[p+kind+'.base_kernel']=bk+torch.randn_like(bk)*.05
            w[p+kind+'.kernel_projection.weight']=torch.randn(2*2*4,16)*.02
    s={'hidden_projection.weight':torch.randn(6,16)*.05,
       'predecessor_codebook':torch.randn(32,6)*.1,
       'successor_codebook':torch.randn(32,6)*.1}
    obj=DFlashWeights(c,w,None,{},selector=s)
    obj.validate()
    x=torch.randn(2,8,16);ctx=torch.randn(2,6,16);head=torch.randn(2,8,16)
    out=obj.forward_reference(x,ctx,torch.tensor([6,3]),head,torch.tensor([[1,1,0,0,0,0,0,0],[0]*8],dtype=torch.bool))
    assert out.shape==x.shape and torch.isfinite(out).all()
    lm=torch.randn(32,16)*.1
    tokens=torch.tensor([[3,7,9,1,2,3,4,5],[4,8,10,2,3,4,5,6]])
    hw=torch.tensor([1,3])
    preds,confs=obj.selector_reference(out,lm,tokens,hw)
    assert preds.shape==(2,7) and torch.all((confs>0)&(confs<=1))
    assert preds[1,:2].tolist()==[8,10]
    # Verify equivalence to explicit KxK lattice greedy walk for hw=1 row.
    logits=torch.nn.functional.linear(out[0,1:],lm).float()
    vals,cids=torch.topk(logits,4,dim=-1)
    hp=torch.nn.functional.linear(out[0,1:],s['hidden_projection.weight'])
    prev=int(tokens[0,0])
    for j in range(7):
        scores=vals[j]+torch.einsum('r,kr->k',s['predecessor_codebook'][prev]*hp[j],s['successor_codebook'][cids[j]]).float()
        pick=int(cids[j,scores.argmax()])
        assert int(preds[0,j])==pick
        prev=pick
    bad_s=dict(s);bad_s.pop('successor_codebook')
    try:DFlashWeights(c,w,None,{},selector=bad_s).validate()
    except AssertionError:pass
    else:raise AssertionError('missing selector tensor accepted')


def test_rejected_suffix_and_wrong_ancestor_never_become_head():
    tokens=torch.tensor([[10,11,12,13,14,15,16,17]])
    ctx=tokens.float().unsqueeze(-1);valid=torch.ones(1,8,dtype=torch.bool)
    count=torch.tensor([2]);correction=torch.tensor([99]);width=torch.tensor([8])
    t,w,c,v=reuse_head(tokens,width,ctx,valid,count,correction,[])
    assert w.item()==1 and t[0,0]==99 and not v.any()
    wrong=torch.tensor([[77,99,100,101,0,0,0,0]])
    source=(wrong,torch.tensor([1]),torch.tensor([4]),wrong.float().unsqueeze(-1),valid)
    t,w,c,v=reuse_head(tokens,width,ctx,valid,count,correction,[source])
    assert w.item()==1 and not v.any(),'ancestor prefix mismatch was reused'
    right=wrong.clone();right[:,0]=11
    source=(right,torch.tensor([1]),torch.tensor([4]),right.float().unsqueeze(-1),valid)
    t,w,c,v=reuse_head(tokens,width,ctx,valid,count,correction,[source])
    assert w.item()==3 and t[0,:3].tolist()==[99,100,101]
    assert torch.equal(c.squeeze(-1)[v],t.float()[v])
