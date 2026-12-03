"""Pure tensor LCSH reuse and cost allocation; also executable on CPU."""
import torch


def reuse_head(tokens, width, old_context, old_valid, count, correction, sources, cap=4):
    B,W=tokens.shape
    cols=torch.arange(W,device=tokens.device)[None]
    desired=count[:,None]+cols
    # Rejected verifier suffixes have the wrong conditioning prefix. Start
    # from the exact correction, never from tokens[count:] or their features.
    result=torch.zeros_like(tokens);result[:,0]=correction
    context=torch.zeros_like(old_context);valid_context=torch.zeros_like(old_valid)
    available=torch.zeros_like(old_valid);available[:,0]=True
    for source,base,length,ctx,ctx_valid in sources:
        absolute=base[:,None]+cols
        ancestor=(absolute<count[:,None])&(cols<length[:,None])
        known=tokens.gather(1,absolute.clamp(0,W-1))
        prefix_ok=((source==known)|~ancestor).all(-1)
        root_index=count-base
        root_ok=(root_index>=0)&(root_index<length)
        root_ok&=source.gather(1,root_index.clamp(0,W-1)[:,None]).squeeze(1)==correction
        legal=prefix_ok&root_ok
        rel=desired-base[:,None]
        valid=legal[:,None]&(rel>=0)&(rel<length[:,None])
        rel=rel.clamp(0,W-1)
        # Each later legal chain supersedes the complete earlier head. Mixing
        # suffixes from different branch histories would reintroduce pollution.
        selected=source.gather(1,rel)
        selected_context=ctx.gather(1,rel[:,:,None].expand(-1,-1,ctx.shape[-1]))
        result=torch.where(legal[:,None],selected,result)
        context=torch.where(legal[:,None,None],selected_context,context)
        valid_context=torch.where(legal[:,None],ctx_valid.gather(1,rel)&valid,valid_context)
        available=torch.where(legal[:,None],valid,available)
    result[:,0]=correction
    next_width=(1+available[:,1:].long().cumprod(-1).sum(-1)).clamp_max(cap)
    valid_context&=cols<next_width[:,None]-1
    return result,next_width,context,valid_context


def tail_policy_data(head_width, remaining, active, confidences):
    B,K=confidences.shape
    cols=torch.arange(K,device=confidences.device)[None]
    base=torch.where(active,torch.minimum(head_width,remaining),0)
    tail=(cols>=base[:,None]-1)&(cols<remaining[:,None]-1)&active[:,None]
    probabilities=torch.where(cols<base[:,None]-1,1.,confidences).cumprod(-1)
    gains=torch.where(tail,probabilities,-torch.ones_like(probabilities))
    order=torch.argsort(gains.flatten(),descending=True,stable=True)
    rank=torch.argsort(order).view(B,K)
    return base,tail,probabilities,gains,rank,order


def allocate_tail(head_width, remaining, active, confidences, N):
    base,valid,probs,gains,rank,_=tail_policy_data(head_width,remaining,active,confidences)
    quota=(N-base.sum()).clamp_min(0)
    take=valid&(rank<quota)
    return base+take.long().sum(-1)


def choose_bucket(head_width,remaining,active,confidences,buckets,times):
    base,valid,probs,gains,rank,order=tail_policy_data(head_width,remaining,active,confidences)
    sorted_gains=gains.flatten()[order].clamp_min(0)
    prefix=torch.cat((torch.zeros(1,device=times.device),sorted_gains.cumsum(0)))
    quota=(buckets-base.sum()).clamp(0,sorted_gains.numel())
    expected=base.sum()+prefix[quota]
    scores=expected/times
    scores=torch.where(buckets>=base.sum(),scores,-torch.ones_like(scores))
    return scores.argmax().view(1)
