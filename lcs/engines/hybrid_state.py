"""Pure tensor LCSH reuse and cost allocation; also executable on CPU."""
import torch


def reuse_head(tokens, width, old_context, old_valid, count, correction, sources, cap=4):
    B,W=tokens.shape
    desired=count[:,None]+torch.arange(W,device=tokens.device)[None]
    ix=desired.clamp(0,W-1)
    result=tokens.gather(1,ix)
    available=desired<width[:,None]
    context=old_context.gather(1,ix[:,:,None].expand(-1,-1,old_context.shape[-1]))
    valid_context=old_valid.gather(1,ix)&available
    for root_only in (False,True):
        for source,base,length,ctx,ctx_valid in sources:
            rel=desired-base[:,None]
            valid=(rel>=0)&(rel<length[:,None])
            if root_only:valid&=((base==count)&(source[:,0]==correction))[:,None]
            rel=rel.clamp(0,W-1)
            result=torch.where(valid,source.gather(1,rel),result)
            context=torch.where(valid[:,:,None],ctx.gather(1,rel[:,:,None].expand(-1,-1,ctx.shape[-1])),context)
            valid_context=torch.where(valid,ctx_valid.gather(1,rel),valid_context)
            available|=valid
    valid_context[:,0]&=result[:,0]==correction
    result[:,0]=correction
    next_width=(1+available[:,1:].long().cumprod(-1).sum(-1)).clamp_max(cap)
    valid_context&=torch.arange(W,device=tokens.device)[None]<next_width[:,None]-1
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
