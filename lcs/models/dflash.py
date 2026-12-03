"""Strict full-checkpoint DFlash loading and CPU-only reference arithmetic.

SpecForge feature contract: final recurrence physical outputs [1,12,23,34,45],
before loop-end norm. The reference is a test oracle, never a decode backend.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

BASE_SHA = 'd7757a0958fe3d62df63baf3451457df4f0f05f0a3f949cf9ca70e44cbf9067c'
DSPARK_SHA = '2ee043ac79aee280cba3126cb9156f2d0d7068836136444566fe149820b9622a'
TAPS = (1, 12, 23, 34, 45)


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rms(x, weight, eps):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def rope(x, positions, theta):
    D = x.shape[-1]
    inv = theta ** (-torch.arange(0, D, 2, device=x.device).float() / D)
    angles = positions.float()[..., None] * inv
    angles = torch.cat((angles, angles), -1)
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    while c.ndim < x.ndim:
        c, s = c.unsqueeze(-2), s.unsqueeze(-2)
    return x*c + torch.cat((-x[..., D//2:], x[..., :D//2]), -1)*s


@dataclass
class DFlashWeights:
    config: dict
    weights: dict
    markov: dict | None
    provenance: dict

    @classmethod
    def load(cls, base, variant='dflash', checkpoint=None, device='cpu'):
        base = Path(base)
        c = json.loads((base/'config.json').read_text())
        assert c['num_hidden_layers'] == 5 and c['block_size'] == 16
        assert tuple(c['dflash_config']['target_layer_ids']) == TAPS
        assert c['dflash_config']['mask_token_id'] == 16
        assert (c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']) == (2048,16,16,128)
        manifest = json.loads((base/'export-manifest.json').read_text())
        assert manifest['metadata']['global_step'] == 10000
        assert manifest['feature_semantics'] == 'final recurrence physical layer output before loop-end norm'
        if variant == 'dflash':
            path = base/'model.safetensors'
            digest = sha256(path)
            assert digest == BASE_SHA, (path,digest)
            weights, markov = load_file(path, device='cpu'), None
        elif variant == 'dspark':
            assert checkpoint is not None
            path = Path(checkpoint); digest = sha256(path)
            assert digest == DSPARK_SHA, (path,digest)
            state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
            assert state['arm'] == 'B3b_DSparkMarkov'
            assert state['fusion'] is None and state['tied_markov'] is None
            weights, markov = state['draft_model'], state['dspark_markov']
            assert markov is not None
        else:
            raise ValueError(variant)
        obj = cls(c, weights, markov, dict(variant=variant, path=str(path), sha256=digest,
                  base_config=str(base/'config.json'), base_manifest=manifest['metadata'],
                  feature_semantics=manifest['feature_semantics']))
        obj.validate()
        return obj.to(device)

    def validate(self):
        c = self.config; h=c['hidden_size']; f=c['intermediate_size']; d=c['head_dim']
        shapes = {'fc.weight':(h,5*h), 'hidden_norm.weight':(h,), 'norm.weight':(h,)}
        for i in range(c['num_hidden_layers']):
            p=f'layers.{i}.'
            for name in ['q_proj','k_proj','v_proj','o_proj']:
                shapes[p+'self_attn.'+name+'.weight']=(h,h)
            for name in ['q_norm','k_norm']:
                shapes[p+'self_attn.'+name+'.weight']=(d,)
            for name in ['input_layernorm','post_attention_layernorm']:
                shapes[p+name+'.weight']=(h,)
            for name in ['gate_proj','up_proj']:
                shapes[p+'mlp.'+name+'.weight']=(f,h)
            shapes[p+'mlp.down_proj.weight']=(h,f)
        assert set(self.weights)==set(shapes), (set(shapes)-set(self.weights),set(self.weights)-set(shapes))
        for k, shape in shapes.items():
            assert tuple(self.weights[k].shape)==shape,(k,self.weights[k].shape,shape)
        if self.markov is not None:
            rank=self.markov['markov_w1.weight'].shape[1]; v=c['vocab_size']
            expected={'markov_w1.weight':(v,rank),'markov_w2.weight':(v,rank),
                      'gate_proj.weight':(rank,h+rank),'gate_proj.bias':(rank,)}
            assert set(self.markov)==set(expected)
            for k,shape in expected.items():assert tuple(self.markov[k].shape)==shape,(k,shape)

    def to(self, device, dtype=torch.bfloat16):
        self.weights={k:v.to(device=device,dtype=dtype).contiguous() for k,v in self.weights.items()}
        if self.markov is not None:
            self.markov={k:v.to(device=device,dtype=dtype).contiguous() for k,v in self.markov.items()}
        return self

    def project_reference(self, features):
        return rms(F.linear(features,self.weights['fc.weight']),self.weights['hidden_norm.weight'],self.config['rms_norm_eps'])

    def markov_reference(self, previous, hidden):
        m=self.markov
        if m is None:return None
        pe=F.embedding(previous,m['markov_w1.weight'])
        gate=F.linear(torch.cat((hidden,pe),-1),m['gate_proj.weight'],m['gate_proj.bias']).sigmoid()
        return F.linear(gate*pe,m['markov_w2.weight'])

    def forward_reference(self, hidden, context, lengths, head, head_valid):
        """Dense independent oracle; hidden B,Q,H, projected contexts B,L/Hd,H."""
        c=self.config; w=self.weights; B,Q,H=hidden.shape; heads=c['num_attention_heads']; D=c['head_dim']
        eps=c['rms_norm_eps']; theta=c['rope_theta']; L=context.shape[1]; K=head.shape[1]
        pos=lengths[:,None]+torch.arange(Q,device=hidden.device)[None]
        pctx=torch.arange(L,device=hidden.device)[None].expand(B,-1)
        ph=lengths[:,None]+torch.arange(K,device=hidden.device)[None]
        valid=torch.cat((torch.arange(L,device=hidden.device)[None]<lengths[:,None],head_valid,
                         torch.ones(B,Q,device=hidden.device,dtype=torch.bool)),1)
        for i in range(c['num_hidden_layers']):
            p=f'layers.{i}.'; a=p+'self_attn.'
            z=rms(hidden,w[p+'input_layernorm.weight'],eps)
            q=rope(rms(F.linear(z,w[a+'q_proj.weight']).view(B,Q,heads,D),w[a+'q_norm.weight'],eps),pos,theta)
            keys=[];values=[]
            for x,px in [(context,pctx),(head,ph),(z,pos)]:
                keys.append(rope(rms(F.linear(x,w[a+'k_proj.weight']).view(B,-1,heads,D),w[a+'k_norm.weight'],eps),px,theta))
                values.append(F.linear(x,w[a+'v_proj.weight']).view(B,-1,heads,D))
            kk=torch.cat(keys,1).transpose(1,2); vv=torch.cat(values,1).transpose(1,2)
            scores=q.transpose(1,2).float()@kk.float().transpose(-1,-2)/D**.5
            probs=scores.masked_fill(~valid[:,None,None],float('-inf')).softmax(-1)
            att=(probs@vv.float()).to(hidden.dtype).transpose(1,2).reshape(B,Q,H)
            hidden=hidden+F.linear(att,w[a+'o_proj.weight'])
            z=rms(hidden,w[p+'post_attention_layernorm.weight'],eps)
            hidden=hidden+F.linear(F.silu(F.linear(z,w[p+'mlp.gate_proj.weight']))*F.linear(z,w[p+'mlp.up_proj.weight']),w[p+'mlp.down_proj.weight'])
        return rms(hidden,w['norm.weight'],eps)
