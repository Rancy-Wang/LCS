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
DFLASH2_SHA = '82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e'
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
    selector: dict | None = None

    @classmethod
    def load(cls, base, variant='dflash', checkpoint=None, device='cpu'):
        base = Path(base)
        c = json.loads((base/'config.json').read_text())
        assert tuple(c['dflash_config']['target_layer_ids']) == TAPS
        assert c['dflash_config']['mask_token_id'] == 16
        assert (c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']) == (2048,16,16,128)
        manifest = json.loads((base/'export-manifest.json').read_text())
        assert c['num_hidden_layers'] == 5
        selector = None
        if variant in ('dflash', 'dspark'):
            assert c['block_size'] == 16
            assert manifest['metadata']['global_step'] == 10000
            assert manifest['feature_semantics'] == 'final recurrence physical layer output before loop-end norm'
            if variant == 'dflash':
                path = base/'model.safetensors'
                digest = sha256(path)
                assert digest == BASE_SHA, (path,digest)
                weights, markov = load_file(path, device='cpu'), None
            else:
                assert checkpoint is not None
                path = Path(checkpoint); digest = sha256(path)
                assert digest == DSPARK_SHA, (path,digest)
                state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
                assert state['arm'] == 'B3b_DSparkMarkov'
                assert state['fusion'] is None and state['tied_markov'] is None
                weights, markov = state['draft_model'], state['dspark_markov']
                assert markov is not None
            prov = dict(variant=variant, path=str(path), sha256=digest,
                        base_config=str(base/'config.json'), base_manifest=manifest['metadata'],
                        feature_semantics=manifest['feature_semantics'])
        elif variant == 'dflash2':
            dc = c['dflash_config']
            assert c.get('architectures') == ['DFlash2DraftModel']
            assert c['block_size'] == 8
            assert dc['conv_kernel_size'] == 2 and dc['conv_group_size'] == 16
            assert dc['selector_rank'] == 256 and dc['selector_top_k'] == 16
            assert c.get('sliding_window') == 2048 and c.get('use_sliding_window') is True and c.get('is_causal') is False
            assert manifest['global_step'] == 13961 and manifest['full_epoch'] is True
            assert manifest['feature_semantics'] == 'final recurrence physical layer output before loop-end norm'
            path = base/'model.safetensors'
            digest = sha256(path)
            assert digest == DFLASH2_SHA, (path, digest)
            raw = load_file(path, device='cpu')
            selector = {k.removeprefix('candidate_selector.'): v for k, v in raw.items() if k.startswith('candidate_selector.')}
            weights = {k: v for k, v in raw.items() if not k.startswith('candidate_selector.')}
            markov = None
            prov = dict(variant='dflash2', path=str(path), sha256=digest,
                        base_config=str(base/'config.json'),
                        base_manifest=dict(global_step=manifest['global_step'], full_epoch=manifest['full_epoch'],
                                           budget_profile=manifest.get('budget_profile'), block_size=c['block_size'],
                                           conv_kernel_size=dc['conv_kernel_size'], conv_group_size=dc['conv_group_size'],
                                           selector_rank=dc['selector_rank'], selector_top_k=dc['selector_top_k'],
                                           sliding_window=c['sliding_window']),
                        feature_semantics=manifest['feature_semantics'])
        else:
            raise ValueError(variant)
        obj = cls(c, weights, markov, prov, selector=selector)
        obj.validate()
        return obj.to(device)

    def validate(self):
        c = self.config; h=c['hidden_size']; f=c['intermediate_size']; d=c['head_dim']
        dc = c.get('dflash_config', {})
        ck = dc.get('conv_kernel_size')
        cg = dc.get('conv_group_size')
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
            if ck and cg:
                assert h % cg == 0
                ng = h // cg
                for kind in ['attention_conv', 'mlp_conv']:
                    shapes[p+kind+'.base_kernel'] = (2, ck, h)
                    shapes[p+kind+'.kernel_projection.weight'] = (2 * ck * ng, h)
        assert set(self.weights)==set(shapes), (set(shapes)-set(self.weights),set(self.weights)-set(shapes))
        for k, shape in shapes.items():
            assert tuple(self.weights[k].shape)==shape,(k,self.weights[k].shape,shape)
        if self.markov is not None:
            rank=self.markov['markov_w1.weight'].shape[1]; v=c['vocab_size']
            expected={'markov_w1.weight':(v,rank),'markov_w2.weight':(v,rank),
                      'gate_proj.weight':(rank,h+rank),'gate_proj.bias':(rank,)}
            assert set(self.markov)==set(expected)
            for k,shape in expected.items():assert tuple(self.markov[k].shape)==shape,(k,shape)
        if self.selector is not None:
            rank = int(dc['selector_rank']); v = int(c['vocab_size'])
            expected = {'hidden_projection.weight': (rank, h),
                        'predecessor_codebook': (v, rank),
                        'successor_codebook': (v, rank)}
            assert set(self.selector) == set(expected), (set(expected) - set(self.selector), set(self.selector) - set(expected))
            for k, shape in expected.items():
                assert tuple(self.selector[k].shape) == shape, (k, self.selector[k].shape, shape)

    def to(self, device, dtype=torch.bfloat16):
        self.weights={k:v.to(device=device,dtype=dtype).contiguous() for k,v in self.weights.items()}
        if self.markov is not None:
            self.markov={k:v.to(device=device,dtype=dtype).contiguous() for k,v in self.markov.items()}
        if self.selector is not None:
            self.selector={k:v.to(device=device,dtype=dtype).contiguous() for k,v in self.selector.items()}
        return self

    def project_reference(self, features):
        return rms(F.linear(features,self.weights['fc.weight']),self.weights['hidden_norm.weight'],self.config['rms_norm_eps'])

    def markov_reference(self, previous, hidden):
        m=self.markov
        if m is None:return None
        pe=F.embedding(previous,m['markov_w1.weight'])
        gate=F.linear(torch.cat((hidden,pe),-1),m['gate_proj.weight'],m['gate_proj.bias']).sigmoid()
        return F.linear(gate*pe,m['markov_w2.weight'])

    @staticmethod
    def _conv_reference(x, delta, base_k, side, group_size, taps):
        B, Q, H = x.shape
        ng = H // group_size
        blocks = x.reshape(B, Q, ng, group_size)
        d = delta[:, :, side]
        w_dyn = base_k[side].reshape(1, 1, taps, ng, group_size) + d.unsqueeze(-1)
        out = (w_dyn[:, :, 0].float() * blocks.float())
        for tap in range(1, taps):
            shifted = F.pad(blocks[:, :max(0, Q - tap)], (0, 0, 0, 0, tap, 0))[:, :Q]
            out = out + w_dyn[:, :, tap].float() * shifted.float()
        return out.to(x.dtype).reshape(B, Q, H)

    def selector_reference(self, hidden, lm_head_weight, tokens, head_width=None):
        s = self.selector
        if s is None:
            return None
        top_k = int(self.config['dflash_config']['selector_top_k'])
        logits = F.linear(hidden[:, 1:], lm_head_weight).float()
        vals, cids = torch.topk(logits, top_k, dim=-1)
        h_proj = F.linear(hidden[:, 1:], s['hidden_projection.weight'])
        pred_cb, succ_cb = s['predecessor_codebook'], s['successor_codebook']
        prev = tokens[:, 0]
        preds, confs = [], []
        for j in range(hidden.shape[1] - 1):
            a = pred_cb[prev]
            q_vec = a * h_proj[:, j]
            b_mat = succ_cb[cids[:, j]]
            edge = torch.einsum('br,bkr->bk', q_vec, b_mat)
            scores = vals[:, j] + edge.float()
            best_idx = scores.argmax(-1)
            picked = cids[:, j].gather(1, best_idx[:, None]).squeeze(1)
            lse_all = torch.logsumexp(logits[:, j], dim=-1)
            lse_u = torch.logsumexp(vals[:, j], dim=-1)
            rest = (torch.exp(lse_all - lse_u) - 1.0).clamp_min(0.0)
            m = torch.maximum(scores.amax(-1), lse_u)
            denom = torch.exp(scores - m[:, None]).sum(-1) + rest * torch.exp(lse_u - m)
            conf_j = torch.exp(scores.gather(1, best_idx[:, None]).squeeze(1) - m) / denom
            if head_width is not None:
                out_j = torch.where(j + 1 < head_width, tokens[:, j + 1], picked)
            else:
                out_j = picked
            preds.append(out_j); confs.append(conf_j)
            prev = out_j
        return torch.stack(preds, 1), torch.stack(confs, 1)

    def forward_reference(self, hidden, context, lengths, head, head_valid):
        """Dense independent oracle; hidden B,Q,H, projected contexts B,L/Hd,H."""
        c=self.config; w=self.weights; B,Q,H=hidden.shape; heads=c['num_attention_heads']; D=c['head_dim']
        eps=c['rms_norm_eps']; theta=c['rope_theta']; L=context.shape[1]; K=head.shape[1]
        dc = c.get('dflash_config', {})
        ck = dc.get('conv_kernel_size'); cg = dc.get('conv_group_size')
        sw = c.get('sliding_window') if c.get('use_sliding_window') else None
        pos=lengths[:,None]+torch.arange(Q,device=hidden.device)[None]
        pctx=torch.arange(L,device=hidden.device)[None].expand(B,-1)
        ph=lengths[:,None]+torch.arange(K,device=hidden.device)[None]
        valid=torch.cat((torch.arange(L,device=hidden.device)[None]<lengths[:,None],head_valid,
                         torch.ones(B,Q,device=hidden.device,dtype=torch.bool)),1)
        valid_3d = valid[:, None, :]
        if sw is not None:
            all_pos = torch.cat((pctx, ph, pos), 1)
            dist = pos[:, :, None] - all_pos[:, None, :]
            valid_3d = valid_3d & (dist < sw) & (dist > -sw)
        for i in range(c['num_hidden_layers']):
            p=f'layers.{i}.'; a=p+'self_attn.'
            z=rms(hidden,w[p+'input_layernorm.weight'],eps)
            has_conv = ck and cg and (p + 'attention_conv.base_kernel') in w
            if has_conv:
                ac = F.linear(z, w[p+'attention_conv.kernel_projection.weight']).reshape(B, Q, 2, ck, H // cg)
                z = self._conv_reference(z, ac, w[p+'attention_conv.base_kernel'], 0, cg, ck)
            q=rope(rms(F.linear(z,w[a+'q_proj.weight']).view(B,Q,heads,D),w[a+'q_norm.weight'],eps),pos,theta)
            keys=[];values=[]
            for x,px in [(context,pctx),(head,ph),(z,pos)]:
                keys.append(rope(rms(F.linear(x,w[a+'k_proj.weight']).view(B,-1,heads,D),w[a+'k_norm.weight'],eps),px,theta))
                values.append(F.linear(x,w[a+'v_proj.weight']).view(B,-1,heads,D))
            kk=torch.cat(keys,1).transpose(1,2); vv=torch.cat(values,1).transpose(1,2)
            scores=q.transpose(1,2).float()@kk.float().transpose(-1,-2)/D**.5
            probs=scores.masked_fill(~valid_3d[:,None,:,:],float('-inf')).softmax(-1)
            att=(probs@vv.float()).to(hidden.dtype).transpose(1,2).reshape(B,Q,H)
            att_out = F.linear(att, w[a+'o_proj.weight'])
            if has_conv:
                att_out = self._conv_reference(att_out, ac, w[p+'attention_conv.base_kernel'], 1, cg, ck)
            hidden = hidden + att_out
            z=rms(hidden,w[p+'post_attention_layernorm.weight'],eps)
            if has_conv:
                mc = F.linear(z, w[p+'mlp_conv.kernel_projection.weight']).reshape(B, Q, 2, ck, H // cg)
                z = self._conv_reference(z, mc, w[p+'mlp_conv.base_kernel'], 0, cg, ck)
            mlp_out = F.linear(F.silu(F.linear(z,w[p+'mlp.gate_proj.weight']))*F.linear(z,w[p+'mlp.up_proj.weight']),w[p+'mlp.down_proj.weight'])
            if has_conv:
                mlp_out = self._conv_reference(mlp_out, mc, w[p+'mlp_conv.base_kernel'], 1, cg, ck)
            hidden = hidden + mlp_out
        return rms(hidden,w['norm.weight'],eps)
