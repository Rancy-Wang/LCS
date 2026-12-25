"""Standalone text prefill with FP32 block mixing and per-pass cache slots."""

import math

import torch
import torch.nn.functional as F

from .inkling2_moe import ordered
from .inkling2_residual import block_mix, message_gate, rms


def clip(x, threshold):
    z = x.float()
    return (
        z * (threshold / (z.norm(dim=-1, keepdim=True) + 1e-6)).clamp_max(1.0)
    ).bfloat16()


def scaled(x, scale, threshold, pos, sliding):
    y = clip(x.float() * scale, threshold)
    if not sliding:
        s = 1 + 0.1 * torch.log(((pos + 1).float() / 8192).clamp_min(1.0))
        y = (y.float() * s[:, None, None]).bfloat16()
    return y


def causal(q, k, v, rel, sink, d, sliding):
    key = k.transpose(0, 1).repeat_interleave(3, 0)
    value = v.transpose(0, 1).repeat_interleave(3, 0)
    bias = rel.transpose(0, 1).gather(2, d.clamp(0, 1023)[None].expand(24, -1, -1))
    bias.masked_fill_((d >= 1024) | (d < 0), 0.0)
    scores = (q.transpose(0, 1) @ key.transpose(1, 2)) * (128**-0.5)
    scores += bias
    scores.masked_fill_((d < 0) | (d >= 1024) if sliding else d < 0, -torch.inf)
    probs = (
        torch.cat([scores, sink.T.unsqueeze(-1)], -1)
        .float()
        .softmax(-1)[..., :-1]
        .bfloat16()
    )
    return (probs @ value).transpose(0, 1).contiguous().view(len(q), 3072)


@torch.inference_mode()
def prefill(w, prompt_ids, trace=None, *, features=False):
    taps = []
    L = len(prompt_ids)
    dev = w.device
    kw = dict(device=dev, dtype=torch.bfloat16)
    n = len(w.layout.physical)
    pos = torch.arange(L, device=dev)
    d = pos[:, None] - pos
    kv = [torch.empty((n, 8, L, 128), **kw) for _ in range(2)]
    hist = [torch.zeros((n, c, 3), **kw) for c in (1024, 1024, 2304, 2304)]

    def conv(s, i, x, weight, dynamic=None):
        count = min(3, L)
        hist[i][s, :, -count:].copy_(x[-count:].T)
        if dynamic is None:
            y = F.conv1d(
                x.T[None].float(), weight.unsqueeze(1), padding=3, groups=x.size(1)
            )[0, :, :L].T
            return ((y + x.float()) / math.sqrt(5)).bfloat16()
        weights = weight.T.view(8, 128, 4) + dynamic.float().view(L, 8, 1, 4)
        padded = F.pad(x.T[None].float(), (3, 0))
        seq = padded.unfold(-1, 4, 1).flip(-1).transpose(1, 2).reshape(L, 8, 128, 4)
        return (((seq * weights).sum(-1).reshape(L, 1024) + x.float()) / 3.0).bfloat16()

    def run(s, state, msg=None):
        lw = w.layers[w.layout.physical[s]]
        h, blocks = state
        if features and s in (5, 29, 47):
            taps.append(h)

        def save(key, x):
            if trace is not None:
                trace[s, key] = x

        def mix(z, i, name, scale):
            z = message_gate(z, None if msg is None else msg[i], lw, name)
            return rms(z, scale).bfloat16()

        if lw.is_sliding:
            a = h.float() if not blocks else block_mix(blocks, h, lw.attn_res_q)[0]
            q = mix(a, 0, "q", lw.in_ln_single)
            k = q if msg is None else mix(a, 1, "k", lw.in_ln_single)
            v = q if msg is None else mix(a, 2, "v", lw.in_ln_single)
        else:
            q, k, v = block_mix(blocks, h, lw.attn_res_q)
            q = mix(q, 0, "q", lw.q_in_ln)
            k = mix(k, 1, "k", lw.k_in_ln)
            v = mix(v, 2, "v", lw.v_in_ln)
        save("qin", q)
        query = scaled(
            F.linear(q, lw.q_w).view(L, 24, 128),
            lw.q_norm_scale,
            math.sqrt(512),
            pos,
            lw.is_sliding,
        )
        rel = (
            scaled(
                F.linear(q, lw.rel_lin_w).view(L, 24, 16),
                lw.rel_norm_scale,
                8.0,
                pos,
                lw.is_sliding,
            )
            @ lw.rel_proj
        )
        sink = F.linear(q, lw.sink_w)
        kc = conv(
            s,
            0,
            F.linear(k, lw.k_w),
            lw.k_conv_static,
            None if lw.is_sliding else F.linear(k, lw.k_conv_wp),
        )
        vc = conv(
            s,
            1,
            F.linear(v, lw.v_w),
            lw.v_conv_static,
            None if lw.is_sliding else F.linear(v, lw.v_conv_wp),
        )
        key = clip(kc.view(L, 8, 128), math.sqrt(512))
        value = rms(vc.view(L, 8, 128)).bfloat16()
        save("q", query)
        save("k", key)
        save("v", value)
        kv[0][s].copy_(key.transpose(0, 1))
        kv[1][s].copy_(value.transpose(0, 1))
        a = causal(query, key, value, rel, sink, d, lw.is_sliding)
        save("att", a)
        o = F.linear(
            (a.float() * F.linear(q, lw.o_gate_w).float().sigmoid()).bfloat16(), lw.o_w
        )
        save("o", o)
        x = conv(s, 2, o, lw.post_attn_conv_w).float()
        save("x", x)
        if lw.is_boundary:
            blocks = (*blocks, h)
        else:
            x = x + h.float()
        z = mix(block_mix(blocks, x, lw.mlp_res_q)[0], 3, "m", lw.post_attn_ln)
        save("min", z)
        m = ordered(z, lw)
        save("m", m)
        y = (x + conv(s, 3, m, lw.post_mlp_conv_w).float()).bfloat16()
        save("y", y)
        return y, blocks

    state = (F.embedding(torch.tensor(prompt_ids, device=dev), w.embed_w), ())
    for s in range(6):
        state = run(s, state)
    pre = state
    for depth in range(1, w.layout.passes + 1):
        prev, blocks = state
        state = pre
        for j in range(12):
            msg = None if depth == 1 else block_mix((blocks[2],), prev, w.msg_res_q[j])
            state = run(w.layout.core(depth) + j, state, msg)
    for s in range(18, 24):
        state = run(s, state)
    y = block_mix(state[1], state[0], w.final_res_q)[0]
    last = rms(y, w.final_norm_w).bfloat16()
    logits = F.linear(last[-1:], w.lm_head_w).float()
    return dict(
        taps=torch.cat([*taps, last], dim=-1) if features else None,
        length=L,
        logits=30 * torch.tanh(logits / 30),
        kv=kv,
        conv=hist,
        layout=w.layout,
    )
