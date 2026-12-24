"""Native single-row arithmetic for diagnosing precision of deployment kernels.

No HF modules, no dependence on a teacher's logits or cache. Fixed-size mode
is capturable. Exact-length mode bounds the discrepancy from padding.
"""

import math

import torch
import torch.nn.functional as F


def gemv(x, mat):
    assert len(x) == 1
    return F.linear(x, mat)


def native_moe(x, layer, valid, trace, direct):
    p = F.linear(x.float(), layer.router_w).sigmoid()
    idx = (p + layer.router_bias).topk(8, sorted=False).indices
    weights = p.gather(1, idx)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 8.0
    idx, sort = idx.sort(1)
    if trace is not None:
        trace.copy_(idx)
    weights = weights.gather(1, sort)

    def project(inputs, mat):
        # Validation control only. Stage the eight selected matrices and
        # preserve native single-row GEMV. Never use this as the speed baseline.
        rows = mat.index_select(0, idx[0])
        return torch.cat([F.linear(a[None], b) for a, b in zip(inputs, rows)])

    gu = project(x.expand(8, -1), layer.gate_up_w)
    g, u = gu.float().chunk(2, dim=-1)
    act = (
        torch.tanh(g / 4.0) * 4.0 * g.sigmoid() * (torch.tanh(u / 25.0) * 25.0)
    ).bfloat16()
    z = project(act, layer.down_w) * weights[0, :, None]
    acc = z[0]
    for j in range(1, 8):
        acc = acc + z[j]
    return acc[None].bfloat16()


def native_conv(x, w, off, nv, hist, raw, spec, dynamic=None):
    assert nv == 1 and spec is None
    sl = slice(off, off + x.size(1))
    raw[:1, sl].copy_(x)
    seq = torch.cat([hist[:, sl], x], 0).float().T
    if dynamic is None:
        y = F.conv1d(seq[None], w[:, None], groups=x.size(1))[0].T
        return ((y + x.float()) / math.sqrt(5.0)).bfloat16()
    wt = w.T.view(8, 128, 4) + dynamic.float().view(8, 1, 4)
    y = (seq.flip(-1).reshape(8, 128, 4) * wt).sum(-1).reshape_as(x)
    return ((y + x.float()) / 3.0).bfloat16()


def native_attention(q, rel, sink, cache, ver, pos, length, local, exact=None):
    size = cache.size(1)
    width = size if exact is None else min(exact + 1, size)
    # Read ring in chronological order, with all padding strictly on the right.
    n = torch.arange(width, device=q.device) + (length - size + 1).clamp_min(0)
    k, v = torch.where(
        (n == length)[None, :, None, None], ver[:, :1], cache.index_select(1, n % size)
    )
    k = k.transpose(0, 1).repeat_interleave(3, 0)
    v = v.transpose(0, 1).repeat_interleave(3, 0)
    dist = length - n
    bias = rel[0].index_select(1, dist.clamp(0, 1023))
    bias.masked_fill_(dist >= 1024, 0)
    score = (q.transpose(0, 1) @ k.transpose(1, 2)) * (128**-0.5)
    score += bias[:, None]
    score.masked_fill_(n > length, -torch.inf)
    row = torch.cat([score, sink.T.unsqueeze(-1)], -1)
    p = row.float().softmax(-1)[..., :-1].bfloat16()
    return (p @ v).reshape(1, 3072)


def verifier_conv(x, w, off, nv, hist, raw, spec, dynamic=None):
    """Four samples for each V; the extra S sees only its own pass-one history."""
    if dynamic is not None and len(x) > 1:
        # Keep the true single-row lag strides for V and S. A transposed
        # window and a concatenated window can reduce lag products differently.
        ys = []
        sl = slice(off, off + x.size(1))
        seq = torch.cat((hist[:, sl], x[:nv]))
        raw[:nv, sl].copy_(x[:nv])
        for i in range(nv):
            wts = w.T.view(8, 128, 4) + dynamic[i].float().view(1, 8, 1, 4)
            z = seq[i : i + 4].T[None].float().flip(-1).reshape(1, 8, 128, 4)
            ys.append((z * wts).sum(-1).reshape(1, -1))
        if spec is not None:
            sample = torch.cat([spec[:, sl], x[nv:]])
            spec[:, sl].copy_(sample[1:])
            wts = w.T.view(8, 128, 4) + dynamic[nv].float().view(1, 8, 1, 4)
            ys.append(
                (sample.T[None].float().flip(-1).reshape(1, 8, 128, 4) * wts)
                .sum(-1)
                .reshape(1, -1)
            )
        return ((torch.cat(ys) + x.float()) / 3.0).bfloat16()
    sl = slice(off, off + x.size(1))
    if nv:
        raw[:nv, sl].copy_(x[:nv])
    seq = torch.cat((hist[:, sl], x[:nv]), dim=0)
    windows = seq.unfold(0, 4, 1) if nv else None
    if spec is not None:
        sample = torch.cat([spec[:, sl], x[nv:]], 0)
        spec[:, sl].copy_(sample[1:])
        windows = (
            sample.T[None] if windows is None else torch.cat([windows, sample.T[None]])
        )
    if dynamic is None:
        # Match the single cached update with a four-sample convolution state.
        # The oldest value is outside the receptive field of the final output.
        buf = F.pad(windows.float(), (1, 0)).contiguous()
        y = F.conv1d(buf, w[:, None], groups=x.size(1))[:, :, -1]
        return ((y + x.float()) / math.sqrt(5.0)).bfloat16()
    wt = w.T.view(8, 128, 4) + dynamic.float().view(len(x), 8, 1, 4)
    z = windows.float().flip(-1).reshape(len(x), 8, 128, 4)
    y = (z * wt).sum(-1).reshape_as(x)
    return ((y + x.float()) / 3.0).bfloat16()
