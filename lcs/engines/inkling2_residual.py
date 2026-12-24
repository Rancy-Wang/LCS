"""FP32 AttnRes and message gates shared by full-prompt and single-row paths."""

import torch
import torch.nn.functional as F


def rms(x, weight=None):
    x = x.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    return y if weight is None else weight * y


def block_mix(blocks, h, q):
    # The query projection is on the left in HF eager. Keep the block axis
    # explicit: using GEMV instead of BMM changes rounding at router boundaries.
    states = rms(torch.stack((*blocks, h), dim=1))
    query = q.view(-1, 2304).expand(len(h), -1, -1)
    scores = (query @ states.transpose(1, 2)) * (2304**-0.5)
    return (scores.softmax(-1) @ states).unbind(1)


def message_gate(x, m, layer, name, linear=F.linear):
    if m is None:
        return x
    nv = len(m)
    v = x[:nv]
    inputs = torch.cat([rms(v), rms(m)], dim=-1).bfloat16()
    z = linear(inputs, getattr(layer, name + "_mg_down")).float()
    f = linear(z, getattr(layer, name + "_mg_fg")).tanh()
    g = linear(z, getattr(layer, name + "_mg_mg")).tanh()
    result = (1 - f) * v + g * m
    return torch.cat([result, x[nv:]], 0) if nv < len(x) else result
