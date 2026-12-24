"""SM80 small-M BF16 GEMV with a fixed 16-lane FP32 reduction for Inkling experts."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _combine(acc, B: tl.constexpr, D: tl.constexpr):
    u, v = tl.split(tl.permute(tl.reshape(acc, (B, 2, D)), (0, 2, 1)))
    return u + v


@triton.jit
def _project(
    X,
    A,
    Ids,
    Y,
    K: tl.constexpr,
    Gate: tl.constexpr,
    B: tl.constexpr,
    Packed: tl.constexpr,
):
    j = tl.program_id(1)
    expert = tl.load(Ids + j)
    if expert >= 128:
        return
    row = tl.program_id(0) * B + tl.arange(0, B)
    t = j // 8 if Gate else j
    d = tl.arange(0, 16)
    acc = tl.zeros((B, 16), dtype=tl.float32)
    w = A + expert * 2304 * K
    for start in tl.range(0, K, 16, loop_unroll_factor=4):
        if Packed:
            ind = (
                tl.program_id(0) * B * K
                + start * B
                + (row % B)[:, None] * 16
                + d[None, :]
            )
        else:
            ind = row[:, None] * K + start + d[None, :]
        a = tl.load(w + ind).to(tl.float32)
        x = tl.load(X + t * K + start + d).to(tl.float32)
        acc += a * x[None, :]
    halves = _combine(acc, B, 8)
    quarters = _combine(halves, B, 4)
    pairs = _combine(quarters, B, 2)
    lo, hi = tl.split(pairs)
    tl.store(Y + j * 2304 + row, lo + hi)


def project(x, w, ids, first, packed=False):
    B = 64
    out = torch.empty((ids.numel(), 2304), device=x.device, dtype=x.dtype)
    _project[(2304 // B, ids.numel())](
        x, w, ids, out, w.size(2), first, B, packed, num_warps=4, num_stages=3
    )
    return out


def indexed(x, layer, valid, trace, direct=True):
    # Preserve the expert index order used by eager index_add_.
    p = torch.cat([F.linear(row[None].float(), layer.router_w) for row in x]).sigmoid()
    ids = (p + layer.router_bias).topk(8, sorted=False).indices
    wt = p.gather(1, ids)
    wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * 8
    ids, perm = ids.sort(1)
    ids = ids.masked_fill(~valid[:, None], 128).int()
    if trace is not None:
        trace.copy_(ids)
    wt = wt.gather(1, perm)
    gu = project(x, layer.gate_up_w, ids, True)
    g, u = gu.float().chunk(2, dim=-1)
    act = (
        torch.tanh(g / 4.0) * 4.0 * g.sigmoid() * (torch.tanh(u / 25.0) * 25.0)
    ).bfloat16()
    z = project(act, layer.down_w, ids, False)
    terms = z.view(len(x), 8, 2304) * wt[:, :, None]
    out = terms[:, 0]
    for j in range(1, 8):
        out = out + terms[:, j]
    return out.masked_fill(~valid[:, None], 0).bfloat16()
