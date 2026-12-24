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


@triton.jit
def _swiglu(GU, G, U, Out):
    j = tl.program_id(0)
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    mask = i < 1152
    g = tl.load(GU + j * 2304 + i, mask, 0.0).to(tl.uint16, bitcast=True).to(tl.int32)
    u = (
        tl.load(GU + j * 2304 + 1152 + i, mask, 0.0)
        .to(tl.uint16, bitcast=True)
        .to(tl.int32)
    )
    tl.store(Out + j * 1152 + i, tl.load(G + g) * tl.load(U + u), mask)


@triton.jit
def _weighted(Z, P, Valid, Y):
    row = tl.program_id(0)
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    acc = tl.zeros((256,), dtype=tl.float32)
    if tl.load(Valid + row):
        for k in tl.static_range(8):
            val = tl.load(Z + (row * 8 + k) * 2304 + i).to(tl.float32)
            acc += val * tl.load(P + row * 8 + k)
    tl.store(Y + row * 2304 + i, acc)


def indexed(x, layer, valid, trace, direct=True, ops=None):
    # Preserve the expert index order used by eager index_add_.
    p = torch.cat([F.linear(row[None].float(), layer.router_w) for row in x]).sigmoid()
    ids = (p + layer.router_bias).topk(8, sorted=False).indices
    if ops is not None and ops.route_ok:
        ids, wt = ops.route(p, ids, valid)
    else:
        wt = p.gather(1, ids)
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * 8
        ids, perm = ids.sort(1)
        ids = ids.masked_fill(~valid[:, None], 128).int()
        wt = wt.gather(1, perm)
    if trace is not None:
        trace.copy_(ids)
    if getattr(layer, "packed", False):
        gu = project(x, layer.gate_up_w, ids, True, True)
        act = x.new_empty((ids.numel(), 1152))
        _swiglu[(ids.numel(), 5)](gu, *layer.table, act)
        z = project(act, layer.down_w, ids, False, True)
        out = torch.empty_like(x)
        _weighted[(len(x), 9)](z, wt, valid, out, enable_fp_fusion=False)
        return out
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
