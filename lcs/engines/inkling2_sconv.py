"""Causal convolution. The draft slot switches to its own pass-one history."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sample(X, Hist, i, c, k, C: tl.constexpr):
    before = tl.load(Hist + (k + 3) * 6656 + c, k < 0, 0.0)
    current = tl.load(X + k * C + i, k >= 0, 0.0)
    return tl.where(k < 0, before, current).to(tl.float32)


@triton.jit
def _conv(
    X,
    W,
    Dynamic,
    Hist,
    Raw,
    DHist,
    Y,
    C: tl.constexpr,
    Off: tl.constexpr,
    NV: tl.constexpr,
    Spec: tl.constexpr,
    Dyn: tl.constexpr,
    Fork: tl.constexpr,
):
    h = tl.program_id(0)
    i = h * 128 + tl.arange(0, 128)
    c = Off + i
    a = tl.load(Hist + c).to(tl.float32)
    b = tl.load(Hist + 6656 + c).to(tl.float32)
    d = tl.load(Hist + 13312 + c).to(tl.float32)
    if Dyn:
        w0 = tl.load(W + i).to(tl.float32)
        w1 = tl.load(W + C + i).to(tl.float32)
        w2 = tl.load(W + 2 * C + i).to(tl.float32)
        w3 = tl.load(W + 3 * C + i).to(tl.float32)
    else:
        w0 = tl.load(W + 4 * i + 3).to(tl.float32)
        w1 = tl.load(W + 4 * i + 2).to(tl.float32)
        w2 = tl.load(W + 4 * i + 1).to(tl.float32)
        w3 = tl.load(W + 4 * i).to(tl.float32)
    for q in tl.static_range(NV + Spec):
        x = tl.load(X + q * C + i).to(tl.float32)
        if q == NV:
            if Fork:
                # A one-row sibling needs no persistent speculative history.
                # Read the last three raw inputs on its own verified prefix.
                base = tl.load(DHist)
                a = _sample(X, Hist, i, c, base - 3, C)
                b = _sample(X, Hist, i, c, base - 2, C)
                d = _sample(X, Hist, i, c, base - 1, C)
            else:
                a = tl.load(DHist + c).to(tl.float32)
                b = tl.load(DHist + 6656 + c).to(tl.float32)
                d = tl.load(DHist + 13312 + c).to(tl.float32)
                tl.store(DHist + c, b)
                tl.store(DHist + 6656 + c, d)
                tl.store(DHist + 13312 + c, x)
        else:
            tl.store(Raw + q * 6656 + c, x)
        if Dyn:
            dp = Dynamic + q * 32 + h * 4
            z = (w0 + tl.load(dp).to(tl.float32)) * x + (
                w1 + tl.load(dp + 1).to(tl.float32)
            ) * d
            z += (w2 + tl.load(dp + 2).to(tl.float32)) * b + (
                w3 + tl.load(dp + 3).to(tl.float32)
            ) * a
            y = (z + x) / 3.0
        else:
            y = (w3 * a + w2 * b + w1 * d + w0 * x + x) * 0.4472135954999579
        tl.store(Y + q * C + i, y)
        a = b
        b = d
        d = x


def conv(x, weight, off, nv, hist, raw, dhist, dynamic=None):
    y = torch.empty_like(x)
    c = x.size(-1)
    _conv[(c // 128,)](
        x,
        weight,
        dynamic if dynamic is not None else x,
        hist,
        raw,
        dhist if dhist is not None else hist,
        y,
        c,
        off,
        nv,
        len(x) - nv,
        dynamic is not None,
        dhist is not None and dhist.ndim == 1,
        num_warps=1,
    )
    return y
