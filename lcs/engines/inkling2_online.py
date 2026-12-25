"""Graph-safe online GQA. All rows use absolute-position tiles, including at wraps."""

import torch
import triton
import triton.language as tl

from .inkling2_attention import _source


@triton.jit
def _partial(
    Q,
    R,
    Sink,
    KC,
    VC,
    KT,
    VT,
    KD,
    VD,
    L,
    Pos,
    Base,
    Width,
    O,
    Max,
    Den,
    T: tl.constexpr,
    Local: tl.constexpr,
    Spec: tl.constexpr,
    Gap: tl.constexpr,
    NS: tl.constexpr,
    B: tl.constexpr,
):
    h, s = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, 128)
    i = tl.arange(0, 16)
    row = tl.program_id(2) * 5 + i // 3
    active = (row < T) & (i < 15)
    head = h * 3 + i % 3
    p = tl.load(Pos + row, active, 0)
    length = tl.load(L)
    if Spec:
        end = tl.load(Pos) + 1
        width = 1
    else:
        width = tl.minimum(tl.load(Width), T)
        end = length + width
    first = tl.load(Pos)
    lo = tl.maximum(first - 1023, 0) if Local else 0
    q = tl.load(
        Q + (24 * row[:, None] + head[:, None]) * 128 + d[None, :],
        active[:, None],
        0.0,
    )
    sink = tl.load(Sink + row * 24 + head, active, 0.0).to(tl.float32)
    # A single sink term, denominator only, in partition zero.
    m = tl.where(s == 0, sink, -float("inf"))
    l = tl.full((16,), 0.0, tl.float32) + (s == 0).to(tl.float32)
    acc = tl.zeros((16, 128), tl.float32)
    start = lo // (NS * B) * (NS * B) + s * B
    for a in range(start, end, NS * B):
        n = a + tl.arange(0, B)
        ok = (n >= lo) & (n < end)
        if Gap:
            ok = ok & ((n < length) | (n >= length + tl.load(Base)))
        keys = tl.where(ok, n, -1)
        k = _source(KC, KT, KD, L, Base, keys, h, d, Local, Spec)
        v = _source(VC, VT, VD, L, Base, keys, h, d, Local, Spec)
        dist = p[:, None] - n[None, :]
        mask = active[:, None] & (row[:, None] < width) & ok[None, :] & (dist >= 0)
        if Local:
            mask = mask & (dist < 1024)
        bias = tl.load(
            R + (row[:, None] * 24 + head[:, None]) * 1024 + dist,
            mask & (dist < 1024),
            0.0,
        )
        dots = tl.dot(q, tl.trans(k)).to(tl.bfloat16)
        scores = (dots.to(tl.float32) * 0.08838834764831845).to(tl.bfloat16)
        scores = (
            (scores.to(tl.float32) + bias.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        )
        scores = tl.where(mask, scores, -float("inf"))
        nm = tl.maximum(m, tl.max(scores, 1))
        safe = tl.where(nm == -float("inf"), 0.0, nm)
        alpha = tl.exp(m - safe)
        prob = tl.exp(scores - safe[:, None])
        l = l * alpha + tl.sum(prob, 1)
        acc = acc * alpha[:, None] + tl.dot(prob.to(tl.bfloat16), v)
        m = nm
    off = (row * 24 + head) * NS + s
    tl.store(Max + off, m, active)
    tl.store(Den + off, l, active)
    tl.store(O + off[:, None] * 128 + d[None, :], acc, active[:, None])


@triton.jit
def _join(O, Max, Den, Y, NS: tl.constexpr):
    row = tl.program_id(0)
    s = tl.arange(0, NS)
    d = tl.arange(0, 128)
    ix = row * NS + s
    m = tl.load(Max + ix)
    l = tl.load(Den + ix)
    w = tl.exp(m - tl.max(m, 0))
    x = tl.load(O + ix[:, None] * 128 + d[None, :])
    y = tl.sum(x * w[:, None], 0) / tl.sum(l * w, 0)
    tl.store(Y + row * 128 + d, y)


def online(q, rel, sink, cache, ver, pos, length, width, local, branch=None, ns=8):
    # Verifier and draft are dispatched separately. A branch may point to a
    # different committed KV pass. TailOnly intentionally omits shadow holes.
    t = len(q)
    assert (
        1 <= t <= 8
        and q.is_contiguous()
        and rel.is_contiguous()
        and sink.is_contiguous()
    )
    assert pos.numel() == t and (branch is None or t == 1)
    base, draft = (length, ver) if branch is None else branch
    gap = ver is None
    if gap:
        ver = draft
    o = torch.empty((t * 24, ns, 128), device=q.device, dtype=torch.float32)
    m = o.new_empty((t * 24, ns))
    l = torch.empty_like(m)
    y = q.new_empty((t, 3072))
    _partial[(8, ns, (t + 4) // 5)](
        q,
        rel,
        sink,
        cache[0],
        cache[1],
        ver[0],
        ver[1],
        draft[0],
        draft[1],
        length,
        pos,
        base,
        width,
        o,
        m,
        l,
        t,
        local,
        branch is not None,
        gap,
        ns,
        64,
        num_warps=4,
        num_stages=1,
    )
    _join[(t * 24,)](o, m, l, y, ns, num_warps=2)
    return y
