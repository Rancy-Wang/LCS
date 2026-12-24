"""Absolute-position split GQA with separate committed, verifier and branch stores."""

import torch
import triton
import triton.language as tl


@triton.jit
def _source(
    Cache, V, D, Length, Base, N, head, d, local: tl.constexpr, spec: tl.constexpr
):
    # Each program sees either a verifier prefix or a single draft path.
    length = tl.load(Length)
    where = N % 1024 if local else N
    old = (N >= 0) & (N < length)
    past = tl.load(
        Cache + where[:, None] * 1024 + head * 128 + d[None, :], old[:, None], 0.0
    )
    if spec:
        b = tl.load(Base)
        verified = (N >= length) & (N < length + b)
        draft = N >= length + b
        z = tl.load(
            D + (N[:, None] - length - b) * 1024 + head * 128 + d[None, :],
            draft[:, None],
            0.0,
        )
    else:
        verified = N >= length
        z = tl.full((N.shape[0], 128), 0.0, tl.bfloat16)
    y = tl.load(
        V + (N[:, None] - length) * 1024 + head * 128 + d[None, :],
        verified[:, None],
        0.0,
    )
    return tl.where(old[:, None], past, tl.where(verified[:, None], y, z))


@triton.jit
def _attention(
    Q,
    KC,
    VC,
    KV,
    VV,
    KD,
    VD,
    Pos,
    L,
    Base,
    Rel,
    Sink,
    Out,
    T: tl.constexpr,
    Size: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    Local: tl.constexpr,
    Spec: tl.constexpr,
    Gap: tl.constexpr,
    PV: tl.constexpr,
):
    head, tile = tl.program_id(0), tl.program_id(1)
    z = tl.arange(0, M)
    row = z // 3
    h = head * 3 + z % 3
    d = tl.arange(0, 128)
    p = tl.load(Pos + row, mask=row < T, other=-1)
    first = tl.load(Pos)
    last = tl.load(Pos + T - 1)
    lo = tl.maximum(0, first - 1023) if Local else 0
    start = lo // B * B + tile * B
    n = start + tl.arange(0, B)
    # The absolute tile index is independent of the other queries and of L.
    if start <= last:
        keys = tl.where(n <= last, n, -1)
        if Gap:
            missing = (n >= tl.load(L)) & (n < tl.load(L) + tl.load(Base))
            keys = tl.where(missing, -1, keys)
        if not PV:
            k = _source(KC, KV, KD, L, Base, keys, head, d, Local, Spec)
            q = tl.load(
                Q + (row[:, None] * 24 + h[:, None]) * 128 + d[None, :],
                row[:, None] < T,
                0.0,
            )
            dot = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
            dist = p[:, None] - n[None, :]
            valid = (row[:, None] < T) & (dist >= 0)
            if Gap:
                valid = valid & (~missing[None, :])
            bias = tl.load(
                Rel + (row[:, None] * 24 + h[:, None]) * 1024 + dist,
                valid & (dist < 1024),
                0.0,
            )
            logits = (dot * 0.08838834764831845).to(tl.bfloat16).to(
                tl.float32
            ) + bias.to(tl.float32)
            if Local:
                valid = valid & (dist < 1024)
            score = tl.where(valid, logits, -float("inf"))
            tl.store(
                Out + (row[:, None] * 24 + h[:, None]) * Size + n[None, :] % Size,
                score,
                row[:, None] < T,
            )
        else:
            v = _source(VC, VV, VD, L, Base, keys, head, d, Local, Spec)
            prob = tl.load(
                Sink + (row[:, None] * 24 + h[:, None]) * Size + n[None, :] % Size,
                (row[:, None] < T) & (n[None, :] <= p[:, None]),
                0.0,
            )
            out = tl.dot(prob, v)
            # A fixed slot for each absolute tile, including at window wraps.
            off = (row * 24 + h) * (Size // B) + ((start // B) % (Size // B))
            tl.store(Out + off[:, None] * 128 + d[None, :], out, row[:, None] < T)


@triton.jit
def _softmax(X, Sink, P, Pos, Size: tl.constexpr, Local: tl.constexpr):
    i = tl.program_id(0)
    n = tl.arange(0, Size)
    p = tl.load(Pos + i // 24)
    valid = n <= p
    if Local:
        valid = valid & ((((p - n) % Size + Size) % Size) < 1024)
    s = tl.load(X + i * Size + n, valid, -float("inf")).to(tl.float32)
    sink = tl.load(Sink + i).to(tl.float32)
    m = tl.maximum(tl.max(s, 0), sink)
    e = tl.exp(s - m)
    total = tl.sum(e, 0) + tl.exp(sink - m)
    tl.store(P + i * Size + n, e / total)


def attention(q, rel, sink, cache, ver, pos, length, local, branch=None):
    """ver and branch KV are [2,width,8,128]. No speculative ring writes."""
    t = len(q)
    base, draft = (length, ver) if branch is None else branch
    gap = ver is None
    if gap:
        ver = draft
    size = 2048 if local else cache.size(1)
    assert size & (size - 1) == 0
    scores = torch.empty((t, 24, size), device=q.device, dtype=q.dtype)
    probs = torch.empty_like(scores)
    partial = torch.zeros(
        (t, 24, size // 64, 128), device=q.device, dtype=torch.float32
    )
    grid = (8, 18 if local else size // 64)
    args = (
        q,
        cache[0],
        cache[1],
        ver[0],
        ver[1],
        draft[0],
        draft[1],
        pos,
        length,
        base,
        rel,
    )
    cfg = (t, size, 16 if 3 * t <= 16 else 32, 64, local, branch is not None, gap)
    _attention[grid](*args, sink, scores, *cfg, False, num_warps=4)
    _softmax[(t * 24,)](scores, sink, probs, pos, size, local, num_warps=4)
    _attention[grid](*args, probs, partial, *cfg, True, num_warps=4)
    return partial.sum(-2).bfloat16().view(t, 3072)
