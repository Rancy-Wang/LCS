"""Inkling-2-Mini DFlash2. One request, eight noncausal draft positions.

The draft context is projected only from committed target partials. Temporary
block keys are never appended, even when all proposals match the verifier.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import load_file
from triton.language.extra.cuda.libdevice import tanh

from .inkling2_online import _join


@triton.jit
def _addnorm(X, R, W, Y, O, Add: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 4096)
    i = row * 2304 + j
    m = j < 2304
    x = tl.load(X + i, m, 0.0).to(tl.float32)
    if Add:
        x += tl.load(R + i, m, 0.0).to(tl.float32)
        tl.store(O + i, x, m)
    scale = tl.rsqrt(tl.sum(x * x, 0) / 2304.0 + 1.0e-6)
    tl.store(Y + i, x * scale * tl.load(W + j, m, 0.0).to(tl.float32), m)


def addnorm(x, w, r=None):
    y = torch.empty_like(x)
    out = x if r is None else torch.empty_like(x)
    _addnorm[(len(x),)](x, r if r is not None else x, w, y, out, r is not None)
    return y, out


@triton.jit
def _conv(X, Delta, Base, Y, Side: tl.constexpr):
    t = tl.program_id(0)
    j = tl.program_id(1) * 256 + tl.arange(0, 256)
    a = t * 2304 + j
    x = tl.load(X + a).to(tl.float32)
    prev = tl.load(X + a - 2304, t > 0, 0.0).to(tl.float32)
    di = t * 576 + Side * 288 + j // 16
    bi = Side * 4608 + j
    w0 = tl.load(Base + bi).to(tl.float32) + tl.load(Delta + di).to(tl.float32)
    w1 = tl.load(Base + bi + 2304).to(tl.float32) + tl.load(Delta + di + 144).to(
        tl.float32
    )
    tl.store(Y + a, x * w0 + prev * w1)


def conv(x, coef, base, side):
    y = torch.empty_like(x)
    _conv[(len(x), 9)](x, coef, base, y, side, num_warps=1)
    return y


@triton.jit
def _swiglu(X, Y):
    r = tl.program_id(0)
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    g = tl.load(X + r * 13824 + i).to(tl.float32)
    u = tl.load(X + r * 13824 + i + 6912).to(tl.float32)
    tl.store(Y + r * 6912 + i, g * tl.sigmoid(g) * u)


@triton.jit
def _rope(X, W, C, S, Y, t, pos, src, dst):
    i = tl.arange(0, 64)
    a = tl.load(X + src + i).to(tl.float32)
    b = tl.load(X + src + i + 64).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + b * b, 0) * (1.0 / 128) + 1.0e-6)
    a = (a * inv * tl.load(W + i).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    b = (b * inv * tl.load(W + i + 64).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    c = tl.load(C + pos * 64 + i)
    s = tl.load(S + pos * 64 + i)
    tl.store(Y + dst + i, a * c - b * s)
    tl.store(Y + dst + i + 64, b * c + a * s)


@triton.jit
def _context(X, W, C, S, Cache, L, N, Cap: tl.constexpr):
    t = tl.program_id(0)
    i = tl.program_id(1)
    if t < tl.load(N):
        pos = tl.load(L) + t
        src = t * 10240 + (i // 8) * 2048 + (i % 8) * 128
        dst = ((i // 8) * 2 * Cap + pos) * 1024 + (i % 8) * 128
        _rope(X, W + (i // 8) * 128, C, S, Cache, t, pos, src, dst)
        d = tl.arange(0, 128)
        tl.store(Cache + dst + Cap * 1024 + d, tl.load(X + src + 1024 + d))


@triton.jit
def _qkv(X, WQ, WK, C, S, L, Q, K, V):
    t = tl.program_id(0)
    i = tl.program_id(1)
    pos = tl.load(L) + t
    src = t * 6144 + i * 128
    if i < 32:
        _rope(X, WQ, C, S, Q, t, pos, src, t * 4096 + i * 128)
    else:
        dst = t * 1024 + (i - 32) * 128
        _rope(X, WK, C, S, K, t, pos, src, dst)
        d = tl.arange(0, 128)
        tl.store(V + dst + d, tl.load(X + src + 1024 + d))


@triton.jit
def _attention(Q, K, V, CK, CV, L, O, M, D, NS: tl.constexpr, B: tl.constexpr):
    h = tl.program_id(0)
    part = tl.program_id(1)
    t = tl.program_id(2)
    j = tl.arange(0, 16)
    r = t * 4 + j // 4
    qix = r * 32 + h * 4 + j % 4
    d = tl.arange(0, 128)
    q = tl.load(Q + qix[:, None] * 128 + d[None, :])
    length = tl.load(L)
    start = tl.maximum(length - 2047, 0)
    m = tl.full((16,), -float("inf"), tl.float32)
    l = tl.full((16,), 0.0, tl.float32)
    acc = tl.zeros((16, 128), tl.float32)
    for a in range(start + part * B, length + 8, B * NS):
        n = a + tl.arange(0, B)
        off = n[:, None] * 1024 + h * 128 + d[None, :]
        cur = off - length * 1024
        prefix = n < length
        valid = n < length + 8
        here = (~prefix) & valid
        k = tl.where(
            prefix[:, None],
            tl.load(CK + off, prefix[:, None], 0.0),
            tl.load(K + cur, here[:, None], 0.0),
        )
        v = tl.where(
            prefix[:, None],
            tl.load(CV + off, prefix[:, None], 0.0),
            tl.load(V + cur, here[:, None], 0.0),
        )
        ok = valid[None, :] & (length + r[:, None] - n[None, :] < 2048)
        scores = tl.where(
            ok, tl.dot(q, tl.trans(k)) * 0.08838834764831845, -float("inf")
        )
        nm = tl.maximum(m, tl.max(scores, 1))
        safe = tl.where(nm == -float("inf"), 0.0, nm)
        alpha = tl.exp(m - safe)
        p = tl.exp(scores - safe[:, None])
        l = l * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = nm
    ix = qix * NS + part
    tl.store(M + ix, m)
    tl.store(D + ix, l)
    tl.store(O + ix[:, None] * 128 + d[None, :], acc)


@triton.jit
def _walk(
    Tokens, Known, Ids, Unary, Hp, Prev, Next, Output, Alternative, W: tl.constexpr
):
    # Conditional transition, following the actual predecessor (which can
    # be outside the shortlist if it came from a recovered LCS branch).
    k = tl.arange(0, 16)
    d = tl.arange(0, 256)
    last = tl.load(Tokens)
    known = tl.load(Known)
    tl.store(Output, last)
    survival = 0.0
    best = -float("inf")
    root = last
    base = known
    for j in range(7):
        ids = tl.load(Ids + j * 16 + k)
        hp = tl.load(Hp + j * 256 + d)
        a = (tl.load(Prev + last * 256 + d).to(tl.float32) * hp.to(tl.float32)).to(
            tl.bfloat16
        )
        b = tl.load(Next + ids[:, None] * 256 + d[None, :])
        edge = tl.sum(a[None, :].to(tl.float32) * b.to(tl.float32), 1).to(tl.bfloat16)
        scores = tl.load(Unary + j * 16 + k).to(tl.float32) + edge.to(tl.float32)
        scores = tanh(scores / 30.0) * 30.0
        win = tl.argmax(scores, 0)
        last = tl.where(
            j + 1 < known, tl.load(Tokens + j + 1), tl.load(Ids + j * 16 + win)
        )
        tl.store(Output + j + 1, last)
        if W > 0:
            # Rank first-error alternatives by the probability of reaching
            # this edge and taking the best *different* successor.
            high = tl.max(scores, 0)
            logz = high + tl.log(tl.sum(tl.exp(scores - high), 0))
            other = tl.where(ids != last, scores, -float("inf"))
            score = survival + tl.max(other, 0) - logz
            take = (j + 1 < W) & (score > best)
            base = tl.where(take, (j + 1).to(tl.int64), base)
            root = tl.where(take, tl.load(Ids + j * 16 + tl.argmax(other, 0)), root)
            best = tl.where(take, score, best)
            survival += high - logz
    if W > 0:
        tl.store(Alternative, base)
        tl.store(Alternative + 1, root)


class Drafter:
    """Shared immutable projections. Each engine owns an independent KV bank."""

    def __init__(self, path, w, cap):
        root = Path(path)
        c = json.loads((root / "config.json").read_text())
        cfg = c["dflash_config"]
        assert (
            c["architectures"] == ["DFlash2DraftModel"] and c["num_hidden_layers"] == 5
        )
        assert (
            cfg["target_layer_ids"] == [5, 23, 41, 48] and cfg["selector_top_k"] == 16
        )
        assert (
            cfg["block_size"] == 8
            and cfg["mask_token_id"] == 200056
            and c["sliding_window"] == 2048
        )
        assert c["rope_parameters"]["rope_theta"] == 10000 and not c["is_causal"]
        self.cap = cap
        self.w = w
        self.sd = sd = load_file(str(root / "model.safetensors"), device=str(w.device))
        self.qkv = []
        self.gu = []
        kv = []
        kn = []
        for i in range(5):
            p = f"layers.{i}."
            q, k, v = [sd.pop(p + "self_attn." + j + "_proj.weight") for j in "qkv"]
            kv.extend([k, v])
            kn.append(sd[p + "self_attn.k_norm.weight"])
            self.qkv.append(torch.cat([q, k, v]))
            self.gu.append(
                torch.cat(
                    [sd.pop(p + "mlp." + j + "_proj.weight") for j in ("gate", "up")]
                )
            )
        self.ctxkv = torch.cat(kv)
        self.kn = torch.stack(kn)
        freq = 10000.0 ** (
            -torch.arange(0, 128, 2, dtype=torch.float32, device=w.device) / 128.0
        )
        a = torch.arange(cap + 8, device=w.device)[:, None] * freq
        self.cos, self.sin = a.cos(), a.sin()
        self.offset = torch.arange(8, device=w.device)
        self.zero = self.offset[:1]

    def bank(self):
        return self.ctxkv.new_empty((5, 2, self.cap, 8, 128))

    def append(self, cache, taps, start, count):
        y, _ = addnorm(
            F.linear(taps, self.sd["fc.weight"]), self.sd["hidden_norm.weight"]
        )
        kv = F.linear(y, self.ctxkv)
        _context[(len(y), 40)](
            kv, self.kn, self.cos, self.sin, cache, start, count, self.cap, num_warps=1
        )

    def attention(self, x, i, sa, cache, length, ns=8):
        q = x.new_empty((8, 32, 128))
        k = x.new_empty((8, 8, 128))
        v = torch.empty_like(k)
        _qkv[(8, 40)](
            x,
            self.sd[sa + "q_norm.weight"],
            self.sd[sa + "k_norm.weight"],
            self.cos,
            self.sin,
            length,
            q,
            k,
            v,
            num_warps=1,
        )
        o = x.new_empty((256, ns, 128), dtype=torch.float32)
        m = o.new_empty((256, ns))
        den = torch.empty_like(m)
        y = x.new_empty((8, 4096))
        _attention[(8, ns, 2)](
            q, k, v, cache[i, 0], cache[i, 1], length, o, m, den, ns, 64, num_stages=1
        )
        _join[(256,)](o, m, den, y, ns, num_warps=2)
        return y

    def block(self, tokens, cache, length, mark):
        sd = self.sd
        h = F.embedding(tokens, self.w.embed_w)
        r = None
        for i in range(5):
            p = f"layers.{i}."
            sa = p + "self_attn."
            ac, mc = p + "attention_conv.", p + "mlp_conv."
            mark("attention")
            h, r = addnorm(h, sd[p + "input_layernorm.weight"], r)
            co = F.linear(h, sd[ac + "kernel_projection.weight"])
            h = conv(h, co, sd[ac + "base_kernel"], 0)
            a = self.attention(F.linear(h, self.qkv[i]), i, sa, cache, length)
            h = conv(
                F.linear(a, sd[sa + "o_proj.weight"]), co, sd[ac + "base_kernel"], 1
            )
            mark("mlp")
            h, r = addnorm(h, sd[p + "post_attention_layernorm.weight"], r)
            co = F.linear(h, sd[mc + "kernel_projection.weight"])
            h = conv(h, co, sd[mc + "base_kernel"], 0)
            gu = F.linear(h, self.gu[i])
            y = h.new_empty((8, 6912))
            _swiglu[(8, 27)](gu, y, num_warps=1)
            h = conv(
                F.linear(y, sd[p + "mlp.down_proj.weight"]),
                co,
                sd[mc + "base_kernel"],
                1,
            )
        return addnorm(h, sd["norm.weight"], r)[0]

    def draft(self, tokens, known, cache, length, mark, alternative=None):
        sd = self.sd
        mask = F.pad(tokens, (0, 8 - len(tokens)), value=200056)
        seed = torch.where(self.offset < known, mask, 200056)
        h = self.block(seed, cache, length, mark)
        mark("unary")
        pred = h[1:]
        logits = F.linear(pred, self.w.lm_head_w[:200058])
        mark("selector")
        unary, ids = torch.topk(logits, 16, dim=-1)
        hp = F.linear(pred, sd["candidate_selector.hidden_projection.weight"])
        out = torch.empty_like(seed)
        _walk[(1,)](
            seed,
            known,
            ids,
            unary,
            hp,
            sd["candidate_selector.predecessor_codebook"],
            sd["candidate_selector.successor_codebook"],
            out,
            alternative if alternative is not None else out,
            len(tokens) if alternative is not None else 0,
        )
        return out
