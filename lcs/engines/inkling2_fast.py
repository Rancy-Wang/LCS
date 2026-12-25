"""Whole-step SM80 Inkling engines. The old Engine stays available as a control."""

import ctypes
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from .inkling2_engine import Engine
from .inkling2_fused import invoke
from .inkling2_lcs import LCS
from .inkling2_online import online
from .inkling2_sconv import conv


@lru_cache(maxsize=1)
def kernels():
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        src = Path(__file__).with_suffix(".cu")
        out = Path(tmp) / "fast.so"
        subprocess.run(
            [
                "nvcc",
                "-O3",
                "-std=c++17",
                "-arch=sm_80",
                "-Xcompiler",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(out),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(out))
    for name in (
        "mix_rows",
        "gate_norm",
        "experts",
        "dense_batch",
        "fp_batch",
        "route_batch",
    ):
        getattr(lib, name).restype = None
    return lib


def prepare(w):
    # Reuse merged tensors across requests, graphs and VarLoop depths.
    for lw in w.layers:
        if hasattr(lw, "q_group"):
            continue
        assert lw.packed
        lw.q_group = torch.cat((lw.q_w, lw.rel_lin_w, lw.sink_w, lw.o_gate_w))
        if lw.is_sliding:
            lw.kv_group = torch.cat((lw.k_w, lw.v_w))
        if lw.is_loop:
            for name in "qkvm":
                setattr(
                    lw,
                    name + "_pair",
                    torch.cat([getattr(lw, name + "_mg_" + p) for p in ("fg", "mg")]),
                )


def mix_rows(blocks, h, q):
    states = [*blocks, h.float()]
    assert 1 <= len(states) <= 5 and q.is_contiguous() and q.dtype == torch.float32
    assert all(
        x.is_contiguous() and x.dtype == torch.float32 and x.shape == (len(h), 2304)
        for x in states
    )
    y = q.new_empty((q.numel() // 2304, len(h), 2304))
    invoke(
        kernels().mix_rows,
        *states,
        *([None] * (5 - len(states))),
        q,
        y,
        len(states),
        len(h),
        len(y),
    )
    return y.unbind(0)


@lru_cache(maxsize=24)
def extend(device, n):
    return torch.arange(8 if n <= 8 else 16, device=device).clamp_max(n - 1)


def mat(x, w, aligned):
    # A fixed tensor-core M tile gives AR and verification identical GEMM
    # arithmetic. Also time the native M=1 dispatch independently.
    if aligned == "warp" and w.shape[0] >= 1024:
        assert (
            x.is_contiguous()
            and w.is_contiguous()
            and x.dtype == w.dtype == torch.bfloat16
        )
        assert w.size(1) == x.size(1) and w.size(1) in (2304, 3072) and 1 <= len(x) <= 9
        y = x.new_empty((len(x), len(w)))
        invoke(kernels().dense_batch, x, w, y, len(x), len(w), w.size(1))
        return y
    if aligned:
        # A single indexed load fills the full tensor-core tile.
        return F.linear(x.index_select(0, extend(x.device, len(x))), w)[: len(x)]
    return F.linear(x, w)


def bmv(x, w):
    assert (
        x.is_contiguous() and w.is_contiguous() and x.dtype == w.dtype == torch.float32
    )
    assert x.size(1) == w.size(1) and w.size(1) in (64, 2304) and len(w) % 4 == 0
    if w.size(1) == 2304:
        return torch.bmm(x[:, None], w.T.expand(len(x), -1, -1))[:, 0]
    y = x.new_empty((len(x), len(w)))
    invoke(kernels().fp_batch, x, w, y, len(x), len(w), w.size(1))
    return y


def gated(x, m, lw, name, w, aligned):
    assert m.is_contiguous() and x.is_contiguous()
    n = len(m)
    both = w.new_empty((n, 4608))
    invoke(kernels().gate_norm, x, m, None, None, both, n, len(x))
    rank = mat(both, getattr(lw, name + "_mg_down"), aligned).float()
    fg = bmv(rank, getattr(lw, name + "_pair"))
    out = w.new_empty((len(x), 2304))
    invoke(kernels().gate_norm, x, m, fg, w, out, n, len(x))
    return out


def route(logits, bias, valid):
    assert logits.shape == (len(valid), 128) and bias.numel() == 128
    assert logits.is_contiguous() and bias.is_contiguous() and valid.is_contiguous()
    assert logits.dtype == bias.dtype == torch.float32 and valid.dtype == torch.bool
    ids = logits.new_empty((len(valid), 8), dtype=torch.int32)
    wt = logits.new_empty((len(valid), 8))
    invoke(kernels().route_batch, logits, bias, valid, ids, wt, len(valid))
    return ids, wt


def grouped(x, lw, ids, weights, splits, tensor=False):
    rows = len(x)
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and 1 <= rows <= 9
    assert ids.dtype == torch.int32 and ids.is_contiguous() and ids.shape == (rows, 8)
    assert (
        weights.dtype == torch.float32
        and weights.is_contiguous()
        and splits in (1, 2, 4, 8)
    )
    pairs = ids.numel()
    hidden, intermediate = lw.down_w.shape[-2:]
    assert (hidden, intermediate) == (2304, 1152) and x.shape[1] == hidden
    assert lw.gate_up_w.shape == (128, 2 * intermediate, hidden)
    job = ids.new_empty((pairs, 10))
    tmp = weights.new_empty((splits, pairs, hidden))
    act = x.new_empty((pairs, intermediate))
    y = torch.empty_like(x)
    invoke(
        kernels().experts,
        x,
        lw.gate_up_w,
        lw.down_w,
        ids,
        weights,
        job,
        tmp,
        act,
        y,
        rows,
        splits,
        int(tensor),
    )
    return y


class FastEngine(Engine):
    def __init__(self, w, *, splits=2, aligned=True, ns=8, tensor=False, **kw):
        super().__init__(w, **kw)
        assert self.fast and self.cache.cap <= 8192 and self.fusion.route_ok
        self.segmented = False
        self.tensor = tensor
        self.ns = ns
        self.splits = splits
        self.aligned = aligned
        self.slots = 1
        self.bucket = 1
        self.graphs = {}
        self.taps = None
        self.current_width = self.one
        prepare(w)
        kernels()

    def stages(
        self, phase, start, n, state, pos, nv, valid, tail, prev=None, branch=None
    ):
        self.phase = phase
        if self.taps is not None and phase == "prelude":
            self.taps.clear()
        h, blocks = state
        if prev is not None:
            self.mark("message")
            messages = mix_rows((prev[1][2],), prev[0], self.w.msg_res_q)
        for j in range(n):
            msg = None if prev is None else messages[4 * j : 4 * j + 4]
            spec = None if branch is None else branch(j)
            h, blocks = self.layer(
                start + j, h, blocks, msg, pos, nv, valid, tail, spec
            )
        return h, blocks

    def layer(self, s, h, blocks, msg, pos, nv, valid, tail, branch=None):
        if self.taps is not None and nv and s in (5, 29, 47):
            self.taps.append(h[:nv])
        lw = self.w.layers[self.layout.physical[s]]
        ops = self.fusion
        t = len(h)
        rows = tail.raw[s]
        hist = self.cache.conv[s]
        dh = None if branch is None else branch[2]

        def tap(**data):
            if self.trace:
                for label, value in data.items():
                    self.debug[self.phase, s, label] = value

        def mm(x, w):
            return mat(x, w, self.aligned)

        def mix(x, i, name, weight):
            if msg is None:
                return ops.norm(x, weight)
            assert len(msg[i]) == nv
            return gated(x, msg[i], lw, name, weight, self.aligned)

        self.mark("residual")
        if lw.is_sliding:
            a = h.float() if not blocks else mix_rows(blocks, h, lw.attn_res_q)[0]
            q = mix(a, 0, "q", lw.in_ln_single)
            k = q if msg is None else mix(a, 1, "k", lw.in_ln_single)
            v = q if msg is None else mix(a, 2, "v", lw.in_ln_single)
        else:
            a, b, c = mix_rows(blocks, h, lw.attn_res_q)
            q = mix(a, 0, "q", lw.q_in_ln)
            k = mix(b, 1, "k", lw.k_in_ln)
            v = mix(c, 2, "v", lw.v_in_ln)
        self.mark("qkv")
        query, bias, sink, gate = mm(q, lw.q_group).split((3072, 384, 24, 3072), dim=-1)
        query = ops.proj(query.contiguous().view(t, 24, 128), lw.q_norm_scale, 0)
        bias = ops.proj(bias.contiguous().view(t, 24, 16), lw.rel_norm_scale, 1)
        # The global position multiplier is one up to position 8191.
        rel = (bias.view(-1, 16) @ lw.rel_proj).view(t, 24, 1024)
        tap(input=h, qin=q, q=query, rel=rel, sink=sink)
        sink = sink.contiguous()
        if k is v:
            kl, vl = mm(k, lw.kv_group).chunk(2, -1)
            kl, vl = kl.contiguous(), vl.contiguous()
        else:
            kl, vl = mm(k, lw.k_w), mm(v, lw.v_w)
        self.mark("sconv")
        dk = None if lw.is_sliding else mm(k, lw.k_conv_wp)
        dv = None if lw.is_sliding else mm(v, lw.v_conv_wp)
        key = conv(kl, lw.k_conv_static, 0, nv, hist, rows, dh, dk)
        value = conv(vl, lw.v_conv_static, 1024, nv, hist, rows, dh, dv)
        self.mark("normalize")
        key = ops.proj(key.view(t, 8, 128), None, 2)
        value = ops.proj(value.view(t, 8, 128), None, 3)
        self.mark("attention")
        tap(kl=kl, vl=vl, key=key, value=value)
        length = self.cache.length
        parts = []
        if nv:
            tail.kv[s, 0, :nv].copy_(key[:nv])
            tail.kv[s, 1, :nv].copy_(value[:nv])
            parts.append(
                online(
                    query[:nv],
                    rel[:nv],
                    sink[:nv],
                    self.cache.kv[s],
                    tail.kv[s],
                    pos[:nv],
                    length,
                    self.current_width,
                    lw.is_sliding,
                    ns=self.ns,
                )
            )
        if branch is not None:
            base, store, _, prefix, vt, index = branch
            store[0].index_copy_(0, index, key[nv:])
            store[1].index_copy_(0, index, value[nv:])
            parts.append(
                online(
                    query[nv:],
                    rel[nv:],
                    sink[nv:],
                    prefix,
                    vt,
                    pos[nv:],
                    length,
                    self.one,
                    lw.is_sliding,
                    (base, store),
                    self.ns,
                )
            )
        self.mark("projection")
        att = parts[0] if len(parts) == 1 else torch.cat(parts)
        o = mm(ops.combine(att, gate.contiguous()), lw.o_w)
        self.mark("sconv")
        x = conv(o, lw.post_attn_conv_w, 2048, nv, hist, rows, dh).float()
        self.mark("residual")
        if lw.is_boundary:
            blocks = (*blocks, h.float())
        else:
            x = x + h.float()
        m = mix(mix_rows(blocks, x, lw.mlp_res_q)[0], 3, "m", lw.post_attn_ln)
        self.mark("moe")
        tap(att=att, o=o, mlp_input=m)
        logits = bmv(m.float(), lw.router_w)
        ids, wt = route(logits, lw.router_bias, valid)
        if self.trace:
            self.routes[self.phase, s] = ids
        out = grouped(m, lw, ids, wt, self.splits, self.tensor)
        self.mark("sconv")
        z = conv(out, lw.post_mlp_conv_w, 4352, nv, hist, rows, dh)
        tap(logits=logits, ids=ids, weight=wt, out=out, z=z)
        return (x + z.float()).bfloat16(), blocks

    def head(self, state):
        self.mark("head")
        h, blocks = state
        z = mix_rows(blocks, h, self.w.final_res_q)[0]
        x = self.fusion.norm(z, self.w.final_norm_w)
        if self.taps is not None and self.phase == "target":
            self.taps.append(x[: self.slots])
        return 30 * torch.tanh(mat(x, self.w.lm_head_w, self.aligned).float() / 30)

    def start(self, pf, budget):
        self.bucket = 1
        super().start(pf, budget)

    def capture(self, pf):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for size in sorted({1, len(self.tokens)}):
                self.slots = size
                for _ in range(2):
                    self.start(pf, 2 * self.r)
                    if size > 1:
                        self.width.fill_(size)
                    self.step()
                self.start(pf, 2 * self.r)
                g = torch.cuda.CUDAGraph()
                g.capture_begin()
                self.step()
                g.capture_end()
                self.graphs[size] = (g, self.logits, self.output)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = self.graphs[1][0]
        self.start(pf, 2 * self.r)

    def replay(self):
        self.slots = self.bucket
        self.graph, self.logits, self.output = self.graphs[self.bucket]
        self.graph.replay()
        if len(self.tokens) == 1:
            self.host_length += 1


class FastLCS(LCS, FastEngine):
    """The committed width is already available in the preceding readback."""

    def read(self, stats=None):
        result = super().read(stats)
        self.host_length += len(result)
        return result
