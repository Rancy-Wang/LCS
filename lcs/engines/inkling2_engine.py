"""Inkling 2 B=1 runtime. A block is a tensor of independent causal input rows."""

import torch
import torch.nn.functional as F

from lcs.models.inkling2 import EOS, PAD

from .inkling2_attention import attention
from .inkling2_cache import Cache, Tail
from .inkling2_graph import Segments, target_attention
from .inkling2_indexed import indexed
from .inkling2_moe import moe
from .inkling2_native import (
    gemv,
    native_attention,
    native_conv,
    native_moe,
    verifier_conv,
)
from .inkling2_norm import (
    _q_norm_clip_log_kernel,
    _rel_norm_clip_log_kernel,
)
from .inkling2_prefill import clip, prefill, scaled
from .inkling2_residual import block_mix, message_gate, rms
from .inkling2_sconv import conv


def singles(x, w):
    if len(x) == 1:
        return F.linear(x, w)
    return torch.cat([F.linear(row[None], w) for row in x])


def dense(x, w):
    # torch chooses entirely different GEMV algorithms for one row. Pin M
    # for the dense projections, including rank-64 gates and the untied head.
    t = x.shape[0]
    return F.linear(F.pad(x, (0, 0, 0, 8 - t)), w)[:t]


def norm(x, w=None, dtype=torch.float32):
    return rms(x, w).to(dtype)


def residual(blocks, h, query, ops=None):
    block = block_mix if ops is None else ops.mix
    if len(h) > 1:
        # cuBLAS changes FP32 reductions across batch sizes. Do not let
        # the companion row change the order used for a verifier row.
        independent = [
            residual(tuple(b[i : i + 1] for b in blocks), h[i : i + 1], query, ops)
            for i in range(len(h))
        ]
        return tuple(torch.cat(rows) for rows in zip(*independent))
    if query.ndim == 3:
        return tuple(z for q in query for z in block(blocks, h, q))
    return block(blocks, h, query)


class Engine:
    def __init__(
        self,
        w,
        cap=4096,
        det=True,
        direct=True,
        trace=False,
        profile=None,
        native=False,
        segmented=True,
    ):
        self.w = w
        self.layout = w.layout
        self.fusion = None
        self.fast = getattr(w.layers[0], "packed", False)
        if self.fast:
            assert not native and segmented
            from .inkling2_fused import fusion

            self.fusion = fusion()
        self.attend = target_attention if self.fusion is None else self.fusion.attention
        self.device = w.device
        self.r = self.layout.passes
        self.det = det
        self.direct = direct
        self.profile = profile
        self.native = native
        self.segmented = segmented and not native
        self.capturing = None
        self.linear = gemv if native else (singles if self.segmented else dense)
        self.exact = None
        self.cache = Cache(w, cap)
        self.tail = Tail(len(self.layout.physical), 1, self.device)
        self.tokens = torch.zeros(1, dtype=torch.long, device=w.device)
        self.valid = torch.ones(1, dtype=torch.bool, device=w.device)
        self.one = torch.ones_like(self.tokens)
        self.graph = None
        self.trace = trace
        self.routes = {}
        self.layers = {}
        self.debug = {}
        self.phase = "ar"

    def mark(self, label):
        if self.profile is not None:
            self.profile(self.phase, label)

    def layer(self, s, h, blocks, msg, pos, nv, valid, tail, branch=None):
        # branch = (base, private KV history, pass-one conv state,
        #           prefix KV, verifier tail KV, next private index).
        lw = self.w.layers[self.layout.physical[s]]
        self.mark("residual")
        mm = self.linear
        convolve = (
            native_conv if self.native else (verifier_conv if self.segmented else conv)
        )
        if self.fast:
            convolve = conv
        experts = native_moe if self.native else (indexed if self.segmented else moe)
        raw = tail.raw[s]
        hist = self.cache.conv[s]
        spec = None if branch is None else branch[2]
        if self.trace:
            self.layers[(self.phase, s)] = h.clone()

        ops = self.fusion

        def mix(x, i, name, weight):
            if ops is not None:
                y = ops.message(x, None if msg is None else msg[i], lw, name, mm)
                return ops.norm(y, weight)
            y = message_gate(x, None if msg is None else msg[i], lw, name, mm)
            return norm(y, weight, torch.bfloat16)

        if lw.is_sliding:
            af = (
                h.float()
                if not blocks
                else residual(blocks, h, lw.attn_res_q, self.fusion)[0]
            )
            q = mix(af, 0, "q", lw.in_ln_single)
            k = q if msg is None else mix(af, 1, "k", lw.in_ln_single)
            v = q if msg is None else mix(af, 2, "v", lw.in_ln_single)
        else:
            af, kf, vf = residual(blocks, h, lw.attn_res_q, self.fusion)
            q = mix(af, 0, "q", lw.q_in_ln)
            k = mix(kf, 1, "k", lw.k_in_ln)
            v = mix(vf, 2, "v", lw.v_in_ln)
        if self.trace:
            self.debug[s, "qin"] = q
        self.mark("qkv")
        t = len(h)
        qr = mm(q, lw.q_w).view(1, t, 24, 128)
        rr = mm(q, lw.rel_lin_w).view(1, t, 24, 16)
        if self.native or self.segmented:

            def apply(x, weight, threshold, i):
                if ops is not None and i in ops.projs and self.cache.cap <= 8192:
                    return ops.proj(x[0], weight, i)[None]
                if t > 1:
                    return torch.cat(
                        [
                            scaled(
                                x[0, j : j + 1],
                                weight,
                                threshold,
                                pos[j : j + 1],
                                lw.is_sliding or self.cache.cap <= 8192,
                            )
                            for j in range(t)
                        ]
                    )[None]
                return scaled(
                    x[0],
                    weight,
                    threshold,
                    pos,
                    lw.is_sliding or self.cache.cap <= 8192,
                )[None]

            qr = apply(qr, lw.q_norm_scale, 22.627416997969522, 0)
            rr = apply(rr, lw.rel_norm_scale, 8.0, 1)
        else:
            _q_norm_clip_log_kernel[(1, t, 24)](
                qr,
                lw.q_norm_scale,
                pos,
                qr,
                *qr.stride()[:3],
                *qr.stride()[:3],
                t,
                22.627416997969522,
                not lw.is_sliding,
                128,
            )
            _rel_norm_clip_log_kernel[(1, t, 24)](
                rr, lw.rel_norm_scale, pos, rr, t, 8.0, not lw.is_sliding, 16
            )
        rel = (
            torch.cat([a[None] @ lw.rel_proj for a in rr[0]])
            if self.segmented and t > 1
            else (rr.reshape(-1, 16) @ lw.rel_proj).view(t, 24, 1024)
        )
        sink = mm(q, lw.sink_w)
        kl = mm(k, lw.k_w)
        vl = mm(v, lw.v_w)
        self.mark("sconv")
        dwk = None if lw.is_sliding else mm(k, lw.k_conv_wp)
        dwv = None if lw.is_sliding else mm(v, lw.v_conv_wp)
        kv_conv = verifier_conv if self.fast and not lw.is_sliding else convolve
        kc = kv_conv(kl, lw.k_conv_static, 0, nv, hist, raw, spec, dwk)
        vc = kv_conv(vl, lw.v_conv_static, 1024, nv, hist, raw, spec, dwv)
        self.mark("normalize")
        if ops is not None and 2 in ops.projs:
            key = ops.proj(kc.view(t, 8, 128), None, 2)
        else:
            xk = kc.view(t, 8, 128)
            key = (
                clip(xk, 512**0.5)
                if t == 1
                else torch.cat([clip(xk[j : j + 1], 512**0.5) for j in range(t)])
            )
        if ops is not None and 3 in ops.projs:
            value = ops.proj(vc.view(t, 8, 128), None, 3)
        else:
            xv = vc.view(t, 8, 128)
            value = (
                norm(xv, dtype=torch.bfloat16)
                if t == 1
                else torch.cat(
                    [norm(xv[j : j + 1], dtype=torch.bfloat16) for j in range(t)]
                )
            )
        if self.trace:
            self.debug.update({(s, "q"): qr[0], (s, "k"): key, (s, "v"): value})
        length = self.cache.length
        self.mark("attention")
        parts = []
        if nv:
            tail.kv[s, 0, :nv].copy_(key[:nv])
            tail.kv[s, 1, :nv].copy_(value[:nv])
            parts.append(
                self.verify(
                    qr[0, :nv],
                    rel[:nv],
                    sink[:nv],
                    self.cache.kv[s],
                    tail.kv[s],
                    lw.is_sliding,
                )
                if self.segmented
                else native_attention(
                    qr[0],
                    rel,
                    sink,
                    self.cache.kv[s],
                    tail.kv[s],
                    pos,
                    length,
                    lw.is_sliding,
                    self.exact,
                )
                if self.native
                else attention(
                    qr[0, :nv],
                    rel[:nv],
                    sink[:nv],
                    self.cache.kv[s],
                    tail.kv[s],
                    pos[:nv],
                    length,
                    lw.is_sliding,
                )
            )
        if branch is not None:
            base, dk, _, prefix, vt, index = branch
            dk[0].index_copy_(0, index, key[nv:])
            dk[1].index_copy_(0, index, value[nv:])
            parts.append(
                attention(
                    qr[0, nv:],
                    rel[nv:],
                    sink[nv:],
                    prefix,
                    vt,
                    pos[nv:],
                    length,
                    lw.is_sliding,
                    (base, dk),
                )
            )
        self.mark("projection")
        a = parts[0] if len(parts) == 1 else torch.cat(parts)
        gate = mm(q, lw.o_gate_w)
        val = (
            ops.combine(a, gate)
            if ops is not None and ops.combine_ok
            else (a.float() * gate.float().sigmoid()).bfloat16()
        )
        o = mm(val, lw.o_w)
        self.mark("sconv")
        x = convolve(o, lw.post_attn_conv_w, 2048, nv, hist, raw, spec).float()
        self.mark("residual")
        if self.trace:
            self.debug.update({(s, "att"): a, (s, "o"): o, (s, "x"): x})
        if lw.is_boundary:
            blocks = (*blocks, h.float())
        else:
            x = x + h.float()
        m = mix(
            residual(blocks, x, lw.mlp_res_q, self.fusion)[0], 3, "m", lw.post_attn_ln
        )
        self.mark("moe")
        ids = None
        if self.trace:
            ids = torch.empty((t, 8), device=h.device, dtype=torch.int32)
            self.routes[(self.phase, s)] = ids
        z = (
            indexed(m, lw, valid, ids, self.direct, ops)
            if ops is not None
            else experts(m, lw, valid, ids, self.direct)
        )
        self.mark("sconv")
        if self.trace:
            self.debug.update({(s, "min"): m, (s, "m"): z})
        z = convolve(z, lw.post_mlp_conv_w, 4352, nv, hist, raw, spec)
        y = (x + z.float()).bfloat16()
        if self.trace:
            self.debug[s, "y"] = y
        return y, blocks

    def stages(
        self, phase, start, n, state, pos, nv, valid, tail, prev=None, branch=None
    ):
        self.phase = phase
        h, blocks = state
        # Previous pass supplies exactly the block appended at L12 and
        # the previous core output. Coda never participates in this message.
        if prev is not None:
            self.mark("message")
            messages = residual((prev[1][2],), prev[0], self.w.msg_res_q, self.fusion)
        for j in range(n):
            msg = None if prev is None else messages[4 * j : 4 * j + 4]
            spec = None if branch is None else branch(j)
            h, blocks = self.layer(
                start + j, h, blocks, msg, pos, nv, valid, tail, spec
            )
        return h, blocks

    def head(self, state):
        self.mark("head")
        h, blocks = state
        y = residual(blocks, h, self.w.final_res_q, self.fusion)[0]
        if self.fusion is not None:
            y = self.fusion.norm(y, self.w.final_norm_w)
        else:
            y = norm(y, self.w.final_norm_w, torch.bfloat16)
        return 30 * torch.tanh(self.linear(y, self.w.lm_head_w).float() / 30.0)

    def verify(self, *args):
        if self.capturing is not None:
            return self.capturing.before_attention(*args)
        return self.attend(self.host_length, *args)

    def start(self, pf, budget):
        self.host_length = pf["length"]
        assert pf["length"] + budget + 2 * self.r <= self.cache.cap
        self.cache.start(pf)
        self.tokens[0].copy_(pf["logits"].argmax(-1)[0])

    def step(self):
        pos = self.cache.length
        args = (pos, 1, self.valid, self.tail)
        h = F.embedding(self.tokens, self.w.embed_w)
        pre = self.stages("prelude", 0, 6, (h, ()), *args)
        prev = None
        for r in range(1, self.r + 1):
            prev = self.stages(f"core{r}", self.layout.core(r), 12, pre, *args, prev)
        out = self.stages("target", 18, 6, prev, *args)
        self.logits = self.head(out)
        self.mark("commit")
        self.cache.publish(self.tail, self.one)
        self.tokens.copy_(self.logits.argmax(-1))
        self.output = self.tokens

    def capture(self, pf):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.start(pf, 2 * self.r)
                self.step()
            self.start(pf, 2 * self.r)
            if self.segmented:
                self.graph = self.capturing = Segments(self.attend)
                self.graph.begin()
                self.step()
                self.graph.end()
                self.capturing = None
            else:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.step()
        self.captured_logits = self.logits
        self.captured_output = self.output
        torch.cuda.current_stream().wait_stream(stream)
        self.start(pf, 2 * self.r)

    def replay(self):
        if self.segmented:
            self.graph.replay(self.host_length)
            self.host_length += 1
        else:
            self.graph.replay()
        self.logits = self.captured_logits
        self.output = self.captured_output

    def generate(self, ids, budget, stats=None):
        import time

        torch.cuda.synchronize()
        start = time.perf_counter()
        pf = prefill(self.w, ids, features=getattr(self, "taps", None) is not None)
        self.start(pf, budget)
        result = [int(self.tokens[0])]
        torch.cuda.synchronize()
        first = time.perf_counter()
        while len(result) < budget and result[-1] not in (EOS, PAD):
            self.replay()
            result.extend(self.read(stats))
        torch.cuda.synchronize()
        return result, first - start, time.perf_counter() - first

    def read(self, stats=None):
        if self.det:
            assert torch.equal(self.logits.argmax(-1), self.tokens)
            assert torch.isfinite(self.logits).all()
            assert not self.segmented or int(self.cache.length) == self.host_length
        return [int(self.output[0])]
