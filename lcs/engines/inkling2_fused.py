"""Numerically checked SM80 specializations, compiled into the run's scratch space."""

import ctypes
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from .inkling2_residual import block_mix, rms


def invoke(fn, *values):
    ptr = ctypes.c_void_p
    args = [ptr(v.data_ptr()) if isinstance(v, torch.Tensor) else v for v in values]
    fn(ptr(torch.cuda.current_stream().cuda_stream), *args)


class Fusion:
    def __init__(self):
        src = Path(__file__).with_suffix(".cu")
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            lib = Path(tmp) / "inkling.so"
            subprocess.run(
                [
                    "nvcc",
                    "-std=c++17",
                    "-O3",
                    "-arch=sm_80",
                    "--fmad=false",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(src),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            self.lib = ctypes.CDLL(str(lib))
        for symbol in (
            "rms",
            "gate",
            "combine",
            "norm_proj",
            "gather",
            "bias",
            "route",
        ):
            getattr(self.lib, symbol).restype = None
        self.rules = {}
        self.projs = []
        self.check()

    def _rms(self, x, w, rule):
        assert (
            x.dtype == torch.float32
            and x.shape[-1] == 2304
            and (w is None or w.dtype == torch.bfloat16)
        )
        y = torch.empty_like(
            x,
            dtype=torch.float32 if w is None else torch.bfloat16,
            memory_format=torch.contiguous_format,
        )
        invoke(
            self.lib.rms,
            x,
            w,
            y if w is None else None,
            None if w is None else y,
            x.stride(-2),
            x.numel() // 2304,
            *rule,
        )
        return y

    def check(self):
        from .inkling2_prefill import clip, scaled

        dev = "cuda"
        gen = torch.Generator(device=dev).manual_seed(930)
        for n in range(1, 6):
            # ATen ReduceConfig on SM80, contiguous FP32 reduction of 2304
            # values. Vector size 4, 512 threads shared among the rows.
            width = 512 // (1 << (n.bit_length() - 1))
            rule = (width, 4)
            probes = []
            for k in range(512):
                x = torch.randn((1, n, 2304), device=dev, generator=gen)
                if k % 2:
                    x[..., ::23] *= 32.0
                probes.append(torch.eq(rms(x), self._rms(x, None, rule)).all())
            if bool(torch.stack(probes).all()):
                self.rules[n] = rule
        for i, (heads, d) in enumerate([(24, 128), (24, 16), (8, 128), (8, 128)]):
            errors = []
            for _ in range(4096):
                x = (
                    torch.randn((1, heads, d), device=dev, generator=gen).bfloat16()
                    * 3.0
                )
                w = (
                    torch.randn((heads, d), device=dev, generator=gen)
                    .bfloat16()
                    .float()
                    * 2.0
                )
                if i < 2:
                    ref = scaled(x, w, 8.0 if d == 16 else 512**0.5, None, True)
                elif i == 2:
                    ref = clip(x, 512**0.5)
                else:
                    ref = rms(x).bfloat16()
                out = self.proj(x, w, i)
                errors.append((out != ref).sum())
            bad = int(torch.stack(errors).sum())
            if bad == 0:
                self.projs.append(i)
            print("projection check", i, bad)
        probs = torch.randn((512, 128), generator=gen, device=dev).sigmoid()
        top = probs.topk(8, sorted=False).indices
        idx, wt = self.route(
            probs, top, torch.ones(len(top), device=dev, dtype=torch.bool)
        )
        p = probs.gather(1, top)
        p = p / (p.sum(-1, keepdim=True) + 1e-20) * 8.0
        ids, perm = top.sort(1)
        self.route_ok = torch.equal(idx, ids.int()) and torch.equal(
            wt, p.gather(1, perm)
        )
        a = torch.randn((256, 3072), device=dev, generator=gen).bfloat16()
        b = torch.randn((256, 3072), device=dev, generator=gen).bfloat16()
        self.combine_ok = torch.equal(
            self.combine(a, b), (a.float() * b.float().sigmoid()).bfloat16()
        )
        a, b, f, g = [
            torch.randn((64, 2304), generator=gen, device=dev) for _ in range(4)
        ]
        out = torch.empty_like(a)
        invoke(self.lib.gate, a, b, f, g, out, len(a), len(a))
        self.gate_ok = torch.equal(out, (1 - f.tanh()) * a + g.tanh() * b)
        print(
            "route",
            self.route_ok,
            "output gate",
            self.combine_ok,
            "message",
            self.gate_ok,
        )
        from .inkling2_graph import target_attention

        def rand(*dims):
            return torch.randn(dims, generator=gen, device=dev, dtype=torch.bfloat16)

        for pos, local in [(23, True), (1022, True), (2048, True), (1025, False)]:
            args = (
                pos,
                rand(5, 24, 128),
                rand(5, 24, 1024),
                rand(5, 24),
                rand(2, 1024 if local else 4096, 8, 128),
                rand(2, 5, 8, 128),
                local,
            )
            assert torch.equal(self.attention(*args), target_attention(*args)), (
                "attention",
                pos,
                local,
            )
        print("RMS rules", self.rules, "projections", self.projs)

    def norm(self, x, w=None):
        assert x.dtype == torch.float32 and x.stride(-1) == 1 and x.shape[-1] == 2304
        if 1 in self.rules:
            return self._rms(x, w, self.rules[1])
        if len(x) > 1:
            return torch.cat([self.norm(row[None], w) for row in x])
        return rms(x, w).to(torch.bfloat16 if w is not None else torch.float32)

    def proj(self, x, w, kind):
        out = torch.empty_like(x)
        invoke(self.lib.norm_proj, x, w, out, len(x), kind)
        return out

    def mix(self, blocks, h, q):
        n = len(blocks) + 1
        if n not in self.rules:
            return block_mix(blocks, h, q)
        states = self._rms(
            torch.stack((*blocks, h.float()), dim=1), None, self.rules[n]
        )
        query = q.reshape(-1, 2304).expand(len(h), -1, -1)
        dots = torch.bmm(query, states.transpose(1, 2)) * (2304**-0.5)
        return torch.bmm(dots.softmax(-1), states).unbind(1)

    def message(self, x, m, layer, name, linear):
        if m is None:
            return x
        nv = len(m)
        z = linear(
            torch.cat((self.norm(x[:nv]), self.norm(m)), 1).bfloat16(),
            getattr(layer, name + "_mg_down"),
        ).float()
        f = linear(z, getattr(layer, name + "_mg_fg"))
        g = linear(z, getattr(layer, name + "_mg_mg"))
        if not self.gate_ok:
            v = (1 - f.tanh()) * x[:nv] + g.tanh() * m
            return v if nv == len(x) else torch.cat((v, x[nv:]))
        x = x.contiguous()
        m = m.contiguous()
        out = torch.empty_like(x)
        invoke(self.lib.gate, x, m, f, g, out, nv, len(x))
        return out

    def combine(self, a, g):
        out = torch.empty_like(a)
        invoke(self.lib.combine, a, g, out, len(a))
        return out

    def route(self, p, ids, valid):
        out = torch.empty_like(ids, dtype=torch.int32)
        wt = torch.empty_like(ids, dtype=torch.float32)
        invoke(self.lib.route, p, ids, valid, out, wt, len(p))
        return out, wt

    def attention(self, length, q, rel, sink, cache, ver, local):
        rows = []
        for i in range(len(q)):
            end = length + i + 1
            first = max(0, end - 1024) if local else 0
            n = end - first
            kv = q.new_empty((2, 24, n, 128))
            invoke(
                self.lib.gather,
                cache,
                ver,
                kv,
                cache.size(1),
                ver.size(1),
                n,
                length,
                first,
            )
            score = torch.bmm(q[i, :, None], kv[0].transpose(1, 2))
            logits = q.new_empty((24, 1, n + 1), dtype=torch.float32)
            invoke(self.lib.bias, score, rel[i], sink[i], logits, n)
            p = logits.softmax(-1)[..., :-1].bfloat16()
            rows.append(torch.bmm(p, kv[1]).reshape(1, 3072))
        return rows[0] if len(rows) == 1 else torch.cat(rows)


@lru_cache(maxsize=1)
def fusion():
    return Fusion()
