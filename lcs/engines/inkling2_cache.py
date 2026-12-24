"""Single-request physical storage. Only publish() can advance target state."""

import torch
import triton
import triton.language as tl

from lcs.models.inkling2 import GLOBAL

CHANNELS = (1024, 1024, 2304, 2304)
D = 6656


class Tail:
    def __init__(self, slots, width, device):
        self.kv = torch.zeros(
            (slots, 2, width, 8, 128), device=device, dtype=torch.bfloat16
        )
        self.raw = torch.zeros((slots, width, D), device=device, dtype=torch.bfloat16)


@triton.jit
def _publish(
    Local, Full, Raw, KV, Conv, Index, Length, Count, W: tl.constexpr, Cap: tl.constexpr
):
    s, c = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, 256) + c * 256
    count = tl.load(Count)
    length = tl.load(Length)
    index = tl.load(Index + s)
    if c < 8:
        for q in tl.static_range(W):
            val = tl.load(
                KV + (2 * s + i // 1024) * W * 1024 + q * 1024 + i % 1024,
                mask=q < count,
                other=0.0,
            )
            if index >= 0:
                tl.store(
                    Local
                    + ((2 * index + i // 1024) * 1024 + (length + q) % 1024) * 1024
                    + i % 1024,
                    val,
                    mask=q < count,
                )
            else:
                tl.store(
                    Full
                    + ((-2 * index - 2 + i // 1024) * Cap + length + q) * 1024
                    + i % 1024,
                    val,
                    mask=q < count,
                )
    # Iterate oldest first. All old samples are read before they can be replaced.
    for j in tl.static_range(3):
        k = count + j
        old = tl.load(Conv + (s * 3 + k) * 6656 + i, mask=k < 3, other=0.0)
        new = tl.load(Raw + (s * W + k - 3) * 6656 + i, mask=k >= 3, other=0.0)
        tl.store(Conv + (s * 3 + j) * 6656 + i, tl.where(k < 3, old, new))


class Cache:
    def __init__(self, w, cap):
        self.cap = cap
        self.layout = w.layout
        p = self.layout.physical
        ng = sum(i in GLOBAL for i in p)
        kw = dict(device=w.device, dtype=torch.bfloat16)
        self.local = torch.zeros((len(p) - ng, 2, 1024, 8, 128), **kw)
        self.full = torch.zeros((ng, 2, cap, 8, 128), **kw)
        self.conv = torch.zeros((len(p), 3, D), **kw)
        self.kv = []
        idx = []
        i = j = 0
        for layer in p:
            if layer in GLOBAL:
                self.kv.append(self.full[j])
                idx.append(-j - 1)
                j += 1
            else:
                self.kv.append(self.local[i])
                idx.append(i)
                i += 1
        self.idx = torch.tensor(idx, dtype=torch.int32, device=w.device)
        self.length = torch.zeros(1, device=w.device, dtype=torch.long)

    def start(self, pf):
        assert pf["layout"] == self.layout and pf["length"] <= self.cap
        L = pf["length"]
        self.length.fill_(L)
        self.conv.copy_(torch.cat(pf["conv"], dim=1).transpose(1, 2))
        for i, t in enumerate(self.kv):
            for dest, x in zip(t, pf["kv"]):
                src = x[i].transpose(0, 1)
                if L <= dest.size(0):
                    dest[:L].copy_(src)
                else:
                    end = L % 1024
                    dest[end:].copy_(src[L - 1024 : L - end])
                    dest[:end].copy_(src[L - end :])

    def publish(self, tail, count):
        _publish[(len(self.kv), 26)](
            self.local,
            self.full,
            tail.raw,
            tail.kv,
            self.conv,
            self.idx,
            self.length,
            count,
            tail.raw.size(1),
            self.cap,
        )
        self.length.add_(count)
