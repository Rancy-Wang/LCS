"""Whole-cycle DFlash2 and LCSH on one full-depth Mini target.

At a cycle boundary tokens[0] is the already emitted anchor. The rest of
the recovered head is tentative. Only the verifier can publish target KV,
SConv inputs and features for the drafter. A cycle emits n tokens, commits
n *input* rows and carries the last prediction as the next anchor.
"""

import torch

from .inkling2_fast import FastLCS


class FastDFlash2(FastLCS):
    def __init__(self, w, drafter, *, width=8, policy="df", dec_k=0, **kw):
        assert w is drafter.w and not w.layout.varloop and w.layout.passes == 3
        assert 3 <= width <= 8
        super().__init__(w, policy=policy, dec_k=dec_k, verify_width=width, **kw)
        assert drafter.cap >= self.cache.cap
        self.df = drafter
        self.context = drafter.bank()
        self.slots = width
        self.taps = []
        self.override = torch.full_like(self.tokens, -1)

    def start(self, pf, budget):
        super().start(pf, budget)
        self.bucket = self.slots
        self.head_width = 1
        if self.poison:
            self.context.fill_(float("nan"))
        self.df.append(self.context, pf["taps"], self.df.zero, self.cache.length)

    def step(self):
        self.phase = "df"
        self.mark("seed")
        block = self.df.draft(
            self.tokens, self.width, self.context, self.cache.length, self.mark
        )
        proposed = block[: self.slots]
        if self.intervene:
            proposed = torch.where(self.override >= 0, self.override, proposed)
        self.tokens.copy_(proposed)
        self.width.fill_(self.slots)
        super().step()

    def before_publish(self, n):
        self.phase = "context"
        self.mark("append")
        assert len(self.taps) == 4
        features = torch.cat(self.taps, -1)
        if self.poison:
            features.masked_fill_((self.cols >= n)[:, None], float("nan"))
        self.df.append(self.context, features, self.cache.length, n)
        self.phase = "publish"
        self.mark("publish")

    def capture(self, pf):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.start(pf, 32)
                self.step()
            self.start(pf, 32)
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            self.step()
            self.graph.capture_end()
            self.graphs[self.slots] = (self.graph, self.logits, self.output)
        torch.cuda.current_stream().wait_stream(stream)
        self.start(pf, 32)

    def read(self, stats=None):
        rows = stats if stats is not None else []
        result = super().read(rows)
        item = rows[-1]
        offers = min(self.head_width, item["width"]) - 1
        hits = min(offers, len(result) - 1)
        item.update(
            head_offered=offers, head_hits=hits, tail_hits=len(result) - 1 - hits
        )
        self.head_width = item["next_width"]
        self.bucket = self.slots
        if self.det:
            assert self.host_length == int(self.cache.length)
        return result


class FastLCSH(FastDFlash2):
    """Recover the longest legal LCS head, then condition DFlash2 on it."""

    def __init__(self, w, drafter, *, policy="late", **kw):
        assert policy in ("tail", "single", "sparse", "late", "late_tail")
        super().__init__(w, drafter, policy=policy, **kw)
