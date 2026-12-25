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
        alt = self.tokens.new_empty(2) if self.policy == "sibling" else None
        block = self.df.draft(
            self.tokens, self.width, self.context, self.cache.length, self.mark, alt
        )
        proposed = block[: self.slots]
        if self.intervene:
            proposed = torch.where(self.override >= 0, self.override, proposed)
        self.tokens.copy_(proposed)
        self.width.fill_(self.slots)
        if self.policy in ("sibling", "frontier"):
            if alt is None:
                base, seed = self.one * self.slots, block[self.slots : self.slots + 1]
            else:
                base, seed = alt[:1], alt[1:]
            if self.intervene:
                base = torch.where(self.forced[:1] >= 0, self.one, base)
                seed = torch.where(self.forced[:1] >= 0, self.forced[:1], seed)
            self.fork(base, seed)
        else:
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
        assert policy in (
            "tail",
            "single",
            "sparse",
            "late",
            "late_tail",
            "sibling",
            "frontier",
        )
        if policy == "frontier":
            assert kw.get("width", 8) < 8
        super().__init__(w, drafter, policy=policy, **kw)

    def fork(self, base, seed):
        """Piggyback one alternative through P1 and the shared coda.

        The extra row is never a target row. Its absolute position and the
        prefix of V it may read both end at base. The middle passes run on
        V alone. There are no extra layer visits or early LM-head launches.
        """
        from torch.nn.functional import embedding

        from .inkling2_lcs import merge, slice_state

        W = self.slots
        width = self.width.minimum(self.remaining).clamp_min(1)
        self.current_width = width
        pos = self.cache.length + self.cols
        valid = self.cols < width
        where = torch.cat([pos, self.cache.length + base])
        active = torch.cat([valid, self.valid])
        offset = self.one - 1

        def spec(s):
            return (
                base,
                self.draft.kv[s],
                base,
                self.cache.kv[s],
                self.tail.kv[s],
                offset,
            )

        def mixed(phase, start, count, h):
            return self.stages(
                phase,
                start,
                count,
                h,
                where,
                W,
                active,
                self.tail,
                branch=lambda j: spec(start + j),
            )

        inp = embedding(torch.cat([self.tokens, seed]), self.w.embed_w)
        pre = mixed("prelude", 0, 6, (inp, ()))
        first = mixed("core1", 6, 12, pre)
        shadow = first[0][-1:], tuple(x[-1:] for x in first[1])
        pre = slice_state(pre, W)
        prev = slice_state(first, W)
        for r in (2, 3):
            prev = self.stages(
                f"core{r}", self.layout.core(r), 12, pre, pos, W, valid, self.tail, prev
            )
        out = mixed("target", 18, 6, merge(prev, shadow))
        logits = self.head(out)
        self.logits = logits[:W]
        pred = logits.argmax(-1)
        # The alternative is a sibling at base (or a next root). It cannot
        # overlap any later accepted input. Recovery checks ancestry too.
        chain = torch.cat([seed, pred[-1:], self.cols[2:]])
        self.finish(width, pred[:W], [(base, chain, self.one + 1)], offset)
