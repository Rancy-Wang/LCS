"""Lockstep speculative verification with transactional KV, SConv and token-only archives."""

import torch
import torch.nn.functional as F

from .inkling2_cache import Tail
from .inkling2_engine import Engine
from .inkling2_state import accept, first_bad, recover, signals


def slice_state(state, n):
    return state[0][:n], tuple(b[:n] for b in state[1])


def merge(v, d):
    return torch.cat([v[0], d[0]]), tuple(
        torch.cat([x, y]) for x, y in zip(v[1], d[1], strict=True)
    )


class LCS(Engine):
    def __init__(
        self,
        w,
        policy="sparse",
        dec_k=1,
        poison=False,
        intervene=False,
        verify_width=None,
        **kw,
    ):
        super().__init__(w, **kw)
        self.policy = policy
        self.signals = signals(self.r, policy)
        assert 0 <= dec_k <= 12
        self.dec_k = dec_k
        self.poison = poison
        self.intervene = intervene
        capacity = self.r if verify_width is None else verify_width
        assert self.r <= capacity <= 8
        self.tail = Tail(len(self.cache.kv), capacity, self.device)
        self.early = Tail(24, capacity, self.device)
        self.snapshot = Tail(24, capacity, self.device)
        self.draft = Tail(24, capacity, self.device)
        for field in ("kv", "raw"):
            assert (
                len(
                    {
                        getattr(x, field).data_ptr()
                        for x in [self.tail, self.early, self.snapshot, self.draft]
                    }
                )
                == 4
            )
        self.cols = torch.arange(capacity, device=self.device)
        self.three = torch.arange(3, device=self.device)
        self.width = self.one.clone()
        self.remaining = self.one.clone()
        self.tokens = torch.zeros_like(self.cols)
        self.forced = torch.full((self.r,), -1, dtype=torch.long, device=self.device)

    def start(self, pf, budget):
        self.tokens.zero_()
        super().start(pf, budget)
        self.width.fill_(1)
        self.remaining.fill_(budget - 1)

    def step(self):
        R = self.r
        L = self.cache.length
        width = self.width.minimum(self.remaining).clamp_min(1)
        cols = self.cols
        # The proposal chain always has R entries, even on an anchor-only graph.
        W = getattr(self, "slots", R)
        self.current_width = width
        valid = cols[:W] < width
        pos = L + cols[:W]
        pre = self.stages(
            "prelude",
            0,
            6,
            (F.embedding(self.tokens[:W], self.w.embed_w), ()),
            pos,
            W,
            valid,
            self.tail,
        )
        prev = None
        size = base = chain = hist = None
        saved = []
        pivot = self.one * 0
        tailonly = self.policy in ("tail", "late_tail")
        start = self.signals[0]

        def history(b, early):
            # Prefix up to b, inclusive of V[b-1]. Decoupling applies to KV only.
            raw = torch.cat([self.tail.raw[:18], early.raw[18:24]])
            return torch.cat([self.cache.conv[:24], raw], 1).index_select(
                1, b + self.three
            )

        for r in range(1, R + 1):
            core = self.layout.core(r)
            draft = r > start
            if draft:
                idx = size - 1
                spos = L + base + idx

                def spec(j):
                    k = j if j < 6 + self.dec_k or j >= 18 else core + j - 6
                    bank = self.tail if j < 18 else self.snapshot
                    if j >= 18 and tailonly:
                        return (
                            base - 1,
                            self.draft.kv[j],
                            hist[j],
                            self.cache.kv[k],
                            None,
                            idx + 1,
                        )
                    vt = bank.kv[k]
                    return base, self.draft.kv[j], hist[j], self.cache.kv[k], vt, idx

                seed = (F.embedding(chain.gather(0, idx), self.w.embed_w), ())
                dp = self.stages(
                    "draft_pre",
                    0,
                    6,
                    seed,
                    spos,
                    0,
                    self.valid,
                    self.draft,
                    branch=spec,
                )
                mixed = merge(pre, dp)
                where = torch.cat([pos, spos])
                active = torch.cat([valid, self.valid])
            else:
                mixed, where, active = pre, pos, valid
            c = self.stages(
                f"core{r}",
                core,
                12,
                mixed,
                where,
                W,
                active,
                self.tail,
                prev,
                branch=(lambda j: spec(6 + j)) if draft else None,
            )
            prev = slice_state(c, W)
            if r < start:
                continue
            if tailonly and r == start:
                # Only this shadow query drops the missing draft coda keys.
                # Its own absolute position and all committed prefix keys are preserved.
                b = width
                jlast = b - 1
                selected = (
                    c[0].index_select(0, jlast),
                    tuple(x.index_select(0, jlast) for x in c[1]),
                )
                hist = torch.cat([history(b, self.early)[:18], self.cache.conv[18:24]])

                def tail_spec(j):
                    k = j + 18
                    return (
                        jlast,
                        self.draft.kv[k],
                        hist[k],
                        self.cache.kv[k],
                        None,
                        self.one - 1,
                    )

                out = self.stages(
                    "early_tail",
                    18,
                    6,
                    selected,
                    L + jlast,
                    0,
                    self.valid,
                    self.early,
                    branch=tail_spec,
                )
                chain = self.head(out).argmax(-1).expand_as(cols)
                base, size = b, self.one
                continue
            if r == R or r in self.signals:
                bank = self.tail if r == R else self.early
                phase = "target" if r == R else "early"
                out = self.stages(
                    phase,
                    18,
                    6,
                    c,
                    where,
                    W,
                    active,
                    bank,
                    branch=(lambda j: spec(18 + j)) if draft else None,
                )
                logits = self.head(out)
            else:
                state = c[0][-1:], tuple(x[-1:] for x in c[1])
                out = self.stages(
                    "draft_coda",
                    18,
                    6,
                    state,
                    spos,
                    0,
                    self.valid,
                    self.draft,
                    branch=lambda j: spec(18 + j),
                )
                logits = self.head(out)
            pred = logits.argmax(-1)
            if draft:
                chain = chain.scatter(0, size, pred[-1:])
                size = size + 1
            if r == R:
                self.logits = logits[:W]
                if draft:
                    saved.append((base, chain, size))
                break
            if r not in self.signals:
                continue
            self.mark("pivot")
            b = first_bad(self.tokens, width, pred[:W].expand_as(cols), cols) + 1
            root = pred.gather(0, b - 1)
            if self.intervene:
                val = self.forced[r - 1 : r]
                b = torch.where(val >= 0, self.one, b)
                root = torch.where(val >= 0, val, root)
            fresh = history(b, self.early)
            if draft:
                saved.append((base, chain, size))
                reset = (b != base) | (chain[:1] != root)
                pivot = pivot + reset.long()
                hist = torch.where(reset, fresh, hist)
                chain = torch.where(reset, root, chain)
                size = torch.where(reset, self.one, size)
                base = torch.where(reset, b, base)
                self.snapshot.kv[18:].copy_(
                    torch.where(reset, self.early.kv[18:], self.snapshot.kv[18:])
                )
            else:
                self.snapshot.kv[18:].copy_(self.early.kv[18:])
                hist = fresh
                base, chain, size = b, root.expand_as(cols), self.one
        self.finish(width, pred[:W], saved, pivot)

    def finish(self, width, pred, saved, pivot):
        W = len(pred)
        cols = self.cols
        self.mark("commit")
        n, root, edge = accept(
            self.tokens, width, pred[:W].expand_as(cols), cols, self.remaining
        )
        tokens, w, owner = recover(self.tokens, n, root, saved, cols)
        if self.poison:
            self.tail.raw.masked_fill_((cols >= n)[None, :, None], float("nan"))
            self.tail.kv.masked_fill_(
                (cols >= n)[None, None, :, None, None], float("nan")
            )
            for a in (self.draft, self.early, self.snapshot):
                a.kv.fill_(float("nan"))
                a.raw.fill_(float("nan"))
        self.before_publish(n)
        self.cache.publish(self.tail, n)
        self.output = torch.cat([n, width, edge, owner, pivot, w, pred[:W]])
        self.width.copy_(w)
        self.tokens.copy_(tokens)
        self.remaining.sub_(n)

    def before_publish(self, n):
        pass

    def read(self, stats=None):
        n, width, edge, owner, pivot, next_w, *pred = self.output.tolist()
        if hasattr(self, "graphs"):
            self.bucket = 1 if next_w == 1 else self.r
        if self.segmented:
            self.host_length += n - 1
        if self.det:
            assert 1 <= n <= width <= len(self.tokens)
            assert pred[:n] == self.logits[:n].argmax(-1).tolist()
            assert torch.isfinite(self.logits[:n]).all()
            assert int(self.tokens[0]) == pred[n - 1]
            assert not self.segmented or int(self.cache.length) == self.host_length
        if stats is not None:
            stats.append(
                dict(
                    emit=n,
                    width=width,
                    edge=edge,
                    owner=owner,
                    pivot=pivot,
                    next_width=next_w,
                    archive=0 <= owner < len(self.signals) - 1,
                )
            )
        return pred[:n]
