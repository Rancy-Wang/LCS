"""Out-of-sample policy selection. This module has no evaluation data dependency."""

import gc
import statistics
import time
from collections import defaultdict

from inkling2_run import dump, probe, template

PROMPTS = (
    "Find the sum of the first ten positive odd integers. Show one short derivation.",
    "A counter starts at 2. Three times, multiply by 3 and add 1. What is the last number?",
    "A box holds nine black beads and seven white beads. Pick two without replacement. Explain how to find the probability both are black.",
)


def mechanism(w, tok, dest):
    import torch

    from lcs.engines.inkling2_cache import Tail
    from lcs.engines.inkling2_engine import Engine, prefill

    class Tap(Engine):
        def __init__(self, w):
            super().__init__(w, trace=True)
            self.early = Tail(24, 1, self.device)
            self.proposals = {}

        def stages(self, phase, *args, **kw):
            state = super().stages(phase, *args, **kw)
            if phase.startswith("core"):
                d = int(phase[4:])
                if d < self.r:
                    early = super().stages(
                        f"readout{d}",
                        18,
                        6,
                        state,
                        self.cache.length,
                        1,
                        self.valid,
                        self.early,
                    )
                    self.proposals[d] = self.head(early).argmax(-1)
            return state

    e = Tap(w)
    e.capture(prefill(w, probe(tok, 0)))
    all_hits = defaultdict(list)
    overlaps = defaultdict(list)
    unique = defaultdict(list)
    raw = []
    for prompt in PROMPTS:
        ids = template(tok, prompt)
        e.start(prefill(w, ids), 49)
        sequence = [int(e.tokens[0])]
        steps = []
        while len(sequence) < 49 and sequence[-1] not in (200006, 199999):
            e.replay()
            sequence += e.read()
            steps.append(
                (
                    torch.cat([*e.proposals.values(), e.tokens]),
                    torch.stack(
                        [
                            e.routes[(phase, slot)][0]
                            for phase, slot in e.routes
                            if not phase.startswith("readout")
                        ]
                    ),
                )
            )
        predictions = torch.stack([item[0] for item in steps]).cpu()
        routes = torch.stack([item[1] for item in steps]).cpu()
        visits = [s for phase, s in e.routes if not phase.startswith("readout")]
        assert (
            visits == w.layout.visits and len(sequence) > 6 and 199999 not in sequence
        )
        for r in range(1, e.r):
            all_hits[r].extend((predictions[:, r - 1] == predictions[:, -1]).tolist())
        for s in visits:
            x = routes[:, visits.index(s)]
            for t in range(1, 7):
                unique[f"{s}/{w.layout.physical[s]}/T{t}"].extend(
                    len(z.unique()) for z in x.unfold(0, t, 1)
                )
        for i in range(1, e.r):
            for j in range(i + 1, e.r + 1):
                for layer in range(6, 18):
                    a, b = [
                        routes[:, visits.index(w.layout.core(k) + layer - 6)]
                        for k in (i, j)
                    ]
                    o = (a[:, :, None] == b[:, None, :]).any(-1).float().mean(-1)
                    overlaps[f"{i}/{j}/L{layer}"].extend(o.tolist())
        raw.append(
            dict(
                prompt=ids,
                tokens=sequence,
                text=tok.decode(sequence),
                pred=predictions.tolist(),
                routes=routes.tolist(),
                visits=visits,
            )
        )

    def means(d):
        return {k: dict(n=len(v), mean=statistics.mean(v)) for k, v in d.items()}

    result = dict(top1=means(all_hits), overlap=means(overlaps), unique=means(unique))
    dump(dest / "mechanism.json", result)
    dump(dest / "trace.json", raw)
    print("Probe", result["top1"], raw[0]["text"][:160])


def timed(e, pf, budget=49):
    import torch

    e.start(pf, budget)
    stats = []
    result = [int(e.tokens[0])]
    torch.cuda.synchronize()
    start = time.perf_counter()
    while len(result) < budget and result[-1] not in (200006, 199999):
        e.replay()
        result += e.read(stats)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(seconds=seconds, cycles=stats, tokens=result)


def calibrate(a, w, tok, dest):
    import torch

    from lcs.engines.inkling2_engine import Engine, prefill
    from lcs.engines.inkling2_lcs import LCS

    assert w.layout.varloop
    mechanism(w, tok, dest)
    gc.collect()
    torch.cuda.empty_cache()
    prefixes = [prefill(w, template(tok, p)) for p in PROMPTS]
    ar = Engine(w, det=False)
    ar.capture(prefixes[0])
    targets = [timed(ar, pf) for pf in prefixes]
    dump(dest / "ar-calibration.json", targets)
    del ar
    policies = ["dense", "sparse", "single", "tail"] + (
        ["pivot2", "start2"] if w.layout.passes > 3 else []
    )
    rows = []
    for k in (0, 1):
        for name in policies:
            gc.collect()
            torch.cuda.empty_cache()
            e = LCS(w, policy=name, dec_k=k, det=False)
            e.capture(prefixes[0])
            timed(e, prefixes[0], 9)
            measurements = [timed(e, pf) for pf in prefixes]
            ok = all(t["tokens"] == v["tokens"] for t, v in zip(targets, measurements))
            cycles = sum(len(v["cycles"]) for v in measurements)
            delivered = sum(len(v["tokens"]) - 1 for v in measurements)
            elapsed = sum(v["seconds"] for v in measurements)
            row = dict(
                policy=name,
                dec_k=k,
                ok=ok,
                cycles=cycles,
                delivered=delivered,
                gamma=delivered / cycles,
                cycle_ms=1000 * elapsed / cycles,
                cost_ms=1000 * elapsed / delivered,
            )
            print("Calibration", row)
            rows.append(row)
            dump(dest / f"{name}-{k}.json", measurements)
            dump(dest / "calibration.json", rows)
            del e
    assert all(z["ok"] for z in rows)
    best = min(rows, key=lambda z: z["cost_ms"])
    dump(dest / "policy.json", dict(R=w.layout.passes, **best))
    print("Frozen", best)
