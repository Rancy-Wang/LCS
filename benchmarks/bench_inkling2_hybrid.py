"""Guarded single-GPU Mini runs. Only the final paired pass uses Math500."""

import gc
import time
from collections import defaultdict

from inkling2_run import H, dump, parser, run, template

CFG = dict(aligned="warp", tensor=True, splits=4, ns=16)
DRAFT = H / "models/Inkling-2-Mini-DFlash2"


def make(w, df, side, rule, det=False, **kw):
    from lcs.engines.inkling2_fast import FastEngine, FastLCS
    from lcs.engines.inkling2_hybrid import FastDFlash2, FastLCSH

    args = {**CFG, **kw, "det": det}
    if side == "A":
        return FastEngine(w, **args)
    if side == "L":
        return FastLCS(w, policy="tail", dec_k=0, **args)
    assert side in "DH"
    cls = FastDFlash2 if side == "D" else FastLCSH
    return cls(w, df, **rule, **args)


def free():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def instrument(w, df, side, rule, pf, cycles=16, plain=True):
    import torch
    from inkling2_opt_eval import warmup

    markers = defaultdict(list)

    def event(external=False):
        return torch.cuda.Event(enable_timing=True, external=external)

    def tap(phase, label):
        if torch.cuda.is_current_stream_capturing():
            ev = event(True)
            markers[e.slots].append((phase, label, ev))
            ev.record()

    result = {}
    for enabled in [False, True] if plain else [True]:
        free()
        e = make(w, df, side, rule, profile=tap if enabled else None)
        warmup(e, pf)
        e.start(pf, 1024)
        rows = []
        for _ in range(cycles):
            b = e.bucket
            before, after = event(), event()
            stats = []
            torch.cuda.synchronize()
            tic = time.perf_counter()
            if enabled:
                before.record()
                submit = time.perf_counter()
            e.replay()
            if enabled:
                host = 1000 * (time.perf_counter() - submit)
                after.record()
            got = e.read(stats)
            torch.cuda.synchronize()
            row = dict(
                bucket=b,
                tokens=got,
                stats=stats,
                wall_ms=1000 * (time.perf_counter() - tic),
            )
            if enabled:
                spans = markers[b]
                op = defaultdict(float)
                phases = defaultdict(float)
                op["entry"] = before.elapsed_time(spans[0][2])
                for (phase, label, u), (_, _, v) in zip(
                    spans, spans[1:] + [("", "", after)]
                ):
                    ms = u.elapsed_time(v)
                    phases[phase] += ms
                    op[phase + "." + label] += ms
                row.update(
                    phases=dict(phases),
                    ops=dict(op),
                    gpu_ms=before.elapsed_time(after),
                    submit_ms=host,
                )
            rows.append(row)
            if 200006 in got:
                break
        result["profile" if enabled else "plain"] = rows
        e = None
    if plain:
        assert [x["tokens"] for x in result["plain"]] == [
            x["tokens"] for x in result["profile"]
        ]
    print(
        "PROFILE",
        side,
        rule,
        {
            k: round(sum(x["phases"].get(k, 0) for x in rows) / len(rows), 3)
            for k in {k for x in rows for k in x["phases"]}
        },
    )
    return result


def describe(rule, meas):
    turns = [c for x in meas for c in x["cycles"]]
    n = len(turns)
    total = sum(len(x["tokens"]) - 1 for x in meas)
    assert total == sum(c["emit"] for c in turns)
    ms = 1000 * sum(x["seconds"] for x in meas)
    return dict(
        rule=rule,
        cycles=n,
        delivered=total,
        cycle_ms=ms / n,
        gamma=total / n,
        cost_ms=ms / total,
        head_offered=sum(c["head_offered"] for c in turns),
        head_hits=sum(c["head_hits"] for c in turns),
        tail_hits=sum(c["tail_hits"] for c in turns),
    )


def probe_set(w, df, tok, dest):
    from inkling2_calibration import PROMPTS, timed
    from inkling2_opt_eval import warmup

    from lcs.engines.inkling2_prefill import prefill

    pf = prefill(w, template(tok, PROMPTS[2]), features=True)
    e = make(w, df, "A", {}, det=True)
    warmup(e, pf)
    ref = timed(e, pf, 97)
    dump(dest / "reference.json", ref)
    del e
    data = []
    for mode, width in [
        ("df", 8),
        ("late", 8),
        ("df", 5),
        ("late_tail", 5),
        ("tail", 8),
        ("sparse", 8),
    ]:
        free()
        side = "D" if mode == "df" else "H"
        rule = dict(policy=mode, width=width)
        print("probe", rule, flush=True)
        e = make(w, df, side, rule)
        warmup(e, pf)
        m = timed(e, pf, 97)
        dump(dest / f"{mode}-{width}.json", m)
        assert m["tokens"] == ref["tokens"], (mode, width)
        row = describe(rule, [m])
        data.append(row)
        dump(dest / "probe.json", data)
        print(row, flush=True)
        del e
        if mode in ("df", "late", "late_tail"):
            dump(
                dest / f"{mode}-{width}-profile.json",
                instrument(w, df, side, rule, pf, 8, False),
            )


def work(a, w, tok, dest):
    from lcs.engines.inkling2_df import Drafter

    assert a.cases == "mini3" and w.layout.passes == 3
    df = Drafter(DRAFT, w, 4096)
    if a.stage == "probe":
        probe_set(w, df, tok, dest)
    else:
        raise ValueError(a.stage)


if __name__ == "__main__":
    run(parser().parse_args(), work)
