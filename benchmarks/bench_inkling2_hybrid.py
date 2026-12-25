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
        if plain and not enabled:
            assert torch.cuda.max_memory_reserved() <= 70 * 2**30
            torch.cuda.reset_peak_memory_stats()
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
        if plain and not enabled:
            result["isolated_peak"] = dict(
                allocated=torch.cuda.max_memory_allocated() / 2**30,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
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


def candidates():
    for width in (8, 7, 6, 5, 4):
        yield dict(policy="df", width=width)
    for width in (8, 7, 6, 5):
        yield dict(policy="sibling", width=width)
    for width in (7, 6, 5):
        yield dict(policy="frontier", width=width)
    for policy in ("late", "late_tail", "sparse", "single", "tail"):
        for k in (0, 1):
            yield dict(policy=policy, width=8, dec_k=k)


def calibrate(w, df, tok, dest):
    from inkling2_calibration import PROMPTS, timed
    from inkling2_opt_eval import warmup

    from lcs.engines.inkling2_prefill import prefill

    prefix = [prefill(w, template(tok, s), features=True) for s in PROMPTS]
    ar = make(w, df, "A", {})
    warmup(ar, prefix[0])
    refs = [timed(ar, p, 97) for p in prefix]
    dump(dest / "calib-reference.json", refs)
    del ar
    data = []
    for ix, rule in enumerate(candidates()):
        free()
        side = "D" if rule["policy"] == "df" else "H"
        e = make(w, df, side, rule)
        warmup(e, prefix[0])
        rows = [timed(e, p, 97) for p in prefix]
        dump(dest / f"calib-{ix}.json", rows)
        assert all(
            r["tokens"] == t["tokens"] for r, t in zip(rows, refs, strict=True)
        ), rule
        row = describe(rule, rows)
        print("Calibration", row, flush=True)
        data.append(row)
        dump(dest / "calibration.json", data)
        del e
    ret = {}
    for side in "DH":
        options = [r for r in data if (r["rule"]["policy"] == "df") == (side == "D")]
        if side == "H":
            options = [r for r in options if r["head_offered"] and r["head_hits"]]
        ret[side] = min(options, key=lambda r: r["cost_ms"])["rule"]
    dump(
        dest / "policy.json",
        dict(
            D=ret["D"],
            H=ret["H"],
            L=dict(policy="tail", dec_k=0),
            target=CFG,
            prompts=PROMPTS,
        ),
    )
    print("FROZEN", ret)
    return ret


def work(a, w, tok, dest):
    from lcs.engines.inkling2_df import Drafter

    assert a.cases == "mini3" and w.layout.passes == 3
    df = Drafter(DRAFT, w, 4096)
    if a.stage == "probe":
        probe_set(w, df, tok, dest)
    elif a.stage in ("all", "check"):
        from inkling2_hybrid_checks import poison, wide_moe
        from inkling2_hybrid_eval import evaluate
        from inkling2_opt_checks import rollback

        free()
        wide_moe(w, CFG)
        poison(w, df, tok, dest, make, dict(policy="sibling", width=8), "H")
        free()
        poison(w, df, tok, dest, make, dict(policy="df", width=8), "D")
        free()
        poison(w, df, tok, dest, make, dict(policy="sparse", width=8), "H")
        free()
        rollback(w, tok, dest, CFG)
        free()
        if a.stage == "all":
            rules = calibrate(w, df, tok, dest)
            for side in "DH":
                rule = rules[side]
                if (
                    rule["width"] != 8
                    or rule["policy"] not in ("df", "sibling", "sparse")
                    or rule.get("dec_k", 0)
                ):
                    free()
                    poison(w, df, tok, dest, make, rule, side)
            free()
            evaluate(w, df, tok, dest, rules, make, free, instrument)
    else:
        raise ValueError(a.stage)


if __name__ == "__main__":
    run(parser().parse_args(), work)
