"""Out-of-sample configuration freeze, five paired requests and q86 profiling."""

import gc
import json
import time
from collections import defaultdict

from inkling2_run import dump, probe, sha, template


def read(p):
    return json.loads(p.read_text())


def checked(a, dest):
    current = read(dest / "model.json")
    for root in [a.checks] + ([a.policy] if a.policy else []):
        status = read(root / "exit.json")
        assert (
            status["returncode"] == 0
            and not status["external"]
            and not status["monitor_error"]
        )
        assert read(root / "after.json")["memory_used_mib"] <= 4
        assert read(root / dest.name / "model.json") == current
    src = a.checks / dest.name
    assert len(read(src / "lcs.json")) == 10 and len(read(src / "hf-check.json")) == 7
    assert len(read(src / "cost.json")["new"]) == 3
    cfg = read(src / "config.json")
    dump(dest / "config.json", cfg)
    if a.policy:
        for case in ("var3", "var4", "var5"):
            assert read(a.policy / case / "policy.json")["ok"]
        assert cfg == read(a.policy / dest.name / "config.json")
    return cfg


def calibrate(a, w, tok, dest):
    import torch
    from inkling2_calibration import PROMPTS, timed

    from lcs.engines.inkling2_engine import prefill
    from lcs.engines.inkling2_fast import FastEngine, FastLCS

    assert w.layout.varloop and not a.policy
    cfg = checked(a, dest)
    prefixes = [prefill(w, template(tok, p)) for p in PROMPTS]
    ar = FastEngine(w, det=False, **cfg)
    ar.capture(prefixes[0])
    timed(ar, prefixes[0], 9)
    targets = [timed(ar, pf) for pf in prefixes]
    dump(dest / "ar-calibration.json", targets)
    del ar
    opts = ["tail", "single", "sparse", "dense"] + (
        ["pivot2", "start2"] if w.layout.passes > 3 else []
    )
    rows = []
    for k in (0, 1):
        for name in opts:
            gc.collect()
            torch.cuda.empty_cache()
            e = FastLCS(w, det=False, **cfg, policy=name, dec_k=k)
            e.capture(prefixes[0])
            timed(e, prefixes[0], 9)
            meas = [timed(e, pf) for pf in prefixes]
            ok = all(t["tokens"] == v["tokens"] for t, v in zip(targets, meas))
            stats = [c for v in meas for c in v["cycles"]]
            cycles = len(stats)
            emitted = sum(len(v["tokens"]) - 1 for v in meas)
            ms = sum(v["seconds"] for v in meas) * 1000
            assert emitted == sum(c["emit"] for c in stats)
            item = dict(
                policy=name,
                dec_k=k,
                ok=ok,
                cycles=cycles,
                delivered=emitted,
                narrow=sum(c["width"] == 1 for c in stats),
                gamma=emitted / cycles,
                cycle_ms=ms / cycles,
                cost_ms=ms / emitted,
            )
            rows.append(item)
            dump(dest / f"{name}-{k}.json", meas)
            dump(dest / "calibration.json", rows)
            print("Calibration", item)
            del e
    assert all(row["ok"] for row in rows)
    best = min(rows, key=lambda r: r["cost_ms"])
    dump(dest / "policy.json", dict(R=w.layout.passes, **best))
    print("Frozen", best, sha(dest / "policy.json"))


def engine(side, w, cfg, rule, **kwargs):
    from lcs.engines.inkling2_engine import Engine
    from lcs.engines.inkling2_fast import FastEngine, FastLCS

    if side == "O":
        return Engine(w, **kwargs)
    if side == "A":
        return FastEngine(w, **cfg, **kwargs)
    assert side == "B"
    return FastLCS(w, **cfg, **rule, **kwargs)


def warmup(e, pf):
    e.capture(pf)
    e.start(pf, 128)
    for _ in range(8):
        e.replay()
        e.read()


def diagnose(left, right, pf, u, v, path):
    """Regenerate the common prefix twice. No state from the timed run is reused."""
    from bench_inkling2_math500 import BUDGET
    from bench_inkling2_opt import difference

    i = next(k for k, (a, b) in enumerate(zip(u, v)) if a != b)
    assert i > 0

    def replay(e, seq):
        e.start(pf, BUDGET)
        deliver = [int(e.tokens[0])]
        while len(deliver) <= i:
            e.replay()
            start = len(deliver)
            deliver += e.read()
        assert deliver[: i + 1] == seq[: i + 1]
        return e.logits[i - start].clone()

    evidence = [difference(replay(left, u), replay(right, v)) for _ in range(2)]
    dump(path, dict(index=i, prefix=u[:i], evidence=evidence))
    assert evidence[0] == evidence[1]
    return i


def forced_control(old, new, pf, tokens):
    """Keep prompt, token IDs, step count and forced input cost the same."""
    import torch

    assert len(tokens) > 1
    inputs = tokens[: min(64, len(tokens) - 1)]
    rows = []
    for side in "OAAO":
        e = old if side == "O" else new
        e.start(pf, len(inputs) + 1)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        for token in inputs:
            e.tokens.fill_(token)
            e.replay()
            e.read()
        torch.cuda.synchronize()
        rows.append(
            dict(side=side, n=len(inputs), ms=1000 * (time.perf_counter() - tic))
        )
    return rows


def quick(a, w, tok, dest):
    import torch
    from bench_inkling2_math500 import BUDGET, FIVE, frozen, measure, samples

    from lcs.engines.inkling2_engine import prefill

    cfg = checked(a, dest)
    rule = frozen(a, w, dest)
    data = samples()
    warm = prefill(w, probe(tok, 0))
    models = {s: engine(s, w, cfg, rule, det=True) for s in "AB"}
    for e in models.values():
        warmup(e, warm)
    del e
    saved = {}
    for i in FIVE:
        ids = template(tok, data[i]["problem"])
        pf = prefill(w, ids)
        from inkling2_calibration import timed

        left = timed(models["A"], pf, BUDGET)["tokens"]
        right = timed(models["B"], pf, BUDGET)["tokens"]
        if left != right:
            diagnose(
                models["A"], models["B"], pf, left, right, dest / f"det1-diff-{i}.json"
            )
            raise AssertionError(("DET1", i))
        assert 199999 not in left and (len(left) == BUDGET or left[-1] == 200006)
        assert (
            models["A"].host_length
            == models["B"].host_length
            == len(ids) + len(left) - 1
        )
        saved[i] = left
        dump(dest / f"det-{i}.json", dict(ids=ids, tokens=left))
        print("DET1", i, len(left))
    del models
    gc.collect()
    torch.cuda.empty_cache()

    models = {s: engine(s, w, cfg, rule, det=False) for s in "OAB"}
    for e in models.values():
        warmup(e, warm)
    del e
    for i in FIVE:
        output = {}
        for order, side in enumerate("OABBAO"):
            row = measure(models[side], tok, data[i]["problem"])
            row.update(
                id=i,
                level=data[i]["level"],
                uid=data[i]["unique_id"],
                order=order,
                side=side,
            )
            dump(dest / f"pair-{i}-{order}.json", row)
            assert row["prompt"] == template(tok, data[i]["problem"])
            tokens = row["tokens"]
            assert output.setdefault(side, tokens) == tokens
            print(
                "Pair",
                i,
                order,
                side,
                len(tokens),
                row["stop"],
                round(row["decode"], 4),
            )
        pf = prefill(w, row["prompt"])
        if output["A"] != output["B"]:
            diagnose(
                models["A"],
                models["B"],
                pf,
                output["A"],
                output["B"],
                dest / f"det0-diff-{i}.json",
            )
            raise AssertionError(("DET0", i))
        assert output["A"] == saved[i]
        matched = output["O"] == output["A"]
        if not matched:
            diagnose(
                models["O"],
                models["A"],
                pf,
                output["O"],
                output["A"],
                dest / f"old-diff-{i}.json",
            )
        ctrl = forced_control(models["O"], models["A"], pf, output["A"])
        dump(dest / f"control-{i}.json", dict(identical=matched, measurements=ctrl))
    del models, pf
    gc.collect()
    torch.cuda.empty_cache()
    profile(a, w, tok, dest)


def profile(a, w, tok, dest):
    import torch
    from bench_inkling2_math500 import BUDGET, frozen, samples

    from lcs.engines.inkling2_engine import prefill

    cfg = checked(a, dest)
    rule = frozen(a, w, dest)
    ids = template(tok, samples()[86]["problem"])
    pf = prefill(w, ids)

    def event(ext=False):
        return torch.cuda.Event(enable_timing=True, external=ext)

    for side in "OAB":
        marks = defaultdict(list)

        def tap(phase, label):
            if torch.cuda.is_current_stream_capturing():
                ev = event(True)
                marks[getattr(e, "slots", 1)].append((phase, label, ev))
                ev.record()

        result = {}
        for instrument in (False, True):
            e = engine(
                side, w, cfg, rule, det=False, profile=tap if instrument else None
            )
            warmup(e, pf)
            e.start(pf, BUDGET)
            rows = []
            for _ in range(16):
                bucket = getattr(e, "bucket", 1)
                before = event()
                after = event()
                stats = []
                torch.cuda.synchronize()
                tic = time.perf_counter()
                if instrument:
                    before.record()
                    submit = time.perf_counter()
                e.replay()
                if instrument:
                    host = 1000 * (time.perf_counter() - submit)
                    after.record()
                got = e.read(stats)
                torch.cuda.synchronize()
                wall = 1000 * (time.perf_counter() - tic)
                row = dict(bucket=bucket, tokens=got, stats=stats, wall_ms=wall)
                if instrument:
                    pieces = marks[bucket]
                    assert pieces
                    op = defaultdict(float)
                    phases = defaultdict(float)
                    op["entry"] = before.elapsed_time(pieces[0][2])
                    for (phase, label, u), (_, _, v) in zip(
                        pieces, pieces[1:] + [("", "", after)]
                    ):
                        elapsed = u.elapsed_time(v)
                        op[label] += elapsed
                        phases[phase] += elapsed
                    row.update(
                        gpu_ms=before.elapsed_time(after),
                        replay_cpu_ms=host,
                        segments=len(e.graph.parts) + 1 if side == "O" else 1,
                        operators_ms=dict(op),
                        phases_ms=dict(phases),
                    )
                rows.append(row)
                if 200006 in got:
                    break
            result["profile" if instrument else "plain"] = rows
            e = None
            gc.collect()
            torch.cuda.empty_cache()
        for p, q in zip(result["plain"], result["profile"], strict=True):
            assert all(p[k] == q[k] for k in ("bucket", "tokens", "stats"))
        flat = [i for row in result["plain"] for i in row["tokens"]]
        path = dest / f"pair-86-{'OAB'.index(side)}.json"
        if path.exists():
            assert flat == read(path)["tokens"][1 : len(flat) + 1]
        dump(dest / f"{side}-profile.json", dict(ids=ids, **result))
        print(
            "Profile",
            side,
            len(flat),
            [sum(d["wall_ms"] for d in l) / len(l) for l in result.values()],
        )
