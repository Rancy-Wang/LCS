"""Paired, symmetric Mini timings. Exclude compilation and graph building."""

from inkling2_run import dump, probe, sha


def evaluate(w, df, tok, dest, rules, make, free, instrument):
    import torch
    from bench_inkling2_math500 import FIVE, TEST, measure, samples
    from bench_inkling2_opt import time_decode
    from inkling2_opt_eval import diagnose, warmup

    from lcs.engines.inkling2_prefill import prefill

    assert rules["D"]["policy"] == "df" and rules["H"]["policy"] != "df"
    data = samples()
    info = dict(
        indices=FIVE,
        sha=sha(TEST),
        policy=sha(dest / "policy.json"),
        eos=200006,
        effort=0.2,
        budget=1024,
    )
    dump(dest / "paired.json", info)
    pf = prefill(w, probe(tok, 2048))
    trials = time_decode(make(w, df, "A", {}), pf)
    dump(dest / "steady.json", trials)
    print("AR 2K", trials)
    del pf
    free()
    pf = prefill(w, probe(tok, 0), features=True)
    sides = "ALDH"
    engines = {k: make(w, df, k, rules.get(k, {}), det=True) for k in sides}
    for e in engines.values():
        warmup(e, pf)
        e.generate(probe(tok, 0), 16)
    print("Four engines ready", torch.cuda.memory_reserved() / 2**30)
    assert torch.cuda.max_memory_reserved() <= 70 * 2**30
    refs = {}
    for det in (True, False):
        for e in engines.values():
            e.det = det
        for idx in FIVE:
            for j, side in enumerate(sides if det else sides + sides[::-1]):
                e = engines[side]
                row = measure(e, tok, data[idx]["problem"])
                row.update(side=side, idx=idx, det=det, order=j)
                dump(dest / f"q{idx}-{int(det)}-{j}-{side}.json", row)
                expected = refs.setdefault(idx, row)
                assert row["prompt"] == expected["prompt"]
                if row["tokens"] != expected["tokens"]:
                    replay = prefill(w, row["prompt"], features=True)
                    if side != "A":
                        diagnose(
                            engines["A"],
                            e,
                            replay,
                            expected["tokens"],
                            row["tokens"],
                            dest / f"divergence-{idx}.json",
                        )
                    raise AssertionError((det, idx, side))
                assert row["stop"] == expected["stop"]
                print(
                    "pair",
                    int(det),
                    idx,
                    j,
                    side,
                    row["n"],
                    row["stop"],
                    round((row["n"] - 1) / row["decode"], 2),
                    flush=True,
                )
    peak = dict(
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    dump(dest / "joint-peak.json", peak)
    assert peak["reserved"] <= 70
    del engines, e, pf
    free()
    pf = prefill(w, refs[86]["prompt"], features=True)
    for k in sides:
        result = instrument(w, df, k, rules.get(k, {}), pf, cycles=24)
        seq = [v for r in result["plain"] for v in r["tokens"]]
        assert seq == refs[86]["tokens"][1 : len(seq) + 1]
        dump(dest / f"q86-profile-{k}.json", result)
    free()
    dump(dest / "ablation.json", overhead(w, df, rules["H"], pf, make))
    print("PASS paired & profile", flush=True)


def overhead(w, df, rule, pf, make):
    """Drop only the piggyback work. Replay identical heads/prefixes on D."""
    import time

    import torch
    from inkling2_opt_eval import warmup

    h = make(w, df, "H", rule)
    d = make(w, df, "D", dict(width=rule["width"]))
    for e in (d, h):
        warmup(e, pf)
    rows = []
    for order in ("DH", "HD"):
        h.start(pf, 1024)
        d.start(pf, 1024)
        for step in range(24):
            d.tokens.copy_(h.tokens)
            d.width.copy_(h.width)
            torch.cuda.synchronize()
            row = {"order": order, "step": step}
            emitted = {}
            for side in order:
                e = h if side == "H" else d
                tic = time.perf_counter()
                e.replay()
                emitted[side] = e.read()
                torch.cuda.synchronize()
                row[side] = (time.perf_counter() - tic) * 1000.0
            assert emitted["D"] == emitted["H"]
            row["tokens"] = emitted["D"]
            rows.append(row)
            if 200006 in row["tokens"]:
                break
    return rows
