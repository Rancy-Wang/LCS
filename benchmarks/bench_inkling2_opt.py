"""A10 single-card controls and five-question VarLoop evaluation."""

import statistics
import time
from pathlib import Path

from inkling2_run import LENGTHS, dump, parser, probe, run


def snapshots(y):
    vals, ids = y.float().topk(8)
    return dict(
        top_ids=ids.tolist(), top_logits=vals.tolist(), margin=float(vals[0] - vals[1])
    )


def difference(a, b):
    import torch

    ids = torch.stack((a.argmax(), b.argmax()))
    x, y = a[ids], b[ids]

    # Distances are measured at BF16 precision on the final logits.
    def order(t):
        v = t.bfloat16().view(torch.int16).int()
        return torch.where(v < 0, -32768 - v, v)

    return dict(
        reference=snapshots(a),
        candidate=snapshots(b),
        ids=ids.tolist(),
        ref_pair=x.tolist(),
        candidate_pair=y.tolist(),
        ulp=(order(x) - order(y)).abs().tolist(),
    )


def check_hf(a, w, tok, dest, cfg):
    import torch
    from check_inkling2 import reference

    from lcs.engines.inkling2_engine import prefill
    from lcs.engines.inkling2_fast import FastEngine

    reference(None, w.layout, tok, dest, a)
    e = FastEngine(w, det=True, **cfg)
    checks = []
    for key in LENGTHS:
        ref = torch.load(dest / f"hf-{key}.pt", weights_only=True)
        pf = prefill(w, ref["ids"])
        target = ref["logits"].cuda()
        if not e.graphs:
            e.capture(pf)
        e.start(pf, 32)
        y = [pf["logits"][0].float()]
        ids = target.argmax(-1).tolist()
        for token in ids[:-1]:
            e.tokens.fill_(token)
            e.replay()
            y.append(e.logits[0].clone())
        z = torch.stack(y)
        assert z.isfinite().all()
        err = (z - target).abs()
        bad = (z.argmax(1) != target.argmax(1)).nonzero().flatten().tolist()
        mismatches = [dict(index=i, **difference(target[i], z[i])) for i in bad]
        e.start(pf, 32)
        free = [int(e.tokens[0])]
        while len(free) < 32 and free[-1] not in (199999, 200006):
            e.replay()
            free += e.read()
        assert free and 199999 not in free
        row = dict(
            length=len(ref["ids"]),
            expected=ids,
            free=free,
            text=tok.decode(free),
            n=len(ids),
            mae=float(err.mean()),
            max_abs=float(err.max()),
            rmse=float(err.square().mean().sqrt()),
            step_mae=err.mean(-1).tolist(),
            top8=float(
                (z.topk(8).indices == target.argmax(1)[:, None]).any(1).float().mean()
            ),
            mismatches=mismatches,
        )
        checks.append(row)
        print(
            "HF",
            key,
            "MAE",
            round(row["mae"], 4),
            "abs",
            round(row["max_abs"], 4),
            "free",
            free == ids,
            "different",
            [(i["index"], round(i["reference"]["margin"], 4)) for i in mismatches],
        )
        dump(dest / "hf-check.json", checks)
    n = sum(row["n"] for row in checks)
    diffs = [m for row in checks for m in row["mismatches"]]
    print(
        "HF total",
        n,
        len(diffs),
        "high margin",
        sum(m["reference"]["margin"] > 1.0 for m in diffs),
    )
    assert statistics.mean(r["mae"] for r in checks) < 0.5 and all(
        m["reference"]["margin"] <= 1.0 for m in diffs
    )
    assert len(diffs) <= 0.05 * n


def time_decode(e, pf, n=128, trial=3):
    import torch

    e.capture(pf)
    times = []
    for _ in range(trial):
        e.start(pf, n + 1)
        for _ in range(8):
            e.replay()
            e.read()
        e.start(pf, n + 1)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            e.replay()
            e.read()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000 / n)
    return times


def cost(w, tok, dest, cfg):
    from lcs.engines.inkling2_engine import Engine, prefill
    from lcs.engines.inkling2_fast import FastEngine

    pf = prefill(w, probe(tok, 2048))
    rows = {}
    for key in ("old", "new"):
        engine = (
            Engine(w, det=False) if key == "old" else FastEngine(w, det=False, **cfg)
        )
        rows[key] = time_decode(engine, pf)
        print("Cost", key, rows[key])
        del engine
    dump(dest / "cost.json", rows)


def verify(a, w, tok, dest):
    from inkling2_opt_checks import rollback

    cfg = dict(aligned=True, splits=a.splits, ns=a.ns)
    dump(dest / "config.json", cfg)
    check_hf(a, w, tok, dest, cfg)
    cost(w, tok, dest, cfg)
    rollback(w, tok, dest, cfg)


def tune(a, w, tok, dest):
    from inkling2_calibration import timed

    from lcs.engines.inkling2_engine import Engine, prefill
    from lcs.engines.inkling2_fast import FastEngine, FastLCS

    pf = prefill(w, probe(tok, 2048))
    rows = []
    for cfg in [None] + [
        dict(splits=s, aligned=al, ns=n)
        for s, n, al in [
            (1, 8, True),
            (2, 8, True),
            (4, 8, True),
            (2, 8, False),
            (2, 16, True),
        ]
    ]:
        e = Engine(w, det=False) if cfg is None else FastEngine(w, det=False, **cfg)
        times = time_decode(e, pf, 40, 2)
        row = dict(cfg=cfg, ar=times)
        print("Timing", row)
        del e
        if cfg is not None:
            e = FastLCS(w, policy="tail", det=False, **cfg)
            e.capture(pf)
            res = timed(e, pf, 65)
            print("LCS", len(res["cycles"]), res["seconds"] * 1000 / len(res["cycles"]))
            row["result"] = res
            del e
        rows.append(row)
        dump(dest / "tune.json", rows)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--splits", type=int, choices=[1, 2, 4, 8], default=2)
    p.add_argument("--ns", type=int, choices=[8, 16], default=8)
    p.add_argument("--checks", type=Path)
    p.add_argument("--policy", type=Path)
    a = p.parse_args()
    assert not a.native
    if a.stage == "micro":
        from inkling2_opt_probes import micro

        run(a, micro)
    elif a.stage == "tune":
        run(a, tune)
    elif a.stage == "verify":
        assert a.reuse
        run(a, verify)
    else:
        from inkling2_opt_eval import calibrate, profile, quick

        assert a.cases == "var3,var4,var5" and a.checks
        run(a, {"calibrate": calibrate, "quick": quick, "profile": profile}[a.stage])
