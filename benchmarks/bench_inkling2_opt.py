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


def reference_variation(w, dest):
    # Isolate two normal BF16 choices, each with the original independent
    # engine. No optimized kernel or speculative state participates here.
    import torch

    from lcs.engines.inkling2_engine import Engine, dense, prefill

    def fp32_pv(length, q, rel, sink, cache, ver, local):
        end = length + 1
        n = min(1024, end) if local else end
        pos = torch.arange(end - n, length, device=q.device)
        idx = pos % 1024 if local else pos
        kv = torch.cat((cache.index_select(1, idx), ver[:, :1]), dim=1)
        k, v = kv.transpose(1, 2).repeat_interleave(3, dim=1).unbind(0)
        score = (q[0, :, None] @ k.transpose(1, 2)) * (128**-0.5)
        score[:, :, -min(1024, n) :] += rel[0, :, : min(1024, n)].flip(-1)[:, None]
        logits = torch.cat((score, sink[0, :, None, None]), dim=-1)
        return (
            (logits.float().softmax(-1)[..., :-1] @ v.float())
            .bfloat16()
            .reshape(1, 3072)
        )

    rows = {}
    for op in ["dense", "pv"]:
        e = Engine(w, det=True)
        if op == "dense":
            e.linear = dense
        else:
            e.attend = fp32_pv
        errors = []
        for key in LENGTHS:
            ref = torch.load(dest / f"hf-{key}.pt", weights_only=True)
            pf = prefill(w, ref["ids"])
            if e.graph is None:
                e.capture(pf)
            e.start(pf, 32)
            target = ref["logits"].cuda()
            y = [pf["logits"][0].float()]
            for token in target.argmax(-1).tolist()[:-1]:
                e.tokens.fill_(token)
                e.replay()
                y.append(e.logits[0].clone())
            errors.append(metrics(torch.stack(y), target))
        del e
        rows[op] = errors
        print(
            "Control",
            op,
            statistics.mean(r["mae"] for r in errors),
            sum(r["changes"] for r in errors),
            statistics.mean(r["kl"] for r in errors),
        )
        dump(dest / "variation.json", rows)
    return rows


def metrics(z, target):

    assert z.isfinite().all()
    errs = (z - target).abs()
    kl = (target.softmax(-1) * (target.log_softmax(-1) - z.log_softmax(-1))).sum(-1)
    return dict(
        mae=float(errs.mean()),
        max_abs=float(errs.max()),
        rmse=float(errs.square().mean().sqrt()),
        step_mae=errs.mean(-1).tolist(),
        changes=int((z.argmax(1) != target.argmax(1)).sum()),
        kl=float(kl.mean()),
        kl_max=float(kl.max()),
        top8=float(
            (z.topk(8).indices == target.argmax(1)[:, None]).any(1).float().mean()
        ),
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
            **metrics(z, target),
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
    mae = statistics.mean(r["mae"] for r in checks)
    print("Aggregate", mae, statistics.mean(r["kl"] for r in checks))
    if mae >= 0.5 or diffs:
        refs = reference_variation(w, dest)
        # Treat prompt as the unit: decode steps share the prompt cache.
        bound = max(
            statistics.mean(v["mae"] for v in group)
            + 2
            * statistics.stdev(
                v["mae"] - u["mae"] for v, u in zip(group, checks, strict=True)
            )
            / len(checks) ** 0.5
            for group in refs.values()
        )
        print("Screen", mae, bound)
        dump(dest / "screen.json", dict(mae=mae, reference_bound=bound))
        assert mae < 0.5 or mae <= bound
    assert all(m["reference"]["margin"] <= 1.0 for m in diffs)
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

    cfg = dict(
        aligned={"tile": True, "native": False, "warp": "warp"}[a.dense],
        tensor=a.tensor,
        splits=a.splits,
        ns=a.ns,
    )
    dump(dest / "config.json", cfg)
    from inkling2_opt_checks import inspect_rows

    inspect_rows(w, tok, dest, cfg)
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
    p.add_argument("--dense", choices=["tile", "native", "warp"], default="tile")
    p.add_argument("--tensor", action="store_true")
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
        from inkling2_run import CASES

        selected = a.cases.split(",")
        assert selected and set(selected) <= set(CASES) and a.checks
        run(a, {"calibrate": calibrate, "quick": quick, "profile": profile}[a.stage])
