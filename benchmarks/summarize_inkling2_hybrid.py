"""Reject incomplete or unpaired runs and export just the small aggregate artifacts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

SIDES = "ALDH"
ORDER = SIDES + SIDES[::-1]
QUESTIONS = (86, 35, 128, 155, 24)


def load(path):
    return json.loads(path.read_text())


def digest(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


def stats(side, rows):
    n = sum(x["n"] for x in rows)
    t = n - len(rows)
    reps = len(rows)
    turns = [c for x in rows for c in x["cycles"]]
    if side != "A":
        assert sum(c["emit"] for c in turns) == t
    count = len(turns) if turns else t
    assert count > 0
    accepted = t - count
    heads = accepted if side == "L" else sum(c.get("head_hits", 0) for c in turns)
    tails = sum(c.get("tail_hits", 0) for c in turns)
    assert heads + tails == accepted
    offered = sum(
        c["width"] - 1 if side == "L" else c.get("head_offered", 0) for c in turns
    )
    tail_offered = sum(c["width"] - 1 for c in turns) - offered
    assert 0 <= heads <= offered and 0 <= tails <= tail_offered
    secs = {k: sum(x[k] for x in rows) for k in ("prefill", "decode", "e2e")}
    return dict(
        side=side,
        requests=reps,
        total_tokens=n,
        total_decode_tokens=t,
        prefill_ms=secs["prefill"] * 1000 / reps,
        decode_ms=secs["decode"] * 1000 / reps,
        e2e_ms=secs["e2e"] * 1000 / reps,
        decode_tps=t / secs["decode"],
        e2e_tps=n / secs["e2e"],
        cycle_ms=secs["decode"] * 1000 / count,
        cycles=count,
        gamma=t / count,
        accepted=accepted,
        head_offered=offered,
        head_hits=heads,
        tail_offered=tail_offered,
        tail_hits=tails,
        head_share=heads / accepted if accepted else 0,
        head_rate=heads / offered if offered else None,
        tail_rate=tails / tail_offered if tail_offered else None,
        recovery=sum(c["next_width"] > 1 for c in turns),
        archive=sum(c["archive"] for c in turns),
    )


def compare(rows):
    grouped = {s: stats(s, [r for r in rows if r["side"] == s]) for s in SIDES}
    for x in grouped.values():
        for y in "AD":
            for kind in ("decode", "e2e"):
                x[f"{kind}_vs_{y}"] = x[kind + "_tps"] / grouped[y][kind + "_tps"]
    return grouped


def profile(result):
    raw = result["plain"]
    obs = result["profile"]
    assert [x["tokens"] for x in raw] == [x["tokens"] for x in obs]

    def combine(field):
        return {
            k: mean(r[field].get(k, 0) for r in obs)
            for k in sorted({k for r in obs for k in r[field]})
        }

    op = combine("ops")
    p = combine("phases")
    return dict(
        steps=len(obs),
        plain_ms=mean(r["wall_ms"] for r in raw),
        instrumented_ms=mean(r["wall_ms"] for r in obs),
        gpu_ms=mean(r["gpu_ms"] for r in obs),
        host_submit_ms=mean(r["submit_ms"] for r in obs),
        df_ms=p.get("df", 0),
        context_ms=p.get("context", 0),
        target_shared_ms=sum(
            p.get(k, 0) for k in ("prelude", "core1", "core2", "core3", "target")
        ),
        extra_lcs_ms=sum(
            p.get(k, 0) for k in ("draft_pre", "early", "early_tail", "draft_coda")
        ),
        moe_ms=sum(v for k, v in op.items() if k.endswith(".moe")),
        peak=result["isolated_peak"],
        phases=p,
        ops=op,
    )


def collect(base):
    guard = load(base / "exit.json")
    assert (
        guard["returncode"] == 0
        and not guard["external"]
        and guard["monitor_error"] is None
    )
    end = load(base / "after.json")
    assert not end["selected_compute_apps"]
    dest = base / "mini3"
    worker = load(base / "worker.json")
    model = load(dest / "model.json")
    assert (
        model["gpu"] == worker["uuid"]
        and model["git"] == worker["git"]["head"]
        and model["R"] == 3
    )
    info = load(dest / "paired.json")
    assert (
        tuple(info["indices"]) == QUESTIONS
        and info["budget"] == 1024
        and info["eos"] == 200006
        and info["effort"] == 0.2
    )
    assert (
        hashlib.sha256((dest / "policy.json").read_bytes()).hexdigest()
        == info["policy"]
    )
    policy = load(dest / "policy.json")
    pairs = []
    timed = []
    for idx in QUESTIONS:
        rows = []
        expected = None
        for det, order in ((1, SIDES), (0, ORDER)):
            for j, s in enumerate(order):
                x = load(dest / f"q{idx}-{det}-{j}-{s}.json")
                assert (x["det"], x["side"], x["idx"], x["order"]) == (det, s, idx, j)
                assert (
                    x["n"] == len(x["tokens"])
                    and 199999 not in x["tokens"]
                    and 200006 not in x["tokens"][:-1]
                )
                assert (x["stop"] == "eos" and x["tokens"][-1] == 200006) or (
                    x["stop"] == "cap" and x["n"] == 1024 and x["tokens"][-1] != 200006
                )
                actual = (x["prompt"], x["tokens"], x["stop"])
                if expected is None:
                    expected = actual
                assert actual == expected
                if not det:
                    rows.append(x)
        timed.extend(rows)
        for s, y in compare(rows).items():
            times = [r for r in rows if r["side"] == s]
            pairs.append(
                dict(
                    index=idx,
                    prompt_n=len(expected[0]),
                    n=len(expected[1]),
                    stop=expected[2],
                    **y,
                    decode1_ms=1000 * times[0]["decode"],
                    decode2_ms=1000 * times[1]["decode"],
                    prompt_sha=digest(expected[0]),
                    token_sha=digest(expected[1]),
                )
            )
    overall = compare(timed)
    for s, y in overall.items():
        y["wins_vs_ar"] = sum(r["decode_vs_A"] > 1 for r in pairs if r["side"] == s)
        y["wins_vs_df"] = sum(r["decode_vs_D"] > 1 for r in pairs if r["side"] == s)
    trials = load(dest / "steady.json")
    prof = {k: profile(load(dest / f"q86-profile-{k}.json")) for k in SIDES}
    ablate = load(dest / "ablation.json")
    ablation = {k: mean(x[k] for x in ablate) for k in "DH"}
    ablation.update(pairs=len(ablate), delta=ablation["H"] - ablation["D"])
    tests = {}
    for path in [dest / "lcs.json", *sorted(dest.glob("poison-*.json"))]:
        checks = load(path)
        cycles = [s for x in checks for s in x["cycles"]]
        tests[path.stem] = dict(
            paths=len(checks),
            lengths=sorted({x["length"] for x in checks}),
            cycles=len(cycles),
            archives=sum(x["archive"] for x in cycles),
            pivots=sum(x["pivot"] for x in cycles),
            forced=sum(x.get("forced", x.get("mode") == "forced") for x in checks),
        )
        assert tests[path.stem]["forced"]
    assert tests["poison-H-sparse"]["archives"] and tests["lcs"]["archives"]
    summary = dict(
        run=str(base),
        git=model["git"],
        gpu=model["gpu"],
        host=end["host"],
        versions=worker["versions"],
        after_mib=end["memory_used_mib"],
        template=model["template"],
        model=model["model"],
        order=ORDER,
        config=info,
        policy=policy,
        calibration=load(dest / "calibration.json"),
        steady_ms=trials,
        steady_median=median(trials),
        strict_runs=len(QUESTIONS) * len(SIDES),
        fast_runs=len(timed),
        equality=True,
        checks=tests,
        context_errors={p.stem: load(p) for p in dest.glob("context-*.json")},
        allocated=load(dest / "joint-peak.json"),
        metrics=overall,
        profile=prof,
        head_ablation_ms=ablation,
    )
    sg = []
    for path in sorted(base.parent.glob("r1-sg-*")):
        if not path.is_dir():
            continue
        meta = load(path / "meta.json")
        err = [
            s
            for s in (path / "worker.log").read_text().splitlines()
            if s.startswith("ValueError:")
        ]
        sg.append(
            dict(
                job=path.name,
                head=meta["source"]["head"],
                version=meta["version"],
                torch=meta["torch"],
                options=meta["options"],
                error=err[-1] if err else None,
            )
        )
    summary["upstream"] = sg
    return summary, pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    a = parser.parse_args()
    summary, pairs = collect(a.job)
    report = a.job / "report"
    report.mkdir(exist_ok=True)
    (report / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (report / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    for key, x in summary["metrics"].items():
        print(
            key,
            *(
                round(x[k], 4)
                for k in (
                    "decode_tps",
                    "e2e_tps",
                    "decode_vs_A",
                    "decode_vs_D",
                    "gamma",
                )
            ),
        )


if __name__ == "__main__":
    main()
