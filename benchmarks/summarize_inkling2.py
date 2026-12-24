"""Compact summaries only. Leave all prompts, token IDs and traces beside the raw jobs."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def gate1(d):
    rows = read(d / "ar.json")
    err = [e for row in rows for e in row["mae"]]
    return dict(
        case=d.name,
        n=len(err),
        greedy=sum(r["expected"] == r["free"] == r["teacher"] for r in rows),
        mae=mean(err),
        step_max=max(err),
        abs_max=max(max(r["max_abs"]) for r in rows),
        exact=sum(max(r["max_abs"]) == 0 for r in rows),
        dequant=read(d / "dequant.json")["bad"],
        **(read(d / "peak.json") if (d / "peak.json").exists() else {}),
    )


def totals(rows):
    result = {k: sum(row[k] for row in rows) for k in ("n", "prefill", "decode", "e2e")}
    result.update(
        nreq=len(rows),
        capped=sum(r["stop"] == "cap" for r in rows),
        decode_tps=(result["n"] - len(rows)) / result["decode"],
        e2e_tps=result["n"] / result["e2e"],
    )
    return result


def interval(pairs, key):
    rng = random.Random(241224)

    def ratio(choices):
        return sum(a[key] for a, b in choices) / sum(b[key] for a, b in choices)

    groups = defaultdict(list)
    for a, b in pairs:
        groups[a["level"]].append((a, b))
    samples = sorted(
        ratio(
            [
                item
                for group in groups.values()
                for item in rng.choices(group, k=len(group))
            ]
        )
        for _ in range(10000)
    )
    return [samples[249], samples[9749]]


def math_result(d, matrix):
    rows = defaultdict(list)
    for f in d.glob("pair-*.json"):
        row = read(f)
        rows[row["id"]].append(row)
    assert len(rows) == 20
    pairs = []
    stats = []
    for idx, r in sorted(rows.items()):
        r.sort(key=lambda x: x["order"])
        assert "".join(v["side"] for v in r) == "ABBA"
        assert all(
            v["tokens"] == r[0]["tokens"]
            and v["prompt"] == r[0]["prompt"]
            and v["stop"] == r[0]["stop"]
            for v in r
        )
        pair = []
        for which in "AB":
            chosen = [v for v in r if v["side"] == which]
            one = {
                key: mean(v[key] for v in chosen)
                for key in ("prefill", "decode", "e2e")
            }
            one.update(id=idx, n=r[0]["n"], level=r[0]["level"], stop=r[0]["stop"])
            pair.append(one)
            matrix.append(dict(R=int(d.name[-1]), method=which, **one))
            if which == "B":
                for item in chosen:
                    assert sum(c["emit"] for c in item["cycles"]) == item["n"] - 1
                    stats.extend(item["cycles"])
        pairs.append(pair)
    ar, lv = [totals(x) for x in zip(*pairs)]
    result = dict(
        R=int(d.name[-1]),
        ar=ar,
        lcs=lv,
        exact_20=len(rows),
        gamma=mean(z["emit"] for z in stats),
        width=mean(z["width"] for z in stats),
        archive=sum(z["archive"] for z in stats),
        pivot=sum(z["pivot"] for z in stats),
        cycles=len(stats),
        rate=[],
    )
    for k in ("decode", "e2e"):
        result[k + "_speedup"] = ar[k] / lv[k]
        result[k + "_ci"] = interval(pairs, k)
        result[k + "_wins"] = sum(a[k] > b[k] for a, b in pairs)
    for j in range(1, result["R"]):
        eligible = sum(c["width"] > j and c["emit"] >= j for c in stats)
        accepted = sum(c["emit"] > j for c in stats)
        result["rate"].append(
            dict(
                position=j,
                trials=eligible,
                accepted=accepted,
                rate=accepted / eligible if eligible else None,
                coverage=eligible / len(stats),
            )
        )
    return result


def small_trace(d):
    trace = read(d / "mechanism.json")
    avg = defaultdict(list)
    for key, stats in trace["overlap"].items():
        left, right, layer = key.split("/")
        avg[left + "-" + right].append(stats["mean"])
        if layer == "L17":
            avg[left + "-" + right + "-L17"].append(stats["mean"])
    uniq = defaultdict(list)
    for key, stats in trace["unique"].items():
        slot, layer, t = key.split("/")
        uniq[t].append(stats["mean"])
    return dict(
        top1=trace["top1"],
        overlap={k: mean(v) for k, v in avg.items()},
        unique={k: mean(v) for k, v in uniq.items()},
        policy=read(d / "policy.json"),
        calibration=read(d / "calibration.json"),
    )


def profile(d):
    result = {}
    for name in ("ar", "lcs"):
        cycles = read(d / (name + "-profile.json"))["cycles"]
        per = {
            key: mean(z[key] for z in cycles)
            for key in [
                "wall_ms",
                "gpu_ms",
                "graph_gpu_ms",
                "graph_submit_cpu_ms",
                "segments",
            ]
        }
        for key in ("operators_ms", "phases_ms"):
            per[key] = {k: mean(z[key][k] for z in cycles) for k in cycles[0][key]}
        per["coda_incl_head_ms"] = sum(
            t
            for k, t in per["phases_ms"].items()
            if k in ("early", "early_tail", "draft_coda", "target")
        )
        result[name] = per
    return result


def main():
    p = argparse.ArgumentParser()
    for field in ("ar", "cost", "check", "calib", "math", "profile", "dest"):
        p.add_argument("--" + field, type=Path, required=True)
    a = p.parse_args()
    paths = [a.ar, a.cost, a.check, a.calib, a.math, a.profile]
    for d in paths:
        assert read(d / "exit.json")["returncode"] == 0
    result = dict(jobs={d.name: read(d / "worker.json")["git"]["head"] for d in paths})
    matrix = []
    for case in ("mini3", "var3", "var4", "var5"):
        cost = read(a.cost / case / "ar-cost.json")
        cost.pop("tokens")
        cost.pop("ids")
        item = result[case] = dict(
            ar=gate1(a.ar / case),
            cost=cost,
            det1=len(read(a.check / case / "lcs.json")),
        )
        if case.startswith("var"):
            item.update(
                mechanism=small_trace(a.calib / case),
                math=math_result(a.math / case, matrix),
                profile=profile(a.profile / case),
            )
    a.dest.mkdir(exist_ok=True)
    (a.dest / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (a.dest / "pairs.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=matrix[0], lineterminator="\n")
        w.writeheader()
        w.writerows(matrix)


if __name__ == "__main__":
    main()
