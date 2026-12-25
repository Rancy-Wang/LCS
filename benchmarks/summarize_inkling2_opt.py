"""Read only aggregate metadata, cycle statistics and paired measurements from the GPU runs."""

import csv
import hashlib
import json
import statistics as s
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def health(base):
    status = read(base / "exit.json")
    assert (
        status["returncode"] == 0
        and not status["external"]
        and not status["monitor_error"]
    )
    meta = read(base / "worker.json")
    before = read(base / "before.json")
    after = read(base / "after.json")
    for snap in before, after:
        assert snap["memory_used_mib"] <= 4 and not snap["selected_compute_apps"]
    return dict(
        path=base.name,
        head=meta["git"]["head"],
        uuid=meta["uuid"],
        pid=status["pid"],
        rc=status["returncode"],
        versions=meta["versions"],
        end_mib=after["memory_used_mib"],
    )


def validations(folder):
    f = read(folder / "hf-check.json")
    changes = [dict(length=u["length"], **m) for u in f for m in u["mismatches"]]
    costs = read(folder / "cost.json")
    latency = {k: s.median(v) for k, v in costs.items()}
    verified = read(folder / "lcs.json")
    assert len(verified) == 10
    cyc = [c for row in verified for c in row["cycles"]]
    assert all(
        sum(c["emit"] for c in row["cycles"]) == len(row["tokens"]) - 1
        for row in verified
    )
    result = dict(
        config=read(folder / "config.json"),
        n=sum(u["n"] for u in f),
        free_identical=sum(u["expected"] == u["free"] for u in f),
        mae=s.mean(u["mae"] for u in f),
        max_abs=max(u["max_abs"] for u in f),
        mean_kl=s.mean(u["kl"] for u in f),
        differences=changes,
        costs=costs,
        median_ms=latency,
        speed=latency["old"] / latency["new"],
        n_cycles=len(cyc),
        n_tokens=sum(c["emit"] for c in cyc),
        n_archive=sum(c["archive"] for c in cyc),
        n_rejections=sum(c["emit"] < c["width"] for c in cyc),
        n_pivot=sum(c["pivot"] > 0 for c in cyc),
        peak=read(folder / "peak.json"),
    )
    path = folder / "variation.json"
    if path.exists():
        result["control"] = {
            k: dict(
                mae=s.mean(u["mae"] for u in group),
                kl=s.mean(u["kl"] for u in group),
                changes=sum(u["changes"] for u in group),
            )
            for k, group in read(path).items()
        }
        result["screen"] = read(folder / "screen.json")
    return result


def profile(folder, side):
    runs = read(folder / f"{side}-profile.json")
    plain, prof = runs["plain"], runs["profile"]
    for p, q in zip(plain, prof, strict=True):
        assert all(p[k] == q[k] for k in ["tokens", "stats", "bucket"])
    flat = [t for c in plain for t in c["tokens"]]
    assert (
        read(folder / f"pair-86-{'OAB'.index(side)}.json")["tokens"][1 : 1 + len(flat)]
        == flat
    )
    assert all(abs(sum(c["operators_ms"].values()) - c["gpu_ms"]) < 0.05 for c in prof)

    def breakdown(label):
        return {
            key: s.mean(c[label].get(key, 0) for c in prof)
            for key in sorted(set().union(*(c[label] for c in prof)))
        }

    return dict(
        cycles=len(prof),
        emit=len(flat),
        segments=prof[0]["segments"],
        plain_ms=s.mean(c["wall_ms"] for c in plain),
        wall_ms=s.mean(c["wall_ms"] for c in prof),
        gpu_ms=s.mean(c["gpu_ms"] for c in prof),
        replay_cpu_ms=s.mean(c["replay_cpu_ms"] for c in prof),
        operators_ms=breakdown("operators_ms"),
        phases_ms=breakdown("phases_ms"),
        buckets={
            k: dict(n=len(v), ms=s.mean(v))
            for k in sorted({c["bucket"] for c in plain})
            if (v := [c["wall_ms"] for c in plain if c["bucket"] == k])
        },
    )


def evaluation(f, case, r, table, trace):
    rec = {k: [] for k in "OAB"}
    diffs = {}
    controls = {k: [] for k in "OA"}
    ids = [86, 35, 128, 155, 24]
    by_id = {}
    for i in ids:
        det = read(f / f"det-{i}.json")
        first = {}
        for j, key in enumerate("OABBAO"):
            path = f / f"pair-{i}-{j}.json"
            d = read(path)
            assert (i, j, key, det["ids"]) == (
                d["id"],
                d["order"],
                d["side"],
                d["prompt"],
            )
            assert (
                d["n"] == len(d["tokens"]) <= 1024
                and 199999 not in d["tokens"]
                and 200006 not in d["tokens"][:-1]
            )
            assert (d["tokens"][-1] == 200006 and d["stop"] == "eos") or (
                d["n"] == 1024 and d["stop"] == "cap"
            )
            assert first.setdefault(key, d["tokens"]) == d["tokens"]
            if key != "O":
                assert det["tokens"] == d["tokens"]
            c = d["cycles"]
            if key == "B":
                assert sum(z["emit"] for z in c) == d["n"] - 1
            rec[key].append(d)
            table.append(
                dict(
                    case=case,
                    R=r,
                    id=i,
                    level=d["level"],
                    order=j,
                    method=key,
                    n=d["n"],
                    stop=d["stop"],
                    prompt_length=len(d["prompt"]),
                    prefill_s=d["prefill"],
                    decode_s=d["decode"],
                    e2e_s=d["e2e"],
                    decode_tps=(d["n"] - 1) / d["decode"],
                    e2e_tps=d["n"] / d["e2e"],
                    cycles=len(c) or d["n"] - 1,
                    gamma=(d["n"] - 1) / len(c) if c else 1,
                    raw_sha256=digest(path),
                )
            )
        by_id[i] = {k: len(v) for k, v in first.items()}
        ctrl = read(f / f"control-{i}.json")
        assert ctrl["identical"] == (first["O"] == first["A"])
        if not ctrl["identical"]:
            d = read(f / f"old-diff-{i}.json")
            k = d["index"]
            assert d["prefix"] == first["O"][:k] == first["A"][:k]
            assert (
                first["O"][k] != first["A"][k] and d["evidence"][0] == d["evidence"][1]
            )
            diffs[i] = k
            trace[f"{case}/{i}"] = dict(position=k, **d["evidence"][0])
        for row in ctrl["measurements"]:
            controls[row["side"]].append(row)
    forced = {
        k: sum(row["ms"] for row in arr) / sum(row["n"] for row in arr)
        for k, arr in controls.items()
    }
    totals = {}
    for key, arr in rec.items():
        n = sum(d["n"] for d in arr) // 2
        de = sum(d["decode"] for d in arr) / 2
        ee = sum(d["e2e"] for d in arr) / 2
        totals[key] = dict(
            n=n,
            eos=sum(d["stop"] == "eos" for d in arr) // 2,
            prefill_s=sum(d["prefill"] for d in arr) / 2,
            decode_s=de,
            e2e_s=ee,
            decode_tps=(n - 5) / de,
            e2e_tps=n / ee,
            decode_ms=1000 * de / (n - 5),
        )
    cycles = [c for d in rec["B"] for c in d["cycles"]]
    emit = sum(c["emit"] for c in cycles)
    assert emit == 2 * (totals["B"]["n"] - 5)
    accepts = []
    for j in range(1, r):
        offered = sum(c["width"] > j for c in cycles)
        hits = sum(c["edge"] >= j for c in cycles)
        delivered = sum(c["emit"] > j for c in cycles)
        accepts.append(
            dict(
                j=j,
                offered=offered,
                matched=hits,
                delivered=delivered,
                hit_rate=hits / offered if offered else None,
                delivered_rate=delivered / offered if offered else None,
            )
        )
    gains = {}
    for m in ("decode_tps", "e2e_tps"):
        gains[m] = dict(
            ar_gain=totals["A"][m] / totals["O"][m],
            paired_gain=totals["B"][m] / totals["A"][m],
            vs_fastest_ar=totals["B"][m] / max(totals["O"][m], totals["A"][m]),
        )
    return dict(
        totals=totals,
        paired=gains,
        control_ms=forced,
        control_gain=forced["O"] / forced["A"],
        lengths=by_id,
        legacy_first_diff=diffs,
        cycles_2x=len(cycles),
        gamma=emit / len(cycles),
        ms_cycle=2000 * totals["B"]["decode_s"] / len(cycles),
        width=s.mean(c["width"] for c in cycles),
        w1=sum(c["width"] == 1 for c in cycles) / len(cycles),
        acceptance_2x=accepts,
        profiles={k: profile(f, k) for k in "OAB"},
    )


def report(root, micro, verify, calib, quick, out):
    dirs = [root / p for p in (micro, verify, calib, quick)]
    meta = list(map(health, dirs))
    assert len({x["uuid"] for x in meta}) == len({x["head"] for x in meta[1:]}) == 1
    m, v, c, q = dirs
    order = ("mini3", "var3", "var4", "var5")
    verify_cases = [case for case in order if (v / case).is_dir()]
    eval_cases = [case for case in order if (q / case).is_dir()]
    assert verify_cases and eval_cases
    summary = dict(
        runs=meta,
        cases=eval_cases,
        controls=read(m / "operators.json"),
        micro_op_us=read(m / "latency.json"),
        verification={case: validations(v / case) for case in verify_cases},
    )
    table = []
    evidence = {}
    for case in eval_cases:
        model_info = read(v / case / "model.json")
        r = model_info["R"]
        for src in (c, q):
            assert read(src / case / "model.json") == model_info
            assert read(src / case / "config.json") == read(v / case / "config.json")
        rules = read(c / case / "calibration.json")
        pol = read(q / case / "frozen.json")
        assert len(rules) == (8 if r == 3 else 12) and all(a["ok"] for a in rules)
        assert (
            pol["policy"]
            == read(c / case / "policy.json")
            == dict(R=r, **min(rules, key=lambda a: a["cost_ms"]))
        )
        assert pol["sha"] == digest(c / case / "policy.json")
        summary[case] = dict(
            frozen=pol,
            calibration=rules,
            peak_gib=[read(d / case / "peak.json") for d in (c, q)],
            **evaluation(q / case, case, r, table, evidence),
        )
    assert len(table) == 30 * len(eval_cases)
    out.mkdir(parents=True, exist_ok=True)
    output(out / "summary.json", summary)
    output(out / "legacy-differences.json", evidence)
    with (out / "pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print("OK", len(table), len(evidence))


if __name__ == "__main__":
    report(Path(sys.argv[1]), *sys.argv[2:6], Path(sys.argv[6]))
