"""VarLoop B=1 paired Math500. Indices and cap were fixed before calibration."""

import hashlib
import json
import time
from pathlib import Path

from inkling2_run import H, dump, parser, probe, run, sha, template

TEST = (
    H
    / ".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"
)
ALL = (
    24,
    35,
    86,
    95,
    128,
    148,
    155,
    180,
    217,
    232,
    243,
    262,
    376,
    416,
    420,
    430,
    450,
    454,
    461,
    487,
)
FIVE = (86, 35, 128, 155, 24)
BUDGET = 1024


def samples():
    assert (
        sha(TEST) == "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
    )
    data = list(map(json.loads, TEST.read_text().splitlines()))
    assert len(data) == 500
    picked = []
    for level in range(1, 6):
        choose = [i for i, x in enumerate(data) if x["level"] == level]
        picked.extend(
            sorted(
                choose,
                key=lambda i: hashlib.sha256(data[i]["unique_id"].encode()).hexdigest(),
            )[:4]
        )
    assert tuple(sorted(picked)) == ALL and [data[i]["level"] for i in FIVE] == [
        1,
        2,
        3,
        4,
        5,
    ]
    return {i: data[i] for i in ALL}


def frozen(a, w, dest):
    source = a.policy / dest.name / "policy.json"
    cfg = json.loads(source.read_text())
    assert cfg["R"] == w.layout.passes and cfg["ok"] and w.layout.varloop
    dump(dest / "frozen.json", dict(source=str(source), sha=sha(source), policy=cfg))
    return dict(policy=cfg["policy"], dec_k=cfg["dec_k"])


def exact(ar, lv, pf):
    import torch

    ar.start(pf, BUDGET)
    lv.start(pf, BUDGET)
    seq = [int(ar.tokens[0])]
    assert seq[0] == int(lv.tokens[0])
    while len(seq) < BUDGET and seq[-1] != 200006:
        lv.replay()
        got = lv.read()
        for j, t in enumerate(got):
            ar.replay()
            assert t == int(ar.tokens[0]) and t != 199999
            assert torch.equal(ar.logits[0], lv.logits[j]), len(seq)
            seq.append(t)
        assert lv.host_length == ar.host_length
    assert torch.equal(ar.cache.conv, lv.cache.conv)
    L = ar.host_length
    for a, b in zip(ar.cache.kv, lv.cache.kv):
        assert torch.equal(a[:, :L], b[:, :L])
    return seq


def measure(e, tok, question):
    import torch

    stats = []
    torch.cuda.synchronize()
    begin = time.perf_counter()
    ids = template(tok, question)
    result, pf, dec = e.generate(ids, BUDGET, stats)
    text = tok.decode(result)
    torch.cuda.synchronize()
    total = time.perf_counter() - begin
    assert result and 199999 not in result and 200006 not in result[:-1]
    if result[-1] != 200006:
        assert len(result) == BUDGET
    return dict(
        prompt=ids,
        tokens=result,
        text=text,
        prefill=pf,
        decode=dec,
        e2e=total,
        n=len(result),
        stop="eos" if result[-1] == 200006 else "cap",
        cycles=stats,
    )


def benchmark(a, w, tok, dest):
    import gc

    import torch

    from lcs.engines.inkling2_engine import Engine, prefill
    from lcs.engines.inkling2_lcs import LCS

    rule = frozen(a, w, dest)
    data = samples()
    warm = prefill(w, probe(tok, 0))
    saved = {}
    for det in (True, False):
        pair = dict(A=Engine(w, det=det), B=LCS(w, det=det, **rule))
        for engine in pair.values():
            engine.capture(warm)
            engine.start(warm, 100)
            for _ in range(8):
                engine.replay()
                engine.read()
        del engine
        if det:
            for i in FIVE:
                ids = template(tok, data[i]["problem"])
                saved[i] = exact(pair["A"], pair["B"], prefill(w, ids))
                dump(dest / f"det-{i}.json", dict(ids=ids, tokens=saved[i]))
                print("DET1", i, len(saved[i]))
        else:
            for i in ALL:
                for order, side in enumerate("ABBA"):
                    row = measure(pair[side], tok, data[i]["problem"])
                    row.update(
                        side=side,
                        order=order,
                        id=i,
                        level=data[i]["level"],
                        uid=data[i]["unique_id"],
                    )
                    dump(dest / f"pair-{i}-{order}.json", row)
                    if order == 0:
                        first = row
                    assert (
                        row["prompt"] == first["prompt"]
                        and row["tokens"] == first["tokens"]
                        and row["stop"] == first["stop"]
                    ), (i, order)
                    if i in saved:
                        assert saved[i] == row["tokens"]
                    print(
                        "DET0",
                        i,
                        side,
                        order,
                        row["n"],
                        row["stop"],
                        round(row["decode"], 3),
                        round(row["e2e"], 3),
                    )
        del pair
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = parser()
    p.add_argument("--policy", type=Path, required=True)
    a = p.parse_args()
    assert a.stage == "math" and a.cases == "var3,var4,var5"
    run(a, benchmark)
