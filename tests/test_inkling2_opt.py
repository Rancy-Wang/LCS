"""Geometry and ownership contracts for the optimized decode path."""

import torch

from lcs.engines.inkling2_state import accept, recover


def test_narrow_keeps_full_chain():
    for r in (3, 4, 5):
        cols = torch.arange(r)
        old = torch.zeros_like(cols)
        width = torch.tensor([1])
        root = torch.tensor([7])
        n, z, _ = accept(old, width, root.expand_as(cols), cols, torch.tensor([9]))
        chain = cols + 7
        new, w, owner = recover(old, n, z, [(n, chain, torch.tensor([r]))], cols)
        assert n == 1 and w == r and owner == 0 and torch.equal(new, chain)


def test_absolute_split_tiles():
    for n in [1, 23, 127, 1023, 1024, 1025, 2048, 4050]:
        for t in range(1, 6):
            for ns in (8, 16):
                for local in (False, True):
                    lo = max(n - 1023, 0) if local else 0
                    start = lo // (ns * 64) * (ns * 64)
                    tiles = [
                        i
                        for s in range(ns)
                        for a in range(start + s * 64, n + t, 64 * ns)
                        for i in range(a, min(n + t, a + 64))
                        if i >= lo
                    ]
                    for j in range(t):
                        keep = [
                            i
                            for i in tiles
                            if i <= n + j and (not local or n + j - i < 1024)
                        ]
                        assert sorted(keep) == list(
                            range(max(0, n + j - 1023) if local else 0, n + j + 1)
                        )
                        if local:
                            assert len(set(i % 1024 for i in keep)) == len(keep)


def test_mini3_policy_and_host_support(tmp_path):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from bench_inkling2_math500 import frozen
    from lcs.models.inkling2 import Layout

    policy_dir = tmp_path / "calib" / "mini3"
    policy_dir.mkdir(parents=True)
    pol = dict(R=3, policy="tail", dec_k=1, ok=True, cost_ms=10.0)
    (policy_dir / "policy.json").write_text(json.dumps(pol))
    dest = tmp_path / "quick" / "mini3"
    dest.mkdir(parents=True)
    a = SimpleNamespace(policy=tmp_path / "calib")
    w = SimpleNamespace(layout=Layout(varloop=False, passes=3))
    got = frozen(a, w, dest)
    assert got == dict(policy="tail", dec_k=1)
    assert (dest / "frozen.json").is_file()


def test_summarize_evaluation_keys_by_case(tmp_path):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from summarize_inkling2_opt import evaluation

    def dump(p, obj):
        p.write_text(json.dumps(obj))

    ids = [86, 35, 128, 155, 24]
    ev = dict(reference=dict(margin=0.01), candidate=dict(margin=0.01))
    for i in ids:
        dump(tmp_path / f"det-{i}.json", dict(ids=[1, 2], tokens=[10, 11, 200006]))
        for j, side in enumerate("OABBAO"):
            toks = [10, 12, 200006] if side == "O" and i == 86 else [10, 11, 200006]
            cycles = (
                [dict(width=3, edge=2, emit=2)]
                if side == "B"
                else []
            )
            dump(
                tmp_path / f"pair-{i}-{j}.json",
                dict(
                    id=i,
                    level="Level 1",
                    order=j,
                    side=side,
                    prompt=[1, 2],
                    tokens=toks,
                    n=len(toks),
                    stop="eos",
                    prefill=0.01,
                    decode=0.02,
                    e2e=0.03,
                    cycles=cycles,
                ),
            )
        same = i != 86
        dump(
            tmp_path / f"control-{i}.json",
            dict(
                identical=same,
                measurements=[
                    dict(side="O", n=2, ms=20.0),
                    dict(side="A", n=2, ms=10.0),
                ],
            ),
        )
        if not same:
            dump(
                tmp_path / f"old-diff-{i}.json",
                dict(index=1, prefix=[10], evidence=[ev, ev]),
            )
    for side in "OAB":
        toks = [12, 200006] if side == "O" else [11, 200006]
        row = dict(
            bucket=1,
            tokens=toks,
            stats=[],
            wall_ms=10.0,
            gpu_ms=9.0,
            replay_cpu_ms=0.2,
            segments=1,
            operators_ms=dict(moe=9.0),
            phases_ms=dict(core=9.0),
        )
        dump(tmp_path / f"{side}-profile.json", dict(ids=[1, 2], plain=[row], profile=[row]))

    table, trace = [], {}
    res = evaluation(tmp_path, "mini3", 3, table, trace)
    assert len(table) == 30
    assert {row["case"] for row in table} == {"mini3"}
    assert list(trace) == ["mini3/86"]
    assert res["legacy_first_diff"] == {86: 1}


def test_reuse_allows_same_gpu_model_different_uuid(tmp_path):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import check_inkling2

    old_root = tmp_path / "old"
    cur_root = tmp_path / "cur"
    (old_root / "mini3").mkdir(parents=True)
    (cur_root / "mini3").mkdir(parents=True)
    header = "index, uuid, name, memory.used [MiB]\n"
    (old_root / "before.json").write_text(
        json.dumps(dict(gpu=header + "0, GPU-old, NVIDIA A100-SXM4-80GB, 0 MiB"))
    )
    (cur_root / "before.json").write_text(
        json.dumps(dict(gpu=header + "7, GPU-cur, NVIDIA A100-SXM4-80GB, 0 MiB"))
    )
    base_model = dict(model="m", cfg="c", R=3, layout=[0], template="t")
    (old_root / "mini3" / "model.json").write_text(
        json.dumps(dict(gpu="GPU-old", **base_model))
    )
    (cur_root / "mini3" / "model.json").write_text(
        json.dumps(dict(gpu="GPU-cur", **base_model))
    )
    for length in check_inkling2.LENGTHS:
        torch.save(
            dict(ids=[length], logits=torch.zeros(1, 2)),
            old_root / "mini3" / f"hf-{length}.pt",
        )

    orig_probe = check_inkling2.probe
    check_inkling2.probe = lambda tok, L: [L]
    try:
        check_inkling2.reference(
            None, None, None, cur_root / "mini3", SimpleNamespace(reuse=old_root)
        )
    finally:
        check_inkling2.probe = orig_probe
    assert all((cur_root / "mini3" / f"hf-{L}.pt").is_symlink() for L in check_inkling2.LENGTHS)
