"""Gate 1 standalone teacher-forced and free greedy differential."""

import json

from inkling2_run import LENGTHS, dump, parser, probe, run


def reference(hf, layout, tok, dest, a):
    import torch

    assert hf is None or hf.config._attn_implementation == "eager"
    for length in LENGTHS:
        ids = probe(tok, length)
        target = dest / f"hf-{length}.pt"
        if a.reuse and (a.reuse / dest.name / "model.json").is_file():
            src = a.reuse / dest.name
            used = json.loads((src / "model.json").read_text())
            current = json.loads((dest / "model.json").read_text())
            assert all(
                used[k] == current[k]
                for k in ("model", "cfg", "R", "layout", "template")
            )
            if used["gpu"] != current["gpu"]:
                def gpu_name(root):
                    return (
                        json.loads((root / "before.json").read_text())["gpu"]
                        .splitlines()[1]
                        .split(",")[2]
                        .strip()
                    )

                assert gpu_name(a.reuse) == gpu_name(dest.parent)
            path = src / target.name
            if path.is_file():
                assert torch.load(path, weights_only=True)["ids"] == ids
                target.symlink_to(path.resolve())
                print("Reusing", path)
                continue
        assert hf is not None
        logits = []
        cache = None
        x = torch.tensor([ids], device="cuda")
        for i in range(32):
            out = hf(input_ids=x, use_cache=True, cache=cache, logits_to_keep=1)
            cache = out.cache
            assert len(cache.layers) == len(layout.physical)
            y = out.logits[0, -1].float()
            assert y.shape == (200058,) and y.isfinite().all()
            logits.append(y.cpu())
            x = y.argmax().view(1, 1)
            if x.item() in (200006, 199999):
                break
        torch.save(dict(ids=ids, logits=torch.stack(logits)), target)
        print(
            "HF",
            length,
            len(logits),
            tok.decode(torch.stack(logits).argmax(-1).tolist())[:150],
        )
        del out, cache


def check_ar(a, w, tok, dest):
    import torch

    from lcs.engines.inkling2_engine import Engine, prefill

    if a.diagnostic:
        from inkling2_diagnostic import diagnose

        diagnose(w, tok, dest, a.native)
    eng = Engine(w, native=a.native)
    rows = []
    for length in LENGTHS:
        ref = torch.load(dest / f"hf-{length}.pt", weights_only=True)
        ids, logits = ref["ids"], ref["logits"]
        pf = prefill(w, ids)
        if eng.graph is None:
            eng.capture(pf)
        eng.start(pf, 32)
        eng.step()
        eager = eng.logits.clone()
        eng.start(pf, 32)
        eng.replay()
        assert torch.equal(eng.logits, eager), "eager/graph"
        assert torch.equal(eng.logits.argmax(-1), eng.tokens)
        eng.start(pf, 32)
        predictions = [pf["logits"][0].cpu()]
        expected = logits.argmax(-1).tolist()
        for token in expected[:-1]:
            eng.tokens.fill_(token)
            eng.replay()
            predictions.append(eng.logits[0].cpu())
            assert predictions[-1].argmax().item() == int(eng.tokens[0])
        pred = torch.stack(predictions)
        err = (pred - logits).abs()
        # Isolate any discrepancy introduced by fixed-size padding in the
        # captured path. The strict control never participates in timings.
        if a.native:
            control = [pred[0]]
            eng.start(pf, 32)
            for i, token in enumerate(expected[:-1]):
                eng.tokens.fill_(token)
                eng.exact = len(ids) + i
                eng.step()
                control.append(eng.logits[0].cpu())
            eng.exact = None
            control = torch.stack(control)
            print(
                "Native exact shape",
                length,
                float((control - logits).abs().max()),
                int((control.argmax(-1) != logits.argmax(-1)).sum()),
            )
        assert pred.isfinite().all()
        eng.start(pf, 32)
        free = [eng.tokens[0].item()]
        while len(free) < 32 and free[-1] not in (200006, 199999):
            eng.replay()
            free.append(int(eng.tokens[0]))
        scores, indices = logits.topk(2)
        row = dict(
            length=len(ids),
            input_ids=ids,
            expected=expected,
            free=free,
            teacher=pred.argmax(-1).tolist(),
            max_abs=err.amax(-1).tolist(),
            mae=err.mean(-1).tolist(),
            margin=(scores[:, 0] - scores[:, 1]).tolist(),
            top2=indices.tolist(),
            text=tok.decode(free),
        )
        if a.native:
            row["control_max_abs"] = (control - logits).abs().amax(-1).tolist()
            row["control_mae"] = (control - logits).abs().mean(-1).tolist()
            row["control_teacher"] = control.argmax(-1).tolist()
        row["pass"] = (
            free == expected == row["teacher"]
            and max(row["max_abs"]) <= 1
            and max(row["mae"]) <= 0.25
        )
        if not length:
            row["pass"] &= (
                199999 not in free
                and len(free) > 1
                and bool(tok.decode(free, skip_special_tokens=True).strip())
            )
        rows.append(row)
        dump(dest / "ar.json", rows)
        print(
            "AR",
            length,
            "pass",
            row["pass"],
            "max",
            max(row["max_abs"]),
            "MAE",
            err.mean().item(),
            "mismatches",
            [i for i, (x, y) in enumerate(zip(row["teacher"], expected)) if x != y],
            row["text"][:128],
        )
    maes = [x for row in rows for x in row["mae"]]
    assert json.loads((dest / "dequant.json").read_text())["bad"] == 0
    assert all(row["pass"] for row in rows) and sum(maes) / len(maes) <= 0.10


if __name__ == "__main__":
    a = parser().parse_args()
    if a.stage == "lcs":
        from inkling2_lossless import check_lcs

        run(a, check_lcs)
    else:
        assert a.stage in ("ar", "indexed", "gemv")
        run(a, check_ar)
