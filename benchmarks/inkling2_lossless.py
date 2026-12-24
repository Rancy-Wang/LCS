"""Gate 3 compares the actual published prefix, including the physical SWA ring."""

from inkling2_run import dump, probe


def check_lcs(a, w, tok, dest):
    import torch

    from lcs.engines.inkling2_engine import Engine, prefill
    from lcs.engines.inkling2_lcs import LCS

    R = w.layout.passes
    ar = Engine(w, det=True)
    lv = LCS(w, det=True, poison=True, intervene=True)
    rows = []

    def compare(length, mode):
        pf = prefill(w, probe(tok, length))
        if ar.graph is None:
            for e in (ar, lv):
                e.capture(pf)
        budget = 33
        for e in (ar, lv):
            e.start(pf, budget)
        lv.forced.fill_(-1)
        seq = [int(ar.tokens[0])]
        logits = []
        prefix = pf["length"]
        for _ in range(budget - 1):
            ar.replay()
            seq.append(int(ar.tokens[0]))
            logits.append(ar.logits[0].clone())
            if seq[-1] in (200006, 199999):
                break
        assert seq[0] == int(lv.tokens[0])
        cycle = []
        # A replayed graph must match uncaptured execution from a clean prefix.
        lv.step()
        eager = lv.logits.clone()
        lv.start(pf, budget)
        lv.replay()
        assert torch.equal(lv.logits, eager)
        lv.start(pf, budget)
        ar.start(pf, budget)
        i = 0
        while i < len(seq) - 1:
            if mode == "forced":
                width = min(R, len(seq) - i - 1)
                n = min((len(cycle) % R) + 1, width)
                x = seq[i : i + width]
                if n < width:
                    x[n] = (x[n] + 1) % 199999
                lv.tokens[:width].copy_(torch.tensor(x, device=w.device))
                lv.width.fill_(width)
                # Archive a true proposal before a deliberately wrong pivot.
                if n == 1 and width > 1:
                    lv.width.fill_(1)
                    lv.forced[0] = seq[i + 1]
                    lv.forced[R - 2] = (seq[i + 1] + 1) % 199999
                else:
                    lv.forced.fill_(-1)
            lv.replay()
            got = lv.read(cycle)
            if mode == "forced":
                assert len(got) == n
                if n == 1 and width > 1:
                    assert cycle[-1]["archive"] and cycle[-1]["pivot"] > 0, cycle[-1]
            assert got == seq[i + 1 : i + 1 + len(got)], (
                length,
                mode,
                i,
                got,
                seq[i + 1 : i + 1 + len(got)],
            )
            for j in range(len(got)):
                ar.replay()
                ref = logits[i + j]
                actual = lv.logits[j]
                if not torch.equal(actual, ref):
                    print(
                        "Logit diff",
                        length,
                        mode,
                        i,
                        j,
                        (actual - ref).abs().max().item(),
                    )
                    for k in ("raw", "kv"):
                        u, v = getattr(lv.tail, k), getattr(ar.tail, k)
                        z = (
                            (
                                u.select(-2 if k == "raw" else 2, j)
                                != v.select(-2 if k == "raw" else 2, 0)
                            )
                            .flatten(1)
                            .sum(1)
                        )
                        print(k, z.tolist())
                    raise AssertionError("DET1")
                assert int(ar.tokens[0]) == got[j]
            i += len(got)
            assert lv.host_length == int(lv.cache.length) == prefix + i
            assert torch.equal(ar.cache.conv, lv.cache.conv), "SConv"
            assert torch.equal(
                ar.cache.local[:, :, : min(prefix + i, 1024)],
                lv.cache.local[:, :, : min(prefix + i, 1024)],
            ), "SWA"
            assert torch.equal(
                ar.cache.full[:, :, : prefix + i], lv.cache.full[:, :, : prefix + i]
            ), "Global"
        rows.append(dict(length=length, mode=mode, tokens=seq, cycles=cycle))
        dump(dest / "lcs.json", rows)
        print("DET1", length, mode, "n", len(seq), "cycles", len(cycle))

    for L in (0, 1023, 1024, 1025, 2048):
        compare(L, "normal")
        compare(L, "forced")
    # Clean paths and the T1 single-slot coda are also tested unpoisoned.
    for rule in ["single", "tail", "dense"] + (["pivot2", "start2"] if R >= 4 else []):
        clean = LCS(w, policy=rule, det=True, dec_k=0)
        pf = prefill(w, probe(tok, 0))
        clean.capture(pf)
        active = []
        got, _, _ = clean.generate(probe(tok, 0), 17, active)
        assert got == rows[0]["tokens"][:17], (rule, got)
        print("clean", rule, len(got))
        del clean
        torch.cuda.empty_cache()
