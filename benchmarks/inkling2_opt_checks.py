"""Test narrow and wide graphs, with an independent clean replay as poison oracle."""

from inkling2_run import dump, probe


def rollback(w, tok, dest, cfg):
    import torch
    from bench_inkling2_opt import difference

    from lcs.engines.inkling2_engine import prefill
    from lcs.engines.inkling2_fast import FastEngine, FastLCS

    r = w.layout.passes
    ar = FastEngine(w, det=True, **cfg)
    pair = [
        FastLCS(w, det=True, poison=p, intervene=True, **cfg) for p in (True, False)
    ]
    rows = []

    def states(a, b, length):
        assert (
            a.host_length
            == b.host_length
            == int(b.cache.length)
            == int(a.cache.length)
            == length
        )
        for key, u, v in [
            ("SConv", a.cache.conv, b.cache.conv),
            (
                "SWA",
                a.cache.local[:, :, : min(1024, length)],
                b.cache.local[:, :, : min(1024, length)],
            ),
            ("Global", a.cache.full[:, :, :length], b.cache.full[:, :, :length]),
        ]:
            assert torch.equal(u, v), (key, length, int((u != v).sum()))

    for size in (0, 1023, 1024, 1025, 2048):
        pf = prefill(w, probe(tok, size))
        if not ar.graphs:
            for e in [ar, *pair]:
                e.capture(pf)
        assert list(ar.graphs) == [1] and all(sorted(e.graphs) == [1, r] for e in pair)
        ar.start(pf, 33)
        seq = [int(ar.tokens[0])]
        while len(seq) < 33 and seq[-1] not in (199999, 200006):
            ar.replay()
            seq += ar.read()
        assert len(seq) > 1 and 199999 not in seq
        for mode in ["normal", "forced"]:
            ar.start(pf, 33)
            for e in pair:
                e.start(pf, 33)
                e.forced.fill_(-1)
                e.slots = 1
                e.step()
                eager = e.logits.clone()
                e.start(pf, 33)
                e.replay()
                assert torch.equal(eager, e.logits)
                e.start(pf, 33)
            cycles = []
            i = 0
            while i < len(seq) - 1:
                width = min(r, len(seq) - 1 - i)
                n = min(1 + len(cycles) % r, width)
                for e in pair:
                    if mode == "forced":
                        v = seq[i : i + width]
                        if n < width:
                            v[n] = (v[n] + 1) % 199999
                        e.tokens[:width].copy_(torch.tensor(v, device=w.device))
                        e.width.fill_(width)
                        e.bucket = r if width > 1 else 1
                        e.forced.fill_(-1)
                        if n == 1 and width > 1:
                            e.forced[0] = seq[i + 1]
                            e.forced[r - 2] = (seq[i + 1] + 1) % 199999
                    e.replay()
                lv, clean = pair
                got = lv.read(cycles)
                assert got == clean.read() and torch.equal(
                    lv.logits[: len(got)], clean.logits[: len(got)]
                )
                assert torch.equal(lv.tokens, clean.tokens)
                if mode == "forced" and n == 1 and width > 1:
                    assert cycles[-1]["archive"] and cycles[-1]["pivot"] > 0
                for j, token in enumerate(got):
                    ar.replay()
                    if ar.read() != [token]:
                        info = dict(
                            length=size,
                            mode=mode,
                            position=i + j + 1,
                            **difference(ar.logits[0], lv.logits[j]),
                        )
                        dump(dest / "divergence.json", info)
                        raise AssertionError(info)
                assert got == seq[i + 1 : i + len(got) + 1]
                if mode == "forced":
                    assert len(got) == n
                i += len(got)
                states(clean, lv, pf["length"] + i)
                states(ar, lv, pf["length"] + i)
            rows.append(dict(length=pf["length"], mode=mode, tokens=seq, cycles=cycles))
            dump(dest / "lcs.json", rows)
            print("DET1", size, mode, len(seq), len(cycles))


def inspect_rows(w, tok, dest, cfg):
    """Locate the earliest unequal layer on identical, forced verifier inputs."""
    import torch

    from lcs.engines.inkling2_engine import prefill
    from lcs.engines.inkling2_fast import FastEngine, FastLCS

    pf = prefill(w, probe(tok, 0))
    ar = FastEngine(w, trace=True, **cfg)
    lv = FastLCS(w, trace=True, **cfg)
    ar.start(pf, 16)
    lv.start(pf, 16)
    ar.step()
    lv.step()
    assert ar.read() == lv.read()
    inputs = [int(ar.tokens[0])]
    snapshots = []
    for _ in range(ar.r):
        ar.step()
        inputs += ar.read()
        snapshots.append(ar.debug.copy())
    lv.tokens.copy_(torch.tensor(inputs[:-1], device=w.device))
    lv.width.fill_(ar.r)
    lv.slots = ar.r
    lv.step()
    data = []
    for j, snap in enumerate(snapshots):
        errs = []
        for key, value in snap.items():
            other = lv.debug[key][j : j + 1]
            errs.append((value != other).sum())
        counts = torch.stack(errs).tolist()
        first = []
        for key, n in zip(snap, counts, strict=True):
            if n:
                u = snap[key].float()
                v = lv.debug[key][j : j + 1].float()
                first.append((key, n, float((u - v).abs().max())))
                if len(first) >= 10:
                    break
        print("Wide row", j, first[:3])
        data.append(dict(row=j, mismatched=sum(counts), first=first))
    dump(dest / "rows.json", data)
    assert lv.read() == inputs[1:]
    assert torch.equal(ar.cache.conv, lv.cache.conv)
