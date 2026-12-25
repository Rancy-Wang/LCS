"""Destructive rejection tests. No evaluation prompts are used here."""

from inkling2_run import dump, probe


def check_context(w, df, pf):
    """Check projection and rotated K against unmerged, eager PyTorch."""
    import torch
    import torch.nn.functional as F

    def norm(x, weight):
        y = x.float()
        return (
            y * (y.square().mean(-1, keepdim=True) + 1.0e-6).rsqrt() * weight.float()
        ).bfloat16()

    x = pf["taps"]
    length = len(x)
    c = df.bank()
    c.fill_(float("nan"))
    df.append(c, x, df.zero, torch.tensor([length], device=w.device))
    ctx = norm(F.linear(x, df.sd["fc.weight"]), df.sd["hidden_norm.weight"])
    pos = torch.arange(length, device=w.device)
    theta = pos[:, None, None] * (
        10000.0 ** (-torch.arange(0, 128, 2, device=w.device).float() / 128)
    )
    errors = []
    for i, weight in enumerate(df.qkv):
        k = F.linear(ctx, weight[4096:5120]).view(length, 8, 128)
        v = F.linear(ctx, weight[5120:]).view(length, 8, 128)
        a, b = norm(k, df.kn[i]).float().chunk(2, -1)
        cos, sin = theta.cos(), theta.sin()
        k = torch.cat((a * cos - b * sin, a * sin + b * cos), -1).bfloat16()
        ref = torch.stack((k, v)).float()
        obs = c[i, :, :length].float()
        err = float((ref - obs).norm() / ref.norm())
        assert err < 0.01, err
        errors.append(err)
    assert c[:, :, length:].isnan().all()
    return errors


def check_states(ar, lv, length):
    import torch

    assert (
        ar.host_length
        == lv.host_length
        == int(ar.cache.length)
        == int(lv.cache.length)
        == length
    )
    for key, a, b in [
        ("SConv", ar.cache.conv, lv.cache.conv),
        (
            "SWA",
            ar.cache.local[:, :, : min(length, 1024)],
            lv.cache.local[:, :, : min(length, 1024)],
        ),
        ("global", ar.cache.full[:, :, :length], lv.cache.full[:, :, :length]),
    ]:
        assert torch.equal(a, b), (key, length, int((a != b).sum()))


def poison(w, df, tok, dest, make, rule, side):
    import torch
    from inkling2_calibration import timed

    from lcs.engines.inkling2_prefill import prefill

    ar = make(w, df, "A", {}, det=True)
    ar.taps = []
    e = make(w, df, side, rule, det=True, poison=True, intervene=True)
    width = e.slots
    oracle = df.bank()
    rows = []
    for size in (0, 1023, 1025, 2048):
        pf = prefill(w, probe(tok, size), features=True)
        if not rows:
            ar.capture(pf)
            e.start(pf, 48)
            e.step()
            eager = e.logits.clone()
            e.capture(pf)
            e.replay()
            assert torch.equal(eager, e.logits) and len(e.graphs) == 1
        if size in (0, 2048) and side == "D":
            dump(dest / f"context-{size}.json", check_context(w, df, pf))
        seq = timed(ar, pf, 42)["tokens"]
        assert len(seq) > 1
        for forced in (False, True):
            ar.start(pf, 42)
            e.start(pf, 42)
            e.override.fill_(-1)
            e.forced.fill_(-1)
            oracle.fill_(float("nan"))
            df.append(oracle, pf["taps"], df.zero, ar.cache.length)
            stats = []
            i = 0
            while i < len(seq) - 1:
                remain = len(seq) - 1 - i
                expect = min(1 + len(stats) % width, remain)
                if forced:
                    v = seq[i : i + min(remain, width)]
                    if expect < len(v):
                        v[expect] = (v[expect] + 1) % 199999
                    e.override.fill_(-1)
                    e.override[: len(v)].copy_(torch.tensor(v, device=w.device))
                    e.forced.fill_(-1)
                    if expect == 1 and remain > 1:
                        e.forced[0] = seq[i + 1]
                        e.forced[1] = (seq[i + 1] + 1) % 199999
                e.replay()
                received = e.read(stats)
                assert received == seq[i + 1 : i + 1 + len(received)]
                if forced:
                    assert len(received) == expect
                    if expect == 1 and remain > 1 and rule.get("policy") == "sparse":
                        assert stats[-1]["archive"] and stats[-1]["pivot"]
                for token in received:
                    ar.replay()
                    assert ar.read() == [token]
                    features = torch.cat(ar.taps, dim=-1)
                    df.append(
                        oracle,
                        features.expand(width, -1).contiguous(),
                        ar.cache.length - 1,
                        ar.one,
                    )
                i += len(received)
                length = pf["length"] + i
                check_states(ar, e, length)
                assert torch.equal(e.context[:, :, :length], oracle[:, :, :length]), (
                    "df context",
                    length,
                )
                assert e.context[:, :, length:].isnan().all()
                assert e.tail.kv[:, :, len(received) :].isnan().all()
                assert e.tail.raw[:, len(received) :].isnan().all()
            rows.append(dict(length=pf["length"], forced=forced, seq=seq, cycles=stats))
            dump(dest / f"poison-{side}-{rule['policy']}.json", rows)
            print("poison", side, rule, size, forced, len(seq), len(stats), flush=True)
    if rule.get("policy") == "sparse":
        assert any(s["archive"] for row in rows for s in row["cycles"])


def wide_moe(w, cfg):
    """Force all eight experts to receive nine distinct inputs."""
    import torch

    from lcs.engines.inkling2_fast import grouped

    ids = torch.arange(8, device=w.device, dtype=torch.int32).repeat(9, 1)
    x = torch.randn((9, 2304), device=w.device, dtype=torch.bfloat16)
    weights = torch.rand((9, 8), device=w.device)

    def project(i):
        return grouped(
            x[i], w.layers[0], ids[i], weights[i], cfg["splits"], cfg["tensor"]
        )

    target = torch.cat([project(slice(i, i + 1)) for i in range(9)])
    assert torch.isfinite(target).all()
    for rows in range(2, 10):
        assert torch.equal(target[:rows], project(slice(rows))), rows
    print("wide MoE 2..9 OK", flush=True)
