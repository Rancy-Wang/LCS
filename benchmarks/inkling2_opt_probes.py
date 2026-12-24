"""Synthetic component controls, independent of checkpoint loading."""

from types import SimpleNamespace

from inkling2_run import dump


def micro(a, w, tok, dest):
    import statistics

    import torch
    import torch.nn.functional as F

    from lcs.engines.inkling2_fast import bmv, gated, grouped, mat, mix_rows, route
    from lcs.engines.inkling2_graph import target_attention
    from lcs.engines.inkling2_native import verifier_conv
    from lcs.engines.inkling2_online import online
    from lcs.engines.inkling2_residual import block_mix, message_gate, rms
    from lcs.engines.inkling2_sconv import conv
    from lcs.models.inkling2_weights import pack_experts

    bf = torch.bfloat16
    fp = torch.float32

    def rand(*shape, dtype=bf):
        return torch.randn(shape, device="cuda", dtype=dtype)

    def arange(n):
        return torch.arange(n, device="cuda")

    def scalar(n):
        return torch.tensor([n], device="cuda")

    results = {}

    def check(label, y, ref, mae, mx):
        d = (y.float() - ref.float()).abs()
        e = float(d.mean()), float(d.max())
        assert e[0] <= mae and e[1] <= mx, (label, e)
        old = results.get(label, [0, 0, 0])
        results[label] = [old[0] + 1, max(old[1], e[0]), max(old[2], e[1])]

    controls = {}
    for t in range(1, 7):
        for n, k in ((128, 2304), (4608, 64)):
            x = rand(t, k, dtype=fp)
            v = rand(n, k, dtype=fp)
            y = bmv(x, v)
            ref = torch.bmm(x[:, None], v.T.expand(t, -1, -1))[:, 0]
            single = torch.cat(
                [torch.bmm(row[None, None], v.T[None])[:, 0] for row in x]
            )
            controls[f"bmm-{t}-{k}"] = int((ref != single).sum())
            check("fp", y, ref, 0.0001, 0.002)
            assert torch.equal(y, torch.cat([bmv(row[None], v) for row in x]))
    dump(dest / "bmm.json", controls)
    print("BMM", controls)
    for t in range(1, 7):
        x = rand(t, 24, 16)
        rel = rand(16, 1024)
        check("rel", x.reshape(-1, 16) @ rel, torch.cat([row @ rel for row in x]), 0, 0)
        for _ in range(24):
            raw = rand(t, 128, dtype=fp) * 2
            bias = rand(128, dtype=fp) * 0.15
            p = raw.sigmoid()
            ref, perm = (p + bias).topk(8, dim=1).indices.sort(1)
            wt = p.gather(1, ref)
            wt = 8 * wt / wt.sum(1, keepdim=True)
            valid = arange(t) >= 0
            ids, wts = route(raw, bias, valid)
            assert torch.equal(ids.long(), ref)
            check("route", wts, wt, 2e-6, 1e-5)
            valid[-1] = False
            masked, z = route(raw, bias, valid)
            assert (
                torch.equal(ids[:-1], masked[:-1])
                and (masked[-1] == 128).all()
                and not z[-1].count_nonzero()
            )
        valid = arange(t) >= 0
        ids, wts = route(raw * 0, bias * 0, valid)
        assert torch.equal(ids.long(), arange(8).expand(t, -1)) and (wts == 1).all()
    for t in range(1, 7):
        for n in range(1, 6):
            for q in [1, 3, 48]:
                v = [rand(t, 2304, dtype=fp) for _ in range(n)]
                z = rand(q, 2304, dtype=fp)
                got = torch.stack(mix_rows(v[:-1], v[-1], z))
                ref = torch.stack(block_mix(v[:-1], v[-1], z))
                check("mix", got, ref, 2e-5, 3e-4)
        h = rand(t, 2304, dtype=fp)
        m = rand(max(1, t - 1), 2304, dtype=fp)
        wt = rand(2304)
        lw = SimpleNamespace(
            q_mg_down=rand(64, 4608) / 64,
            q_mg_fg=rand(2304, 64, dtype=fp) / 8,
            q_mg_mg=rand(2304, 64, dtype=fp) / 8,
        )
        lw.q_pair = torch.cat([lw.q_mg_fg, lw.q_mg_mg])
        y = gated(h, m, lw, "q", wt, True)
        ref = rms(message_gate(h, m, lw, "q"), wt).bfloat16()
        check("gate", y, ref, 0.003, 0.15)
        if t > 1:
            assert torch.equal(y[-1], gated(h, -m, lw, "q", wt, True)[-1])
        for off, c in ((0, 1024), (1024, 1024), (2048, 2304), (4352, 2304)):
            hist = rand(3, 6656)
            raw = rand(t, 6656)
            dh = rand(3, 6656)
            old = dh.clone()
            dyn = rand(t, 32) if off < 2048 else None
            wt = rand(4, c, dtype=fp) if off < 2048 else rand(c, 4, dtype=fp)
            x = rand(t, c)
            y = conv(x, wt, off, t - 1, hist, raw, dh, dyn)
            ref = verifier_conv(x, wt, off, t - 1, hist, raw.clone(), old, dyn)
            check("conv", y, ref, 0.0002, 0.05)
            assert torch.equal(old, dh)
    dump(dest / "operators.json", results)
    print("Residual controls", results)
    for local in [True, False]:
        cache = rand(2, 1024 if local else 4096, 8, 128)
        tail = rand(2, 5, 8, 128)
        for length in [23, 127, 1022, 1023, 1024, 1025, 2048]:
            for t in [1, 3, 4, 5]:
                q = rand(t, 24, 128)
                rel = rand(t, 24, 1024)
                sink = rand(t, 24)
                p = arange(t) + length
                y = online(
                    q, rel, sink, cache, tail, p, scalar(length), scalar(t), local
                )
                ref = target_attention(length, q, rel, sink, cache, tail, local)
                check("online", y, ref, 0.002, 0.03)
                # Publish one AR row at a time and compare the wide tile.
                single = cache.clone()
                for j in range(t):
                    ar = online(
                        q[j : j + 1],
                        rel[j : j + 1],
                        sink[j : j + 1],
                        single,
                        tail[:, j : j + 1],
                        p[j : j + 1],
                        scalar(length + j),
                        scalar(1),
                        local,
                    )
                    check("causal", ar, y[j : j + 1], 0, 0)
                    single[:, (length + j) % single.size(1)] = tail[:, j]
                # Private query at the same position, reading V up to t-1.
                draft = tail[:, t - 1 : t].contiguous()
                z = online(
                    q[-1:],
                    rel[-1:],
                    sink[-1:],
                    cache,
                    tail,
                    p[-1:],
                    scalar(length),
                    scalar(1),
                    local,
                    (scalar(t - 1), draft),
                )
                check("branch", z, ref[-1:], 0.002, 0.03)
                poison = tail.clone()
                poison[:, 1:] = float("nan")
                yy = online(
                    q, rel, sink, cache, poison, p, scalar(length), scalar(1), local
                )
                assert torch.equal(y[0], yy[0])
    dump(dest / "operators.json", results)
    print("Attention controls", results)

    def latency(f):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            g = torch.cuda.CUDAGraph()
            for _ in range(3):
                f()
            g.capture_begin()
            for _ in range(3):
                f()
            g.capture_end()
            samples = []
            for _ in range(3):
                lo, hi = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                lo.record()
                for _ in range(18):
                    g.replay()
                hi.record()
                hi.synchronize()
                samples.append(1000 * lo.elapsed_time(hi) / 54)
        return round(statistics.median(samples), 2)

    timings = {}
    for t in [1, 3, 5, 6]:
        x = rand(t, 2304)
        z = rand(t, 3072)
        matrices = [
            (x, rand(6552, 2304) / 48),
            (x, rand(2048, 2304) / 48),
            (z, rand(2304, 3072) / 56),
        ]
        for al in [True, False, "warp"]:
            for u, wt in matrices:
                check("dense", mat(u, wt, al), F.linear(u, wt), 0.0003, 0.032)
                if al:
                    assert torch.equal(mat(u[:1], wt, al), mat(u, wt, al)[:1])
            timings[f"dense-{t}-{al}"] = latency(
                lambda: [mat(u, wt, al) for u, wt in matrices]
            )
    print("Dense microseconds", timings)
    gu = rand(48, 2304, 2304) / 48
    down = rand(48, 2304, 1152) / 32
    lw = SimpleNamespace(gate_up_w=gu, down_w=down)
    pack_experts(SimpleNamespace(device="cuda", layers=[lw]))
    for t in range(1, 7):
        x = rand(t, 2304)
        p = rand(t, 8, dtype=fp).sigmoid()
        for stride in (0, 3, 8):
            ids = (arange(8)[None] + arange(t)[:, None] * stride).int()
            out = []
            for j in range(t):
                rows = ids[j].tolist()
                g, u = (
                    torch.cat([F.linear(x[j : j + 1], gu[i]) for i in rows])
                    .float()
                    .chunk(2, 1)
                )
                z = (
                    torch.tanh(g / 4) * 4 * g.sigmoid() * (torch.tanh(u / 25) * 25)
                ).bfloat16()
                out.append(
                    torch.stack(
                        [
                            F.linear(z[k], down[i]).float() * p[j, k]
                            for k, i in enumerate(rows)
                        ]
                    )
                    .sum(0)
                    .bfloat16()
                )
            target = torch.stack(out)
            for splits, tensor in [
                (k, mode) for mode in (False, True) for k in (1, 2, 4)
            ]:
                y = grouped(x, lw, ids, p, splits, tensor)
                check("grouped", y, target, 0.003, 0.18)
                if (t == 1 and stride == 0) or (t in (2, 4, 6) and stride == 3):
                    timings[f"experts-{t}-{tensor}-{splits}"] = latency(
                        lambda: grouped(x, lw, ids, p, splits, tensor)
                    )
                if t > 1:
                    single = grouped(x[:1], lw, ids[:1], p[:1], splits, tensor)
                    check("shared", y[0], single[0], 1e-6, 1e-4)
                    holes = ids.clone()
                    holes[0] = 128
                    z = grouped(x, lw, holes, p, splits, tensor)
                    assert not z[0].count_nonzero() and torch.equal(z[1:], y[1:])
    dump(dest / "operators.json", results)
    print("PASS micro", results)
    print("us", timings)
    dump(dest / "latency.json", timings)
