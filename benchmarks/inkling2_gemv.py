"""Small-M arithmetic checks. No checkpoint or dataset needed."""


def inspect_gemv(dest):
    import torch
    import torch.nn.functional as F
    from inkling2_run import dump

    def trials(n, k):
        def make(*s):
            return torch.randn(s, device="cuda", dtype=torch.bfloat16)

        w = make(8, n, k)
        x = make(8, k)
        ref = torch.cat([F.linear(t[None], z) for t, z in zip(x, w)])
        bench = {
            "bmm": (x[:, None, :] @ w.transpose(1, 2))[:, 0],
            "bmmT": (w @ x[:, :, None])[:, :, 0],
            "dot": (x[:, None, :].float() * w.float()).sum(-1).bfloat16(),
            "float": torch.stack(
                [F.linear(t[None].float(), z.float())[0] for t, z in zip(x, w)]
            ).bfloat16(),
            "m8": torch.cat([F.linear(x, z)[i : i + 1] for i, z in enumerate(w)]),
        }
        errors = {key: int((v != ref).sum()) for key, v in bench.items()}
        print("GEMV", n, k, errors)
        return errors

    def order(n, k):
        # For positive 1 and a cancelling pair of much larger inputs, 1
        # survives only if it joins the sum after the pair cancels. Inspect
        # sibling groups on the reduction path of input channel zero.
        m = torch.zeros((n, k), device="cuda", dtype=torch.bfloat16)
        ones = m.new_ones((1, k))
        a = torch.arange(min(k, n), device="cuda")
        ranks = []
        for j in sorted(
            {i << b for b in range(12) for i in (1, 3, 7, 15) if i << b < k} | {k - 1}
        ):
            m.zero_()
            m[a, a] = 1.0
            m[:, 0] = 2.0**30
            m[:, j] = -(2.0**30)
            ranks.append(F.linear(ones, m)[0, : len(a)])
        ranks = torch.stack(ranks).int().cpu()
        hist = {}
        for i, row in enumerate(ranks):
            cells = (row == 0).nonzero().flatten().tolist()
            hist[len(cells)] = dict(head=cells[:16], tail=cells[-5:])
        print("tree", n, k, sorted(hist))
        return hist

    data = {}
    for n, k in [(2304, 2304), (2304, 1152), (3072, 2304), (1024, 2304), (2304, 3072)]:
        data[f"{n}x{k}"] = dict(errors=trials(n, k), tree=order(n, k))
    dump(dest / "gemv.json", data)
    try:
        from torch.profiler import ProfilerActivity, profile

        weights = torch.randn((8, 2304, 2304), device="cuda", dtype=torch.bfloat16)
        x = torch.randn((8, 2304), device="cuda", dtype=torch.bfloat16)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            F.linear(x[:1], weights[0])
            F.linear(x, weights[0])
            torch.bmm(x[:, None], weights.transpose(1, 2))
        names = [e.name for e in prof.events() if "CUDA" in str(e.device_type)]
        dump(dest / "kernels.json", names)
        print("Kernels", names)
    except RuntimeError as exc:
        print("Optional kernel names unavailable", str(exc))


def gemv_test(dest):
    import torch
    import torch.nn.functional as F
    from inkling2_run import dump

    from lcs.engines.inkling2_indexed import project

    data = []
    kw = dict(dtype=torch.bfloat16, device="cuda")
    for K in [2304, 1152]:
        w = torch.randn(16, 2304, K, **kw)
        packed = w.view(16, 36, 64, K // 16, 16).transpose(2, 3).contiguous().view_as(w)
        for t in [1, 2, 3, 4, 5, 6]:
            ids = torch.randint(0, 16, (t, 8), device="cuda", dtype=torch.int32)
            x = torch.randn(t if K == 2304 else 8 * t, K, **kw)
            ref = torch.cat(
                [
                    F.linear(x[i // 8 if K == 2304 else i][None], w[j])
                    for i, j in enumerate(ids.flatten().tolist())
                ]
            )
            for use, weight in [(False, w), (True, packed)]:
                out = project(x, weight, ids, K == 2304, use)
                bad = int((out != ref).sum())
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(48):
                    project(x, weight, ids, K == 2304, use)
                end.record()
                end.synchronize()
                us = start.elapsed_time(end) * 1000 / 48
                row = dict(t=t, k=K, packed=use, bad=bad, us=us)
                data.append(row)
                print(row)
    dump(dest / "indexed.json", data)


def shape_test(dest):
    import torch
    import torch.nn.functional as F
    from inkling2_run import dump

    kw = dict(dtype=torch.bfloat16, device="cuda")
    data = []
    for L in (
        23,
        24,
        25,
        32,
        33,
        55,
        127,
        128,
        129,
        130,
        136,
        143,
        1023,
        1024,
        1025,
        1201,
        2049,
    ):
        # BF16 QK and PV with static right padding. Test masking and
        # unnormalised scores separately from the value reduction.
        q = torch.randn(24, 1, 128, **kw)
        k = torch.randn(24, L, 128, **kw)
        v = torch.randn(24, L, 128, **kw)
        x = q @ k.transpose(1, 2)
        s = torch.randn(24, 1, L + 1, **kw)
        p = s.float().softmax(-1).bfloat16()
        out = p[:, :, :-1] @ v
        for m in sorted(
            {(L + 7) // 8 * 8, (L + 127) // 128 * 128, 1024 if L <= 1024 else 4096}
        ):
            kp = F.pad(k, (0, 0, 0, m - L))
            vp = F.pad(v, (0, 0, 0, m - L))
            xp = q @ kp.transpose(1, 2)
            pp = F.pad(s, (0, m - L), value=-torch.inf).float().softmax(-1).bfloat16()
            op = F.pad(p[:, :, :-1], (0, m - L)) @ vp
            row = dict(
                L=L,
                m=m,
                qk=int((xp[:, :, :L] != x).sum()),
                p=int((pp[:, :, : L + 1] != p).sum()),
                pv=int((op != out).sum()),
            )
            data.append(row)
            print(row)
    dump(dest / "shape.json", data)
