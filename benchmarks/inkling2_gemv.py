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
