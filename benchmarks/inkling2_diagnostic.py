"""Per-operator error localization, outside capture and all timings."""

from inkling2_run import dump, probe


def collect(hf, layout, tok, dest):
    import torch

    ids = probe(tok, 0)
    hooks = []
    records = []
    taps = {}

    def attach(mod, key, how):
        def record(module, x, y):
            slot = layout.visits[len(records)]
            taps[slot, key] = how(x, y).detach()

        hooks.append(mod.register_forward_hook(record))

    def complete(module, x, y):
        records.append(len(records))

    for ly in hf.model.layers:
        sa = ly.self_attn
        attach(sa.q_proj, "qin", lambda x, y: x[0][0])
        for key, mod in (("q", sa.q_proj), ("k", sa.k_proj), ("v", sa.v_proj)):
            attach(mod, key, lambda x, y: y[0].transpose(0, 1))
        attach(sa.o_proj, "att", lambda x, y: x[0][0])
        attach(sa.o_proj, "o", lambda x, y: y[0])
        attach(ly.post_attention_convolution, "x", lambda x, y: y[0])
        attach(ly.mlp, "min", lambda x, y: x[0][0])
        attach(ly.mlp, "m", lambda x, y: y[0])
        attach(ly, "y", lambda x, y: y[0])
        hooks.append(ly.register_forward_hook(complete))
    cache = None
    data = torch.tensor([ids], device="cuda")
    for step in ["pf", "step"]:
        records.clear()
        taps.clear()
        y = hf(input_ids=data, cache=cache, use_cache=True, logits_to_keep=1)
        cache = y.cache
        data = y.logits[0].argmax(-1).view(1, 1)
        assert len(records) == len(layout.visits)
        torch.save(
            {k: v.contiguous().cpu() for k, v in taps.items()}, dest / (step + ".pt")
        )
    for hook in hooks:
        hook.remove()


def diagnose(w, tok, dest, native=False):
    import torch
    from torch.nn.functional import linear

    from lcs.engines.inkling2_engine import Engine, prefill
    from lcs.engines.inkling2_engine import dense as mm
    from lcs.engines.inkling2_indexed import indexed
    from lcs.engines.inkling2_moe import experts, moe, ordered

    rows = {}
    t = {}
    pf = prefill(w, probe(tok, 0), trace=t)
    e = Engine(w, trace=True, native=native)
    e.start(pf, 32)
    if native:
        e.exact = pf["length"]
    e.step()
    for name, computed in [("pf", t), ("step", e.debug)]:
        ref = torch.load(dest / (name + ".pt"), weights_only=True, map_location="cuda")
        diffs = []
        for s in w.layout.visits:
            dif = {}
            for k in ("qin", "q", "k", "v", "att", "o", "x", "min", "m", "y"):
                v = computed[s, k]
                a = ref[s, k]
                assert v.shape == a.shape, (k, v.shape, a.shape)
                dif[k] = (v != a).sum()
            if name == "step":
                layer = w.layers[w.layout.physical[s]]
                x = ref[s, "min"]
                y = ref[s, "m"]
                dif["indexed"] = (indexed(x, layer, e.valid, None) != y).sum()
                dif["moe"] = (moe(x, layer, e.valid) != y).sum()
                dif["ordered"] = (ordered(x, layer) != y).sum()
                p = linear(x.float(), layer.router_w).sigmoid()
                idx = (p + layer.router_bias).topk(8, sorted=False).indices
                weights = p.gather(1, idx)
                weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 8
                idx, perm = idx.sort(1)
                dif["expert"] = (
                    experts(x, layer, idx.int(), weights.gather(1, perm), True) != y
                ).sum()
                for key, mat in [
                    ("qmm", layer.q_w),
                    ("kmm", layer.k_w),
                    ("router", layer.router_w),
                ]:
                    z = ref[s, "qin"].to(mat.dtype)
                    dif[key] = (mm(z, mat) != linear(z, mat)).sum()
            diffs.append(dif)
        keys = list(diffs[0])
        values = torch.stack([torch.stack(list(d.values())) for d in diffs]).cpu()
        rows[name] = [
            dict(slot=s, **dict(zip(keys, vals)))
            for s, vals in zip(w.layout.visits, values.tolist())
        ]
        print(
            name,
            "isolated and cumulative",
            dict(zip(keys, values.sum(0).tolist())),
            "first",
            next((r for r in rows[name] if r["y"] > 0), None),
        )
    dump(dest / "diagnostic.json", rows)
