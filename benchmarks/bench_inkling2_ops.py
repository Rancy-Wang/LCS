"""Same-card AR cost floor and deployment baseline."""

import importlib.util
import statistics
import time

from inkling2_run import LEGACY, dump, parser, probe, run, sha


def gate2(a, w, tok, dest):
    import torch

    from lcs.engines.inkling2_engine import Engine, prefill

    ids = probe(tok, 2048)
    pf = prefill(w, ids)
    output = dict(R=w.layout.passes, ids=ids)
    # Nominal datasheet bandwidth, decimal bytes/s. Excludes all activations.
    visits = len(w.layout.physical)

    def matrix_bytes(layer):
        return sum(
            x.numel() * x.element_size()
            for name, x in vars(layer).items()
            if torch.is_tensor(x)
            and name not in ("gate_up_w", "down_w")
            and (not name.startswith(("q_mg", "k_mg", "v_mg", "m_mg")) or layer.is_loop)
        )

    p = w.layout.physical
    raw = visits * 8 * 2304 * 1152 * 3 * 2 + w.lm_head_w.numel() * 2
    raw += sum(matrix_bytes(w.layers[j]) for j in p)
    raw -= sum(
        x.numel() * x.element_size()
        for j in range(6, 18)
        for k, x in vars(w.layers[j]).items()
        if "_mg_" in k
    )
    output.update(weight_bytes=raw, hbm_ms=raw / 2.039e9, history_ms=21.335)
    if not w.layout.varloop:
        assert (
            sha(LEGACY)
            == "c22567b8765d6e91802471db54e118ca49d816a07f3af2f491d338f6742557c6"
        )
        spec = importlib.util.spec_from_file_location("old_inkling", LEGACY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pf_old = mod.prefill_prompt_with_taps(w, ids)
        output["legacy_ms"] = [
            mod.run_ar_standalone(w, [pf_old], 1, gen_len=128)["step_ms"]
            for _ in range(3)
        ]
        print("Legacy", output["legacy_ms"])
    for direct in (False, True):
        eng = Engine(w, direct=direct)
        eng.capture(pf)
        times = []
        for trial in range(3):
            eng.start(pf, 128)
            for _ in range(8):
                eng.replay()
            eng.start(pf, 128)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            seq = []
            for _ in range(128):
                eng.replay()
                seq.append(int(eng.tokens[0]))
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000 / 128)
        name = "direct" if direct else "grouped"
        output[name] = times
        assert output.setdefault("tokens", seq) == seq
        print(name, times, output["hbm_ms"])
        del eng
    output["winner"] = min(
        ("direct", "grouped"), key=lambda s: statistics.median(output[s])
    )
    best = statistics.median(output[output["winner"]])
    output["ms"] = best
    dump(dest / "ar-cost.json", output)
    if "legacy_ms" in output:
        assert best <= 1.05 * statistics.median(output["legacy_ms"]), output


if __name__ == "__main__":
    a = parser().parse_args()
    assert a.stage == "ar"
    run(a, gate2)
