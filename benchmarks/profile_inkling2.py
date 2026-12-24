"""Separate, instrumented runs. Coda and graph totals overlap the operator partition."""

import time
from collections import defaultdict
from pathlib import Path

from bench_inkling2_math500 import frozen, samples
from inkling2_run import dump, parser, run, template


def profile(a, w, tok, dest):
    import torch

    from lcs.engines.inkling2_engine import Engine, prefill
    from lcs.engines.inkling2_lcs import LCS

    cfg = frozen(a, w, dest)
    ids = template(tok, samples()[86]["problem"])
    pf = prefill(w, ids)

    def event(external=False):
        return torch.cuda.Event(enable_timing=True, external=external)

    for method in ("ar", "lcs"):
        marks = []

        def tap(phase, label):
            if torch.cuda.is_current_stream_capturing():
                ev = event(True)
                marks.append((phase, label, ev))
                ev.record()

        e = (
            Engine(w, profile=tap, det=False)
            if method == "ar"
            else LCS(w, profile=tap, det=False, **cfg)
        )
        e.capture(pf)
        assert marks
        e.start(pf, 256)
        for _ in range(8):
            e.replay()
            e.read()
        wraps = []

        class Monitor:
            def __init__(self, g):
                self.g = g
                self.before = event()
                self.after = event()
                wraps.append(self)

            def replay(self):
                self.before.record()
                tic = time.perf_counter()
                self.g.replay()
                self.host = 1000 * (time.perf_counter() - tic)
                self.after.record()

        e.graph.parts = [(Monitor(g), args, out) for g, args, out in e.graph.parts]
        e.graph.g = Monitor(e.graph.g)
        cycles = []
        e.start(pf, 256)
        for _ in range(16):
            tick = event()
            last = event()
            torch.cuda.synchronize()
            tic = time.perf_counter()
            tick.record()
            e.replay()
            last.record()
            got = e.read()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - tic) * 1000
            totals = defaultdict(float)
            phase_time = defaultdict(float)
            for (phase, label, before), (_, _, after) in zip(
                marks, marks[1:] + [("end", "end", last)]
            ):
                dt = before.elapsed_time(after)
                phase_time[phase] += dt
                totals[label] += dt
            totals["entry"] = tick.elapsed_time(marks[0][2])
            cycles.append(
                dict(
                    tokens=got,
                    wall_ms=ms,
                    gpu_ms=tick.elapsed_time(last),
                    operators_ms=dict(totals),
                    phases_ms=dict(phase_time),
                    graph_gpu_ms=sum(g.before.elapsed_time(g.after) for g in wraps),
                    graph_submit_cpu_ms=sum(g.host for g in wraps),
                    segments=len(wraps),
                )
            )
            if 200006 in got:
                break
        dump(dest / (method + "-profile.json"), dict(ids=ids, cycles=cycles))
        print("Profile", method, len(cycles), cycles[-1])
        del e
        wraps.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = parser()
    p.add_argument("--policy", type=Path, required=True)
    a = p.parse_args()
    assert a.stage == "profile" and a.cases == "var3,var4,var5"
    run(a, profile)
