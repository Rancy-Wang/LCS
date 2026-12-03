"""Paired active-row bitwise checks and CUDA Graph/Event idle-scan benchmark."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--gpu', type=int, default=5)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lcs.engines.ragged_attention import RaggedLCSAttention

torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.manual_seed(903)
dev, dt = 'cuda', torch.bfloat16
H, D, T, W = 16, 128, 2304, 8
records = []
checks = 0


def graph_ms(call):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(10):
            call()
    for _ in range(5):
        graph.replay()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for _ in range(9):
        start.record(); graph.replay(); end.record(); end.synchronize()
        times.append(start.elapsed_time(end) / 10)
    return statistics.median(times)


for B in [1, 2, 4, 8, 16]:
    rand = lambda *shape: torch.randn(*shape, device=dev, dtype=dt) * .3
    caches = [rand(B, H, T, D) for _ in range(4)]
    tails = [rand(B, H, W, D) for _ in range(4)]
    branches = [rand(B, H, 4, D) for _ in range(2)]
    patterns = {
        'full': [True] * B,
        'alternating': [i % 2 == 0 for i in range(B)],
        'last_only': [i == B - 1 for i in range(B)],
        'empty': [False] * B,
    }
    for det in [True, False]:
        old = RaggedLCSAttention(B, H, D, T, W, dev, det, skip_idle=False)
        new = RaggedLCSAttention(B, H, D, T, W, dev, det, skip_idle=True)
        for label, mask in patterns.items():
            active = torch.tensor(mask, device=dev)
            width = torch.where(active, 8, 0).long()
            # Exercise unequal packed verifier offsets as well as finished rows.
            if label == 'alternating':
                width = torch.where(active, torch.arange(B, device=dev) % 5 + 3, 0)
            qs = width.cumsum(0) - width
            lens = torch.full((B,), 2048, device=dev, dtype=torch.long)
            base = width.clamp_max(3)
            N = B * W
            for ut in range(4):
                start = torch.full_like(width, max(0, ut - 1))
                q = rand(N + B * (ut > 0), H, D)
                for shallow in ([False] if ut == 0 else [False, True]):
                    def call(att):
                        return att(q, *caches, *tails, *branches, lens, width,
                                   base, start, qs, N, ut, shallow)
                    ref, out = call(old), call(new)
                    for b, enabled in enumerate(mask):
                        if enabled:
                            s, n = int(qs[b]), int(width[b])
                            assert torch.equal(ref[s:s+n], out[s:s+n]), (B, det, label, ut, shallow, b)
                            if ut:
                                assert torch.equal(ref[N+b], out[N+b]), (B, det, label, ut, shallow, 'spec', b)
                        elif ut:
                            assert torch.isfinite(out[N+b]).all() and not out[N+b].any()
                    checks += 1
                    # One representative final-recurrence kernel per pattern;
                    # all paths above are checked independently for correctness.
                    if not det and ut == 3 and not shallow:
                        before = graph_ms(lambda: call(old))
                        after = graph_ms(lambda: call(new))
                        record = dict(B=B, active_rows=sum(mask), pattern=label,
                                      baseline_ms=before, skip_idle_ms=after,
                                      speedup=before / after)
                        records.append(record)
                        print(json.dumps(record), flush=True)
            # Finished rows can contain arbitrary stale/poisoned private data.
            # Verify zero outputs without relying on benign inactive memory.
            poisoned = [t.clone() for t in caches + tails + branches]
            for t in poisoned:
                t[~active] = float('nan')
            out = new(q, *poisoned[:4], *poisoned[4:8], *poisoned[8:],
                      lens, width, base, start, qs, N, 3, True)
            for b, enabled in enumerate(mask):
                if not enabled:
                    assert torch.isfinite(out[N+b]).all() and not out[N+b].any()
            del poisoned
        print('PASS active bitwise / inactive zero / poison', B, int(det), flush=True)
    del old, new, caches, tails, branches, q, ref, out
    torch.cuda.empty_cache()

a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(dict(checks=checks, records=records), indent=2) + '\n')
print('PASS idle attention', checks, 'paired cases', flush=True)
