# LCS

Independent Ouro LCS/LCSH inference runtime, derived from
[MisakiTaro0414/floodgates@351b77a](https://github.com/MisakiTaro0414/floodgates/tree/351b77a66f18b7e0bd1eee1c651e49345e34fe04)
under Apache-2.0. See [LICENSE](LICENSE) and the source manifest; imported files
retain upstream attribution. Development, commits and experiment publication use
**test** only.

The full 2K comparison is in [RESULTS.md](experiments/2026-12-03-ouro-lcs-vs-floodgates/RESULTS.md),
with [90-row CSV](experiments/2026-12-03-ouro-lcs-vs-floodgates/MATRIX_OURO_2K.csv)
(88 measured cells and two official B=1 cost N/A rows), profiles, per-cell raw
paths and GPU evidence. DET=1 passes exact paired greedy parity for every batch
and method. DET=0 has 25 explicitly recorded BF16-boundary divergences; it is
**not** universally token-identical. FG leads at B=1/2; the best LCSH is near FG
at B=4 and slightly faster at B=8/16 on this fixture. DSpark is not always better
than Base. See the report for complete decode/E2E and acceptance definitions.

## Inkling-2-Mini and VarLoop

The standalone text engines in `lcs/engines/inkling2_engine.py` and
`lcs/engines/inkling2_lcs.py` support greedy B=1 on A100. Mini uses three
passes. VarLoop supports three, four or five passes. See the
[runbook](experiments/2026-12-24-inkling2-varloop-lcs/RUNBOOK.md),
[correctness and calibration checks](experiments/2026-12-24-inkling2-varloop-lcs/GATES.md)
and [paired Math500 results](experiments/2026-12-24-inkling2-varloop-lcs/RESULTS.md).
All measured pairs agreed on tokens and stopping positions. LCS was slower
in aggregate at every tested depth.

## Runtime

`BatchEngine` supplies plain AR for B=1/2/4/8/16. `LCSEngine` implements Q_VER=4,
Q_TOTAL=5 at ut>0, early pivots, archived proposals, shallow KV0 decoupling and
accepted-prefix publication. `LCSHEngine` uses Q_HEAD=4, Q_VER=8, Q_TOTAL=9 with
five-layer DFlash tails. Base_10k and DSpark load separately; DSpark uses its own
full fine-tuned backbone plus Markov head.

Fixed mode captures draft, verify and commit with ahead launch. Cost mode
calibrates packed token buckets at Lcal=2048 and chooses ragged allocations from
active-row confidence and measured cost, using pinned policy readback. DFlash
uses fused norm/GEMM, dual-context Triton attention and independent accepted-only
context KV. Decode runs in CUDA Graphs. Fused target RoPE/private-KV publication
preserves the original arithmetic and branch ownership.

## Reproduce on an idle A100-80GB

Access A-series hosts through the retained X5 SSH jump connection. Use the
existing environment without replacing its dependencies. On the selected host,
verify a clean `test` checkout and fresh GPU availability first:

```bash
cd /homes/ruoxi07/repo/LCS
export LCS_PY=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python
export CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$CUDA_HOME/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1
export LCS_RUN=/homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/reproduce-$(date -u +%Y%m%dT%H%M%SZ)

# One command runs all methods, DET=1/0, warmup + two timed repeats and profiles.
$LCS_PY benchmarks/bench_matrix.py final --gpu 3 \
  --uuid GPU-5c246b45-e69d-f105-7e30-c7a2d2b4f4c8 \
  --batches 16,2 --output "$LCS_RUN/gpu3" --profile
```

Defaults use the specified Ouro-2.6B-Thinking model (four recurrences), fixture
SHA256 `47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40`,
L=2048, 128 greedy output tokens and ignore_eos=True. Torch is 2.14.1+cu130,
Triton 3.8.0. The worker sets the aligned Floodgates flags and source paths.

For parallel execution, run these independent commands in separate retained
terminal panes **only after confirming each card is currently idle**. Together
with GPU3 above, they reproduce the final per-B assignment on A13:

```bash
$LCS_PY benchmarks/bench_matrix.py final --gpu 4 \
  --uuid GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5 \
  --batches 8,4 --output "$LCS_RUN/gpu4" --profile
$LCS_PY benchmarks/bench_matrix.py final --gpu 5 \
  --uuid GPU-59f5ff86-90f7-34a8-f400-c047533e8548 \
  --batches 1 --output "$LCS_RUN/gpu5" --profile
```

Never run two launchers on one card. Every B's methods and plain denominator
must use one host/physical UUID. The launcher checks no compute processes,
0% utilization and <=4 MiB before/after each worker; the A13 Persistence Mode
baseline is **4 MiB**, not 0. It monitors external PIDs every two seconds and
stops only its own child on contention or monitoring failure. It refuses raw
output inside Git or a nonempty output directory. Following interruption, use
a fresh directory to rerun the affected B/card and retain previous evidence;
the entry does not automatically resume or merge partial matrices.

Outputs include `launcher.json`, per-worker JSON/logs/traces,
`matrix-summary.json` and `MATRIX_OURO_2K.csv`. Keep these raw outputs outside Git.
The published table additionally contains detailed acceptance counters and
first-divergence evidence derived from the per-worker JSONs.

`official_decode_tok_s = B*127/t_decode` excludes prefill and final ahead drain;
`fully_drained_e2e_tok_s = B*128/wall` includes prefill, host work and all pending
work. Preparation/graph capture/calibration precedes generation wall timing.
Active-row emit and `gamma_outer = 127/n_cycles` are distinct. FG cycle emission
can include final overshoot; the report also supplies clipped delivered emit.

## Focused validation and history

On a freshly idle selected GPU, the numerical/ownership and fusion checks are:

```bash
$LCS_PY benchmarks/check_hybrid.py --cpu
$LCS_PY benchmarks/check_hybrid.py --gpu 3
$LCS_PY benchmarks/check_rope_store.py --gpu 3 --output "$LCS_RUN/rope-store.json"
```

These focused check programs require an external idle/process guard; they are
not the monitored matrix launcher. Do not overlap them with benchmark workers.
Use `bench_matrix.py gate3` for the paired LCSH gate subset, or `final` for all
methods. Historical Gate1 is available through `bench_ouro_2k.py gate1`; its A10
results are archived separately and never supply A13 speedup denominators.

The [record](experiments/2026-12-03-ouro-lcs-vs-floodgates/record.md) preserves all
plans, failures, resource retries and the user's extension from 10 to 20 rounds.
Delivery uses **11/20 rounds**: inference at `2d4da09`, guarded launcher at
`c69ef94`. The remaining rounds were not used for unsupported tuning.
