# LCS

Independent Ouro inference runtime. The engine base is derived from
[MisakiTaro0414/floodgates@351b77a](https://github.com/MisakiTaro0414/floodgates/tree/351b77a66f18b7e0bd1eee1c651e49345e34fe04),
under Apache-2.0; see LICENSE and the source manifest. Imported files retain the
upstream behavior and document local modifications in their headers.

Development and experimental publication use **test** only. The native LCS/LCSH
paths are subject to sequential gates; their presence or performance is not
claimed until recorded in the experiment results.

## Reproduce the AR gate

Use the specified shared experiment Python without installing or replacing its
dependencies. The benchmark sets package paths explicitly, checks source SHAs,
uses an independent worker per batch/method, and writes raw evidence outside Git.

```bash
cd /homes/ruoxi07/repo/LCS
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python \
  benchmarks/bench_ouro_2k.py gate1 \
  --output /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/round-1
```

Defaults: A10 GPU6, B=1,2,4,8,16, supplied L=2048 fixture, 128 greedy output
tokens, ignore EOS, warmup and two timed repeats. The launcher refuses to start a
worker on a nonempty GPU, records system/GPU state before and after each worker,
and runs workers sequentially. Do not run two launchers against the same GPU.

`official_decode_tok_s` excludes prefill and the last look-ahead drain, exactly
as the original engine. `fully_drained_e2e_tok_s` includes prefill, host work and
all pending device work. The two acceptance-length definitions are separate:
active-row `emit_per_row` and outer-loop `gamma_outer = 127 / n_cycles`.

See `experiments/2026-12-03-ouro-lcs-vs-floodgates/record.md` for the plan,
10-round budget, gates, environment and evidence locations.

## Native LCS candidate (Gate 2 pending)

`lcs.engines.lcs_engine.LCSEngine` implements Q_VER=4, Q_TOTAL=5 for ut>0,
with private temporary KV and accepted-prefix publication. It is a candidate,
not yet validated on the GPU. `benchmarks/check_lcs_attention.py` checks masks,
poisoned rejected branches, exact DET verifier output and commit ownership.
`benchmarks/bench_lcs.py --output <external-log-directory> --profile` runs paired
DET=1/0 AR and LCS workers. Both require an actually idle GPU; the launcher
refuses occupied devices. LCSH is not yet implemented.
