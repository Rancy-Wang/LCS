# Results — Gate 1 completed; full matrix pending

Tested commit: `bc561a4a8b9f39cd8dfbadb2c7abe59f7a9ccb30`, A10 GPU6 A100-SXM4-80GB. Warmup + two timed repeats per independent worker. DET=0. Medians below.

| B | FG plain tok/s | lcs-plain tok/s | deviation | token parity |
|---|---:|---:|---:|---|
| 1 | 50.641 | 50.642 | +0.0003% | PASS |
| 2 | 90.826 | 90.831 | +0.0052% | PASS |
| 4 | 153.574 | 153.544 | -0.0192% | PASS |
| 8 | 236.380 | 236.377 | -0.0014% | PASS |
| 16 | 324.387 | 324.368 | -0.0056% | PASS |

All five cells also lie within ±2% of the supplied historical reference. B=1 BatchEngine 50.642 tok/s vs legacy Engine 50.628 tok/s: throughput non-regression passes, but the small +0.027% difference is not evidence of a statistically meaningful speedup.

Legacy Engine and BatchEngine DET=0 outputs differ at zero-based output position 26 (legacy ID 3, batch ID 4). Gate 1 token parity uses native BatchEngine plain, and passes. No numerical root cause has yet been established for legacy-vs-batch; do not label it proven ULP drift.

All 11 worker exit codes were 0. Each had 0 MiB GPU6 before and after in the launcher ledger. A separate first attempt failed CUDA initialization without the existing compatibility library; that failure is preserved. Subsequent unrelated GPU jobs briefly occupied all A10 GPUs and then exited; no other process was modified.

Raw logs: `/homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/round-1-compat/`; initial environment failure in sibling `round-1/`.

`MATRIX_OURO_2K.csv` currently contains only AR measurements, not the final requested methods. LCS, both LCSH checkpoints, fixed/cost, DET=1 parity and kernel profiles are NOT RUN. Gate 2 and Gate 3 are pending.

Official decode excludes the final ahead drain; fully-drained E2E includes it. Raw per-repeat input/output IDs, full fixture/template metadata, timings and cycles remain on A10.
