# Current status: Gate2 passed; Gate3/full matrix incomplete

Current candidate `cb8c593` (round9/10; implementation repair in `1074797`).
Round9 CPU and complete GPU unit checks pass; full-model regression is blocked
by repeated external GPU occupancy. No benchmark worker is currently running.
The quick quality numbers below remain explicitly round8 evidence.
All current quick results below use A13 GPU5, UUID
`GPU-59f5ff86-90f7-34a8-f400-c047533e8548`. GPU3 and4 were occupied before
round6, so the user's authorized fallback selected GPU5. Historical A10/A12/GPU3
numbers are archives and are never combined into these speedup ratios.

## Round8 quick quality and correctness results

Warmup plus two timed repeats, independent workers, exact L=2048 fixture,
128 tokens, greedy, ignore EOS. Values are medians. Every worker exits0 and
returns to4MiB/0%/no selected compute processes (Persistence Mode baseline).

|DET|B|Method|Decode tok/s|Speedup|emit/active row|outer gamma|Parity|
|---|---|---|---:|---:|---:|---:|---|
|1|1|lcs-plain|34.982|1.000x|1.000|1.000|PASS|
|1|1|lcsh-dflash-fixed|154.169|4.407x|5.292|5.292|PASS|
|1|1|lcsh-dspark-fixed|159.130|4.549x|5.522|5.522|PASS|
|1|4|lcs-plain|116.042|1.000x|1.000|1.000|PASS|
|1|4|lcsh-dflash-fixed|253.409|2.184x|4.269|3.175|PASS|
|1|4|lcsh-dspark-fixed|251.330|2.166x|4.233|3.175|PASS|
|0|4|lcs-plain|154.254|1.000x|1.000|1.000|PASS|
|0|4|lcsh-dflash-fixed|459.133|2.976x|4.379|3.629|BF16 boundary mismatch|
|0|4|lcsh-dspark-fixed|452.341|2.932x|4.305|3.629|BF16 boundary mismatch|

Base B1 is restored to24cycles/5.291667 emit; DSpark23cycles/5.521739.
B4 DET1 Base4.268908 andDSpark4.233333 both exceed the respective original e46
B4 references4.096774 and4.163934. Current B4 row-cycle counts are Base
[24,23,32,40] andDSpark[23,24,33,40]. The outer-loop gamma is3.175 for both;
it is not the active-row emit metric.

The initial quick launcher exited5 on a DSpark>=Base ranking condition. The user
explicitly released that condition; it has been removed. Full round8 DET1 then
passed all20 hybrid cells; DET0 B1/2/4/8 completed, but external GPU5 workloads
blocked B16. See `gate3-round8-full-partial.json`; the contaminated B16 AR cell
is excluded. GPU4/6 also had external jobs during migration checks, so valid
round9 unit windows and partial full regression used GPU5. Subsequent GPU4 attempts were also
interrupted by external jobs. No cross-card
performance ratios are reported.

Round9 skips MQ prefix/private-tail work for width=0 rows. All280 paired GPU
attention cases preserve active outputs bitwise in both DET modes; poisoned
inactive KV yields finite zero speculative outputs. Half-active B2/4/8/16
attention microbench speedups are1.768/1.773/1.635/1.689x; full-active overhead
is below1% for this kernel. Full-model speedup remains to be measured. The
complete DFlash/DSpark GPU suite also passes. `round9-unit-summary.json` records
all evidence; invalid GPU4 timing is excluded.

B4 DET0 native LCSH first diverges from paired AR atrow3/index11: AR IDs260/623
both have logit22.875; LCSH ID623 has23.0 andID260 has22.875. Both checkpoints
show the same one-ULP boundary; pairedDET1 is exact and ownership/mask tests pass.
This is disclosed numerical non-parity, never reported as strictDET0 parity.

## Repair and numerical checks

The stopped round6 candidate `e7393a5` passed targetDET1 parity but had a draft
scheduling quality regression. It delayed the early pivot untilut1, reset atut2,
and let a rejected verifier suffix refill the next head. The repaired candidate
initializes the pivot atut0, refines atut1, only appends atut2 (spec-only readout),
and permits a reused head only if its source conditioning prefix and exact
correction match. Tokens and features share the same source slots.

DFlash head-context projection uses3slots. Large M/vocab/feature GEMMs use the
Floodgates Triton/cuBLAS dispatcher; small masked GEMMs use two stages. Greedy
ID and confidence reduction is fused. These changes preserve target arithmetic.

Round8 CPU tests:5passed. GPU tests: DET0/1 ragged/fixed attention equivalence,
poisoned branch isolation, accepted-only target/DF commits, ordinary residual,
masked GEMM, confidence/tie handling, complete drafter graph capture/replay.
Full real-weight forward versus independent reference: Base relativeRMS0.007464,
cosine0.999972; DSpark0.006670/cosine0.999978. These drafter numerical tolerances
are separate from the exact full-target parity gate.

## Evidence and metric definitions

`gate3-round8-quick.json` contains compact metrics and all pre/post idle proofs.
`MATRIX_OURO_2K.csv` currently contains QUICK_DIAGNOSTIC_ONLY rows, not the full
requested matrix. `MATRIX_GATE1_A10_ARCHIVE.csv` preserves the historical AR CSV.
Large per-cell IDs, cycles, first10cycle traces and logs remain under
`/homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/a13-round-8-gpu5/`.

Official decode is B*127/t_decode; fully-drained E2E is B*128/wall. Actual accept
rate uses verified drafts after tail clipping; nominal rate uses7slots per active
LCSH row-cycle (the e46 convention). For example BaseB1 actual63.58% and nominal
61.31% describe the same103 accepted drafts/24cycles. The CSV includes both.

Gate3 all-five-batch repaired-candidate validation/profile and the full native
Floodgates/LCS/LCSH paired matrix are still required. Round9 is active;
round10 remains available. Full same-card final results are not yet complete.

## Historical Gate1 and Gate2 archive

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


Gate2 completed on candidate0b7c696 with the user-requested A13GPU3 DET1 B1/8/16
completion and unchanged-candidate A12 B2/4 evidence. See gate2-a13-summary.json,
gate2-a12-archived.json and record.md. This archival correctness evidence is not
used as the final same-card performance matrix.

## Current resource blocker after the idle-card request

A11 has no empty card. A13 GPU4/5/6 offer short idle windows but external jobs
repeatedly enter during our workers, even after a62.5-second continuous idle
observation. The runtime monitor terminated only this task's process groups;
interrupted/contaminated cells are excluded. A10/A12 remain reserved. X5's
occupied32GB RTX5090 cards cannot satisfy the specified80GB A100 matrix.

Valid round9 partial full-model evidence: GPU5 B1 DET1 AR35.026, LCS108.748,
Base fixed153.800tok/s, all strict parity, Base emit5.291667. GPU4 B16 DET1 AR
281.293tok/s is a separate baseline-only cell. These are NOT a completed matrix
and are never combined across cards. See `gate3-round9-partial.json` and
`round9-resource-summary.json`. Stable exclusive test availability is needed
for the remaining Gate3/Phase4 workers. Budget remains9/10; one code round left.
