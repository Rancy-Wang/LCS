# Round 9/20 — complete same-card-per-B matrix

Unchanged implementation `cb8c593` / requested candidate `abae24b`; document-only worker HEADs are retained in the evidence. All 88 required workers complete, two B1 FG cost rows are N/A. All 44 DET1 cells have exact paired greedy parity. DET0 has 25 disclosed mismatching cells; see the first-difference/logit evidence. Both repeats and the separate diagnostic replay agree within each cell.

A13 assignments: B1/2 GPU5 `GPU-59f5ff86-90f7-34a8-f400-c047533e8548`; B4/8 GPU4 `GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5`; B16 GPU3 `GPU-5c246b45-e69d-f105-7e30-c7a2d2b4f4c8`. All methods within each B use that UUID. Every accepted cell has exit0 and pre/post <=4MiB,0%,empty selected compute-apps. Actual persistence baseline is4MiB. Foreign-process interruptions are excluded and retried individually.

Native FG plain and lcs-plain have exact IDs at all B/both DET modes; largest throughput deviation is0.119181%. Fixture SHA47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40, L2048,128tokens, greedy,ignoreEOS, warmup+2timed repeats. Torch2.14.1+cu130 / Triton3.8.0 and original flags.

## DET=0 official decode tok/s

|Method|B1|B2|B4|B8|B16|
|---|---:|---:|---:|---:|---:|
|fg-plain|50.84|91.21|154.22|237.37|325.24|
|fg-fixed|254.94|439.38|458.28|645.45|793.47|
|fg-cost|N/A|441.57|481.94|694.39|1063.05|
|lcs-plain|50.84|91.21|154.22|237.36|325.25|
|lcs|158.44|281.31|387.30|559.89|779.89|
|lcsh-dflash-fixed|225.12|394.47|479.65|651.40|873.58|
|lcsh-dflash-cost|223.52|395.38|449.50|706.76|1072.78|
|lcsh-dspark-fixed|231.00|389.54|470.38|656.38|922.46|
|lcsh-dspark-cost|228.82|390.30|429.55|674.72|933.75|

## DET=1 official decode tok/s

|Method|B1|B2|B4|B8|B16|
|---|---:|---:|---:|---:|---:|
|fg-plain|34.98|65.93|116.00|190.90|281.27|
|fg-fixed|191.68|342.95|321.21|441.70|588.51|
|fg-cost|N/A|347.44|369.45|552.16|701.38|
|lcs-plain|35.03|65.93|115.99|190.91|281.35|
|lcs|108.75|198.10|250.16|352.53|438.59|
|lcsh-dflash-fixed|153.80|274.24|268.52|366.78|484.97|
|lcsh-dflash-cost|152.97|278.03|301.47|444.69|576.94|
|lcsh-dspark-fixed|158.70|270.91|265.84|363.71|481.13|
|lcsh-dspark-cost|157.86|273.41|291.29|432.83|560.76|

## Interpretation and evidence

The best LCSH variant does not win every batch. FG leads B1/B2; B4 best LCSH is approximately level with FG cost; B8/B16 Base cost is slightly faster than FG cost. DSpark is better in some fixed cells and worse in others. Two timed repeats do not establish statistical significance for small differences. DET0 numerical differences may also affect acceptance trajectories; exact DET1 comparison is provided separately.

`MATRIX_ROUND9_ARCHIVE.csv` contains all timing/acceptance/parity fields and raw paths; `round9-full-matrix.json` contains repeated metrics, top-logit diagnostics, commands and idle proofs. `PROFILE_ROUND9.csv` separates target GEMM/MQ, DFlash, Markov and other device work. Trace durations/gaps include profiler instrumentation; they are not an uninstrumented host-stall measurement.

Official decode=B*127/t_decode, drained E2E=B*128/wall including prefill and outstanding work. emit_per_row averages active row-cycles; outer gamma=127/n_cycles. Actual acceptance uses actual verified drafts; nominal LCSH acceptance uses7*active_row_cycles. Native FG cycles can include terminal overshoot before output clipping (the CSV reports it); the requested FG effective rate=(emit_per_row-1)/avg_k_b uses those original cycle records. LCSH rows clip to remaining output budget. reuse_rate measures offered next heads wider than one, including the final offer, not a fraction of output tokens. Offline graph capture/calibration is outside generation wall.

Historical A10/A12 evidence remains archival; it supplies no denominator in this matrix. Round10 will evaluate a measured RoPE/private-KV-store fusion and unprofiled policy-gap diagnostics, while preserving this complete round9 snapshot.
