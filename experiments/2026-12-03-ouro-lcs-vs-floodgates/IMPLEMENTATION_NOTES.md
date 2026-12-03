# Implementation evidence and original design review

The design review below was written before Gate 1. Final validated behavior is summarized here; historical constraints are retained for context.

## Final validated implementation (round11/20 delivery)

- Inference candidate `2d4da09`; the round11 launcher `c69ef94` does not change
  the inference tree or timed worker. Full results and limitations are in
  [RESULTS.md](RESULTS.md), with same-UUID per-B evidence.
- Hybrid ut0 computes the full verifier logits and early pivot; ut1 refines the
  chain; ut2 appends only and projects the speculative lane; ut3 completes exact
  verification. Reuse requires a matching ancestor/prefix and correction;
  rejected verifier suffixes are never fallback head tokens.
- DFlash head context has three slots. Five-layer draft inference uses static
  context KV and private head KV, fused norm/GEMM and dual-context attention,
  all captured in graphs. Large GEMMs dispatch through Floodgates configuration
  or cuBLAS; masking does not force every shape through the small-M kernel.
- Cost mode calibrates total-token buckets at Lcal=2048, zeros finished rows and
  scores expected output against measured bucket cost. Ragged graphs use the
  same accepted-prefix ownership contract as fixed graphs.
- Round9 skips inactive-row MQ traversal; round10 fuses RoPE with private KV
  stores. The latter passed 236 bitwise/poison/slot checks and 20 CUDA Graph/Event
  comparisons, removing 192 separate store launches per hybrid cycle.
- DET1 is strictly paired across all five batches. DET0 is not universally
  identical: first-logit differences of 1–2 BF16 ULP are recorded alongside
  cache/mask/state tests. The measurements do not prove a global performance
  optimum outside the specified fixture and hardware.

## Original pre-Gate1 review

## Evidence boundaries

- Floodgates `BatchEngine`: four complete target recurrences, continuous static
  KV `(R, layer, B, H, tmax, D)`, fused sandwich norms, fixed/cost graph scheduling.
- SGLang `CycleGraph`: Q=4 (hybrid Q=8), extra speculative lane only at ut>0;
  dynamic width, pivot/root changes reset the draft chain, final exact target
  verify chooses the emitted prefix. Retained suffix token IDs are proposals,
  never permission to retain rejected target KV.
- Standalone hybrid script: physical taps [1,12,23,34,45] before each loop-end
  norm; final-recurrence taps condition committed DFlash context. Piggyback taps
  are shallow branch-owned context and require separate masks/ownership.

## Numerical parity

Upstream DET=0 plain attention uses FP32 probabilities; its MQ verification
attention rounds probabilities to BF16 and changes tile boundaries. DET=1 fixes
both GEMM reduction order and absolute-position attention tiling. A new MQ
implementation must preserve the latter to diagnose any DET=0 divergence.
Passing DET=1 alone does not automatically attribute a DET=0 mismatch to ULPs:
record the first mismatch and compare target logits with the same committed
prefix, plus cache/mask/rollback evidence.

## KV ownership and scans

The target committed prefix, private verification tail, speculative branch tail,
and DFlash committed context must have independent validity. Speculative
positions need not equal verification columns after an early pivot. An MQ
kernel should load the common prefix tile once for all queries that share that
KV source. In shallow decoupled layers the speculative lane reads KV0 while
verification reads KV_ut: these are different data and cannot be represented by
one aliased buffer. A joint traversal may load each distinct source once; it
must never silently replace either source to claim a single scan.

## Measurements

Official `run_wave` cycle records include pre-clipping n_new on each active host
row. Retain these raw counts for direct Floodgates comparison, and distinguish
clipped delivered tokens from accepted/verified computation. Count head/tail
verified proposals explicitly; report sequentially tested proposals separately
if needed. Outer gamma is 127 divided by outer cycles, not mean emit/active row.
The final ahead launch is excluded from official decode time, included in the
external fully-drained wall measurement.

## Checkpoint isolation

Base_10k loads all five DFlash layers from its safetensors. DSpark loads its own
full fine-tuned `draft_model` plus `dspark_markov`; do not combine Base_10k
backbone weights with the DSpark head. Validate checkpoint/config keys, shapes,
taps, step metadata and hashes independently.
