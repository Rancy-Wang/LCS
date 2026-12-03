# Read-only design review before Gate 1

These are design constraints, not claims of implemented or validated behavior.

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
