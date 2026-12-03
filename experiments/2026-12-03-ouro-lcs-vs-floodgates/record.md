# Ouro LCS / LCSH vs Floodgates, L=2048

## Identity and immutable constraints
- Task: 2026-12-03-ouro-lcs-vs-floodgates. Budget: 10 modification + validation rounds, shared across phases/chats.
- Local: /Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/LCS
- Remote: A10 /homes/ruoxi07/repo/LCS; branch test only. Never publish to main.
- Initial main/test: 646d4612b0c0f5d07a9173ed182cc573306fb791.
- Floodgates source: MisakiTaro0414/floodgates@351b77a66f18b7e0bd1eee1c651e49345e34fe04; Apache-2.0.
- SGLang reference HEAD: 1a0592b6d3bc918d14b7d74433f8c6f2231e5956. Existing untracked evidence preserved; reference only.
- Read-only remote references: /homes/ruoxi07/repo/floodgates-official, /homes/ruoxi07/repo/LoopCache-official; hybrid scripts under /homes/ruoxi07/experiments/ouro-hybrid-dflash-20261202/scripts/.
- Raw logs: /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/. No weights, datasets, raw traces or caches in Git.
- Model: /homes/ruoxi07/models/Ouro-2.6B-Thinking, BF16, 48 physical layers, total_ut_steps=4.
- Python: /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python.
- Fixture: /homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json; SHA256 47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40.
- Inputs: fixture input_ids['2048'], prompts[i % len(ids)], 128 output tokens, ignore_eos=True, greedy. Fixture already contains original token prefixes; do not apply a second template. Preserve complete input IDs and template metadata in raw evidence.
- Environment: DET=0 SHARE=0 FP32P=1 FUSED=1 PIPE=1 PREFILL=eager PREFIX=0 GEMM=triton EXACT1=1 CALIB=0 GEMM_TMAX=64. Repeat parity with DET=1.

## Six-part plan (before code changes)
1. Purpose: build an independent Ouro runtime on the Floodgates engine, establish zero-regression AR, then native LCS and distinct Base_10k / DSpark LCSH paths.
2. Steps: import engine and provenance -> Gate 1 -> native LCS -> Gate 2 -> native DFlash/DSpark fixed and calibrated ragged cost -> Gate 3 -> full paired matrix. Do not advance past a failed/unexecuted gate.
3. Scope: only LCS/lcs/{models,engines}, package metadata, benchmark/profile scripts, experiments/2026-12-03-ouro-lcs-vs-floodgates. Round 1 imports the unchanged engine (namespace/provenance only) and AR gate harness.
4. Success criteria: Gate 1 all B=1,2,4,8,16 token IDs strictly equal to native Floodgates plain and throughput within ±2%; B=1 BatchEngine no slower than old Engine. Gate 2/3 DET=0/1 parity at all B; investigate DET=0 disagreements with DET=1 and numerical evidence, cache/mask tests, kernel profiles. Final full matrix includes both LCSH checkpoints and fixed/cost modes separately.
5. Risks: BF16 accumulation/rounding differences, distinct shallow KV0 and target-depth caches, rejected-branch pollution, final-recurrence pre-norm DFlash feature semantics, ragged allocation/active masks, asynchronous readback, GPU clocks and other users' activity. Preserve failed evidence; do not weaken gates or claim global optimality without measurements.
6. Validation: local syntax/diff checks; reviewed commits pushed only to origin/test, remote ff-only pull and SHA/import verification; A10 GPU6 on specified Python/environment. Each cell in a separate process, warmup + >=2 repeats. Before/after GPU/process/memory/port checks; no interference with others. Measure official_decode_tok_s=B*127/t_decode and fully_drained_e2e_tok_s=B*128/wall independently; prefill/decode/cycle time, paired speedup, active-row emit, 127/n_cycles, accepted/verified drafts, head/tail/reuse/verify length and parity. Keep raw outputs on A10.

## Phase 0 evidence (0/10; read-only analysis / repository setup)
- Local clone and git switch -c test; git push -u origin test: exit 0.
- A10 clone --branch test: exit 0; both HEADs match initial main above; origin tracks test.
- X5 persistent exec session 79402, host x5, user ruoxi, shell PID 543635, ControlPath /tmp/lcs-01a23b42-x5.sock.
- A10 persistent exec session 41500, host a10.mit.edu, user ruoxi07, shell PID 2974185, ControlPath /tmp/lcs-01a23b42-a10.sock. SSH_CONNECTION proves source X5 18.25.6.221. Neither session is intentionally closed.
- GPU6: GPU-cb6f61c7-9ca8-fe07-b00e-6f4b177a93e6, NVIDIA A100-SXM4-80GB, 81920 MiB total, 0 MiB used at initial check. Other user's scheduler on GPU1 observed; untouched.
- Host available memory ~1.9 TiB, swap 7.9/8 GiB used; /homes ~4.1 TiB available. Ports inspected; benchmark does not serve a port.
- Floodgates clean main HEAD and fixture SHA256 match requested values.
- Reference source read via git archive over checked, live A10 ControlMaster into /tmp/lcs-01a23b42-reference (not a deployment channel). Hybrid scripts copied read-only to local temporary reference directory over same connection.
- Read OuroMin, fused_gemm, decode_attn, decode_attn_batch, det_kernels, Engine, BatchEngine, LICENSE; native SGLang LCS state/refinement/finish and hybrid draft loading; standalone hybrid forward and graft/commit flow.
- Important semantics: BatchEngine plain/fixed runs one cycle ahead; official t_decode excludes final drain. Outer wall measurement must include it. Fast AR attention uses FP32 probabilities; multi-query attention uses BF16 probabilities. DET=1 uses M-invariant matmul and absolute cache tiling. Shallow decoupling reads a distinct KV source (KV0) only for draft; cannot alias it to verifier KV.
- Standalone metrics are reference only: its host loop may overshoot per-row token budgets and its acceptance denominator is sequentially visited proposals. New metrics must explicitly count computationally verified proposals and clipped outputs.

## Round 1/10 — started
- Candidate: namespace/provenance-only engine import plus independent AR benchmark/gate harness.
- Hypothesis: identical code + identical execution path matches native Floodgates tokens and throughput; BatchEngine B=1 must be measured against Engine rather than assumed.
- Gates: Gate 1 pending; Gate 2/3 and final matrix NOT RUN.
- Commands/SHAs/results: pending implementation and validation.
- Local validation: AST parse all new Python; compare all 7 imported engine/model ASTs after namespace normalization: PASS, exit 0. `python3 benchmarks/bench_ouro_2k.py --help`: exit 0. `git diff --check`: exit 0.
- Benchmark convention: EXACT1=1 explicitly sets fg.EXACT_ROUND=1 for both packages (upstream does not consume this environment variable). Source import is otherwise behavior-identical.
- A10 environment confirmed: torch 2.14.1+cu130, triton 3.8.0. LoopCache reference HEAD e8bb649c260dce7ece85958ce1288b131596c74e; existing untracked bytecode/build/egg-info observed and preserved.
- Planned remote command: specified Python `benchmarks/bench_ouro_2k.py gate1 --output /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/round-1`; sequential independent workers, same GPU6, warmup 16 + 2 timed repeats of 128 outputs per worker; tmax=2304, prepare Lcal=2048. Native FG and lcs paired for each B, plus native single Engine at B=1.
