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

## Round 1/10 — completed, Gate 1 PASS
- Candidate: namespace/provenance-only engine import plus independent AR benchmark/gate harness.
- Hypothesis: identical code + identical execution path matches native Floodgates tokens and throughput; BatchEngine B=1 must be measured against Engine rather than assumed.
- Initial gate state: Gate 1 pending; Gate 2/3 and final matrix NOT RUN. See conclusion below.
- Commands/SHAs/results follow below.
- Local validation: AST parse all new Python; compare all 7 imported engine/model ASTs after namespace normalization: PASS, exit 0. `python3 benchmarks/bench_ouro_2k.py --help`: exit 0. `git diff --check`: exit 0.
- Benchmark convention: EXACT1=1 explicitly sets fg.EXACT_ROUND=1 for both packages (upstream does not consume this environment variable). Source import is otherwise behavior-identical.
- A10 environment confirmed: torch 2.14.1+cu130, triton 3.8.0. LoopCache reference HEAD e8bb649c260dce7ece85958ce1288b131596c74e; existing untracked bytecode/build/egg-info observed and preserved.
- Planned remote command: specified Python `benchmarks/bench_ouro_2k.py gate1 --output /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/round-1`; sequential independent workers, same GPU6, warmup 16 + 2 timed repeats of 128 outputs per worker; tmax=2304, prepare Lcal=2048. Native FG and lcs paired for each B, plus native single Engine at B=1.
- Candidate SHA (local/origin/A10): bc561a4a8b9f39cd8dfbadb2c7abe59f7a9ccb30. Remote ff-only pull: exit 0.
- First launcher PID 3001092; fg-plain-b1 worker exit 1 before model load: cu130 saw driver interface 12080 without the existing CUDA compatibility directory. GPU6 returned to 0 MiB. Infrastructure failure, not an algorithm result.
- Same candidate retry (still round 1): LD_LIBRARY_PATH starts with existing environment/compat and environment/cuda13/nvidia/cu13/lib, CUDA_HOME=environment/cuda13/nvidia/cu13. Established project environment restored; no driver/Python installation or code change. Preserve first logs in round-1; retry logs in round-1-compat, environment.txt records actual values.
- Retry launcher PID 3005301 completed all 11 workers, each exit 0, each before/after GPU6 0 MiB. Gate summary gate1_pass=true. Paired token parity PASS at B=1/2/4/8/16; max throughput deviation 0.01923%; all within ±2% of supplied historical values.
- B=1 legacy Engine median 50.627950 tok/s; BatchEngine 50.641671 tok/s (1.000271x, effectively equal). Legacy-vs-batch tokens differ first at output index 26 (IDs 3 vs 4); not a required legacy token gate and not attributed to ULP without additional evidence. The required native BatchEngine-vs-lcs parity passes.
- Compact results in gate1-summary.json, per-repeat AR matrix in MATRIX_OURO_2K.csv, RESULTS.md. Full raw fixture/token/cycle/host records remain on A10. Initial compatibility failure remains separate.
- Post-completion unrelated jobs briefly used all A10 GPUs (GPU6 PIDs 3019354/3022015); neither was ours or modified. Later snapshot records all GPUs back at 0 MiB and empty compute process list.
- Round 1 conclusion: Gate 1 PASS; proceed to round 2. Rounds used: 1/10.

## Round 2/10 — started
- Purpose: implement zero-training native LCS (Q_VER=4, Q_TOTAL=5 after ut0, 4 full recurrences, shallow decoupling 2) after Gate 1.
- Files: lcs/engines/lcs_attention.py (joint split-KV MQ scan), lcs/engines/lcs_engine.py (state, graph, rollback/commit), benchmarks/bench_lcs.py (DET0/1 paired checks, timing/profile), related experiment documents only.
- Design: private verifier tails and speculative branch tails; committed contiguous cache changes only via accepted-prefix commit. Shared prefix scanned once for common-depth queries; shallow draft KV0 is a separate source explicitly loaded in the same traversal. Absolute tiling and DET GEMM preserve DET1 target arithmetic. Fused GEMM/prep and RoPE, full-cycle graph, pipelined ahead. Early root/pivot reset invalidates branch slots; retained guesses are reverified from embeddings.
- Success criteria: DET1 strict greedy parity for 128 outputs at all five B; DET0 parity or first-difference numerical diagnosis against DET1, KV/mask/rollback tests, cycle and kernel timing relative to paired plain. No Phase 3 before Gate 2.
- Validation: local syntax; Git-only sync; empty GPU6 preflight; per-B workers with paired AR, warmup + >=2 repeats, outputs/logs under round-2, source SHA and exit status recorded. Profile is diagnostic and separate from throughput timing.

- Candidate SHA (local/origin/A10): 505e5769c4e464515ef8a966641b1391ba45db65. Syntax AST parse: exit 0; staged diff check: exit 0; Git push/pull: exit 0, clean test worktrees.
- CPU state-machine validation: actual LCSEngine._cycle extracted with ast and executed with synthetic independent autoregressive oracle / noisy draft logits, 100 randomized cases over B=1/2/4/8/16 (620 rows), generation budgets 1..128. Exact outputs/lengths, bounded commit counts, and inert ahead replay after completion: PASS, exit 0. Raw log: /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/round-2/cpu-state-machine.log. This does NOT prove real-model/GPU correctness.
- Offline Triton compilation: CUDA_VISIBLE_DEVICES='' and explicit GPUTarget('cuda',80,32), no CUDA device initialization/execution. All 7 (ut, shallow) MQ variants plus store_tail and commit compiled to A100 code: PASS, exit 0. Shared memory 36864 bytes common / 57344 bytes shallow (DET config). Raw log: round-2/offline-compile.log under the same absolute task log root. This is compilation only, not a kernel correctness or performance result.
- GPU preflight BLOCKED: another chat's full 8-GPU Raven training started after Gate 1. GPU6 ~16133 MiB, all eight A10 GPUs occupied; training workers include 3030061..3030068 and target workers 3030494..3030513. No process was stopped or changed. Saved snapshot: /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/round-2/preflight-blocked.txt.
- GPU attention/mask/commit test NOT RUN; DET0/DET1 full-model parity NOT RUN; CUDA Event/kernel profile NOT RUN. Gate 2 remains pending. No Phase 3/LCSH implementation or final full matrix is claimed.
- GPU commands ready after a fresh 0 MiB preflight (same Python/compat environment): `CUDA_VISIBLE_DEVICES=6 PYTHONDONTWRITEBYTECODE=1 <python> benchmarks/check_lcs_attention.py`; then `<python> benchmarks/bench_lcs.py --output /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/round-2 --profile`. Preserve logs and record exit codes. Do not use GPU6 until it is actually free.
- User asked asynchronously whether to wait for A10 or authorize A11>A12>A13 with a new same-card baseline; no answer received at this record update. Default remains the explicitly requested A10. No automatic GPU watcher/job has been launched while blocked.
- Budget: round 1 complete; round 2 candidate implemented, CPU/offline checks passed, GPU validation pending. Resume this same round for unchanged-candidate GPU tests; do not reset the count. Total entered 2/10.

## A12 continuation — same round 2/10
- User explicitly authorized A12 fallback. A10 skipped: user-confirmed full 8-GPU six-epoch Raven DFlash training (`2026-12-03-specforge-full-dflash-2k/full-raven-a10`); A11 skipped: user-confirmed 2155–2445 MiB on every GPU. No other job touched.
- Switch verified at 2026-12-03T10:33:23+00:00 (18:33:23 Asia/Singapore). A12 persistent session 32060, shell PID 603253, ControlPath /tmp/lcs-01a23b42-a12.sock, SSH_CONNECTION source X5 18.25.6.221. Reuses X5 master /tmp/lcs-01a23b42-x5.sock.
- First IP connection failed host-key lookup (exit 255); used existing verified a12.mit.edu host-key alias with IP tunnel, retaining host-key validation. No global SSH changes.
- Selected A12 GPU0: GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e, NVIDIA A100-SXM4-80GB. All eight GPUs 0 MiB / 0%, empty compute process list; host available RAM 1.9 TiB, swap 426 MiB used.
- Shared clean test HEAD 63adabdc6713eb4700bf2f35eaff1db11a191d06; Floodgates reference commit and fixture SHA match immutable constraints. Model and Python paths visible. Existing compat CUDA environment reused.
- Raw preflight: /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/a12-round-2/preflight.txt.
- Same unchanged round-2 code candidate: GPU attention test, then `benchmarks/bench_lcs.py --gpu 0 --output /homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/a12-round-2 --profile`. Every worker checks GPU0 before/after. A10 Gate 1 stays archived; final speedups will use A12 same-card paired baselines only.

## Round 2/10 conclusion — GPU launch failure
- A12 attention check exit 1: shallow _split runtime compilation requests 188416 shared bytes, exceeding A100 166912. Common variant 102400 bytes. GPU0 returned to 0 MiB. Evidence: a12-round-2/attention-status.txt, compile-diagnosis.txt, ir-diagnosis.txt under absolute log root above. Runtime target sm80 and BF16 IR confirmed. Offline compilation resource counts did not predict runtime specialization; no GPU correctness claim.

## Round 3/10 — shared-memory launch repair
1. Purpose: make shallow KV0 MQ variants launch within A100 shared-memory limits.
2. Steps: reduce shallow variant pipeline stages to 1, rerun independent attention/commit check then unchanged paired Gate 2 matrix/profile.
3. Scope: lcs/engines/lcs_attention.py launch configuration only, plus this record.
4. Success: all 63 mask cases, exact DET verifier and accepted-only commit pass; then full model DET1/DET0 checks and profile.
5. Risks: pipeline depth can affect performance; no block shape or arithmetic change planned. Profile before further optimization.
6. Validation: local syntax/diff; Git test push/A12 pull; GPU0 pre/post 0 MiB; attention check and bench_lcs.py --gpu 0 --profile, >=2 repeats, logs a12-round-3. Round budget now 3/10; no Phase 3 before Gate 2.

## Round 3/10 conclusion — launch repaired, DET unit parity failed
- Candidate acac14ba7128958d8d9e3a96a52e6e54f3325b2a, local syntax/diff and push/pull exit 0. First preflight found transient 523 MiB and did not launch; follow-up all GPUs 0 MiB, no compute processes. Retry attention check ran and exited 1 at (L=256, ut=1, shallow=True), exact DET comparison. All launches now fit. GPU0 returned to 0 MiB. Logs a12-round-3/attention-status-retry.txt and det-diagnosis.txt.

## Round 4/10 — preserve deterministic accumulator order
1. Purpose: restore exact verifier attention arithmetic in shallow variant.
2. Steps: compute each source's full `acc * alpha + dot(p, v)` separately, then select the speculative lane; common verifier expression matches official CacheAttention.
3. Scope: shallow accumulator in lcs_attention.py and record only.
4. Success: strict existing mask/reference/DET/commit test, followed by full Gate 2 matrix.
5. Risks: Triton scheduling and register/shared pressure; retain shallow num_stages=1 and verify launch. No tolerance relaxation.
6. Validation: AST/diff, test-only Git sync, A12 GPU0 pre/post 0 MiB, attention check and paired bench_lcs with profile, logs a12-round-4. Budget 4/10.

## Round 4/10 conclusion
- Candidate 2c4a816a276f804c579a1e7d3e1fbb4905c083bc. AST/diff/push/pull exit 0. Attention test exit 0: 63 masks, poisoned branches, bitwise DET reference and accepted-only commit.
- A12 paired DET1 parity PASS at B=1/2/4/8/16, LCS tok/s 108.477/197.683/250.660/353.059/438.375; paired speedups 3.102/2.999/2.161/1.849/1.558. All workers exit 0, GPU0 pre/post 0 MiB in launcher.json.
- DET0 lcs-plain B1 completed; LCS B1 failed launch with 331776 shared bytes >166912, exit 1, GPU0 0 MiB. Remaining DET0 NOT RUN. Gate 2 not passed.
- Same-candidate diagnostic B1 DET1 profile worker exit 0, GPU0 0 MiB. Graph 32.512 ms, per-cycle kernel totals GEMM 24.202 ms, _split 5.562 ms, prep 1.362 ms, combine 0.441 ms, RoPE 0.432 ms, private tail store 0.333 ms. Raw trace and records: a12-round-4/lcs-b1-det1-profile.{json,trace.json,log}; compare AR DET0 graph 19.552 ms only as a different-mode diagnostic, not a paired DET1 speedup.

## Round 5/10 — fast prefix/tail separation and diagnostics
1. Purpose: remove DET0 resource failure and redundant long-prefix work; avoid ut0 extra vocabulary projections.
2. Steps: dedicated fast prefix-only traversal with the private block processed once in split 0; retain DET absolute tiling; gather one ut0 readout per row; expand attention tests and record top-logit diagnostics outside timed repeats.
3. Scope: lcs_attention.py, lcs_engine.py, check_lcs_attention.py, bench_ouro_2k.py / bench_lcs.py diagnostics, experiment records.
4. Success: DET1 exact unit/model parity, fast SDPA mask/ownership checks, all five DET0 workers launch and profile; first-divergence numerical evidence if needed.
5. Risks: different fast reduction order may change near-tie BF16 greedy IDs; retain DET1 and strict correctness checks. No claim of globally maximal speed.
6. Validation: AST/diff, local test-only commit/push, A12 ff-only pull; GPU0 pre/post 0 MiB; full unchanged fixture and 2 repeats per worker, profiles and diagnostics outside timing; raw a12-round-5. Budget 5/10.

## Round 5/10 progress and user-directed migration
- Candidate 0b7c696d90379156f554fdc4d6293cb38905db99. AST/diff/push/pull exit 0. 63 DET plus 63 fast attention masks, poisoned branches, exact DET verifier and accepted-only commit PASS, attention exit 0, GPU0 returned to 0 MiB.
- Initial a12-round-5 launcher stopped (exit 2) after paired B1 DET1 PASS and B2 AR exit 0 but post-worker GPU0 52361 MiB due external Inkling/Spec processes. Exclude this B2 performance record. All GPUs returned to 0 MiB at 10:53:33 UTC without intervention. Preserve external-occupancy.txt; no external process stopped.
- Unchanged-candidate retry a12-round-5-retry, det order 0,1, 2 timed repeats + warmup + separate diagnostics/profile. DET0 all five B complete. LCS tok/s 158.278/280.888/386.884/559.498/780.004; paired same-A12 speedups 3.108/3.080/2.513/2.363/2.398. B1/B2 exact parity; B4 first mismatch row3 output-index10: AR IDs511/665 tied20.25, LCS 20.125/20.25. B8/B16 row3 output-index11: AR IDs260/623 tied22.875, LCS22.875/23.0. All first divergences one BF16 ULP at AR tie; raw diagnostic non-pipelined replay exactly matches timed outputs. Record mismatches honestly, not as DET0 exact parity.
- DET0 CUDA graph AR/LCS ms by B: 19.572/21.617,21.833/24.352,25.764/28.371,33.322/37.301,48.276/55.585. Kernel profiles explain additional MQ scans for distinct shallow sources, more GEMM rows, private-tail stores and graph state operations; no unexplained multi-millisecond host stall. These are A12 measurements only.
- Round5 DET1 B1/B2/B4/B8 pass. Round4 all five DET1 passed. Round5 B16 LCS was interrupted by user-requested host migration; do not claim this last cell complete. Gate 2 completion awaits selected-host validation. Compact archive gate2-a12-archived.json; final primary matrix will be rerun on selected A11/A13 card.
- 2026-12-03T11:08:06Z user reserved A10 and A12 for other work and requested idle A11/A13. Terminated only this task's launcher668607 and child700565 via SIGTERM. At11:08:18Z both PIDs absent, A12 GPU0 0 MiB (a12-round-5-retry/user-stop-drained.txt). No further task GPU launches on A10/A12.
- A11 persistent session33798, shell1497380, /tmp/lcs-01a23b42-a11.sock through existing X5 master. At11:08:25Z all eight occupied (2155..10887MiB), including PID1348986 across all GPUs. Skip; untouched.
- A13 persistent session24085, shell303686, /tmp/lcs-01a23b42-a13.sock through X5 (SSH_CONNECTION18.25.6.221 ->18.25.7.81). At11:08:51Z GPUs2–6 report4MiB/0%, no NVML compute processes; GPU2 subsequently taken by external Inkling PID304816 (~54275MiB). GPU3–6 initially still4MiB/0%; no task worker launched. Raw a13-round-5/preflight.txt.
- Original hard pre/post requirement is0MiB; asked user asynchronously whether a fresh no-compute-process check and4MiB baseline is acceptable. Question initially named GPU2 before it became occupied; clarified candidate must be another freshly checked free card (e.g GPU3). Authorization pending at this record update. Preserve current round5, no source candidate change.
- Checkpoint audit (CPU-only): both Base_10k paths have config SHA53f5bda531f90430a379a69a4ee68df1ffbe5e09ca96d00225bce6e3843d418d and weights SHAd7757a0958fe3d62df63baf3451457df4f0f05f0a3f949cf9ca70e44cbf9067c. Export manifest explicitly global_step10000, 5 layers, block16, taps[1,12,23,34,45], final recurrence physical layer output before loop-end norm. DSpark SHA2ee043ac79aee280cba3126cb9156f2d0d7068836136444566fe149820b9622a, armB3b_DSparkMarkov, full draft_model and dspark_markov present, fusion/tied_markov None. Raw a12-round-5/checkpoint-audit.txt. No Phase3 implementation yet.

## A13 authorization — continue unchanged round5/10
- User explicitly authorizes A13 GPU3 (GPU-5c246b45-e69d-f105-7e30-c7a2d2b4f4c8), fallback4/5/6 only if occupied before selection. Idle gate replaces literal0MiB with selected-card compute-apps empty, utilization0%, memory<=4MiB. Record actual Persistence Mode baseline, never normalize to0.
- At2026-12-03T11:22:04Z GPU3 Persistence Mode Enabled,4MiB,0%, empty selected-card compute-apps. Persistent A13 session24085 reused; source665545a clean/test.
- Unchanged algorithm candidate0b7c696; manual existing worker invocations (no source/test artifact edits) finish DET1 B1/8/16 and paired DET0 B1/profile, with authorized pre/post idle checks recorded in a13-round-5/launcher.json. This is continued round5 validation, not a new candidate. Prior same-candidate A12 DET1 B2/4/8 and DET0 five-batch numerical evidence archived; final Phase4 speedups will use A13 same-card cells only.

## Round5/10 complete — Gate2 PASS with disclosed DET0 numerical differences
- A13 completion launcher exit0; all8 workers exit0, every pre/post GPU3 memory4MiB, utilization0%, selected compute-apps empty. Log root a13-round-5; compact gate2-a13-summary.json.
- A13 DET1 strict128-token parity: B8 AR190.987/LCS353.097, B16 AR281.352/LCS438.428, B1 AR34.958/LCS108.531 tok/s. Combined with unchanged-candidate A12 B2/B4 strict DET1, all five covered. A13 B1 DET0 strict parity AR50.937/LCS158.277 (3.107x), graph/profile confirms fast path; A12 DET0 B4/8/16 one-ULP tie differences remain explicitly reported. These correctness validations do not authorize cross-host performance ratios.
- Local isolated CPU self-check environment /tmp/lcs-cpu-check-01a23b42 (torch2.15.0, safetensors0.8.0, pytest9.2.0); no local GPU model. Performance environment remains A13 torch2.14.1+cu130/triton3.8.0 with existing compat.

## Round6/10 — native full DFlash/DSpark LCSH fixed/cost
1. Purpose: complete native LCSH on proven LCS base, distinct Base_10k and full DSpark checkpoints, fixed and calibrated packed ragged cost graphs.
2. Steps: strict checkpoint loader and CPU reference; pure tensor head reuse/allocation state and independent tests; fused DFlash RMS/residual/GEMM/QK-norm/RoPE/dual-context attention; packed target verification preserving LCS pivot/rollback; graphs, cost calibration and expanded benchmark.
3. Scope: new lcs/models/dflash.py, lcs/engines/{hybrid_state,hybrid_kernels,ragged_attention,lcsh_engine}.py, tests/benchmarks; backward-compatible fused_gemm helpers; experiment documents. All local edits, Git test sync only.
4. Success: DET1 strict all five B for both checkpoints/modes; DET0 recorded parity and numerical diagnostics; native 5-layer draft entirely graphed, target/branch/DF cache ownership independent; full same-card matrix ready.
5. Risks: final-physical-layer taps before norm; branch tokens/features must select identical source indices; packed offsets/active rows/bucket padding; shared-memory specialization; exact weight identity. Cover with independent CPU and GPU checks before timed matrix.
6. Validation: local CPU randomized state/allocation + reference math; remote CPU checkpoint validation/offline resource compilation; A13 GPU3 mask/ownership/numerical tests, then per-B DET1/DET0 paired workers with warmup and2 repeats and kernel profile. Every worker <=4MiB/0%/no selected compute-apps before/after; raw a13-round-6. Remaining rounds7–10 reserved for measured fixes/optimization; no count reset.
- Local CPU command `PYTHONDONTWRITEBYTECODE=1 /tmp/lcs-cpu-check-01a23b42/bin/python -m pytest -q tests/test_hybrid_cpu.py`: exit0,4passed/9.90s (allocator60cases perB, actual cycle50seeds, feature-source witness, toy5-layer/Markov reference). AST and git diff --check exit0. Full weights remain remote; CPU audit and real GPU launch tests next.
- At2026-12-03T11:52:32Z prelaunch A13 GPU3 became occupied by external Inkling PID358298 (54249MiB); GPU4 also occupied PID351031 (54273MiB). No task process on either. Apply user's explicit fallback3->4->5->6: choose GPU5 UUID GPU-59f5ff86-90f7-34a8-f400-c047533e8548, observed4MiB/0%/no compute processes. Gate3 and final full paired matrix will use GPU5 only; historical GPU3 Gate2 stays archived, never mixed into speedup tables.
- Round6 candidate e7393a5 committed/pushed test; A13 ff-only pull successful. CPU full checkpoint audit (`check_hybrid.py --cpu`) exit0: both exact SHA, full state shapes/finiteness, 10k manifest and feature contract pass.
- GPU5 `check_hybrid.py --gpu 5` exit0; unit-before.json/unit-after.json both4MiB/0%/empty apps. DET0/1 packed attention bitwise matches fixed layout over L0/63/64/127/128/2048, allUT/shallow branches, N11/16, invalid-branch poison, packed stores and accepted-only commits. Dual-context noncausal DFlash and inactive-row masks pass; plain residual/masked GEMM pass.
- Full real weights native/reference forward: Base relativeRMS0.00717667/cosine0.99997425, DSpark relativeRMS0.01310594/cosine0.99991417; graph capture/replay and DF append ownership pass. Unit uses synthetic embedding/readout to isolate drafter numerics; full Ouro parity is separately required in Gate3. Raw logs a13-round-6-gpu5/{cpu-weights.log,gpu-unit.log,unit-before.json,unit-after.json}.
- Gate3 command: `$LCS_PY benchmarks/bench_matrix.py gate3 --gpu 5 --uuid GPU-59f5ff86-90f7-34a8-f400-c047533e8548 --output $LCS_LOG/gate3 --profile`; raw gate3-launch.log and per-cell JSON/log/trace; result pending.
- Read-only Triton cache metadata after successful launches: ragged DET shared57344/102400bytes, fast73728/139264bytes; DFlash split43008bytes; masked draft GEMM10240..24576bytes (current tested shapes), norm/RoPE512bytes, packed store0/1024bytes. Actual launch tests passed on A100; these are observed specializations, not an assertion that untested future shapes fit.

## Round6/10 stopped — quality regression, Gate3 NOT PASSED
- User identified poor acceptance versus same-fixture SGLang e46 and ordered immediate stop. At2026-12-03T12:21:18Z sent SIGTERM only to owned launcher362151 and worker398669 (lcsh-dflash-fixed B2 DET0); both absent afterward, launcher exit143. GPU5 UUID unchanged,4MiB/0%/empty selected compute-apps. Partial logs retained at a13-round-6-gpu5/gate3; launcher ledger may have unfinished last entry because launcher itself was terminated.
- All20 hybrid DET1 cells had strict target parity, but that does not establish correct draft scheduling or acceptable quality. B1 DET1 emit4.097 vs user-reported same-fixture e46 5.292; B4/B8 ~3.195 (DSpark~3.117) vs4.16–4.25. Candidate e7393a5 fails acceptance-quality gate and is not final benchmark evidence.
- Source review confirms greedy hybrid SGLang initializes early pivot atut0 and only appends atut2; e7393a5 instead delayed pivot untilut1 and reset again atut2. Its reuse fallback also treated rejected verifier suffix as head input. SGLang current reuse_head retains generic fallback too; user's explicit restriction supersedes that fallback for this repair.

## Round7/10 plan — repair head semantics and draft hotspots
1. Purpose: restore verified LCSH scheduling/acceptance quality, isolate legal head context, remove measured redundant draft work.
2. Steps: ut0 full verify logits/early pivot; ut1 refinement; ut2 append-only/spec-only lm_head; reuse only sources whose conditioning prefix and correction match; head-context width3; Floodgates GCFG/cuBLAS dispatch for large M/N/K, masked small-M only where appropriate; fused greedy/confidence readout if numerically validated.
3. Scope: lcs/engines/{lcsh_engine,hybrid_state,hybrid_kernels,fused_gemm}.py plus CPU/GPU tests and first10cycle diagnostics/quality gate in benchmarks. Local changes, commit/push test, A13 pull only.
4. Success: CPU/GPU ownership/numerical tests; B1/B4 DET1 exact parity and gamma approximately>=5.2/>=4.1 (B8 about4.1–4.3); DSpark quality compared explicitly to Base_10k, no presumption of superiority. Full20 DET1 and20 DET0 hybrid cells/profile only after quick gate.
5. Risks: ancestor/archive chain conditioning and feature provenance, differing BF16 draft arithmetic, context3 strides/masks, GEMM dispatch thresholds. Preserve first10cycle tokens/widths/pivots/chain/root/head/accept records; diagnose first discrepancy against independent DFlash forward if needed.
6. Validation: local CPU randomized state/pollution/reference tests; remote CPU full weights and GPU numerical/poison/commit/graph tests; quick pairedB1/B4 DET1 warmup+2repeats + first10cycle trace, then full Gate3 and same-GPU5 Phase4. Each worker pre/post4MiB/0%/noapps. Raw a13-round-7-gpu5; remaining rounds8–10, never reset.
- Round7 local CPU validation exit1:4passed/1failed. `test_actual_cycle_randomized` SimpleNamespace test double lacked newly introduced trace_cycles; AttributeError before cycle numerical checks. No GPU worker launched for this candidate. Per strict budget definition, subsequent test edit is round8, not hidden within7.

## Round8/10 plan — complete diagnostic fixture and validate repaired candidate
1. Purpose: unblock verification of round7 scheduling/quality repairs without weakening any tests.
2. Steps: initialize diagnostic fields in CPU test double, exercise trace-enabled state machine, repeat CPU suite and AST/diff review; then strict GPU numerical/ownership checks and quick quality gate.
3. Scope: tests/test_hybrid_cpu.py fixture; retain round7 implementation unchanged unless validation identifies a new issue, which would require round9.
4. Success: all CPU tests, GPU tests; B1/B4 DET1 parity and required acceptance-quality thresholds, followed by full Gate3 and Phase4 only on success.
5. Risks: diagnostic fixtures must match production state; no suppression of exceptions, parity, gamma, poison or numerical checks. Remaining rounds9–10 only.
6. Validation: same CPU command; A13 GPU5 guarded unit worker and quick `bench_matrix.py gate3 --batches 1,4 --dets 1 --methods lcs-plain,lcsh-dflash-fixed,lcsh-dspark-fixed --cycle-trace --quality-gate`; independent processes/warmup/2repeats and first10cycle trace. Logs a13-round-8-gpu5.
- Round8 local CPU validation exit0:5passed/1.34s, including trace-enabled actual cycle assertions thatut2 preserves base/pivot and increments chain length; rejected suffix and wrong-ancestor rejection tested. AST/diff checks exit0. Round7 source snapshot1074797; round8 changes only CPU diagnostic fixture/assertions. GPU/quick quality validation next.
- Round8 b765170 pushed/pulled test. GPU unit exit0; pre/post GPU5 4MiB/0%/empty apps. All existing ownership/mask tests and fused confidence/tie checks pass; full Base forward relativeRMS0.00746436/cos0.99997211, DSpark0.00667004/0.99997783.
- Quick DET1 B1/B4 all six workers exit0 and strict parity. Base B1 cycles24/emit5.291667, DSpark23/5.521739. Base B4 row-cycles[24,23,32,40], emit4.268908; DSpark[23,24,33,40], emit4.233333. Both B4 outer gamma127/40=3.175; never conflate this with active-row emit. Quick launcher exit5 because additional DSpark>=Base criterion fails atB4 by0.8333%; full matrix remains held.
- Read-only e46 original evidence: B4 Base row-cycles[24,23,36,41]/emit4.096774; DSpark[23,25,33,41]/4.163934. Same prompt IDs all four; output rows0–2 agree with currentDET1, row3 first differs atindex10 e46ID665/current511 (known target BF16 boundary). Base improved row2 more strongly; DSpark is above its own reference. e46 B8 Base4.251046 vsDS4.198347 andB16 Base4.163934 vsDS4.113360 also show no universal DSpark dominance. Asked user to clarify ranking criterion versus each-checkpoint reference quality; no full matrix started pending answer.
- Further unchanged-candidate diagnostic only: B4 DET0 paired AR/Base/DSpark, first10cycle trace, output a13-round-8-gpu5/quick-det0-b4; no new source edit/round.
- B4 DET0 diagnostic launcher exit0, all3workers exit0/idle proofs valid. Base459.133tok/s, emit4.37931, speedup2.97647; DSpark452.341tok/s, emit4.30508, speedup2.93245. Both first mismatch row3/index11 (candidate623/reference260), AR top260/623=22.875tie vs candidate623=23.0,260=22.875; pairedDET1 exact. Full matrix remains pending ranking clarification; no source changes afterb765170.
- Compact evidence gate3-round8-quick.json and updated RESULTS.md; MATRIX_OURO_2K.csv clearly markedQUICK_DIAGNOSTIC_ONLY, oldA10 CSV preserved asMATRIX_GATE1_A10_ARCHIVE.csv. Historical references are not mixed into current same-GPU speedups. Nominal7-slot accept rate added as a derived reporting column to distinguish e46 from actual clipped verification denominators.

## User release — resume round8 full Gate3 / Phase4
- User explicitly accepts restored per-checkpoint reference quality and removes any requirement that DSpark beat Base in every batch. Report their real per-B ranking. Remaining rounds9–10 reserved for evidence-driven optimization/fixes; unchanged candidateb765170 under docHEADabd835b.
- At2026-12-03T12:54:28Z A13GPU5 UUID unchanged,4MiB/0%/empty compute-apps. Existing X5/A13 ControlMasters verified alive(PIDs58954/62410). Old PTY24085 write was rejected by tool approval policy; reused the same live A13 master in persistent channel52418 (no new authentication or direct A-series connection).
- Full command: `benchmarks/bench_matrix.py gate3 --gpu 5 --uuid GPU-59f5ff86-90f7-34a8-f400-c047533e8548 --output .../a13-round-8-gpu5/gate3-full --profile` (default DET1,0 andB1,2,4,8,16). Do not enable the now-superseded optional DSpark-ranking quality flag. Independent workers/warmup/2timed repeats and idle evidence remain mandatory.

## Round9/10 plan — skip finished-row KV traffic and align cost profiling
1. Purpose: remove measured redundant MQ work for finished rows without altering draft scheduling or active-row arithmetic; correct isolated cost-profile readback to the production pinned-copy/event mechanism.
2. Steps: skip prefix/private-tail traversal when width=0, produce finite zero speculative output; retain an explicit unoptimized attention switch for bitwise/event comparison; remove the superseded DSpark>=Base quality gate.
3. Scope: ragged_attention.py, dedicated GPU attention correctness/event benchmark, bench_ouro_2k.py cost readback, bench_matrix.py quality criterion, experiment records. Local test commits/push, A13 ff-only pull only after round8 workers drain.
4. Success: exact active outputs against unchanged arithmetic for DET0/1, all B/UT/shallow paths; zero finite inactive spec output with poisoned inactive KV; reduced inactive-case CUDA Event time and no material full-active regression; full Gate3 then same-GPU Phase4.
5. Risks: branch compilation/resource pressure, inactive -inf normalization/NaNs, packed offsets and stale padding, profiler instrumentation mistaken for production host stalls. No changes to head reuse, masks of active rows or accepted KV publication.
6. Validation: AST/diff and CPU suite; GPU guarded old/new kernel equivalence, all5 B plus fractional/all inactive cases and Event/graph microbench; existing hybrid checks; full DET1/0 Gate3/profile, then final matrix. All worker pre/post GPU5<=4MiB/0%/empty apps. Raw a13-round-9-gpu5. Round8 full run continues unchanged remotely while this candidate is prepared locally; one final round10 remains.
- Evidence motivating this candidate: round8 B8 Base fixed MQ split17.523ms/cycle, graph42.698ms, 25% inactive row-cycles across full decode; B4 MQ9.766ms. B4 isolated cost trace has2.4–2.7ms/cycle device gaps, but the profile helper used choice.item() rather than production pinned hchoice/event. Do not interpret those gaps as proven production host idle or promise to eliminate them by this change.
- Round9 local CPU suite exit0 (5passed/1.35s); all lcs/benchmarks/tests AST parse and git diff --check exit0. New GPU check covers5 B,2 DET,4 activity patterns,all4 UT/shallow cases (280 paired active-output cases), inactive KV NaN poison and20 graph/Event timing pairs. GPU results pending; no success claim before actual launch.

## User-authorized idle-card migration during round9
- Round8 GPU5 full launcher exited2 after lcs-plain B16 DET0 exited0 but post-worker memory6761MiB from another user's process. Exclude that performance cell. Twenty hybrid DET1 cells pass; sixteen hybrid DET0 cells(B1/2/4/8) completed with individual first-logit diagnostics; four B16 hybrid DET0 cells not run. No claim of complete round8 Gate3.
- GPU5 briefly returned to4MiB/0%/empty apps, so unchanged-candidate B16 retry was launched; retry also exited2 at the AR post-check when external SAM31 workers returned. Both raw ledgers preserved, no external process terminated.
- User explicitly requested finding an idle card and continuing. A10/A12 remain reserved; A11 all8 GPUs occupied(29157–45317MiB on fresh check). A13 GPU3 occupied58481MiB; GPU4 and6 are4MiB/0%/empty selected compute-apps. Choose GPU4 UUID GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5 by prior fallback order. Final primary matrix and new full Gate3 will all be on GPU4; GPU5 results remain archives, never mixed into ratios. Persistent X5/A13 sessions reused.
- Round9 candidate cb8c593 local commit/push exit0. No GPU validation of this candidate before migration. Raw destination a13-round-9-gpu4. Migration consumes no extra candidate round; budget remains9/10, last round10 reserved.

- GPU4 migration preflight subsequently failed: an external SAM31 process entered before launch(2865MiB). GPU6 preflight also failed(1051MiB); no task GPU worker launched in either attempt. Fresh automatic idle selection then started GPU4 attention check, but another external process entered during the check. Stopped only owned worker512560 via SIGTERM(exit-15; wrapper241); timing data invalidated despite completed partial correctness checks. Raw a13-round-9-gpu4/unit-launcher.json and idle-attention.log preserved.
- GPU5 attempt-1 failed preflight(1051MiB). Attempt-2 launched on a fresh4MiB/0%/empty-app snapshot and completed all280 attention equivalence/poison checks, exit0, no external PIDs in the2-second monitor, post4MiB/0%/empty apps. Half-active B2/4/8/16 attention speedups1.768/1.773/1.635/1.689x; all-active kernel change0..0.95% slower, equivalent to a much smaller full-cycle fraction. These are isolated attention Event times, not full-model speedups.
- GPU5 attempt-3 full hybrid GPU suite exit0, monitored without external PIDs, pre/post4MiB/0%/empty apps. Full weights/reference, mask/branch poison, commits, fused readout and graphs pass. Compact evidence round9-unit-summary.json. Thus stable unit windows were found on GPU5; no GPU4/6 timing enters the valid evidence.
- Full round9 Gate3 restarted on GPU5 at1796305409.26 UTC epoch, candidatecb8c593 under docHEAD7f3d7e8. Include lcs-plain,lcs and four hybrids across bothDET/all5B (60workers) to obtain same-card LCS comparison simultaneously. Raw a13-round-9-gpu5/gate3-full. Parent monitor checks selected-card PIDs every3s and terminates only its own process group if an external PID enters; pre/post launcher idle gates remain. Phase4 FG-only28workers will follow only after this gate completes. No source change/round reset due resource retries.
