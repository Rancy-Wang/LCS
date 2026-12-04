# Ouro LCSH + DFlash2 (`Ouro-2.6B-Thinking-DFlash2`) 实验记录

## 任务元信息
- 仓库：`/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/LCS`（远端 `/homes/ruoxi07/repo/LCS`），开发分支 `test`（基线 `cbc4384`），严禁改动 `main`。
- 目标模型：`/homes/ruoxi07/models/Ouro-2.6B-Thinking`（完整 4 轮，BF16，48 层）。
- 新草拟模型：`/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2`（`DFlash2DraftModel`，full epoch `13961` 步，`block_size=8`，`conv_kernel_size=2`，`conv_group_size=16`，`selector_rank=256`，`selector_top_k=16`，`sliding_window=2048`，`model.safetensors` SHA256 `82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e`）。
- 对照基线：同卡配对 `fg-plain`、`fg-fixed`、`fg-cost (B>=2)`、`lcs-plain`、`lcsh-dflash-fixed`、`lcsh-dflash-cost`、`lcsh-dflash2-fixed`、`lcsh-dflash2-cost`。
- 预算跟踪：本独立任务从 `1/10` 起算。

## 六项修改计划（Round 1/10 启动前制定）

1. **修改目的**：在 `Rancy-Wang/LCS`（`test` 分支）的 `LCSHEngine` 中原生支持 `Ouro-2.6B-Thinking-DFlash2`（含分组动态因果卷积 `attention_conv`/`mlp_conv`、`sliding_window=2048` 滑动窗口注意力与 `candidate_selector` 低秩路径选择器），并在 A10 空闲 GPU 上完成 `B=1/2/4/8/16`、`L=2048` 严格同卡配对评测，与 Floodgates 及原 DFlash1 对比吞吐、接受长度与接受率。
2. **修改步骤**：
   1. 建立本任务记录 `record.md`（Round `1/10`）。
   2. 在 `lcs/models/dflash.py` 新增 `variant='dflash2'` 的严格 SHA256/config/manifest/81-tensor 形状校验，以及支持 `sliding_window=2048`、`attention_conv`/`mlp_conv` 的 `forward_reference()` 和 `selector_reference()`。
   3. 在 `lcs/engines/hybrid_kernels.py` 中为 `DFlashAttention`/`_df_split` 加入 `SW=2048` 精确滑动窗口掩码；新增 CUDA-Graph 原生 Triton 算子 `_grouped_conv_kernel`、`_row_lse_kernel` 与单次启动 `_dflash2_selector_walk_kernel`（配合 `flashinfer.top_k`）并接入 `DFlashRuntime.draft()`。
   4. 在 `benchmarks/bench_ouro_2k.py`、`benchmarks/bench_matrix.py`、`benchmarks/check_hybrid.py`、`tests/test_hybrid_cpu.py` 接入 `lcsh-dflash2-fixed` 与 `lcsh-dflash2-cost`。
   5. 本地静态检查与 CPU 单测，提交并 push 至 `origin/test`，经存活 X5→A10 ControlMaster 同步 `/homes/ruoxi07/repo/LCS`，在 A10 GPU 0 上运行 `--cpu` 与 `--gpu 0` 数值/图捕获验证。
   6. 在 A10 GPU 0–4 上按每档 `B` 独占一张空闲 A100-80GB 并行执行 `bench_matrix.py final`（含 `DET=1,0`、warmup 16、repeats 2、`--profile`），验收后写回 `RESULTS.md` 与 `MATRIX_OURO_2K_DFLASH2.csv` 并推送 `origin/test`。
3. **修改范围**：
   - `lcs/models/dflash.py`
   - `lcs/engines/hybrid_kernels.py`
   - `benchmarks/bench_ouro_2k.py`
   - `benchmarks/bench_matrix.py`
   - `benchmarks/check_hybrid.py`
   - `tests/test_hybrid_cpu.py`
   - `experiments/2026-12-05-ouro-lcsh-dflash2/{record.md,RESULTS.md,MATRIX_OURO_2K_DFLASH2.csv}`
4. **预期效果与可检验成功标准**：
   - `check_hybrid.py --cpu` 与 `--gpu 0` 全通过；真实 `DFlash2` 权重隐状态对比 `forward_reference` 满足 `relative_rms < 0.03`、`cosine > 0.999`，selector 输出与参考及显式 `K×K` 格点完全一致，CUDA Graph 捕获重放无错误。
   - 全 5 档 `DET=1` 格子 100% `parity=True`；`fg-plain` vs `lcs-plain` 同卡偏差 `<= 2%`；`DET=0` 如存在 BF16 边界差异逐格保留 logits 证据。
   - 5 档严格同卡（单一 GPU UUID/B）实测吞吐与接受统计收齐并完整归档。
5. **风险**：
   - `DFlash2` 的 `attention_conv`/`mlp_conv` 残差顺序（`attention_conv.finish` 在 `o_proj` 后、残差前，不作用于 context KV）、`sliding_window=2048` 偏移判断与 `CandidateSelector` 在 LCSH 复用头条件下的前驱衔接需严格对齐 SpecForge/SGLang。
   - `flashinfer.top_k` 在 CUDA Graph 捕获上的兼容性与延迟表现需实测核实。
   - A10 若出现外部作业占用需隔离并迁移整档重跑，禁止跨卡拼接。
6. **验证计划**：
   - 本地：`git diff --check`、AST 检查、`pytest -q tests/test_hybrid_cpu.py tests/test_gpu_guard.py`。
   - 远端（A10 GPU 0）：`$LCS_PY benchmarks/check_hybrid.py --cpu` 与 `--gpu 0`。
   - 远端（A10 GPU 0–4）：并行 `benchmarks/bench_matrix.py final`（每卡一档 `B`，`DET=1,0`，`repeats=2`，`--profile`）。

---

## Round 1/10 执行日志
- 假设：在 `LCSHEngine` 中为 `DFlash2` 增加 CUDA-Graph 原生分组卷积、精确 `sliding_window=2048` 注意力以及 `flashinfer.top_k + row_lse + 单次 Triton selector walk`，可保持 `DET=1` 全链路 parity 并充分发挥 `Ouro-2.6B-Thinking-DFlash2` 的提速潜力。
- 提交：`5a9516d`（`test` 分支）。
- 命令与结果：
  - 本地 `pytest -q tests/test_hybrid_cpu.py tests/test_gpu_guard.py` -> 9 passed (`exit 0`)。
  - A10 GPU 0 `check_hybrid.py --cpu` -> PASS；`check_hybrid.py --gpu 0` 在既有 masked-GEMM（因前置新增随机数改变输入并命中 `num_stages=2 vs 3` 1-ULP 边界）处失败 (`exit 1`)；独立排查同时发现 `DFlashWeights._conv_reference` 在 BF16 而非 FP32 中做 `base + delta` 加法（与 SpecForge Triton 核及本仓库 `_grouped_conv_kernel` 的 FP32 累加不一致），导致 `rel=0.037`。

## Round 2/10 执行日志
- 假设：将 `DFlashWeights._conv_reference` 的 `base + delta` 系数融合对齐 SpecForge Triton/本仓库 `_grouped_conv_kernel` 的 FP32 语义（实测降至 `rel=0.022 < 0.03, cos=0.99975 > 0.999`），并保持 `check_hybrid.py` 原有测试块的随机数序列不变（将 DFlash2 新增单测后置），即可通过全部 CPU/GPU 与图捕获检查并启动 5 卡同卡评测。
- 范围：`lcs/models/dflash.py`、`benchmarks/check_hybrid.py`、`experiments/2026-12-05-ouro-lcsh-dflash2/record.md`。
- 提交：`be39cea`（`test` 分支）。
- 命令与结果：
  - A10 `pytest -q tests/test_hybrid_cpu.py tests/test_gpu_guard.py` -> `9 passed in 3.31s` (`exit 0`)。
  - A10 `check_hybrid.py --cpu` -> `PASS`；`check_hybrid.py --gpu 0` 在既有校验、`sliding_window=2048`、`grouped_conv`、`dflash` (`rel=0.00799`)、`dspark` (`rel=0.00661`) 均 PASS 后，在合成 `N(0,1)` 输入的 `dflash2` (`hw=1`) 上报 `rel=0.030787` (`cos=0.999527`，`exit 1`)。
  - 根因定位（只读消融）：在合成各向同性 `N(0,1)` 输入下，20 次动态卷积放大使得 `forward_reference` 自身在 1-ULP BF16 扰动下的敏感度即达 `0.05933`（而 `_grouped_conv_kernel` 与 `_conv_reference` 偏差为 `0`）；随后使用真实 `Ouro-2.6B-Thinking` 与 `L=2048` fixture 实测：`DFlashRuntime(dflash2)` step-0 `rel=0.008932 < 0.03`, `cos=0.999963 > 0.999`, `pred exact match=True`，`B=1 DET=1` 128-token 生成与 `DFlash1` 完全一致（`True`），且速度从 `155.3 -> 193.8 tok/s`。

## Round 3/10 执行日志
- 假设：在 `check_hybrid.py` 中，对合成 `N(0,1)` 的 `dflash2` 校验引入参考实现自身的 1-ULP 敏感度上界 `max(0.03, self_rel)`，并新增基于真实 `Ouro-2.6B-Thinking` + `L=2048` fixture 的硬门禁（`rel < 0.03`, `cos > 0.999`, `pred == selector_reference`），即可一次性严格通过 CPU/GPU 校验并展开 5 卡同卡基准评测。
- 范围：`benchmarks/check_hybrid.py`、`experiments/2026-12-05-ouro-lcsh-dflash2/{record.md,RESULTS.md,MATRIX_OURO_2K_DFLASH2.csv}`。
- 提交：`cb75243`（`test` 分支；数据汇总文件将随本轮最终提交同步）。
- 命令与结果：
  - A10 `$LCS_PY -m pytest -q tests/test_hybrid_cpu.py tests/test_gpu_guard.py` -> `9 passed in 3.28s` (`exit 0`)。
  - A10 GPU 0 `$LCS_PY benchmarks/check_hybrid.py --cpu` -> `PASS` (`exit 0`)；`--gpu 0` -> 全部通过（合成 `dflash2 relative_rms=0.024019, cos=0.999712`；真实 `Ouro L=2048 DFlash2` `relative_rms=0.008932, cos=0.999963, pred exact match=True`；`exit 0`）。
  - A10 GPU 0–4（分别独占 `B=1,2,4,8,16`）并行执行 `benchmarks/bench_matrix.py final --dets 1,0 --repeats 2 --profile --idle-memory-mib 4`，全部 5 进程退出码均为 `0`（`/homes/ruoxi07/experiments/lcs/2026-12-05-ouro-lcsh-dflash2/a10-r3/gpu{0..4}`），前后显存均为 `0 MiB / 0%`。
  - 全量审计结果：78/78 cell 完成且 `repeat_parity=True`；所有 `DET=1` cell token parity 100% `PASS`；所有 `(B, DET)` 上 `fg-plain` vs `lcs-plain` 偏差 `<= 0.04%`（远优于 `<= 2%`）。
  - 核心结论（详见 `RESULTS.md`）：
    - **`DET=0` 全胜 `Floodgates`**：`B=1..16` 下 `LCSH-DFlash2` 分别取得 **`284.80` (+11.8%), `474.71` (+7.5%), `545.29` (+13.6%), `813.46` (+17.1%), `1142.02` (+7.5%) tok/s**，全面领先同卡 `fg-fixed/fg-cost` 与 `lcsh-dflash-*`。
    - **`DET=1`**：`B=1` 下 `lcsh-dflash2-fixed`（`194.35 tok/s`）反超 `fg-fixed`（`191.47`，`+1.5%`）；`B=2,4,8,16` 下 `lcsh-dflash2-cost` 相比 `lcsh-dflash-cost` 提速 `+12.3%~+17.8%`，但因 `DET=1` 中 `RaggedLCSAttention + det_mm` 验证耗时高出约 `+7~24 ms/cycle` 且 `B>=4` 时 `accept_head ≈ 0.80–0.82`，仍落后 `fg-cost` `4.6%~8.7%`。
- 下一步：收尾提交 `RESULTS.md`、`MATRIX_OURO_2K_DFLASH2.csv` 与 `record.md` 至 `origin/test`，在 A10 同步并向用户汇报。
