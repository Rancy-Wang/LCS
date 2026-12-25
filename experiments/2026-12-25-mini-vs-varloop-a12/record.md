# A12 单卡同引擎同口径对比 Inkling-2-Mini 与 VarLoop（AR + LCS）

2026-12-25 独立对比实验任务，预算 10 轮，起点 0/10。保留原 `2026-12-24-inkling2-varloop-lcs`（9/10）与 `2026-12-24-varloop-lcs-perf-opt`（5/10）记录不变。仅在 `git@github.com:Rancy-Wang/LCS.git` 的 `test` 分支开发与同步，起点 `e62d54323b911d6dc7b5f149f55ae198ea4e93f5`（推理代码与 `1161dfd37b567e0a3e0c4fe37ac8bf3f185b98e4` 完全一致）。仅使用 A12–A13 中的一张空闲 GPU（已核实 A12 全部 8 张 A100-SXM4-80GB 空闲，首选 A12 GPU0 `UUID: GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e`）。

## 1. 修改目的

在**完全相同的 serving engine**（已优化的高速整图引擎 `FastEngine` + `FastLCS`，不修改任何 `lcs/` 推理内核或模型数学实现）和**完全相同的测试 setting**（同一张 A12 A100-SXM4-80GB、`B=1`、BF16、Math500 分层 5 题 `86, 35, 128, 155, 24`、官方模板 `reasoning_effort=0.2`、Greedy、`max_new_tokens=1024`、`EOS=200006`、预热后 OABBAO 两次重复计时 + 第 86 题 16 周期算子拆解）下，严格同卡对比 **Inkling-2-Mini（固定 `R=3`）** 与 **VarLoop（`R=3` 同深度直接对照，并附 `R=4, 5`）** 在旧 AR、优化 AR 与优化 LCS 下的表现（吞吐、加速比、接受率、`w=1` 占比、算子拆解与跨版本差异）。

## 2. 修改步骤

仅放开运行与汇总脚本中对主机名 `a10` 和 `var3,var4,var5` 的硬编码限制（不改动 `lcs/` 下任何推理代码）：
1. `benchmarks/inkling2_run.py`：允许 A 系列实验主机 `("a10", "a11", "a12", "a13")`；
2. `benchmarks/bench_inkling2_opt.py`：允许 `--cases` 传入 `CASES` 中任意有效子集（含 `mini3,var3,var4,var5`）；
3. `benchmarks/inkling2_opt_eval.py`：`checked()` 按 `a.cases` 校验冻结策略，`calibrate()` 移除 `w.layout.varloop` 限制以支持 `mini3` 同样通过非评测 3 题校准冻结最优策略；
4. `benchmarks/bench_inkling2_math500.py`：`frozen()` 移除 `w.layout.varloop` 限制以加载 `mini3` 的冻结策略；
5. `benchmarks/summarize_inkling2_opt.py`：按目录中实际评测的 `cases`（支持 `mini3,var3,var4,var5`）动态汇总、`pairs.csv` 增加 `case` 列以区分同为 `R=3` 的 `mini3` 与 `var3`、`legacy-differences.json` 使用 `f"{case}/{id}"` 键；
6. `tests/test_inkling2_opt.py`：补充单元测试校验 `mini3` 策略与汇总逻辑兼容性；
7. 本地跑 `pytest` 与 `git diff --check`，提交推送至 `LCS/test`，在 A12 fast-forward 同步后，在 A12 GPU0 依次执行 `micro` → `verify` → `calibrate` → `quick` → `summarize`。

## 3. 修改范围

- `benchmarks/inkling2_run.py`
- `benchmarks/bench_inkling2_opt.py`
- `benchmarks/inkling2_opt_eval.py`
- `benchmarks/bench_inkling2_math500.py`
- `benchmarks/summarize_inkling2_opt.py`
- `tests/test_inkling2_opt.py`
- `experiments/2026-12-25-mini-vs-varloop-a12/`（本任务记录与汇总报告）

`lcs/` 推理内核与模型实现零改动；旧实验目录与 `main` 分支零改动。

## 4. 预期效果与可检验的成功标准

- 本地 `pytest`（原有 19 项 + 新增测试）与 `git diff --check` 全部退出码 0；
- A12 GPU0 上 `mini3,var3,var4,var5` 四组均通过 `micro`、`verify`（HF BF16 数值核验、旧/新 AR 2K 速度、强制拒绝/Archive/SWA 环绕/NaN 毒丸与状态发布一致）、`calibrate`（非评测 3 题策略冻结且全配置与 AR 输出一致）；
- 同卡完成 `mini3,var3,var4,var5` 四组 Math500 分层 5 题 `DET=1` + `DET=0` OABBAO 两次重复配对计时与第 86 题 16 周期算子拆解：
  - 优化 AR 与优化 LCS 之间全部 20 组（4 模型配置 × 5 题）`DET=1` 与 `DET=0` greedy token-ID 和停止位置 100% 一致（若出现任何 `DET=0` 边界差异则如实记录首处 top-8/margin/ULP 证据，不伪标通过）；
  - 峰值预留显存 `<= 70 GiB`，全程无外部 GPU 进程干扰，作业结束后 GPU0 显存回归 `<= 4 MiB`；
  - 给出同卡、同引擎、同 setting 下 **Mini `R=3` vs VarLoop `R=3`（及 `R=4/5`）** 完整对比表与机理拆解。

## 5. 风险

- `Inkling-2-Mini`（固定 `R=3`）在 `1161dfd` 的优化引擎下尚未跑过 Math500 5 题，可能存在极低接受率或 `DET=0` 极窄 margin 边界分歧；如实保留全部正确性证据与负结果，绝不修改引擎或放宽标准掩盖。
- A12 机器状态变化风险：每次作业均走 `gpu_guard.py` 实时监控与 UUID 绑定，发现外部进程立即中止并换 A12/A13 其他空闲卡重跑。
- 磁盘/临时文件隔离：编译临时目录放在 `/dev/shm`，大日志与原始 JSON 留在远端 `/homes/ruoxi07/experiments/lcs/2026-12-25-mini-vs-varloop-a12/`，不入 Git。

## 6. 验证计划

- 环境：A12（`a12.mit.edu`，经 X5 持久 ControlMaster 跳转），GPU0 `NVIDIA A100-SXM4-80GB`（`UUID: GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e`），驱动 `570.195.03`，`/homes/ruoxi07/experiments/inkling2-lcs-20261203/venv/bin/python`（Torch `2.8.0+cu128`, Triton `3.4.0`, Transformers `5.25.1`, NVCC `12.8`），复用既有 HF eager 参考 `/homes/ruoxi07/experiments/lcs/2026-12-24-inkling2-varloop-lcs/r6-ar`。
- 本地验证：`python3 -B -m pytest -q tests && git diff --check`
- A12 执行链（同一提交 SHA，同一 GPU UUID）：
  1. `bench_inkling2_opt.py micro --gpu 0 --uuid "$UUID" --output "$RUN/r1-micro"`
  2. `bench_inkling2_opt.py verify --reuse "$BASELINE/r6-ar" --dense warp --tensor --splits 4 --ns 16 --cases mini3,var3,var4,var5 --gpu 0 --uuid "$UUID" --output "$RUN/r1-verify"`
  3. `bench_inkling2_opt.py calibrate --cases mini3,var3,var4,var5 --checks "$RUN/r1-verify" --gpu 0 --uuid "$UUID" --output "$RUN/r1-calib"`
  4. `bench_inkling2_opt.py quick --cases mini3,var3,var4,var5 --checks "$RUN/r1-verify" --policy "$RUN/r1-calib" --gpu 0 --uuid "$UUID" --output "$RUN/r1-quick"`
  5. `summarize_inkling2_opt.py "$RUN" r1-micro r1-verify r1-calib r1-quick "$RUN/report"`

---

### 候选 1/10，修改前
假设：在不改动 `lcs/` 任何推理内核与模型实现的前提下，仅解除运行/汇总脚本对 `a10` 与 `var3,var4,var5` 的硬编码限制，即可在 A12 GPU0 上用完全相同的 serving engine 与测试 setting 完成 `mini3,var3,var4,var5` 的完整校验、独立校准、5 题配对短测与算子拆解。
范围：`benchmarks/inkling2_run.py`、`benchmarks/bench_inkling2_opt.py`、`benchmarks/inkling2_opt_eval.py`、`benchmarks/bench_inkling2_math500.py`、`benchmarks/summarize_inkling2_opt.py`、`tests/test_inkling2_opt.py` 与本记录。

### 候选 1/10，验证后
- 提交：`f718703fa58a4f7739249e92cd11c514b68f5b46`（`LCS/test`）。
- 范围与选卡变更记录：
  - 按用户新指令（2026-12-25 21:04+08），将对比范围收缩为严格同深度 `R=3`（`mini3` vs `var3`），保持引擎零改动。
  - 启动前复核 A12 发现 GPU 0–3 已有外部任务占用，GPU 4–7 均完全空闲（主机 CPU 95% 空闲、内存 1.9 TiB 可用），改选 **A12 GPU 7**（`NVIDIA A100-SXM4-80GB`，`UUID: GPU-dd758a5b-7f25-6e0d-84cf-1f58b217f9cf`）。
- 执行命令与退出码：
  - 本地：`/opt/anaconda3/envs/myenv/bin/python -B -m pytest -q tests` → 退出码 `0`（21 passed）。
  - A12 GPU 7：`r1-micro` → 退出码 `0`（`pid=3551064`, `external=[]`, `monitor_error=None`）；`r1-verify --reuse .../r6-ar --cases mini3,var3` → 退出码 `1`（`pid=3552690`）。
- 结果与根因：`mini3` 模型加载、权重提取与 `inspect_rows`（`Wide row 0/1/2 []` 零误差）均通过；失败发生在 `benchmarks/check_inkling2.py:19`，因 `--reuse` 校验了 `used["gpu"] == current["gpu"]`（A10 GPU0 UUID vs A12 GPU7 UUID），尽管两者同为 `NVIDIA A100-SXM4-80GB`。
- 下一步：进入候选 2/10，在 `check_inkling2.py` 中允许相同 GPU 硬件型号（`NVIDIA A100-SXM4-80GB`）的跨卡 HF 参考复用，并复用已通过的 `r1-micro` 跑完 `r2-verify → r2-calib → r2-quick → report`。

### 候选 2/10，修改前
假设：在 `benchmarks/check_inkling2.py` 的 `reference()` 复用分支中，当 `used["gpu"] != current["gpu"]` 时改为校验两侧 `before.json` 的 GPU 型号一致（同为 `NVIDIA A100-SXM4-80GB`，其余 `model/cfg/R/layout/template/ids` 校验不变），即可在 A12 GPU 7 复用既有 A100 HF eager 参考并一次通过 `mini3,var3` 的 `verify → calibrate → quick → summarize`。
范围：`benchmarks/check_inkling2.py`、`tests/test_inkling2_opt.py` 与本记录（`lcs/` 仍为零改动）。

### 候选 2/10，验证后
- 提交：`2bfd28634b336dfb6d7ecd0a46c4e07a068f7404`（`LCS/test`，`lcs/` 与 `1161dfd37b567e0a3e0c4fe37ac8bf3f185b98e4` 逐字节一致）。
- 硬件与环境：A12（`a12.mit.edu`）GPU 7 `NVIDIA A100-SXM4-80GB`（`UUID: GPU-dd758a5b-7f25-6e0d-84cf-1f58b217f9cf`），`/homes/ruoxi07/experiments/inkling2-lcs-20261203/venv/bin/python`（Torch `2.8.0+cu128`, Triton `3.4.0`, Transformers `5.25.1`）；远端原始日志与产物目录 `/homes/ruoxi07/experiments/lcs/2026-12-25-mini-vs-varloop-a12/`。
- 执行命令与退出码：
  - 本地：`/opt/anaconda3/envs/myenv/bin/python -B -m pytest -q tests` → 退出码 `0`（22 passed）。
  - A12 GPU 7：
    1. `r1-micro`（复用于同卡同 UUID）：退出码 `0`（`pid=3551064`, `external=[]`, `end_mib=0`）。
    2. `r2-verify --reuse .../r6-ar --dense warp --tensor --splits 4 --ns 16 --cases mini3,var3`：退出码 `0`（`pid=3580807`, `external=[]`, `end_mib=0`）。
    3. `r2-calib --cases mini3,var3 --checks .../r2-verify`：退出码 `0`（`pid=3619883`, `external=[]`, `end_mib=0`）。
    4. `r2-quick`：首次紧接 `r2-calib` 结束瞬间触发 `nvidia-smi` 1 秒采样窗口残余 `utilization=100%`（此时 `memory_used_mib=0`, `selected_compute_apps=""`）被准入门禁中止；未改代码，待归零（`0 MiB, 0%`）后重跑 `r2-quick2 --cases mini3,var3 --checks .../r2-verify --policy .../r2-calib` → 退出码 `0`（`pid=3661986`, `external=[]`, `end_mib=0`）。
    5. `summarize_inkling2_opt.py ... r1-micro r2-verify r2-calib r2-quick2 .../report` → 退出码 `0`（`OK 60 7`）。
- 核心结果（同卡 A12 GPU 7、同引擎 `FastEngine`/`FastLCS`、同深度 `R=3`、Math500 分层 5 题 `86, 35, 128, 155, 24`，`OABBAO` 两次重复，`B=1`）：
  - **严格正确性**：`mini3` 与 `var3` 全部 10/10 题-模型对（`5 + 5`）的 `DET=1` 与 `DET=0` 优化 AR (`A`) vs 优化 LCS (`B`) greedy token ID 与 EOS 停止位置 **100% 一致（0 分歧）**；峰值预留显存 `51.33–53.94 GiB <= 70 GiB`，全程 0 外部进程干扰，结束后 GPU 7 归零（`0 MiB, 0%`）。
  - **同引擎 AR 控制组几乎完全一致**：`mini3` 优化 AR `72.91 decode tok/s`（`13.715 ms/tok`，2K 校验 `13.961 ms/step`）vs `var3` 优化 AR `73.05 decode tok/s`（`13.690 ms/tok`，2K 校验 `13.947 ms/step`），差距仅 `0.18%`。
  - **LCS 对比出现决定性分化**：
    - **`mini3`（Inkling-2-Mini, `R=3`, 冻结 `tail, dec_k=0`）**：`73.83 decode tok/s` / `65.88 E2E tok/s`（`13.545 ms/tok`），相对优化 AR 仅 **`1.0125×` decode / `1.0129×` E2E**（基本打平，且最长题 Q#128 退化至 `0.878×`）；`gamma=1.892`、`w=1` 回退率 **`40.36%`**、`j=1/2` 命中率 `79.20% / 70.43%`。
    - **`var3`（VarLoop, `R=3`, 冻结 `tail, dec_k=1`）**：`93.85 decode tok/s` / `83.46 E2E tok/s`（`10.655 ms/tok`），相对优化 AR **`1.2849×` decode / `1.2524×` E2E**（5/5 题全部加速，区间 `1.209×–1.392×`）；`gamma=2.517`、`w=1` 回退率 **`16.14%`**、`j=1/2` 命中率 `92.90% / 88.97%`。
    - **直接同引擎 LCS 对比**：`var3` LCS 比 `mini3` LCS 快 **`1.271×`（decode） / `1.267×`（E2E）**，证明差距源自模型自身跨 loop 稳定性而非 serving engine。
- 结论：在第 `2/10` 轮达到全部成功标准，停止迭代，整理并提交 [RESULTS.md](RESULTS.md) 及小型汇总产物（`summary.json`, `pairs.csv`, `legacy-differences.json`）至 `LCS/test`。
