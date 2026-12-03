# Ouro LCS / LCSH：2K 全量同卡配对结果

已完成 Gate 3 回归、profile 优化与 Phase 4 全矩阵。最终推理候选为 `2d4da09`（第 10/20 轮）；第 11/20 轮仅完善 benchmark 进程监控与 CSV 导出，`lcs/` 和计时 worker 均未改动。

共 88 个实测格子及 2 个官方 B=1 cost 的 N/A。每格独立 worker、warmup + 2 次 timed repeats。DET=1 的 20 个 LCSH 格子、5 个 LCS 格子、9 个 FG 加速格子均与各自同卡 AR 严格一致；两个包的 AR 在五档、两种 DET 下也严格一致。DET=0 有 25 个非严格一致格子，首处分歧的候选/参考 logits 变化为 1–2 个 BF16 ULP，全部明确标记，不能把它们称为 token parity PASS。

FG 在 B=1/2 的吞吐仍更高；最佳 LCSH 在 B=4 约持平，在 B=8/16 略高于 FG cost。DSpark 并非每个 batch 都优于 Base。两次重复不足以给出小幅差距的统计显著性结论，也不代表所有输入长度/硬件的全局最优。

## 环境、权重与物理配对

目标为 `/homes/ruoxi07/models/Ouro-2.6B-Thinking`，完整 4 轮、48 层、BF16；L=2048、128 tokens、greedy、ignore_eos=True，`prompts=[ids[i % len(ids)] for i in range(B)]`。固定 fixture SHA256：`47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40`。完整 token IDs、chat-template 元数据、停止条件在原始 JSON 中，未重新分词或更换模板。四个原始 prompt 在大 batch 中重复，不是额外独立样本。

Python：`/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python`；Torch `2.14.1+cu130`、Triton `3.8.0`，使用既有 compat 库。`SHARE=0 FP32P=1 FUSED=1 PIPE=1 PREFILL=eager PREFIX=0 GEMM=triton EXACT1=1 CALIB=0 GEMM_TMAX=64`；DET 分别为 0/1。

|B|主机/GPU|物理 UUID|
|---|---|---|
|1|A13 GPU5|`GPU-59f5ff86-90f7-34a8-f400-c047533e8548`|
|2|A13 GPU3|`GPU-5c246b45-e69d-f105-7e30-c7a2d2b4f4c8`|
|4|A13 GPU4|`GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5`|
|8|A13 GPU4|`GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5`|
|16|A13 GPU3|`GPU-5c246b45-e69d-f105-7e30-c7a2d2b4f4c8`|

同一 B 的所有方法、两种 DET 和速度分母都来自表中同一 UUID。B=2 在第 10 轮整档迁到 GPU3并重跑全部方法；旧 GPU5 B=2 只归档，不用于本表分母。B=4 的 GPU3 备用组未选用，原 GPU4 整组先完成后已停止备用进程。历史 A10/A12 数据全部独立归档。

所有采用的 worker 退出码为 0，前后 selected compute-apps 为空、利用率 0%、显存 4 MiB（Persistence Mode 基线）。运行时每 2 秒观察外部 PID，发现插入只停止自己的 worker 并排除该次；两个复用的早期 B1 DET1 基线使用 3 秒外层监控。完整快照、命令、时间和原始日志绝对路径保存在 [证据 JSON](matrix-final-evidence.json) 与 [任务记录](record.md)。

|草拟器|权重/训练身份|SHA256|
|---|---|---|
|FG|只读官方 `floodgates-official@351b77a`，Ouro LoopFlow drafter；16k steps、k=8、rank=64、kappa=4|官方 args 与路径逐格记录|
|Base_10k|`/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash`，SpecForge global_step=10000，5 层、block_size=16|`d7757a0958fe3d62df63baf3451457df4f0f05f0a3f949cf9ca70e44cbf9067c`|
|DSpark|`.../ouro-hybrid-dflash-20261202/checkpoints/B3b_DSparkMarkov/checkpoint.pt`，10k 底座 + 800 步全参微调；加载它自己的完整 draft_model 与 Markov head|`2ee043ac79aee280cba3126cb9156f2d0d7068836136444566fe149820b9622a`|

DFlash taps 为 [1,12,23,34,45]，已提交 context 使用 final recurrence 物理层输出、loop-end norm 之前的特征。piggyback head 的临时特征与 committed context 分开管理。两套 DFlash 权重分别报告，没有把 Base backbone 与 DSpark head 混装。FG 与两套 DFlash 的训练数据/步数不同，本表是指定 checkpoint 的实测对比。

## 吞吐

以下为两次重复的中位数，单位 tok/s。官方 decode=`B×127/t_decode`；完全排空 E2E=`B×128/wall`。offline prepare/图捕获/桶标定不计入生成 wall；prefill、host 处理及最终 ahead 排空计入 E2E。所有 `t_prefill`、`t_decode`、wall、ms/cycle、相对各自 plain 的加速比与重复范围均在 [完整 CSV](MATRIX_OURO_2K.csv)。

### DET=0 官方 decode

|Method|B=1|B=2|B=4|B=8|B=16|
|---|---:|---:|---:|---:|---:|
|fg-plain|50.84|91.18|154.22|237.37|325.24|
|fg-fixed|254.94|439.83|458.28|645.45|793.47|
|fg-cost|N/A|442.19|481.94|694.39|1063.05|
|lcs-plain|50.84|91.18|154.22|237.36|325.25|
|lcs|158.44|281.00|387.30|559.89|779.89|
|lcsh-dflash-fixed|228.68|400.25|486.35|659.93|883.71|
|lcsh-dflash-cost|227.14|400.13|455.21|715.98|1082.04|
|lcsh-dspark-fixed|234.58|395.25|477.13|664.75|933.66|
|lcsh-dspark-cost|232.84|395.94|436.36|682.77|943.16|

### DET=0 完全排空 E2E

|Method|B=1|B=2|B=4|B=8|B=16|
|---|---:|---:|---:|---:|---:|
|fg-plain|43.73|72.27|109.58|147.88|179.52|
|fg-fixed|137.37|190.86|205.23|241.51|264.16|
|fg-cost|N/A|194.95|212.16|250.13|290.11|
|lcs-plain|43.75|72.29|109.57|147.63|179.21|
|lcs|103.94|153.95|190.20|228.76|262.75|
|lcsh-dflash-fixed|130.13|183.99|211.26|244.30|273.50|
|lcsh-dflash-cost|132.02|186.29|206.98|252.80|290.86|
|lcsh-dspark-fixed|131.91|182.89|209.58|244.84|278.34|
|lcsh-dspark-cost|133.84|185.59|202.80|248.37|280.42|

### DET=1 官方 decode（严格一致路径）

|Method|B=1|B=2|B=4|B=8|B=16|
|---|---:|---:|---:|---:|---:|
|fg-plain|34.98|65.91|116.00|190.90|281.27|
|fg-fixed|191.68|342.72|321.21|441.70|588.51|
|fg-cost|N/A|348.22|369.45|552.16|701.38|
|lcs-plain|35.03|65.93|115.99|190.91|281.35|
|lcs|108.75|197.76|250.16|352.53|438.59|
|lcsh-dflash-fixed|155.62|276.78|271.29|369.13|487.68|
|lcsh-dflash-cost|154.96|281.56|304.75|448.97|580.08|
|lcsh-dspark-fixed|160.48|273.47|268.42|365.97|484.11|
|lcsh-dspark-cost|159.65|276.63|293.28|435.51|563.77|

### DET=0 最佳指定变体与配对参考

|B|最佳 LCSH|Decode tok/s|对 lcs-plain|对最佳 FG|
|---|---|---:|---:|---:|
|1|lcsh-dspark-fixed|234.58|4.614×|0.920×|
|2|lcsh-dflash-fixed|400.25|4.389×|0.905×|
|4|lcsh-dflash-fixed|486.35|3.154×|1.009×|
|8|lcsh-dflash-cost|715.98|3.016×|1.031×|
|16|lcsh-dflash-cost|1082.04|3.327×|1.018×|

这里的“最佳”仅是四个已报告变体中的逐 B 最大值，不是隐藏的按样本调参。完整表保留较慢的模式；例如 B=4 cost 比 fixed 更慢，不能只展示获胜的模式。

## 接受长度与接受率

`emit/row` 是原始 cycles 中的活跃行平均产出；`γ_outer=127/n_cycles`。它们不可互换。FG cycles 保留末轮裁剪前产出，可能包含少量 overshoot；LCS/LCSH 按剩余输出长度裁剪。因此 CSV 同时给出 `delivered_emit_per_row=B×127/active_row_cycles` 与 overshoot，便于按实际交付 token 比较。下表保留用户要求的原始 cycles 口径。

`accept_rate=accepted_drafts/verified_drafts`，FG 同时核对 `(emit/row−1)/avg_k_b`。LCSH head/tail 分别以实际验证数量为分母；另附 `nominal_accept_rate=accepted/(7×active_row_cycles)` 供 e46 口径参考。reuse_rate 是生成的下轮合法 head 宽度>1 的比例（包含最后一次 offer），不是输出 token 的复用比例。`avg_verify_len=1+avg_k_b`，`avg_k_tail_b`、head/tail 计数、tail_calls 与 DET1 的所有接受指标均在 CSV。

|B|DET0 方法|emit/row|γ_outer|accept %|head %|tail %|reuse %|avg k_b|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|1|fg-fixed|6.737|6.684|71.71|—|—|—|8.000|
|1|lcs|3.432|3.432|87.38|—|—|—|2.784|
|1|lcsh-dflash-fixed|5.292|5.292|63.58|96.83|42.42|95.83|6.750|
|1|lcsh-dflash-cost|5.292|5.292|64.38|96.83|43.30|95.83|6.667|
|1|lcsh-dspark-fixed|5.522|5.522|67.10|96.67|48.42|95.65|6.739|
|1|lcsh-dspark-cost|5.522|5.522|67.97|96.67|49.46|95.65|6.652|
|2|fg-fixed|7.081|6.684|76.01|—|—|—|8.000|
|2|fg-cost|7.081|6.684|79.23|—|—|—|7.676|
|2|lcs|3.479|3.432|90.05|—|—|—|2.753|
|2|lcsh-dflash-fixed|5.292|5.292|63.58|93.70|44.16|97.92|6.750|
|2|lcsh-dflash-cost|5.292|5.292|68.67|93.70|50.29|97.92|6.250|
|2|lcsh-dspark-fixed|5.404|5.292|64.89|94.44|45.60|97.87|6.787|
|2|lcsh-dspark-cost|5.404|5.292|69.70|94.44|51.46|97.87|6.319|
|4|fg-fixed|5.875|4.233|60.94|—|—|—|8.000|
|4|fg-cost|5.809|4.233|67.72|—|—|—|7.101|
|4|lcs|3.098|2.761|78.00|—|—|—|2.689|
|4|lcsh-dflash-fixed|4.379|3.629|49.87|83.73|29.53|96.55|6.776|
|4|lcsh-dflash-cost|4.269|3.175|56.46|82.87|37.72|89.08|5.790|
|4|lcsh-dspark-fixed|4.305|3.629|48.75|80.47|30.02|95.76|6.780|
|4|lcsh-dspark-cost|4.130|3.098|54.00|81.36|34.69|87.80|5.797|
|8|fg-fixed|5.831|4.097|60.39|—|—|—|8.000|
|8|fg-cost|5.875|4.097|69.64|—|—|—|7.000|
|8|lcs|3.060|2.646|76.17|—|—|—|2.705|
|8|lcsh-dflash-fixed|4.233|3.175|47.32|83.74|27.50|88.33|6.833|
|8|lcsh-dflash-cost|4.198|3.256|56.66|81.85|37.85|90.08|5.645|
|8|lcsh-dspark-fixed|4.269|3.256|47.85|82.35|28.82|88.24|6.832|
|8|lcsh-dspark-cost|4.164|3.098|54.99|82.55|34.65|89.34|5.754|
|16|fg-fixed|5.767|3.969|59.58|—|—|—|8.000|
|16|fg-cost|6.070|4.885|72.67|—|—|—|6.977|
|16|lcs|3.079|2.761|77.08|—|—|—|2.697|
|16|lcsh-dflash-fixed|4.198|3.256|46.91|82.06|26.72|93.39|6.818|
|16|lcsh-dflash-cost|4.496|3.735|63.20|86.17|44.31|93.81|5.531|
|16|lcsh-dspark-fixed|4.379|3.528|49.87|84.54|29.49|93.10|6.776|
|16|lcsh-dspark-cost|4.130|3.098|55.56|80.81|36.62|89.43|5.634|

质量恢复的严格 DET1 参照：B1 Base emit=5.292（24 cycles），DSpark=5.522（23 cycles）；B4 Base=4.269、DSpark=4.233，outer gamma 均为3.175。不再要求 DSpark 每档都胜过 Base。

## Parity 与数值证据

|方法|B1 DET0|B2 DET0|B4 DET0|B8 DET0|B16 DET0|
|---|---|---|---|---|---|
|fg-plain|PASS|PASS|PASS|PASS|PASS|
|fg-fixed|PASS|PASS|BF16 Δ|BF16 Δ|BF16 Δ|
|fg-cost|N/A|PASS|BF16 Δ|BF16 Δ|BF16 Δ|
|lcs-plain|PASS|PASS|PASS|PASS|PASS|
|lcs|PASS|PASS|BF16 Δ|BF16 Δ|BF16 Δ|
|lcsh-dflash-fixed|PASS|PASS|BF16 Δ|BF16 Δ|BF16 Δ|
|lcsh-dflash-cost|PASS|PASS|BF16 Δ|BF16 Δ|BF16 Δ|
|lcsh-dspark-fixed|BF16 Δ|BF16 Δ|BF16 Δ|BF16 Δ|BF16 Δ|
|lcsh-dspark-cost|BF16 Δ|BF16 Δ|BF16 Δ|BF16 Δ|BF16 Δ|

所有对应 DET1 格子均 PASS。每个实测格子的两次生成完全一致；DET0 的独立非 pipelined 诊断 replay 也与计时输出一致。25 个 DET0 首处分歧归并为以下 8 类 logits 边界（位置从0起；同一首处分歧之前的 token 前缀相同）：

|输出位置|参考 ID / 候选 ID|AR logits（参考/候选）|加速 logits（参考/候选）|格子数|
|---:|---|---|---|---:|
|10|511 / 665|20.25 / 20.25|20.125 / 20.25|4|
|11|260 / 623|22.875 / 22.875|22.875 / 23.0|6|
|26|4 / 3|16.75 / 16.625|16.75 / 16.75|6|
|26|4 / 3|16.75 / 16.625|16.75 / 16.875|1|
|26|4 / 3|16.75 / 16.625|16.875 / 16.875|2|
|69|1644 / 1032|23.0 / 22.875|22.875 / 22.875|1|
|69|1644 / 1032|23.0 / 22.875|22.875 / 23.0|4|
|69|1644 / 1032|23.0 / 22.875|23.0 / 23.0|1|

这与 DET1 全量严格 parity、独立 KV/mask/rollback 污染测试、236 组新旧 Q/K/V 逐位等价检查共同支持 BF16 算术边界解释；没有将 DET0 差异改标为一致。逐格首个 row/position、ID、参考/候选 logits 与原始路径保存在 CSV；完整 top-8 logits 另存于证据 JSON。

## Profile 与优化收口

第10轮将每周期192次独立私有 KV store 融入 RoPE，保留相同舍入、padding 与 branch ownership。236组 bitwise/poison/slot 检查通过；20组算子 CUDA Graph/Event 测量为1.521–1.988×。同卡 fixed 全模型 DET0 改善1.16–1.58%（B1/4/8/16，两个 checkpoint），所有 fixed 输出和接受统计保持一致。B2迁卡后未计算跨卡前后加速比。

下表为 Base fixed 的三周期 trace 分解（ms/cycle）。Event 是单独的 CUDA Event 计时；trace instrumentation 会改变耗时，不应把 trace 求和与完整 run_wave 的平均周期混用。完整方法级分解见 [PROFILE CSV](PROFILE_OURO_2K.csv)。

|B|Event full-active|target GEMM|MQ Attn|target logits|DFlash draft/selection|DF context projection|fused RoPE/KV|其余 norm/state/commit|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1|23.093|14.785|4.236|0.511|0.955|0.147|0.533|2.319|
|2|26.398|15.439|6.899|0.509|1.021|0.242|0.557|2.249|
|4|31.166|16.484|10.516|0.513|1.038|0.210|0.612|2.308|
|8|42.358|18.737|18.557|0.568|1.349|0.220|0.719|2.827|
|16|65.384|24.875|34.398|0.718|1.878|0.250|0.913|3.473|

Markov + 顺序选择在 DSpark fixed 的额外设备成本随 B 约为：B1=0.414ms, B2=0.463ms, B4=0.484ms, B8=0.508ms, B16=0.554ms。

profiler 外的 CUDA Event 诊断中，cost policy→verify 间隙为0.037–0.239ms，包含 pinned readback 与 Event 插入成本；不是纯 host CPU 时间，也不等同于完整 run_wave 的全部 host 处理。先前 trace 中数毫秒空隙与被采样 cudaGraphLaunch 的耗时重合，不能据此声称生产路径存在同等 stall。fixed graph 间隙约数微秒。

剩余主耗时为 target GEMM 与长上下文 MQ 扫描；5层 DFlash 全图执行，无 eager/SDPA decode 路径，Markov 与 target/DF context KV 也在图中。浅层投机读取 KV0、验证读取各自 KV_ut；这是不同数据源，各读取一次，不以别名替换来虚称省扫描。cost 在Lcal2048标定 draft+policy+各N验证桶+host估计，依据活跃行置信度选择预期产出/T(N)，使用 packed ragged verify 图。

不再进行缺少 profile 依据的推理迭代。此结论限于指定4个prompt、2K/128tokens、A13 A100、当前权重与两次重复；不证明全局峰值或更长上下文的最优参数。

## 交付与复现

入口为 `benchmarks/bench_matrix.py final`，参数/三卡启动示例见仓库 [README](../../README.md)。它每2秒监控所选GPU，发现外部PID或监控失败时只停止自己启动的worker，拒绝覆盖已有输出目录，输出 launcher.json、原始 JSON/log/trace、matrix-summary.json 与CSV。资源中断时使用新目录重跑受影响B/卡，保留旧证据。

第11轮进程级CPU测试3项通过；A13 GPU3 B2 lcs-plain 实际启动器 smoke（warmup+2repeats+profile）退出0，前后4MiB/0%/empty，CSV与JSON逐字段一致；重用目录返回预期错误2且文件hash不变。该smoke不是替换主矩阵的速度分母。

主要原始目录：`/homes/ruoxi07/experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/parallel-round10-rebalanced/`。复用基线保留原始绝对路径；备用组 `parallel-round10-b4-backup/` 未进入主表。完整第9轮对照见 [ROUND9_RESULTS](ROUND9_RESULTS.md)、[MATRIX_ROUND9_ARCHIVE](MATRIX_ROUND9_ARCHIVE.csv)。Gate1 A10 与 Gate2 A12/A13历史证据保持归档，不提供本表分母。

已使用11/20轮；未修改 main、SGLang 或只读参考源码，未提交权重、原始大型trace或临时缓存。
