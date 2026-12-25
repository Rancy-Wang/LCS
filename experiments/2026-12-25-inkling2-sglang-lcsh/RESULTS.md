# 单卡 Inkling-2-Mini 全深度推理

`$RUN=/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh`。原始运行记录、环境、上游克隆和大日志均保留在此目录。

## 结论

A10 GPU 7 上，**纯 DFlash2 在 5/5 题的 decode 和 E2E 均最快**。LCSH 在 5/5 题超过 AR，decode 2.0278×，E2E 1.8313×。相对纯 DFlash2，LCSH 吞吐分别低 7.53% 和 6.01%。纯 LCS 在第 128 题慢于 AR。就这次固定短测，优先使用纯 DFlash2。SGLang 原生路径在本卡未能完成加载，不能计算相对加速。

所有正式数据均来自 `$RUN/r6-a10-all`。代码为 `LCS/test@dfc8d36244c4a20b4abfe3457c7e457b0c73e9e5`，NVIDIA A100-SXM4-80GB SM80，UUID `GPU-e6c98e24-0316-204b-2aa5-a657d5b7a113`，驱动 570.195.03，nvcc 12.8.93，PyTorch 2.8.0+cu128，Triton 3.4.0，Transformers 5.25.1。比较范围限于此硬件、模型和样本。本次未做全 Math500、正确答题率或并发评估。

## 五题同卡配对

官方模板数值 `reasoning_effort=0.2`，EOS 200006，greedy，B=1，max_new_tokens=1024，R=3。使用 FastEngine、FastLCS、FastDFlash2 和 FastLCSH，同一套 BF16 目标权重、FP32 累积、warp 投影、Tensor Core MoE、4 个 K 分块、16 个 KV 分区，整步或整周期各一次 CUDA Graph replay。纯 LCS 沿用 Mini 的 tail、dec_k=0。DFlash2 和 LCSH 按独立校准结果冻结为 df8、sibling8。

先预热和 DET=1 全量核验，再按每题 A L D H H D L A 的顺序交替计时，A、L、D、H 依次对应表中四行。每路径每遍 1271 个生成 token，扣除每题首 token 后共 1266 个 decode token，全部 EOS，无截断。吞吐按两遍总 token 除以总秒数，倍数按总吞吐相除，时间按每次请求平均。prefill 包含首 token 和状态初始化，E2E 从模板渲染到输出文本解码，均排除模型加载、编译、图捕获及外部 profile 事件。

| 引擎 | prefill ms/题 | decode ms/题 | E2E ms/题 | decode tok/s | E2E tok/s | decode/AR | E2E/AR | decode/DF | E2E/DF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AR | 433.25 | 3493.03 | 3927.16 | 72.49 | 64.73 | 1.0000× | 1.0000× | 0.4560× | 0.5132× |
| 纯 LCS | 421.56 | 3429.66 | 3851.93 | 73.83 | 65.99 | 1.0185× | 1.0195× | 0.4644× | 0.5233× |
| 纯 DFlash2 | 422.13 | 1592.83 | 2015.60 | 158.96 | 126.12 | 2.1930× | 1.9484× | 1.0000× | 1.0000× |
| LCSH | 421.18 | 1722.59 | 2144.42 | 146.99 | 118.54 | 2.0278× | 1.8313× | 0.9247× | 0.9399× |

另以固定合成 2048 token 前缀测试 AR。每次预热 8 步、重置后连续 128 步，依次为 14.0691、14.0668、14.0707 ms/步，中位数 **14.0691 ms/步，71.08 tok/s**。同卡 SGLang 详情见下文。

## 接受、延迟与机制

| 引擎 | 周期/遍 | ms/周期 | γ | LCS 头接受/提供 | DF 尾接受/提供 | 头占接受 | 尾占接受 | 目标追加 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR | 1266 | 13.796 | 1.000 | — | — | — | — | 1266 |
| 纯 LCS | 669 | 25.633 | 1.892 | 597/798 | — | 100.00% | 0.00% | 669 |
| 纯 DFlash2 | 288 | 27.653 | 4.396 | — | 978/2016 | 0.00% | 100.00% | 288 |
| LCSH | 298 | 28.902 | 4.248 | 45/59 | 923/2027 | 4.65% | 95.35% | 298 |

γ 为输出 token 数除以周期数，等于平均已接受提议数加一。头和尾计数按一遍五题统计，提供数包括同一周期中首拒之后仍被并行验证的槽位。每个周期的纠正或额外预测单列为目标追加。纯 LCS 的草稿均记入头。

- 每遍 LCSH 只有 59 个可复用的头提议，其中 45 个接受，命中率 76.27%。在 1266 个 decode token 中，头、尾、目标追加各占 3.55%、72.91%、23.54%。头只占已接受提议的 4.65%。
- 纯 DF 每遍接受 978 个提议，LCSH 的尾部接受量降至 923，合计 968。尾部减少的 55 个超过新增的 45 个头，因而须多走 10 个周期。变化集中在 86、128、24 题，分别多 2、4、4 个周期。35 和 155 的周期数持平。
- 单周期耗时增加 4.52%，γ 下降 3.36%。按纯 DF 的周期均价计，额外 10 个周期对应 276.53 ms。另按 298 个周期计算单周期差价为 372.27 ms。合计每遍多 648.80 ms decode。这个算术分解与以下控制输入的消融相互印证。

## 第 86 题算子拆解

每次从相同提示开始，最多采样 24 周期，遇 EOS 停止。AR、纯 LCS、纯 DF、LCSH 分别为 24、24、22、24 周期。时间单位为 ms/周期。每条图均复核插桩前后的输出。插桩增加开销，主表以无插桩全题计时为准。提交为 CPU 调用 replay 所耗时间，与 GPU 执行可重叠。每路径峰值是单路径图测试时的进程口径，含已加载的共享目标和草拟权重。四引擎同驻时进程峰值 allocated **53.50 GiB**，reserved **54.90 GiB**。

| 引擎 | 无事件 wall | 有事件 wall | GPU | 提交 | 目标共享 | 独立 LCS 阶段 | DF | 上下文 | allocated GiB | reserved GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AR | 13.792 | 16.558 | 16.514 | 1.272 | 16.497 | 0.000 | 0.000 | 0.000 | 51.078 | 51.494 |
| 纯 LCS | 26.058 | 30.192 | 30.139 | 7.432 | 22.054 | 8.063 | 0.000 | 0.000 | 51.093 | 51.539 |
| 纯 DFlash2 | 28.717 | 31.535 | 31.480 | 1.290 | 29.815 | 0.000 | 1.549 | 0.088 | 51.187 | 51.633 |
| LCSH | 29.888 | 32.750 | 32.698 | 1.286 | 31.017 | 0.000 | 1.564 | 0.088 | 51.190 | 51.631 |

目标共享一列合计 Prelude、三遍 Core、终端 Coda 及相邻的读出和提交。LCSH 的分支和验证行合批，额外计算记在目标共享列，因而独立 LCS 阶段为零。纯 LCS 的独立阶段包含 early_tail、draft_pre 和 draft_coda。DF 包含条件选择，提交的上下文投影另外列出。下表按同一批事件改以算子分类，含 LCS 草拟侧，不含 DFlash2 内部算子，不能与阶段表累加。

| 引擎 | moe | residual | qkv | projection | sconv | attention | head | normalize | message |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AR | 5.206 | 4.308 | 2.162 | 0.862 | 1.937 | 0.962 | 0.538 | 0.463 | 0.033 |
| 纯 LCS | 11.653 | 5.446 | 3.751 | 1.511 | 3.168 | 2.071 | 1.679 | 0.710 | 0.036 |
| 纯 DFlash2 | 15.230 | 5.208 | 3.383 | 1.262 | 2.352 | 1.111 | 0.700 | 0.492 | 0.037 |
| LCSH | 15.637 | 5.196 | 3.474 | 1.324 | 2.436 | 1.507 | 0.830 | 0.495 | 0.038 |

纯 DF / LCSH 的草拟器内部，注意力为 0.362 / 0.363 ms，MLP 为 0.455 / 0.454 ms，词表投影为 0.593 / 0.594 ms，条件选择为 0.119 / 0.134 ms。MoE 仍是两者最大的目标侧开销。

**同前缀消融**将 LCSH 产生的头和已知长度复制给去掉额外分支的 DF 图，复制在计时区外。两图从同一前缀出发，逐周期断言交付序列相同。按 DH、HD 各 24 周期，48 对无事件实测为 28.658 / 29.897 ms。多一条 LCS 分支的净成本为 **1.239 ms/周期**。这项对照与独立运行的纯 DF 不同，后者自行决定全部草稿。

## 逐题结果

| 题号 | 引擎 | 生成 | 停止 | prefill ms | decode ms | E2E ms | decode tok/s | E2E tok/s | decode/AR | decode/DF | γ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 86 | AR | 115 | eos | 421.25 | 1572.20 | 1994.14 | 72.51 | 57.67 | 1.0000× | 0.4016× | 1.000 |
| 86 | 纯 LCS | 115 | eos | 423.16 | 1372.75 | 1796.49 | 83.05 | 64.01 | 1.1453× | 0.4599× | 2.192 |
| 86 | 纯 DFlash2 | 115 | eos | 421.90 | 631.36 | 1053.74 | 180.56 | 109.14 | 2.4902× | 1.0000× | 5.182 |
| 86 | LCSH | 115 | eos | 422.34 | 717.57 | 1140.47 | 158.87 | 100.84 | 2.1910× | 0.8799× | 4.750 |
| 35 | AR | 170 | eos | 441.10 | 2331.44 | 2773.45 | 72.49 | 61.30 | 1.0000× | 0.3353× | 1.000 |
| 35 | 纯 LCS | 170 | eos | 410.17 | 2038.74 | 2449.52 | 82.89 | 69.40 | 1.1436× | 0.3834× | 2.139 |
| 35 | 纯 DFlash2 | 170 | eos | 406.78 | 781.72 | 1189.04 | 216.19 | 142.97 | 2.9825× | 1.0000× | 5.828 |
| 35 | LCSH | 170 | eos | 400.47 | 815.30 | 1216.26 | 207.29 | 139.77 | 2.8596× | 0.9588× | 5.828 |
| 128 | AR | 483 | eos | 423.21 | 6649.81 | 7074.13 | 72.48 | 68.28 | 1.0000× | 0.5872× | 1.000 |
| 128 | 纯 LCS | 483 | eos | 394.04 | 7527.06 | 7922.04 | 64.04 | 60.97 | 0.8835× | 0.5188× | 1.623 |
| 128 | 纯 DFlash2 | 483 | eos | 395.40 | 3905.01 | 4301.22 | 123.43 | 112.29 | 1.7029× | 1.0000× | 3.443 |
| 128 | LCSH | 483 | eos | 394.37 | 4194.29 | 4589.57 | 114.92 | 105.24 | 1.5854× | 0.9310× | 3.347 |
| 155 | AR | 258 | eos | 418.06 | 3544.68 | 3963.52 | 72.50 | 65.09 | 1.0000× | 0.3780× | 1.000 |
| 155 | 纯 LCS | 258 | eos | 419.15 | 2968.92 | 3388.77 | 86.56 | 76.13 | 1.1939× | 0.4514× | 2.254 |
| 155 | 纯 DFlash2 | 258 | eos | 427.34 | 1340.03 | 1767.99 | 191.79 | 145.93 | 2.6452× | 1.0000× | 5.245 |
| 155 | LCSH | 258 | eos | 420.38 | 1400.70 | 1821.71 | 183.48 | 141.63 | 2.5306× | 0.9567× | 5.245 |
| 24 | AR | 245 | eos | 462.64 | 3367.00 | 3830.57 | 72.47 | 63.96 | 1.0000× | 0.3879× | 1.000 |
| 24 | 纯 LCS | 245 | eos | 461.27 | 3240.82 | 3702.83 | 75.29 | 66.17 | 1.0389× | 0.4030× | 1.921 |
| 24 | 纯 DFlash2 | 245 | eos | 459.24 | 1306.03 | 1766.02 | 186.83 | 138.73 | 2.5780× | 1.0000× | 5.083 |
| 24 | LCSH | 245 | eos | 468.33 | 1485.08 | 1954.12 | 164.30 | 125.38 | 2.2672× | 0.8794× | 4.692 |

[逐题两次 decode 时间与序列摘要](pairs.csv) 和 [完整汇总及算子明细](summary.json) 可直接复核。原始输入、输出 ID、文本与每周期统计保存在 `$RUN/r6-a10-all/mini3/q{题号}-{DET}-{顺序}-{路径}.json`。

## 运行时与正确性

1. 目标在 CPU 展开量化权重后搬入 GPU，完整 6+3×12+6 层，128 专家取 8，保留全局与 SWA-1024、相对位置、四路 SConv、AttnRes 和 MessageGates。在线 GQA 每组最多五行，8 行时分为两组。共享专家的前 8 行使用一块 MMA 的列，若额外的第 9 行命中同一专家才分配下一块。强制同路由的 2–9 行验证全部与单行相同。
2. 取逻辑访问 5、23、41 前的 partial 和最后归一化特征，对应缓存槽 5、29、47 和最终 norm。DFlash2 五层 BF16，Q=8，32Q/8KV，SWA-2048、块内非因果、两抽头卷积、合并 QKV 与 gate/up、RoPE 及在线注意力。按真实 200058 词表取 top16，按实际前驱做低秩条件修正，再 softcap。只把已提交目标特征投影为五层上下文 KV，临时草拟 KV 不可晋升。
3. sibling 按条件概率估计到达每条边并选择另一后继的概率，选一条备选根。额外行与验证行合批走 Prelude、Core1、终端 Coda。其 KV 独立，卷积只读分叉点以前最近三个样本，后两遍 Core 只处理目标。仅在拒绝位置、前缀和最终纠正 token 匹配时，下一周期才提供额外头，再由 DFlash2 条件补尾。所有提议都必须通过完整目标。
4. 纯 LCS 经过 171 周期检查，67 次 pivot、39 次 archive。DF、sibling 和 sparse 各 99 个周期，覆盖模板短提示、1023、1025 和 2048 长度及自然与强制拒绝；纯 LCS 另显式检查 1024。sparse 有 50 次 pivot 和 14 次 archive。已提交全局 KV、SWA 环、SConv 与逐步 AR 相同；被拒槽、临时分支和未来上下文设为 NaN，逐次核对安全提交。已写入的 DFlash2 上下文与逐 token AR 特征重投影完全相同。与独立 PyTorch 未合并投影相比，五层短提示和 2048 长度最大相对 L2 误差为 0.0277% 和 0.00905%。
5. 同一高速图的 DET=1 启用额外运行时检查，DET=0 为测速。四路共 20 次检查和 40 次计时，逐题完整输出 ID、EOS 位置全部相同。无需 HF 逐位对齐，不对所有输入作统计外推。gpu_guard 无外来进程、监控无错误，完成后 0 MiB。

## 非评测校准

三道独立提示取自 `benchmarks/inkling2_calibration.py` 的 PROMPTS，三题实际交付 278 个 decode token，候选均与同引擎 AR 一致。每个候选计一次三题总时间。仅在各自类别内按 ms/token 选最小值，混合策略必须有实际头命中。未使用五题计时反馈做选择。策略、提示文本、模板 SHA 和数据文件 SHA 见 summary.json。

| 方法 | 宽度 | dec_k | ms/周期 | γ | ms/token | 头接受/提供 |
|---|---:|---:|---:|---:|---:|---:|
| df | 8 | — | 27.595 | 4.964 | 5.559 | 0/0 |
| df | 7 | — | 26.617 | 4.712 | 5.649 | 0/0 |
| df | 6 | — | 25.131 | 4.277 | 5.876 | 0/0 |
| df | 5 | — | 23.746 | 3.861 | 6.150 | 0/0 |
| df | 4 | — | 22.158 | 3.349 | 6.616 | 0/0 |
| sibling | 8 | — | 28.823 | 4.793 | 6.013 | 7/10 |
| sibling | 7 | — | 27.589 | 4.484 | 6.153 | 7/10 |
| sibling | 6 | — | 26.151 | 4.029 | 6.491 | 11/14 |
| sibling | 5 | — | 24.784 | 3.707 | 6.686 | 11/16 |
| frontier | 7 | — | 27.704 | 4.484 | 6.179 | 19/20 |
| frontier | 6 | — | 26.377 | 4.088 | 6.452 | 17/23 |
| frontier | 5 | — | 24.929 | 3.707 | 6.725 | 23/27 |
| late | 8 | 0 | 33.310 | 4.793 | 6.950 | 18/19 |
| late | 8 | 1 | 33.310 | 4.793 | 6.950 | 18/19 |
| late_tail | 8 | 0 | 31.956 | 4.793 | 6.667 | 15/17 |
| late_tail | 8 | 1 | 31.944 | 4.793 | 6.665 | 15/17 |
| sparse | 8 | 0 | 39.275 | 4.484 | 8.759 | 30/36 |
| sparse | 8 | 1 | 39.228 | 4.413 | 8.890 | 30/38 |
| single | 8 | 0 | 37.415 | 4.712 | 7.941 | 14/24 |
| single | 8 | 1 | 37.359 | 4.712 | 7.929 | 13/22 |
| tail | 8 | 0 | 35.799 | 4.712 | 7.598 | 20/27 |
| tail | 8 | 1 | 35.884 | 4.793 | 7.487 | 20/27 |

frontier 从未进入验证窗的下一个 DF 提议搭载早期头。late 和 late_tail 从第二遍开始，分别执行完整和单槽早期 Coda。single、tail 从第一遍开始，sparse 在第一、二遍均读出。此处最优限于实测候选和给定校准集。

## 上游 SGLang 准入

在 2026-12-25 独立浅克隆的 [sgl-project/sglang 固定版本](https://github.com/sgl-project/sglang/tree/de1b14f361557916285f0a147c5b05032f0b6b0a) 测试。未修改上游或既有的 sglang 工作区。版本标识来自浅克隆，复现以完整 SHA 为准。

- 版本为 `0.0.0.dev1+gde1b14f36`，Python 3.12.3、torch 2.15.0+cu134、Triton 3.9.0、transformers 5.19.0、sglang-kernel 0.4.12、FlashInfer 0.7.8、CUDA runtime 13.4.49，独立进程加载 CUDA 580.126.20 兼容库，系统驱动 570.195.03 未改动。依赖快照在 `$RUN/sg-freeze.txt`。
- 识别到 `Inkling2LoopForConditionalGeneration`。单卡 tp=1，max_running_requests=1，context_length=4096，mem_fraction_static=0.82。指定 dtype=bfloat16 仍按原始 [Inkling2 精度配置](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/layers/quantization/inkling2.py#L80-L113) 读取 NVFP4/MXFP8 专家和 BF16/FP32 张量。无全模型 BF16 回退生效。该检查点没有 auto_map，隔离环境 transformers 5.19.0 未导出 Inkling2LoopForConditionalGeneration。
- `r1-sg-auto`、`r1-sg-fa4`、`r1-sg-triton`（显式 triton 且 disable_cuda_graph）在 A12 GPU 7 测试。随后在四路计时同卡 A10 GPU 7 用默认参数复核（`r1-sg-a10-auto`）。四次都在模型加载后的 [专家精度转换](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/models/inkling_common/inkling2_moe.py#L591-L635) 失败。SM80 不满足原生计算要求，也不进入 [SM90/SM120 的 Marlin 分支](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/models/inkling_common/inkling2_moe.py#L306-L326)。前两次有开发头文件警告，后两次在独立目录解包 libpython3.12-dev 并设 CPATH 后消失，模型失败位置未变。
- 独立源码检查表明 [默认后端选择](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/arg_groups/model_overrides/inkling.py#L149-L170) 在 SM80 选 Triton，[CUDA 前向](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/models/inkling_common/inkling2_attn.py#L700-L703) 仍要求 FA4。这是第二个兼容性问题，实际异常先发生在权重加载。四次均未到达图捕获或产生 token，2K 和五题的 SGLang 吞吐、相对加速均为 N/A。

A10 完整异常如下，四份原始日志见 `$RUN/r1-sg-{a10-auto,auto,fa4,triton}/worker.log`。

```text
[2026-12-25 15:06:46 PID860459] Scheduler hit an exception: Traceback (most recent call last):
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/managers/scheduler.py", line 8690, in run_scheduler_process
    scheduler = Scheduler(server_args, port_args)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/managers/scheduler.py", line 743, in __init__
    self.init_model_worker()
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/managers/scheduler.py", line 1449, in init_model_worker
    self.init_tp_model_worker()
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/managers/scheduler.py", line 1310, in init_tp_model_worker
    self.tp_worker = TpModelWorker(**worker_kwargs)
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/managers/tp_worker.py", line 358, in __init__
    self._init_model_runner()
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/managers/tp_worker.py", line 531, in _init_model_runner
    self._model_runner = ModelRunner(
                         ^^^^^^^^^^^^
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_executor/model_runner.py", line 640, in __init__
    self.initialize()
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_executor/model_runner.py", line 937, in initialize
    self.load_model()
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_executor/model_runner.py", line 1808, in load_model
    loaded = load_model_with_memory_saver(
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_executor/model_runner_components/load_model_utils.py", line 502, in load_model_with_memory_saver
    model = loader.load_model(
            ^^^^^^^^^^^^^^^^^^
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_loader/loader.py", line 1349, in load_model
    return self.load_weights(
           ^^^^^^^^^^^^^^^^^^
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_loader/loader.py", line 1327, in load_weights
    self.load_weights_and_postprocess(
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_loader/loader.py", line 1355, in load_weights_and_postprocess
    DefaultModelLoader.load_weights_only(model, weights, target_device)
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_loader/loader.py", line 1391, in load_weights_only
    _load_validated_weights(model, weights, validate_complete=validate_complete)
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/model_loader/loader.py", line 590, in _load_validated_weights
    model.load_weights(weights)
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/models/inkling2.py", line 952, in load_weights
    self.post_load_weights()
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/models/inkling2.py", line 958, in post_load_weights
    module.swizzle_nvfp4_scales()
  File "/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh/sglang-upstream/python/sglang/srt/models/inkling_common/inkling2_moe.py", line 632, in swizzle_nvfp4_scales
    raise ValueError(
ValueError: NVFP4 expert computation requires an SM100, SM103 or SM107 GPU

[2026-12-25 15:06:46] Received sigquit from a child process. It usually means the child failed.
```

## 第一版整图探针

A12 GPU 7，`182857d961b4187e0cf13b7afcb67f766495b878`，`$RUN/r3-probe-c/mini3`。测试输入仅为独立校准集 PROMPTS[2] 的抽珠问题，97 个生成 token 含 prefill 首 token，96 个 decode token。每条整图路径预热后各测一次。六条 DET=0 候选的输出与 DET=1 FastEngine 全部一致。AR 启用了额外检查，仅作为此探针的正确性参考。GPU 峰值 allocated 51.03 GiB、reserved 51.53 GiB，退出后为 0 MiB。

| 路径 | 验证宽度 | 周期 | ms/周期 | gamma | ms/token | decode tok/s | LCS 头命中/提供 | DF 尾命中 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DFlash2 | 8 | 17 | 27.763 | 5.647 | 4.916 | 203.40 | 0/0 | 79 |
| LCSH late | 8 | 19 | 33.559 | 5.053 | 6.642 | 150.56 | 6/7 | 71 |
| DFlash2 | 5 | 23 | 23.921 | 4.174 | 5.731 | 174.49 | 0/0 | 73 |
| LCSH late_tail | 5 | 26 | 28.183 | 3.692 | 7.633 | 131.01 | 7/10 | 63 |
| LCSH tail | 8 | 18 | 35.784 | 5.333 | 6.710 | 149.04 | 8/9 | 70 |
| LCSH sparse | 8 | 18 | 39.534 | 5.333 | 7.413 | 134.91 | 7/9 | 71 |

每周期最多额外输出一个目标 token，所以头命中 + 尾命中 + 周期数 = 96。单例按 97 token 截断，不能外推五题排名。下表是前 8 周期额外插入 CUDA 事件的 GPU 时间，各列单位均为 ms，合计包含没有单列的投影、归一化、输出及提交成本。

| 路径 | GPU 合计 | MoE | 残差 | QKV | SConv | 目标侧注意力 | DF 含 selector | DF 上下文 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DFlash2 8 | 31.779 | 15.465 | 5.190 | 3.402 | 2.390 | 1.105 | 1.552 | 0.088 |
| LCSH late 8 | 38.434 | 18.340 | 5.703 | 4.133 | 3.003 | 1.678 | 1.556 | 0.087 |
| DFlash2 5 | 27.377 | 12.288 | 4.839 | 3.051 | 2.190 | 1.054 | 1.551 | 0.084 |
| LCSH late_tail 5 | 32.622 | 14.261 | 5.304 | 3.626 | 2.827 | 1.622 | 1.556 | 0.085 |

8 槽 late 在 19 周期里仅提供 7 个头 token，其中 6 个通过。DF 尾接受数从 79 降至 71，整条链比纯 DF 多用了两个周期。另按阶段统计，早期 Coda 和草拟 Prelude 分别占 3.91 和 1.74 ms，二者已经包含在上述算子时间内。由此增加两种合批方案，sibling 在最可能的拒绝边构造一个备选根，frontier 使用验证窗后的下一个候选。它们只携带候选 token，目标状态始终来自完整 R=3 验证。
