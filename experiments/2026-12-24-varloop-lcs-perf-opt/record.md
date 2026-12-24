# VarLoop AR 和 LCS 联合高速优化

2026-12-24 独立优化任务，用户批准新预算 10 轮。起点 0/10。保留原适配任务 9/10 和归档不变。仅 git@github.com:Rancy-Wang/LCS.git 的 test，起点 82fe60c51b4d59f27c5b74f44b4aafa809bd9d4a，原推理代码 56a7a4b3dfb9a78ddc9d751b1e65ea27905716fa。所有改动在本地完成，Gate 0 后从 test 推送并在 A10 fast-forward。禁止使用 A12/A13 和正式分支。

## 1. 目的
保留完整深度 R、128E top8 和目标模型数学定义，测量稠密投影、残差、设备端注意力、共享专家与宽度图一起优化后，B=1 的 VarLoop LCS 能否超过同时优化的 AR。Mini R3 参加验证，VarLoop R3/4/5 独立配对。限 5 题短测。

## 2. 实现
保留旧引擎和同权重的精确预填充。新路径采用多行 GEMM，合并 Q/Rel/sink、门控投影，融合 AttnRes、消息和归一化，四项 SConv 批量处理。Triton 按设备长度、绝对位置做 split-KV 在线 softmax，8 个 KV 头服务 24 个 Q 头，保留相对偏置、sink、SWA 和独立尾部。单行用向量化 split-K 专家计算，多行按唯一专家和行掩码共享权重块。AR 每步、LCS 每周期一次图重放，单独捕获 w=1 图。S 槽只读自身的 pass 1 卷积历史，无跨 pass 消息。只发布合法 V 前缀，拒绝分支和 early coda 与 target 物理隔离。按非评测输入重新校准并冻结策略。

## 3. 范围
lcs/engines/inkling2_* 内独立快速引擎、融合内核和共享 LCS 调度接口，benchmarks/bench_inkling2_opt.py、benchmarks/inkling2_*、tests/test_inkling2_* 及本目录。旧实验路径、原始模型、其他模型引擎保持不动。候选按相关性合并，每次行为变更验证前记轮次。

## 4. 验收
本地 pytest 和 diff 通过。GPU 做合成数学对照、同前缀 HF BF16 数值与高 margin 检查、旧/新 AR 同卡实测、配对 DET1 greedy 与停止位、拒绝强制干预、NaN 毒丸、Archive、SWA 环绕和发布检查。取消 HF 全词表零差和单行归约复刻。DET0 若有极窄边界差异，留存首分歧位置、双方 top8、margin、ULP 和同前缀重放，不视为严格一致。每卡峰值预留 <=70 GiB。报告 AR 自身提速和相对最快合格 AR 的 LCS decode/E2E，均 >1 才称本次双加速，负结果照实保留。

## 5. 风险
重点检查 BF16 误差与路由放大、S 槽污染、窗口和尾部边界、分桶指针、专家去重与分组开销。屏蔽无效键避免 0×NaN。显存保持单份模型，重排按层进行。单卡需要每次 preflight 与进程监测。HF 不同的项按同前缀诊断，不能把分支错误归咎于舍入。

## 6. 执行与短测
A10 经 X5，14:58 UTC 复查 GPU0 A100-SXM4-80GB GPU-28724466-676c-013c-747a-ae88ed3f11ec 空闲，主机可用 1.9 TiB，swap 已满，NFS 余 1.3 TiB。TMPDIR=/dev/shm/lcs-ruoxi07-opt.xvJ4bQrE，缓存与输出置于 $RUN=/homes/ruoxi07/experiments/lcs/2026-12-24-varloop-lcs-perf-opt。/homes/ruoxi07/experiments/inkling2-lcs-20261203/venv/bin/python，Torch 2.8.0+cu128、Triton 3.4.0、Transformers 5.25.1、NVCC 12.8。基线 HF logits 在旧任务 r6-ar，验证身份后复用。
本地 python -B -m pytest -q tests，ruff check，git diff --check。远端 bench_inkling2_opt.py 按 micro、验证、独立校准、短测、profile 顺序执行。固定 Math500 86、35、128、155、24，官方模板 0.2，EOS 200006，上限 1024。配对预热，旧 AR、新 AR、新 LCS 均两次计时，嵌套对称顺序。另用第 86 题比对无插桩与有事件的算子成本。只跑五题。大日志保留在 A10。

### 候选 1/10，修改前
合并新内核、批量引擎、窄图及验证入口，先测算子数学和分组语义，再按门禁推进。全程沿用旧预填充与原始量化权重。

候选 1 的本地 ruff format、ruff check --select F,I --fix、隔离环境 pytest -q tests 和 diff 均退出 0，19 passed。先用 micro 验证合成张量，再用 tune 核实分桶执行及 split 候选，verify 按模型执行 HF、旧/新 AR 和强制回滚。新引擎的 BF16 gate 在 224 位置按模型检查平均 MAE <0.5，top1 不同率不超过 5%，HF top1 与 top2 margin 大于 1 的分歧需先定位再继续。实测阈值仅用于筛查异常，不复刻原 16-lane 算术。

候选 1 提交 b5ca44b，A10 $RUN/r1-micro 退出 1，残差/门控/卷积合成对照通过，Triton 默认流水线需要 167936 B 共享内存，SM80 上限 166912 B。未进入模型验证，GPU 已释放。

### 候选 2/10，修改前
限制在线 attention 的编译流水级数为 1。修复新 tune 阶段与原先同名阶段的预打包条件，确保旧/新引擎使用相同的打包权重。先复跑 micro，再执行核对照。
