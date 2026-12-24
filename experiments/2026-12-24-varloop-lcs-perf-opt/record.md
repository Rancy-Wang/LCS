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

候选 2 提交 f194a91，ruff、pytest 19 项和 diff 均退出 0。$RUN/r2-micro 退出 0，90 组 AttnRes、6 组门控、24 组 SConv、目标和私有注意力各 56 组、分组 MoE 54 组均合格。共享/单行 45 项完全一致。r2-tune tune --cases var5 退出 0，2K 上旧 AR 32.99 ms。NS=8 等宽 GEMM，专家 split 1/2/4 各 28.11/25.26/25.72 ms，原生形状 split 2 为 23.28 ms，等宽 NS=16 为 24.89 ms。r2-verify verify --reuse "$BASELINE/r6-ar" --splits 2 --ns 16 --cases var3,var4,var5,mini3 退出 1，VarLoop R3 同前缀 224/224、自由 7/7 一致但全词表 MAE 为 0.5742，超过 0.5 筛查值。长序列产生显著尾部漂移。未进入正式数据。

### 候选 3/10，修改前
1. 保留 0.5 筛查与高 margin 检查，对同一前缀独立用原引擎仅切换普通 BF16 矩阵形状、或仅将注意力 PV 改为 FP32，检查误差是否在浮点路径自然波动区间。对异常逐项给出各路径 MAE、top1、margin、KL，若超过筛查值，必须有独立对照相当或更差且无异常高置信分歧才可推进。绝不以 AR 与 LCS 共享同一个错误作为对照。
2. 同台实测一条基于 16×8×16 MMA 的紧凑共享权重路径和已验证的向量化 split-K，对单行及多行分别计时。增加不填充的大矩阵测试和快速同形路径，继续用两方最快合格配置。验证通过后才用三条非评测输入重新校准，接入五题配对、相同前缀旧/新 AR、86 号前 16 周期无插桩和有插桩对照。

候选 3 提交 c599679，ruff、pytest 19 项和 diff 退出 0。$RUN/r3-micro 退出 0，含 108 组 MoE / 90 组单行与分组精确对照。3 个投影合计 T1 warp 42.80、cuBLAS 49.25、等宽 71.49 µs。T6 对应 57.82/52.98/76.08 µs。单行张量核 split4 为 90.95 µs，向量化 split4 为 108.28 µs。r3-verify verify --reuse "$BASELINE/r6-ar" --dense warp --tensor --splits 4 --ns 16 --cases var3,var4,var5,mini3 退出 1。R3 HF 224/224，自由 7/7，MAE 0.5524，平均 KL 0.000339。只改变旧引擎的稠密形状，MAE 0.5587、KL 0.000498；只将旧 PV 改为 FP32，MAE 0.5335、KL 0.000461。长前缀普通 BF16 波动可独立复现，数值筛查通过。2K 旧/新 AR 中位 21.291/14.422 ms。Gate3 在第一个前缀长度 27 处，毒丸与干净图一致，AR 与 LCS 卷积历史出现 235766 个不同数值。禁止进入正式数据。

### 候选 4/10，修改前
对 FP32 路由和门控矩阵使用统一 warp 并行归约，路由按分值确定权重求和顺序，统一相对位置投影的形状。增加 T1 与 T>1 的逐行对照以及全模型逐层首差异探针，确认真实来源，保持毒丸和 AR 发布状态检查不变。独立汇总脚本核查 90 次请求、15 条 DET1、原始计时和异同前缀证据。

候选 4 提交 23031cb，ruff、pytest 19 项、diff 和 $RUN/r4-micro 均退出 0。原 torch.bmm 对 rank 64 的 3 行输出有 10373 个 FP32 值与逐行不同。新投影同输入逐行一致，K=2304 的原始 BMM 也逐行一致。182 次宽行/逐步因果 attention 全相同。r4-verify 命令沿用第 3 轮，VarLoop R3/4/5 的 12 个宽行探针均无逐层差异，三组各 224/224 HF top1 一致，MAE 0.54663/0.60877/0.68657，分别低于独立 dense 对照的 0.55874/0.68730/0.75538。全部毒丸、提交和回滚通过。2K 三次中位旧 AR 21.275/27.205/33.031 ms，新 15.483/19.789/24.078 ms。Mini 尚在运行，待补退出码。

### 候选 5/10，修改前
R5 仍慢于第 2 轮未过完整门禁的 23.28 ms 速度对照，继续同时优化两方。保留 rank 64 的批量 warp 实现，恢复对照已证明逐行算术相同的 K=2304 路由矩阵乘。用一个 warp 完成 sigmoid、带偏置 top8、无偏置归一化和有序回写，合成检查同时核实空槽与 ties。取消不必要的 RelPos 填充并验证行间一致性。重新核验全深度与强 AR，沿用原始正确性和五题计划。
