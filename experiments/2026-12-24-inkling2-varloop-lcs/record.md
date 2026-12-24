# Inkling2Loop 与 VarLoop 的 standalone AR 和 LCS

2026-12-24，阶段二已批准并纳入五项审核修订。基线 3cc6569878b032365f3e93542e76ec3f3ef10b58，git@github.com:Rancy-Wang/LCS.git，仅 test。计划时已用 0/10，后续以文末逐轮记录为准。实验仅经 X5 到 A10 单卡，不访问 A12 或 A13。禁止改动历史引擎、原模型和系统环境。

## 一、目的与现场条件

检验全深度 greedy 模式下，搭便车草拟是否能同时提高 decode 和端到端吞吐。Mini 固定 R3，VarLoop R3/4/5 分别使用同深度 AR。A10 8×A100-SXM4-80GB SM80，阶段一全空闲，A11 占满。NFS /homes/ruoxi07 余约 598 GiB，根分区紧张。仓库 /homes/ruoxi07/repo/LCS。模型目录 models/Inkling-2-Mini 及 models/TML-d24-varloop-research。后者固定 bb6c158ff24e109820aeff6af9d5164f0f434398，排除 mtp.safetensors，主权重 SHA256 79e60b65c4f2a2a5acdb8e3c7b6994bf00da5477f45d18027afbfad752a64595。下载后先对比模板数值 0.2 和字符串 low 的渲染及非评测生成格式。
环境 /homes/ruoxi07/experiments/inkling2-lcs-20261203/venv/bin/python，Python 3.11.18 Torch 2.8.0+cu128 Triton 3.4.0 Transformers 5.25.1。原始日志、临时目录及编译缓存置于 /homes/ruoxi07/experiments/lcs/2026-12-24-inkling2-varloop-lcs/。

## 二、架构与算法

24 套权重。6 prelude + 12 core × R + 6 coda，逻辑层 48/60/72。逐层或主机 BF16 解量化 NVFP4/MXFP8，GPU 不保留双份权重。T1 直索引专家，T<=6 小 M 分组，禁止 64 行填充。128E top8，FP32 路由，softcapped SwiGLU。SWA1024 环、Global、RelPos、sink，四路卷积保留三个原始输入。每个 core pass 从 pre-loop 重启，上一遍 block 与 hidden 生成 Q/K/V/MLP 消息。
W=R，首 Tick 处理 V 的 prelude 和 core1，后续每 Tick 处理 V 的 core_r 和单个草稿 S 的 prelude、core1。T1 起草，稀疏策略在倒数第二 Tick 重判 pivot，末 Tick 全深度 coda 和 LM head。早读出均经过 6 层完整 coda。EarlyCodaTail KV 与卷积必须与 Target VerifyTail 物理隔离。S 无跨 pass 消息且四路卷积只用 pass1 合法历史，dec_k 仅改变草稿的 KV。Archive 仅保存 token 和祖先，按实际接受前缀和 correction 匹配整条链。仅提交前 m 个 verifier 输入的 KV 和 raw conv，末个已交付 token 为未物化 anchor。未命中恢复宽度 1，不串行补草稿。整周期静态 CUDA Graph，GPU 内更新状态。
独立非 Math500 校准先测 P1/P2/P3/P4 对 PR 一致率、跨 pass 专家交集含 L17、T1..6 实际唯一专家数。比较 Dense、Sparse、Single、TailOnly、R4/5 的 T2 pivot 和 T2 起草，dec_k=0/1，必要时 2/12。只对正确候选按总耗时/有效输出独立冻结各 R 的 policy.json。

## 三、实施顺序

先核查资源和权重，读取历史版本并归档来源。候选合并相关模块，在本地 CPU 通过后检查 diff、提交、push origin test，经 A10 pull --ff-only 对齐 SHA。依次做 HF 参考、AR 性能、严格 LCS、机理和校准、正式评测、独立 profiling 和汇总。修改并重新验证计一轮，预算 10。失败保留证据，不放宽门槛。

## 四、修改范围

lcs/models/inkling2*.py、lcs/engines/inkling2*.py 覆盖权重、prefill、AR、attention、MoE、SConv、残差、缓存、调度与图。tests/test_inkling2*.py，benchmarks/{check_inkling2,bench_inkling2_ops,bench_inkling2_math500,profile_inkling2}.py 与公共监控。README.md、本目录清单、摘要及 CSV。保持 Ouro 路径独立，不引入 DFlash、MTP 或训练。

## 五、成功标准

Gate0 结构、1000 组随机状态机、卷积和回滚、已有 CPU 测试。Gate1 独立 HF eager 比对四配置，文本权重完整、解量化抽样逐位相同，无非有限值，全词表 mean MAE<=0.10，max step MAE<=0.25，max abs<=1.0，greedy 100%，同路径 eager/graph 逐位相同。Gate2 同卡重测旧 Mini 引擎，优化 AR 延迟不超过同机旧值 105%，对照历史 21.335ms 与 A100 HBM 下界。峰值 <=70GiB。
Gate3 全部四配置 DET1 配对 logits、token、EOS、KV、卷积逐位相同，含强制拒绝、早拒、Archive、SWA 环绕、毒丸、图重放。DET0 正式样本 token 与停止位置全部一致。Gate4 仅在配对无损时计算加速，decode 和 E2E 均 >1 才称双加速，>=1.05 且配对统计支持才称稳定正收益。负结果照报。

## 六、风险与验证命令

风险包括 BF16 归约、Top8 边界、SWA 提前覆盖、消息泄漏、错误分支和额外 coda 代价。每个远端 GPU 进程前检查 GPU UUID/显存/负载、内存、swap、端口、其他进程，运行时监控并仅停止自己的子进程。原始输出不入 Git。
本地 python -B -m pytest -q tests 和 git diff --check。远端依次 check_inkling2.py ar，bench_inkling2_ops.py ar，check_inkling2.py lcs，bench_inkling2_ops.py calibrate，bench_inkling2_math500.py，profile_inkling2.py。HF 配对覆盖短输入、128、1023/4/5、1200、2048，32 token。记录完整 prompt IDs、停止条件及首个分歧。
Math500 test.jsonl SHA256 35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132。每 level 按 unique_id 的 SHA256 取最小四项，零基 24,35,86,95,128,148,155,180,217,232,243,262,376,416,420,430,450,454,461,487。仅 VarLoop R3/4/5，单卡 B1，官方模板 low/0.2、原题、greedy、max_new_tokens=1024，EOS 200006，异常 pad 199999 独立标记，200010 不中止。预热 8 步，DET1 分层 86,35,128,155,24，DET0 全 20 题 ABBA 两轮。prefill 至首 token，decode 为 N-1，E2E 为 N 含主机开销与同步，排除加载编译捕获。总 token/总耗时、配对比、bootstrap、实际 emit/cycle、逐位条件接受率、覆盖、pivot/archive 和截断。另测阶段与算子分项，防止重复相加。

### 候选 1/10，修改前

A10 经 X5，07:01 UTC GPU0 UUID GPU-28724466-676c-013c-747a-ae88ed3f11ec 空闲，其余繁忙。NFS 可写，597 GiB 可用，无 quota CLI，ulimit -f unlimited。模板实测 low 与数值 0.2 完全相同，见 template.log。候选一实现模型加载、动态层数、共享算子、AR、基础状态机与 Gate0/1/2 脚本。以独立 HF eager 参考和同卡旧 AR 核验数值与延迟。目标是验证后续 LCS 所依赖的完整 AR；不因数值误差修改验证标准。

Gate0 本地隔离 Python 第一次缺 safetensors（收集退出 2），使用 uv 离线增加该依赖，候选未改。ruff check、git diff --check、python -B -m pytest -q tests 退出 0，13 passed。固定 revision 下载结束且主文件 SHA256 核对成功，没有 MTP。

候选 1 提交 babd59081ae7cb4533035d396e90002dbf65573e。A10 GPU0，$RUN/r1-ar，check_inkling2.py ar，退出 1，无外部进程。Mini 7×32 参考已缓存。引擎权重 48.647 GiB，短题自由生成一致，128、1023、1025、2048 自由生成不一致。发现 eager 复验后 self.logits 指向 eager 张量，强制输入检查反复读取同一行。首 token 的 MAE 0.137 至 1.273 说明还存在独立的数值问题。未进 Gate2。

### 候选 2/10，修改前

修复图输出所有权。逐层拆解 HF 对照，复用同一环境同一输入的 HF logits，精确对齐 prefill 的 FP32 归约、注意力与 MoE 顺序，增加原始量化文件抽样复算与独立算子误差诊断。优先验证 Mini，保留全部原始输入和门槛。

候选 2 提交 b61ccf6b9f895f68e4709d271bdfab826346af6b。13 项本地测试、diff 检查退出 0。A10 GPU0，$RUN/r2-ar，check_inkling2.py ar --cases mini3 --reuse "$RUN/r1-ar" --diagnostic，退出 1，无外部进程。抽样 1,990,656 个 BF16 权重精确一致。HF 加载器先将 amax、denominator 转成目标 dtype，再转回 FP32 求比值。若直接按原 FP32 计算，328,143 个值不同。7 组 prefill 的全词表误差均为零，短题全部 48 层 tap 一致。修复图引用后 teacher 221/224，分歧为 128 第 25、1023 第 5、1025 第 3 步（零基）。最大绝对误差 10.7211，最大单步 MAE 2.38194。解码第 0 层 Q 投影已有 4 个值随 M=1→8 改变，同输入的独立 MoE 检查共 4513 个值不同，逐专家 F.linear 和有序累加则完全一致。

### 候选 3/10，修改前

保留快速路径，增加独立的原生单行算子路径，验证 M=1、严格 attention 长度与缓存状态。分别检测 cuBLAS 单行、BMM、索引专家的归约差异及静态 padding 和动态长度的边界。诊断或慢数值路径不作为 Gate2 和配对计时分母。仅当最终部署配置同样通过 Gate1 才可进入 Gate2。

候选 3 提交 2876adf78c974a8912622731dfb29125d6fdd4ac。Gate0 13 passed、diff 退出 0。A10 GPU0，$RUN/r3-gemv（check_inkling2.py gemv，退出 0）确认两组专家的 GEMV 沿 K 步长 16 逐路累加，再合并 8、4、2、1。BMM 改变结果。$RUN/r3-ar（check_inkling2.py ar --cases mini3 --reuse "$RUN/r1-ar" --diagnostic --native，退出 1），Mini 实长控制路径 224/224 teacher，最大绝对误差 0.642754，平均/最大单步 MAE 0.004092/0.136696，其中 6 组全词表逐位相同。固定长度图仍有 4 个 teacher 分歧，最大绝对误差 8.68853。失败项保留，不用慢控制路径计分。

### 候选 4/10，修改前

按观测的 16 路归约设计专用 BF16 索引 GEMV，测试 T=1..6 和两种权重排布。将验证道的真实长度注意力移到分段图之间，图重放使用上一周期已返回的长度，无层间主机同步。使用同一数值路径实现 LCS、独立 Early Coda、TailOnly、S 槽和回滚验证，逐个门禁推进。若 Gate1 未通过，不启动 Gate2/3。

候选 4 本地格式化后 ruff check --select F,I --fix 退出 1，未到 pytest，未提交、未同步、未占用 GPU。静态检查指出跨 tick 草稿变量及被 del 的闭包 lv。按保守口径计一轮。

### 候选 5/10，修改前

初始化跨 tick 的状态变量，分离独立策略测试和强制干预引擎的生命周期。继续候选 4 未运行的 CPU、索引算子和 Gate1 差分检查。

候选 5 本地 ruff 退出 0，pytest 退出 1，15 passed、1 failed。新 SWA 环绕测试发现第二段 ring 切片误选 head 轴。未提交、未启动 GPU。

### 候选 6/10，修改前

修正 SWA 第二段切片，检查相邻路径，继续原 Gate0 和 GPU 门禁。保留触发问题的环绕测试。

候选 6 提交 1762ccf807bdb1120709c4607e87ff0dca2817da。Gate0 本地 16 passed、ruff 和 diff 退出 0。A10 GPU0，$RUN/r6-ops，check_inkling2.py indexed 退出 0。两种 K × 6 种 T × 两种权重排布，24/24 组随机输入与 cuBLAS 单行 GEMV 逐位一致。T1 的 W13/W2 非预排布 127.93/47.24 μs、预排布 85.35/37.36 μs。微测为 16 专家重复读取，不代表 128 专家整模计时。独立 shape 探针对齐运算中也观察到补长会改变 QK 与 PV。

Gate1，$RUN/r6-ar，check_inkling2.py ar --reuse "$RUN/r1-ar" --diagnostic 退出 0。复用 Mini HF logits 时核对 model、GPU、config、R、layout、template、输入 ids。VarLoop 三组在该次运行内分别生成 HF 参考。HF 5.25.1 eager、单卡 SM80、贪心、7 组 × 32。每组在首步检查 eager 与图 logits 逐位相同，逐步核对图内 argmax。每个配置独立抽查原始量化值 1,990,656 个，全部一致。VarLoop 短题能正常输出思考标签和文字。下表为该提交的 A10 实测，不代表后续配置或 LCS 已通过。

| 模型 | R | teacher 和 free | 平均 MAE | 最大单步 MAE | 最大绝对误差 | allocated / reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| Mini | 3 | 224/224 | 0.004092 | 0.136696 | 0.642754 | 51.011 / 52.703 |
| VarLoop | 3 | 224/224 | 0 | 0 | 0 | 51.018 / 52.707 |
| VarLoop | 4 | 224/224 | 0 | 0 | 0 | 51.247 / 53.301 |
| VarLoop | 5 | 224/224 | 0 | 0 | 0 | 51.477 / 53.453 |

Mini 仅 1023 组有非零误差，实长原生对照亦观察到相同偏差，未将其宣称为逐位一致。分段图保留每行真实注意力长度，主机长度由上一周期已交付计数递推。当前部署路径用直接索引 GEMV。旧的补行和 grouped tensor-core 计算仅作差分诊断。

Gate2，$RUN/r6-cost，bench_inkling2_ops.py ar，监控正常，Mini 退出 1，未进入 VarLoop 或后续门禁。同卡 2K+128，旧 Mini [21.300, 21.337, 21.296] ms/步，历史 21.335。候选 6 [42.910, 42.881, 42.870]，大于 1.05×21.300=22.365，不能作为性能比较分母。估算每步主矩阵读取 9,856,585,728 B，仅按 [NVIDIA A100 SXM 80GB 规格](https://www.nvidia.com/en-us/data-center/a100/) 2039 GB/s 算理想时间 4.834 ms，未计激活、KV 和调度成本。

### 候选 7/10，修改前

分析分段图的真实代价并压缩专家、卷积和逐元素开销。按层重排索引 GEMV 权重，保持单份 BF16，精确有序归约。保留候选 6 和旧引擎的可复现对照。使用不含 Math500 的同单卡 2K 输入做算子诊断，变更后的部署路径重过全套 Gate1 和 Gate2。并入独立机理、固定策略、分层配对评测和分项统计脚本。校准及评测在前序门禁完成前禁跑。

候选 7 提交 a5fa98519ed9ba41f354d419b8425817aa72532b。Gate0 17 passed、ruff 和 diff 退出 0。$RUN/r7-tune，bench_inkling2_ops.py tune --cases mini3，退出 0。独立 2K+64 对照 42.618→33.751 ms，64 个 token 相同。带事件的分项测量为 MoE 13.882→8.670、SConv 5.910→2.270、残差和门控 9.970→9.943、实长 attention 6.099→6.107 ms。带事件数值仅用于定位开销。
$RUN/r7-ar，check_inkling2.py ar --reuse "$RUN/r6-ar"，退出 0，四组 896 位置结果同候选 6，最高预留 53.371 GiB。$RUN/r7-cost，bench_inkling2_ops.py ar --cases mini3，退出 1。旧 [21.242,21.205,21.216]，新 [33.795,33.823,33.793] ms，未达到 22.277 ms 门槛。

### 候选 8/10，修改前

SM80 CUDA 融合归一化、门控、路由排序、KV 展开及偏置，保持真实注意力长度。仅由本地 Git 提交的 .cu 编译，临时二进制留在本次运行的 TMPDIR。用非题库张量实测 ATen 的归约顺序，不能精确复现的算子保留原生实现。先做独立开销拆分及数值验证，再核验同卡性能门槛。

候选 8 提交 08a259382d2a9d99238320c84f8dc6602d6b6658。17 passed、ruff 退出 0，提交前去除 .cu 文件末尾的空白行，git diff --cached --check 通过。$RUN/r8-tune 首次因 NFS 临时目录中映射的 .so 延迟释放而退出 1，未改代码，TMPDIR 改用 A10 /dev/shm 私有目录。$RUN/r8-tune2 同一提交退出 0，2K+64 为 21.341 ms，64 token 相同。带事件分项 ms 为 residual 5.275、qkv 2.631、sconv 2.276、normalize 0.461、attention 2.940、projection 1.916、moe 7.505、message 0.515、head 0.604、commit 0.028。该诊断结果因数值未达标不得作为配对分母。
Gate1，$RUN/r8-ar 和 $RUN/r8-diag 均退出 1（check_inkling2.py ar --reuse "$RUN/r6-ar"，后者加 --diagnostic --cases mini3）。最大绝对误差 8.394，128 与 1023 自由生成不符。首个差异在物理层 13 的 MLP 输入，随后第 15 层 Q 输入及 slot 32 的 MLP 输入各一值不同。均为四个残差状态，8 组样本错误接受了 512 线程的四行归约，ATen 的线程形状对应 128。未进 Gate2。

### 候选 9/10，修改前

按 ATen 的连续 2304 维归约方式确定线程数与向量宽度，不再依次猜测。扩增独立随机和异常尺度输入自检，保持逐位门槛并校正 L2 clip 运算顺序。若不完全一致就保留原生算子。整体依次重测 HF、强基线与 LCS。
同时核查 LCS 的形状敏感项，输出归一化固定为单行归约，动态卷积保持与 AR 一致的滞后维度步长，原生 Q/K/V 回退逐行处理。

候选 9 提交 56a7a4b3dfb9a78ddc9d751b1e65ea27905716fa。Gate0 17 passed，ruff 与 diff 检查退出 0。A10 GPU0，$RUN/r9-ar，check_inkling2.py ar --reuse "$RUN/r6-ar"，退出 0。五种 2304 维归约形状、四种投影、消息混合、输出门控和路由均通过算子自检。Mini 224/224，平均 MAE 0.00409165、最大单步 0.13669543、最大绝对误差 0.64275360，VarLoop 三种深度各 224/224 且全词表误差为 0。teacher 与 free 一致。预留峰值依次 52.012、52.043、53.219、53.371 GiB。Mini 与 VarLoop 各抽查 1,990,656 值，无差异。VarLoop 三种深度共用同一份物理权重和解量化核查。

Gate2，$RUN/r9-cost，bench_inkling2_ops.py ar 退出 0。同卡 2K+128、每组三次，中位延迟 Mini 21.30544 ms，旧 Mini 21.180，历史 21.335，门槛 22.239。VarLoop R3/4/5 依次 21.28787、27.12714、32.97652 ms。估算 HBM 理想读取下界 4.83403、5.95034、7.06664 ms。使用完整验证版 AR 算子，DET0 不执行逐步断言。峰值预留 51.613 GiB。

Gate3，$RUN/r9-lcs，check_inkling2.py lcs 退出 0。四配置各 5 个前缀 × 自然和强制两种模式，共 528 个周期、1,280 个 decode 位置，逐周期全词表 logits、greedy、已发布 Global 和 SWA KV、SConv raw 状态逐位一致，单步 eager 与图相同。发布前向拒绝尾部、独立草稿和 early/snapshot 写 NaN。强制输入的部分接受周期依次 55/55/50/45，Archive 命中 35/30/20/15。独立无毒丸策略测试含 Single、TailOnly、Dense，R4/5 加测 Pivot2、Start2。预留显存最高 53.652 GiB。合成序列均跑到上限，EOS/PAD 裁剪路径另有 CPU 用例。

独立校准，$RUN/r9-calib，bench_inkling2_ops.py calibrate --cases var3,var4,var5 退出 0，最高预留 51.250 GiB。3 条非评测 prompt，每条 48 个 decode 位置，每个 R 先测跨 pass 一致率、专家重叠和唯一专家数。8+12+12 个配置均与 AR 输出相同。R3 TailOnly、dec_k=1，23.0424 ms/token。R4 Single、dec_k=0，29.7690。R5 TailOnly、dec_k=1，44.0149。R3 的 Sparse 和 Dense 等价，R4 的 Pivot2 和 Dense 等价，均保留实测项。

| R | 冻结策略 SHA256 |
|---|---|
| 3 | e65532639f7a8ad3f4f94c142b5a7df1b8f6b6469d46d42e76e39a1e4067ea6c |
| 4 | 27d667f5d9ecec7fc6df6171881f7a68f8fab1a2ce3ab58fd7923f9513e42ffe |
| 5 | 789fde92e85f6220429b9b259f81f5c8d3df944445e2fad1a346d438324b897e |

A10 08:47:18 UTC 确认策略哈希、test 干净和 GPU0 空闲，08:47:19 启动 $RUN/r9-math，bench_inkling2_math500.py math --cases var3,var4,var5 --policy "$RUN/r9-calib"。固定 20 题且不回看修改策略。

Gate4 正式计时，$RUN/r9-math 于 09:39:55 UTC 完成，退出 0，监控无外部进程。DET1 每 R 5/5 分层序列一致，R3/4/5 分别 1,898、1,372、1,392 个输出 token。DET0 每 R 20/20 题 ABBA 四次完全一致。按每种深度每题计一次，共 23,730 个输出 token。三个深度均仅 232 触及 1024 上限。每 R 吞吐按两次计时求均值后汇总，decode 加速比分别 0.88162、0.89002、0.89601，E2E 分别 0.88720、0.89562、0.90107。预留最高 51.316 GiB。无总体加速，保留结果，不使用正式题集重选策略。

独立 profiling，$RUN/r9-profile，profile_inkling2.py profile --cases var3,var4,var5 --policy "$RUN/r9-calib"，退出 0。各方法每深度测第 86 题前 16 个周期，预留峰值 51.244 GiB。AR 每深度 16 个输出、LCS 分别 37/45/46 个，全部与正式输出对应前缀一致。原始逐周期 CUDA 事件文件留在远端。summarize_inkling2.py 读取六个 r9 作业生成 $RUN/report，退出 0。六个作业的 Git HEAD 与测试提交一致，全部监控无异常、无外部进程，结束时 GPU0 显存均为 0 MiB。

交叉复核 240 次计时输出、15 份 DET1 序列、归档策略文件 SHA256、EOS 位置、正式交付计数和逐题汇总，退出 0。summary.json 与 pairs.csv 回传后 SHA256 与远端相同。另据原始周期记录区分含 EOS 的 token 命中率与实际额外交付率，见 [结果](RESULTS.md) 和 [接受统计](acceptance.csv)。实测部署使用分段图、逐行实长目标注意力和索引专家计算，未使用初始计划的整周期单图。最终候选在测试范围内通过正确性门槛，单卡未见总体加速。已用 9/10 轮，停止修改，剩余轮次未使用。最后的汇总提交仅含文档和测量结果。
