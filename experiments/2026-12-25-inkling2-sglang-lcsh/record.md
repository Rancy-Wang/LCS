# Inkling-2-Mini 的原生 SGLang 与 LCSH 实验

2026-12-25，新任务合计预算 0/10。仅 git@github.com:Rancy-Wang/LCS.git 的 test，git pull --ff-only origin test 后 7ead87aa09689748ba2d5711ff7ba287efd4184d，工作区干净。旧实验不动。既有两套 sglang 仓库不参与。

## 1. 目的
在同一张 A100 复核上游 SGLang 是否能原生运行 Mini R3；实现全流程的 FastDFlash2 和 FastLCSH，与相同全深度 BF16 目标的 FastEngine 和 FastLCS 对比，不把历史组件定价当作速度。

## 2. 步骤
经 X5 核实机器与 NFS。上游在独立目录按实际 HEAD 建隔离环境，不修改上游源码。核实自动、FA4 和允许的其他后端及量化，能启动则测 2K+128 和 5 题，否则保存完整报错和代码位置。独立测量 drafter、宽验证与 LCS 早期 readout 代价，端到端校准。使用 5、23、41 号访问前的 partial 和最终 norm 48，增量维护五层 RoPE KV。固定 8 槽并行 DFlash2，GQA、SWA-2048、两抽头动态卷积、真实词表 top16、条件修正后 softcap。扩展验证行，使用整图、共享专家和在线注意力。LCSH 从归属有效且与最终纠正 token 相符的 LCS 分支保留 head，重新交给 DFlash2 补 tail；评估不同 root pass、宽度、早期 Coda 和按需开关。只冻结非评测样本上的有效策略。

## 3. 范围
lcs/engines/inkling2_{fast,online,lcs,prefill,df*,hybrid*} 的 Python/CUDA 代码和必要的宽度、状态接口；benchmarks/ 下 Inkling 上游对照、性能探针、计时和汇总，tests/test_inkling2*。本目录只放 record.md、RESULTS.md、summary.json、pairs.csv。大文件留在 $RUN。

## 4. 成功标准
不设 HF logits 零误差约束。四个引擎的 DET=1/0 都与优化 AR 贪心序列和 EOS 完全相同，拒绝不得写入任何已提交目标状态或 DFlash2 上下文，保留强制干预、Archive、SWA 环绕及 NaN 毒丸。报告吞吐和延迟、cycle、gamma、头尾贡献、峰值以及逐题数据，相对 AR 和纯 DFlash2 正负收益均保留。上游支持受限时明确标 N/A。

## 5. 风险
上游要求 CUDA FA4，SM80 可能直接拒绝；驱动 570 需独立 CUDA 13 兼容库。不可把加载失败当作后端速度。wave4 有非小分差，wave5/6 主要是组件仿真，附加早期 Coda 可能抵消头收益。重点检查 Q>5 行掩码、四路卷积、tap 的逻辑层、S 槽门控、被拒上下文及 graph 回放指针。GPU 不得双份大权重，按独立进程清理并监测。

## 6. 验证和现场
13:49 UTC A10/A11 均 8 张卡有负载，A13 空闲卡有 9–11 MiB 基础占用；13:50 复核优先级更高的 A12 空出 0–4、7，选择原实验同卡 7，A100-SXM4-80GB SM80，GPU-dd758a5b-7f25-6e0d-84cf-1f58b217f9cf，驱动 570.195.03，1.9 TiB 可用主存，NFS 1.1 TiB 可用。X5 跳转，A12 终端 96172。$RUN=/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh，TMPDIR=/dev/shm/inklh-ruoxi07.ubQ9V6au。原有 $REF=/homes/ruoxi07/experiments/inkling2-lcs-20261203/venv/bin/python。新上游 git clone --depth 1 https://github.com/sgl-project/sglang.git $RUN/sglang-upstream，退出 0，de1b14f361557916285f0a147c5b05032f0b6b0a。独立 $RUN/venv。模型 /homes/ruoxi07/models/Inkling-2-Mini 和 Inkling-2-Mini-DFlash2。
本地 ruff、pytest -q tests、git diff --check 后 git push origin HEAD:refs/heads/test，A12 在 /homes/ruoxi07/repo/LCS 核实后 git pull --ff-only origin test。各作业启用 gpu_guard 和空卡检查。2K 测稳态，5 题固定 86/35/128/155/24，官方模板数值 0.2，贪心，EOS 200006，cap 1024，B=1，预热、对称交替至少两次，decode 排除首 token，E2E 含模板和解码。题 86 另做无事件与 CUDA 事件对照。

### 候选 1/10，修改前
实现独立上游准入、原生 Engine 启动及单请求计时入口，跟踪子进程，先测实际配置能否工作，错误按原文留档。

候选 1 的本地检查和推送、A12 fast-forward 均退出 0，22 tests，535117bf9395d74177d0494f34d670253b6d38d8。uv pip install -r "$U/python/pyproject.toml" 与 SGLANG_BUILD_RUST_EXTS=none 的 editable --no-deps 装入独立 venv，退出 0，完整 freeze 在 $RUN/sg-freeze.txt。仅上游进程使用独立 compat 580.126.20 与 CUDA 13.4 库。$V/bin/python -Bu benchmarks/bench_inkling2_upstream.py --upstream "$U" --gpu 7 --uuid "$UUID" --output "$RUN/r1-sg-auto" 默认配置退出 247（子进程 -9），worker.log 在模型权重加载完成后 swizzle_nvfp4_scales 遇 SM80 ValueError，GPU 退回 0 MiB。显式后端复核沿用同一份代码。

### 候选 2/10，修改前

扩展 8 验证行和第 9 个草稿行、分块 GQA、增量 context、固定 8 槽的五层 DFlash2、融合条件 selector，接入整图验证和真实归属的 LCS 头，增加独立非评测探针及拒绝测试。先测完整路径和组件，按证据优化。

候选 1 显式后端补录。同参数加 --backend fa4，r1-sg-fa4，退出 247。首次两个环境出现开发头缺失，独立 apt-get download libpython3.12-dev 后 dpkg-deb -x 到 $RUN/headers，CPATH 仅给隔离进程，再测 --backend triton --eager，r1-sg-triton 退出 247，无编译报错，三次同一 ValueError，gpu_guard 均无外来进程，GPU 归零。Inkling 模型 CUDA 前向另有 FA4 要求。

候选 2 本地格式化通过，ruff check --select F,I --fix 退出 1，事件回调闭包里引用随后被 del 的引擎触发 F821。本轮未提交，未执行 GPU，代码保留至下一候选。

### 候选 3/10，修改前

显式释放事件回调所用对象，重跑静态检查和测试。上卡先测非评测的 5/8 行宽、P1/P2 草稿、稀疏和尾槽早读，建立优化前的组件基准。

候选 3 本地 ruff、pytest（24 passed）、diff、push、远端 fast-forward 均退出 0。提交 182857d961b4187e0cf13b7afcb67f766495b878。以下 $B 指 `$REF -Bu benchmarks/bench_inkling2_hybrid.py STAGE --cases mini3 --gpu 7 --uuid "$UUID" --output "$RUN/JOB"`。$B probe 的 r3-probe 与 r3-probe-b 在 CPU 加载过程中 GPU 7 先后出现外部 PID 3948354、3957176，gpu_guard 均主动只停本作业（worker -15，launcher 1）。复核 A10/A11 均全卡繁忙、A13 0 卡亦有计算常驻，A12 7 外部进程均已退出，在同一空卡重试 r3-probe-c，结果后补。

### 候选 4/10，修改前

先加入针对新路径的毒丸、上下文独立重算、三段回滚与强制归档验证。结合候选 3 探针的时间和接受率证据优化，补非评测校准与冻结、正式四路计时和插桩入口。所有性能测量均由整图真实 replay 得出。

候选 3 补录，r3-probe-c 退出 0，gpu_guard external=[]，monitor_error=null，峰值 51.53 GiB reserved。独立 PROMPTS[2] 的 96 decode token 在 6 个策略全匹配 AR。DF8 / late8 / DF5 / late_tail5 / tail8 / sparse8 无插桩分别 27.76 / 33.56 / 23.92 / 28.18 / 35.78 / 39.53 ms/cycle；gamma 5.65 / 5.05 / 4.17 / 3.69 / 5.33 / 5.33。DF8 事件版 MoE 15.46 ms，残差 5.19，DF 1.55（其中 unembed 0.59、selector 0.12）；late8 另有 3.91 early、1.74 draft_pre。任务退出后同卡被其他作业使用。

候选 4 采用两种低成本 LCS 分支。用 DFlash2 条件分布给出的高概率备选纠正锚点，或下一个未验证的槽位做锚点，沿真实前缀合批运行额外一行 Prelude、Core1 和终端 Coda。共享矩阵运算，私有 KV 和卷积历史，只有位置及锚点二者都被最终全深度确认才进入下一轮。独立对照保留 P1、P2、Archive 和完整草拟器。

候选 4 本地 ruff、pytest 25 项、diff、push 和远端 fast-forward 退出 0，2cabd6f3226168da62c98be40226da8e0a761803。A12 以 CUDA_VISIBLE_DEVICES 置空、triton.compile(ASTSource, target=GPUTarget("cuda",80,32)) 离线编译带备选路径的 _walk、_conv 和 nvcc kernels()，退出 0，见 offline-4.log。14:13 UTC A10/A11/A12 全部繁忙，A13 0 号有常驻计算进程，保持准入，不在忙卡试验。

### 候选 5/10，修改前

加入纯 CPU 汇总脚本，核查原始序列、停止位置、题号、GPU UUID、轮次、交替顺序和累计时间，输出小型 summary.json 与 pairs.csv。推理与验收代码沿用 2cabd6f，等待空卡时进行结果校验器的合成数据单测。

候选 5 本地 ruff、pytest 26 项、diff 和 Git 同步退出 0，提交 c2f312d60c97f35dd49abeb3a7a0c84af1383123。上游独立环境 CUDA_VISIBLE_DEVICES 置空检查 `getattr(transformers, "Inkling2LoopForConditionalGeneration", None)` 返回 None。14:40 UTC 四机各 8 卡均仍有计算进程。待空卡后按原候选执行 $B all。

14:51:31 UTC 按 A10 > A11 > A12 > A13 复核，A10 空出 8 卡，选择 GPU 7，NVIDIA A100-SXM4-80GB SM80，GPU-e6c98e24-0316-204b-2aa5-a657d5b7a113，进程为空，利用率和显存均为 0，驱动 570.195.03，nvcc 12.8.93。主机可用 1.9 TiB，swap 已用 8 GiB，NFS 余 1.1 TiB，独立 TMPDIR=/dev/shm/inklh-ruoxi07.wIUwkR4Q。X5 跳转复用 A10 session 14059，共享的 /homes/ruoxi07/repo/LCS 已为 c2f312d，test 干净。启动 $B all，JOB=r5-a10-all。A12 的单例探针不参与配对。

候选 4/5 共同的 GPU 验证失败。r5-a10-all 在首个 sibling 测试触发 CUDA illegal memory access（退出 1）。对比 182857d 确定修改 Job 大小时误将中间激活分配宽度从 1152 改为了 1052。r5-a10-debug 的 CUDA_LAUNCH_BLOCKING=1 $B check 在加载期间发现上述错误后，仅向本次 pid.json 所标明且命令行一致的 worker 836629 发 TERM，worker -15，父进程 1，显存回到 0；未使用任何输出。

### 候选 6/10，修改前

按 down_w 的 K 维分配激活，以形状和 C++ static_assert 固定 ABI；增加九行全部同路由且逐行值不同的 GPU 差分，先核对对应的单行 Tensor Core 输出，再执行全验收。

候选 6 本地 ruff 及 26 tests 退出 0，首次 git diff --check 因报告末尾空行退出 2，仅清除文档空行后复查退出 0。提交 dfc8d36244c4a20b4abfe3457c7e457b0c73e9e5，push 和 A10 fast-forward 成功。14:56:34–15:05:13 UTC，$B all，JOB=r6-a10-all，launcher 和 worker 退出 0，gpu_guard external=[]，monitor_error=null，结束显存 0 MiB。相同专家强制 2–9 行与单行一致。先通过 sibling、df、sparse 的交叉验证、强制拒绝和零污染测试，再通过纯 LCS rollback。子集外 3 题、每题最多 97 token，22 个真实整图候选按总 decode ms/总交付 token 选最小值，DF8 与 sibling8 冻结。policy.json SHA256 3403e4effb173d50ef53b66ba29c544767dc32c856b3054fbd7e4a9cd2db4d33。固定 5 题共 20 次 DET=1、40 次 DET=0，一致。2K+128 三次；Q86 各最多 24 周期无事件及逐算子事件，另两遍同前缀配对消融。实际四引擎联合峰值读 joint-peak.json（profiling 时分路径重置峰值计数器，单独的 peak.json 只代表末段）。

同卡复核上游，A10 GPU 7 启动前显存与进程归零。以候选 1 命令默认后端、补齐头文件环境，目录 r1-sg-a10-auto，退出 247，worker -9，明确在 Inkling2MoE 的 NVFP4 swizzle 处失败，GPU 恢复 0 MiB。最终 `CUDA_VISIBLE_DEVICES="" "$REF" -B benchmarks/summarize_inkling2_hybrid.py "$RUN/r6-a10-all"` 退出 0。通过两个已确认存活的 ControlMaster 仅取回 report/summary.json、report/pairs.csv，本地和远端 SHA256 分别相符，3cc236b349a07b2a93a2e65271809afe01ca123dfcf70ebf7e86b1addf2c5622、9313e24bb7fc4cb4c532b5b42f1ce6b6a6894cb8d79087fc65429c99a9ae5ed8。纯 DF 和 LCSH 分别 158.96、146.99 decode tok/s，AR 72.49、纯 LCS 73.83；五题均为纯 DF 最快。完成 6/10 轮，剩余 4 轮未用。仅提交汇总文档与表格，不再调参。

## 复核入口

A10 GPU 7 的 DFlash2 checkpoint 配置和主权重 SHA256 为 d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa、217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee。与上文相同的 $RUN、$REF、$UUID，$U=$RUN/sglang-upstream，$V=$RUN/venv。重放用独立输出目录，避免覆盖原始文件。以下为实际命令形式，选择空卡后由 gpu_guard 做二次检查。

```bash
cd /homes/ruoxi07/repo/LCS
export TMPDIR=$(mktemp -d /dev/shm/inklh-ruoxi07.XXXXXXXX)
export TRITON_CACHE_DIR=$RUN/triton CUDA_CACHE_PATH=$RUN/cuda XDG_CACHE_HOME=$RUN/cache
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
"$REF" -Bu benchmarks/bench_inkling2_hybrid.py all --cases mini3 --gpu 7 --uuid "$UUID" --output "$RUN/r6-a10-all"
CUDA_VISIBLE_DEVICES="" "$REF" -B benchmarks/summarize_inkling2_hybrid.py "$RUN/r6-a10-all"
CU13=$V/lib/python3.12/site-packages/nvidia/cu13
env CPATH="$RUN/headers/usr/include/python3.12:$RUN/headers/usr/include" \
    LD_LIBRARY_PATH="$RUN/compat:$CU13/lib:${LD_LIBRARY_PATH:-}" \
    PATH="$V/bin:$CU13/bin:$PATH" CUDA_HOME="$CU13" TORCH_CUDA_ARCH_LIST=8.0 \
    SGLANG_CACHE_DIR="$RUN/sg-cache" "$V/bin/python" -Bu benchmarks/bench_inkling2_upstream.py \
    --upstream "$U" --gpu 7 --uuid "$UUID" --output "$RUN/r1-sg-a10-auto"
```

两次汇总分别在同卡 SGLang 复核期间及退出后进行，最终表使用退出后的版本。另在本地从 20 行 pairs.csv 独立重算加权吞吐、核对每题 4 个 prompt 和 token 哈希、EOS 与周期数，退出 0。15:09 UTC 再查 GPU 7 无计算 PID，0 MiB。独立上游工作区干净，原有两套 sglang 仓库未参与。
