# Inkling2Loop 单卡复现

仅限文本、greedy、B=1。Mini 使用 R=3，VarLoop 每次固定一个 R。两模型均使用原 checkpoint 的聊天模板，`reasoning_effort=0.2`，`add_generation_prompt=True`。短题实测与传入 `"low"` 的 ID 序列完全一致。EOS 为 200006，PAD 为 199999，200010 是消息边界，不能据此提前截断。主权重、参考引擎和配置见 [来源清单](source-manifest.json)。每个作业的 `worker.json` 和各模型的 `model.json` 记录版本、环境、GPU、模板 SHA256 和缓存布局。

## 单卡入口

在已通过 X5 建立的 A10 会话运行。确认 `test` 干净且 HEAD 与 [逐轮记录](record.md) 中要复现的代码一致。运行前检查主机、空闲 GPU、显存、进程和空间。示例使用本次 GPU 0 的 UUID。每个脚本均会自行检查进入和退出时的设备状态，检测到外部进程时只终止自己的子进程。使用全新的输出目录，已有结果不会覆盖。下一阶段只在上一阶段成功后执行。

```bash
cd /homes/ruoxi07/repo/LCS
git status -sb
git rev-parse HEAD
nvidia-smi -i 0
free -h
df -h /homes/ruoxi07 /dev/shm

(
  set -eu
  BASE=/homes/ruoxi07/experiments
  REF="$BASE/inkling2-lcs-20261203/venv/bin/python"
  RUN=$(mktemp -d "$BASE/lcs/inkling2-repro.XXXXXXXX")
  export TMPDIR=$(mktemp -d /dev/shm/lcs-ruoxi07-inkling2.XXXXXXXX)
  export TRITON_CACHE_DIR="$RUN/triton-cache" CUDA_CACHE_PATH="$RUN/cuda-cache"
  export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  gpu=(--gpu 0 --uuid GPU-28724466-676c-013c-747a-ae88ed3f11ec)
  cases=(--cases var3,var4,var5)
  echo "$RUN"
  "$REF" -Bu benchmarks/check_inkling2.py ar "${gpu[@]}" --output "$RUN/ar"
  "$REF" -Bu benchmarks/bench_inkling2_ops.py ar "${gpu[@]}" --output "$RUN/cost"
  "$REF" -Bu benchmarks/check_inkling2.py lcs "${gpu[@]}" --output "$RUN/check"
  "$REF" -Bu benchmarks/bench_inkling2_ops.py calibrate "${gpu[@]}" "${cases[@]}" --output "$RUN/calib"
  "$REF" -Bu benchmarks/bench_inkling2_math500.py math "${gpu[@]}" "${cases[@]}" --policy "$RUN/calib" --output "$RUN/math"
  "$REF" -Bu benchmarks/profile_inkling2.py profile "${gpu[@]}" "${cases[@]}" --policy "$RUN/calib" --output "$RUN/profile"
  "$REF" -B benchmarks/summarize_inkling2.py --ar "$RUN/ar" --cost "$RUN/cost" --check "$RUN/check" --calib "$RUN/calib" --math "$RUN/math" --profile "$RUN/profile" --dest "$RUN/report"
)
```

原始作业根目录为 `/homes/ruoxi07/experiments/lcs/2026-12-24-inkling2-varloop-lcs`。本次使用 A100-SXM4-80GB SM80、驱动 570.195.03、NVCC 12.8、Python 3.11.18、Torch 2.8.0+cu128、Triton 3.4.0、Transformers 5.25.1。运行时需有可执行的本地临时目录供 NVCC 编译 `inkling2_fused.cu`，NFS 上卸载映射中的共享库可能导致临时目录清理失败。这里的 `--reuse` 只用于复用同环境、同模型和同输入的 HF 参考输出，完整重跑无需这个选项。

## 数值与缓存边界

* 在 CPU 完成 BF16 权重转换。引擎接管 GPU 侧同一份专家权重，释放 HF 包装后逐层重排。每个专家的输出通道分块为 64，K 维使用 16 路有序归约。每个有效 token 仅发起其 top-8 的索引 GEMV，无 64 行 token 填充。不同 token 命中同一专家时仍可能重复读权重。
* AR 和验证道按单行矩阵运算顺序求值，保留逐行注意力的真实长度。CUDA Graph 在目标注意力两侧分段，段间使用已知前缀长度。S 槽使用独立 Triton 注意力。DET 只影响运行时检查，正式计时与严格检查共用权重和计算路径。
* 每个周期有 R 个验证槽和最多一个草稿槽。只有已经生成的连续前缀可以发布。逻辑 slot 0..23 对应首次物理层，后续 pass 的 core 放在 24 以后，coda 固定在 18..23，实际访问顺序由 `Layout.visits` 决定。SWA 按绝对位置模 1024，Global 用实长，容量 4096，启动时检查 prompt、预算和推测余量。
* 在同一 Tick 合批时，S 重新跑 prelude，仅用 pass 1 卷积历史和 S 自身的后续输入。MessageGates 仅接收 V 行，`dec_k` 只决定 core 的前几层从 pass 1 读 KV。AttnRes 块和跨 pass 消息为本次前向的局部状态。拒绝前只保留临时尾部，发布时拷贝接受的 verifier 输入 KV 和四路卷积的最后三项，校正 token 留作下一轮未物化输入。
* 每个早读出都经过 6 层完整 coda 和 head。早读出、快照、S 和目标尾部互不共址。Dense 每个非末 Tick 在 V 做早读出，Sparse 使用 1 与 R−1，Single 只用 1。TailOnly 在 T1 只读最后一个有效 V，跳过同一周期中缺失的早期 coda 键，卷积从已提交前缀开始。R4/5 的 Pivot2 增加 T2 重判，Start2 从 T2 开始起草。S 从首个读出的下一 Tick 开始，包含末 Tick。Archive 只能接回与已验证祖先和校正 token 一致的草稿 token 链。
* 校准只用 `inkling2_calibration.py` 中三个独立输入，按每个深度的总 decode 时间除以实际交付量选策略。机理探针的唯一专家数为真实 AR 连续 T 行的滑窗统计，不能直接等同于含错误分支的 LCS 硬件读带宽。正式评测不参与选策略。报告将计时和带事件的分项测量分开。
