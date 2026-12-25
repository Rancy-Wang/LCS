# 单卡 Inkling-2-Mini 全深度推理

`$RUN=/homes/ruoxi07/experiments/lcs/2026-12-25-inkling2-sglang-lcsh`。原始运行记录、环境、上游克隆和大日志均保留在此目录。

## 上游 SGLang 准入

在 2026-12-25 独立浅克隆的 [sgl-project/sglang 固定版本](https://github.com/sgl-project/sglang/tree/de1b14f361557916285f0a147c5b05032f0b6b0a) 测试。未修改上游或既有的 sglang 工作区。版本标识来自浅克隆，复现以完整 SHA 为准。

- 版本为 `0.0.0.dev1+gde1b14f36`，Python 3.12.3、torch 2.15.0+cu134、Triton 3.9.0、transformers 5.19.0、sglang-kernel 0.4.12、FlashInfer 0.7.8、CUDA runtime 13.4.49，独立进程加载 CUDA 580.126.20 兼容库，系统驱动 570.195.03 未改动。依赖快照在 `$RUN/sg-freeze.txt`。
- 识别到 `Inkling2LoopForConditionalGeneration`。单卡 tp=1，max_running_requests=1，context_length=4096，mem_fraction_static=0.82。指定 dtype=bfloat16 仍按原始 [Inkling2 精度配置](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/layers/quantization/inkling2.py#L80-L113) 读取 NVFP4/MXFP8 专家和 BF16/FP32 张量。无全模型 BF16 回退生效。该检查点没有 auto_map，隔离环境 transformers 5.19.0 未导出 Inkling2LoopForConditionalGeneration。
- `r1-sg-auto`、`r1-sg-fa4`、`r1-sg-triton`（显式 triton 且 disable_cuda_graph）三次都在模型加载后的 [专家精度转换](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/models/inkling_common/inkling2_moe.py#L591-L635) 失败。SM80 不满足原生计算要求，也不进入 [SM90/SM120 的 Marlin 分支](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/models/inkling_common/inkling2_moe.py#L306-L326)。前两次有开发头文件警告，第三次在独立目录解包 libpython3.12-dev 并设 CPATH 后消失，模型失败位置未变。
- 独立源码检查表明 [默认后端选择](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/arg_groups/model_overrides/inkling.py#L149-L170) 在 SM80 选 Triton，[CUDA 前向](https://github.com/sgl-project/sglang/blob/de1b14f361557916285f0a147c5b05032f0b6b0a/python/sglang/srt/models/inkling_common/inkling2_attn.py#L700-L703) 仍要求 FA4。这是第二个兼容性问题，实际异常先发生在权重加载。三次均未到达图捕获或产生 token，2K 和五题的 SGLang 吞吐、相对加速均为 N/A。

完整异常如下，原始日志见 `$RUN/r1-sg-{auto,fa4,triton}/worker.log`。

```text
[2026-12-25 14:00:24 PID3938073] Scheduler hit an exception: Traceback (most recent call last):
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

[2026-12-25 14:00:24] Received sigquit from a child process. It usually means the child failed.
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
