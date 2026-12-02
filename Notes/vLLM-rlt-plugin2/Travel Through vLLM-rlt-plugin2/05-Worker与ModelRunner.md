# 05 Worker 与 ModelRunner

## Worker 和 Runner

`LoopWorker` 继承 vLLM GPU Worker，只覆写 `_make_model_runner()`，检查 DP/PP、保留 graph mode 并创建 `LoopModelRunner`。设备初始化、模型加载和 worker 生命周期继续由 vLLM 管理。

`LoopModelRunner` 继承 `GPUModelRunner`。一张 scheduler output 是一个逻辑 loop dispatch；dispatch 可按深度、terminal variant 或 speculative path 拆成多个物理 MRv2 forward。

## execute_model 主流程

```text
清理 finished / preempted / discarded state
  -> 读取 LoopSchedulerOutput.op 和 spans
  -> 判断 mixed-depth / mixed-prefill / speculative 形状
  -> _build_execution_groups()
  -> 每组创建 LoopExecution 并设入 ContextVar
  -> _submit_forward() -> super().execute_model()
  -> 需要时单独采样、存 draft 或验证 block
  -> 组合 LoopModelRunnerOutput 或暂存 AsyncOutput
```

普通 SchedulerOutput 和 dummy run 走上游路径。RLT output 要求模型标记 `rlt_loop_ops`。`_build_execution_groups()` 默认按 CORE depth、terminal、draft 类型分组；模型 capability 与输入布局允许时用 compact/merged core。多组执行只有第一组携带 request/block delta，避免重复更新 MRv2 slots。

## LoopExecution 和输入 row

`ContextVar loop_execution` 将当前 op、spans、model state store、depth 和 graph/position options 传给 adapter 与 model state，不改变上游各层签名。

`LoopInputBuilder` 的 `InputRowKey` 为 `(request_id, request_slot, absolute_start, token_count, prefill)`。它复用 MRv2 最近准备的输入与 attention buffers，再按 span 重排物理行。同一 request 多 span 或 mixed depth 时，request 级 computed position 不足以描述每行，因此 explicit position 使用绝对 token 起点。Graph 固定行数需要 padding 时，不改变真实 span 的位置。

`PreparedBatch` 持有借用的 input batch、descriptor、attention metadata 和可选 packed state，但不拥有 MRv2 backing allocation；MRv2 下次 prepare 会复用地址。因此 request/block delta、采样或布局改变时要清 prepared batch。

## UVA buffer 和 event

Runner 将 slot index、absolute position 写进 UVA pool，GPU stream 异步读取。CPU 写完不代表 GPU 已读完；过早重用会覆盖仍在被读取的数据。

`_submit_forward()` 为物理 forward 轮转 CUDA event，并在 main stream 记录完成边界。event queue 达容量后，取最旧 event synchronize，再复用 host buffer slot。条件允许 early release 时，`LoopExecution.release_uva_inputs` 保存回调；`LoopInklingModelState.prepare_inputs()` 在 reader 已排入 stream 后触发，使 host 输入槽无需等整个模型 forward 完成。

需区分 CPU 写 UVA、stream reader 已排队、event 完成可复用。early release 仅在配置和 op 满足条件时启用；否则按 forward event 保守管理。

## 采样与 CUDA Graph

`_submit_forward()` 调上游 `GPUModelRunner.execute_model()`，结果可以是同步输出、异步 wrapper 或 None。CODA、Ouro terminal CORE 和 block verification 在正确边界单独采样；`_pending_loop_output` 暂存结果，`sample_tokens()` 交还上游。`postprocess_sampled()` 屏蔽仅用于 draft 的行，verified prefix 才能计入接受数。

`LoopCudaGraphManager` 管理 RLT graph bucket 和 warmup。Runner 先完成上游必需 capture，再进行 RLT warmup。Inkling model state 可提供 packed graph buffers；PIECEWISE 固定部分 SConv metadata，同时使用 live attention metadata。layout 不兼容则回退 grouped/普通 forward。graph 改变物理执行形态，不改变逻辑 span 完成和 token commit 条件。

## 源码入口

`worker/gpu_worker.py`、`worker/model_runner.py:233` / `394` / `420` / `476` / `530`、`worker/loop_execution.py`、`worker/input_batch.py`、`worker/cuda_graph.py`、`models/inkling2/model_state.py:80`。