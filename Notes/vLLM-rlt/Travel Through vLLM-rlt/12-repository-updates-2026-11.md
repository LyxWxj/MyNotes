#### 本次更新的范围

本章记录旧基准 `ce200f0d2085fb041c66691245e29aef2a9ed714` 到当前 `4821d47cec92aa1d7d2ec4be5f589d19b2794ae3` 之间的运行时变化。代码变更集中在 Inkling 2 Mini 适配、异步 speculative 的设备侧状态、packed/pipeline graph、wavefront 调度和 KV 元数据；模型底层 operator 只作为 runtime 的能力边界出现，不在这里展开算子实现。

### Inkling 2 Mini 的模型边界

```text
config.json
  -> model_type = inkling2_loop
  -> ModelConfig / Inkling2Config
  -> fixed checkpoint 或 VarLoop checkpoint
  -> Inkling2ForCausalLM
       -> PRELUDE：prompt/token -> hidden
       -> RECURRENT：按 pass/depth 更新 hidden、循环 KV 和卷积历史
       -> CODA：按 ordered target/draft 状态产生输出
```

`vllm_rlt/models/config.py` 现在把 `inkling2_loop` 接到 `Inkling2Config` 和 `Inkling2ForCausalLM`。配置从 `text_config.loop_config` 读取循环参数，校验 hidden/head/intermediate 等维度，并区分固定深度和 VarLoop。固定版本的默认深度为三次 pass；VarLoop 可以通过 `max_loops` 选择 worker 启动深度，显式深度会写回模型配置。

Inkling 的 runtime 能力声明改变了初始化路径：它支持 async scheduling、packed prefill、mixed prefill、wavefront prefill、packed recurrent graph、packed prefill graph 和 ordered pipeline coda；使用 interleaved KV，并为每个 pass 保存独立的 KV/卷积历史。它不使用 device-owned KV metadata，因此 async path 仍由 host 规划 packed ranges，再通过 input stream 上传。模型要求 CUDA、BF16 KV、SM10x 和可用的 vLLM Inkling operators；`StageEngine` 会强制 Triton attention，禁止 preemption，并限制为 `prefill_decode` stage。

### StageEngine 的新准入关系

```text
StageEngine.__init__()
  -> 检查 auxiliary cache / interleaved KV / BF16 / stage role
  -> 解析 packed_prefill、wavefront、async scheduling
  -> pipeline + ordered coda
       -> device_boundary_pipeline
       -> async + interleaved KV
  -> mode = mixed
       -> 只允许 native Inkling async pipeline
       -> 强制 packed prefill
  -> 创建 ModelRunner、PackedGraphs、Pipeline graphs 和可选 AsyncSpeculativeRunner
```

`mode="mixed"` 现在有两种含义。普通 mixed 仍然把兼容的 prompt/recurrent work 合批；当 speculative config 也存在时，只有同时满足 ordered pipeline、interleaved KV、fixed loop、async scheduling、`draft_loops=1`、`prefill_decode` stage、packed prefill 和无 preemption 等条件，才允许把 speculative rows 与 prompt rows 放入同一轮。否则初始化直接拒绝，避免 Scheduler 选择出 ModelRunner 无法表达的 batch。

`pipeline_graph` 有 `off`、`transition`、`full` 三种模式，只能用于 async pipeline CUDA Graph。`transition` 只捕获 pipeline state update；`full` 还捕获 dense decode round。graph 受 batch size、page capacity、请求布局和 mixed/sparse 形状限制，超出范围时保留 eager/stage graph 回退。

### 异步 Pipeline speculative

```text
StageEngine._step_async_speculative()
  -> retire 已完成 round
  -> 最多保留两个 pending round
  -> _schedule()
       -> SPECULATIVE
       -> 或 mixed(prompt rows + speculative rows)
  -> submit / submit_mixed_speculative()
  -> device state 推进 draft/target pipeline
  -> copy stream 读回 compact wire
  -> _collect_speculative()
  -> update_from_output() 提交 token、frontier 和 stop decision
```

`AsyncSpeculativeRunner` 的两个 `SpeculativeRoundBuffer` 现在还保存 page-table 的 version、shape、dirty 状态和 plan key。输入 stream 负责上传变化的 table/plan；当 allocation identity 和 shape 没变时，后续 round 可以复用设备页表。compute stream 等待 `inputs_ready`，copy stream 负责 result readback。支持 UVA 时可重叠 staging 与 compute，不支持时使用异步 copy，最终仍通过 `compute_done`/`copy_done` 维护生命周期。

pipeline state 保存在设备数组中，包含 token、position、depth、hidden、candidate 和 active。`pipeline_transition()` 负责一次 target decision：推进 draft depth，判断 emitted/accepted/rejected，保留有效后继，拒绝或耗尽时从 target token 重启，并写出紧凑的结果 wire。CPU 不需要每一轮重新把 token 和位置提交给模型，只按提交顺序 collect ticket，并把 stop decision 交回 Scheduler。

`PipelineTransitionGraphs` 捕获状态更新；`PipelineRoundGraph` 捕获 prelude、recurrent、coda 和状态更新组成的 dense round。async Inkling speculative 与 prompt prefill 共用 core stream，因为模型的 expert scratch 需要统一排序；prompt 和 speculative 的 ticket、readback、update 仍然分开。

### Packed Graph、Pipeline Graph 和启动 warmup

`vllm_rlt/worker/packed_graph.py` 引入了按吞吐网格生成的 packed graph bucket。`PackedGraphs` 分别管理 packed prelude、core 和 KV-only coda，graph key 包括 operation、bucket size、variant 和 compute gate。capture 时保留 attention 的 live KV 区域；如果 shape、KV prefix 或 graph pool 不满足条件，调用方回退到 eager。

`ModelRunner` 现在按配置创建 `packed_graphs` 和 `mixed_graphs`。mixed speculative 启动时会扩大 speculative core 的 graph capacity；`inkling_graph_warmup.py` 在 worker ready 前用临时 KV pages 预热 FA4 变体并 capture prelude/core/coda、packed/mixed graph，完成后释放临时 pages，并在 ready 消息中报告 warmup 状态。`AsyncSpeculativeRunner` 随后初始化时按 `pipeline_graph` 配置 capture transition graph；`full` 模式还会 capture dense pipeline round graph。这些 capture 也发生在 worker ready 之前，但不属于 `graph_warmup` 返回的 ModelRunner graph 统计。

这也解释了为什么 `StageClient` 的 worker ready timeout 单独延长到默认 600 秒：ready 表示 graph warmup、KV planning 和模型初始化已完成，而不是子进程刚刚创建。

### 自适应 Wavefront Prefill

`SchedulerConfig` 新增 `adaptive_wavefront_prefill`，它要求 wavefront chunked prefill。请求第一次进入 wavefront 时，调度器根据未缓存 token 数、prompt owner 数、当前 resident rows、空闲 KV pages、`storage_depths` 和 block size 选择 `prefill_chunk_size`，并固定到该请求。随后：

```text
_take_wavefront_phase()
  -> _wavefront_limits()
       -> 预留 queued decode 的下一页增长
       -> 预留 speculative rows
  -> 每个 ready depth 先取一个请求的 chunk
  -> 有剩余预算时填充同一 depth 的相邻 staged chunk
  -> 更新 prelude/recurrent frontier
```

`_wavefront_limits()` 把 decode growth、prompt rows 和 speculative rows 放进同一预算。decode 压力升高时，prefill 会让出页面；这样不会因为一次扩大 chunk 而耗尽下一轮 decode 所需的 KV page。`_take_wavefront_phase()` 仍然保持 depth 的 round-robin 顺序，并在容量不足时跳过不能安全接纳的 chunk。

mixed scheduler 还增加了对 Inkling native pipeline 的 prompt/speculative 组合：prompt 子批按 `loop_count=batch.loop_count` 提交，speculative 子批从 `loop_count=0` 开始。`StageEngine` 对 prompt 调用 `_update(prompt, None)` 推进 prefill，对 speculative 调用 `update_after_submission()` 创建 output placeholder，之后由 round ticket 的 collect 完成真正 token 交付。

### KVCacheManager 与 metadata 的变化

Inkling 的 KV 不再只有普通的 depth plane。`KVCacheManager` 增加 auxiliary cache width 和 interleaved KV 规划，`bytes_per_block` 会把卷积历史等辅助状态纳入容量估算。external/fused KV 写入完成后，`record_external_kv()` 记录对应 coverage；packed path 使用 `PackedKVRange` 表达多个 query range，prepared write 会检查这些范围是否覆盖正确。

`MetadataBuilder` 现在可以构造 `MixedRecurrentKVMetadata`、`DeviceKVMetadata` 和 packed range。前者描述 prompt recurrent 与 decode recurrent 共存的布局，后者保留设备侧地址或 host 规划的 page table；它们都不接管 allocation ownership。`KVCacheManager` 继续负责 block table、written prefix、prefix cache、transfer lease 和 snapshot/restore。

### 代码、文档和验证入口

|区域|本次更新入口|
|---|---|
|Inkling 模型边界|`vllm_rlt/models/inkling2mini.py`、`vllm_rlt/models/config.py`、`docs/launching.md`|
|异步 speculative|`vllm_rlt/worker/async_speculative.py`、`vllm_rlt/worker/pipeline_graph.py`、`docs/async-speculative.md`|
|packed/mixed graph|`vllm_rlt/worker/packed_graph.py`、`vllm_rlt/worker/inkling_graph_warmup.py`、`vllm_rlt/worker/model_runner.py`|
|wavefront 调度|`vllm_rlt/core/scheduler.py`、`vllm_rlt/core/scheduling_policy.py`、`docs/split-prefill-wavefront.md`|
|KV 与容量|`vllm_rlt/core/kv_cache_manager.py`、`vllm_rlt/core/memory.py`、`vllm_rlt/worker/metadata.py`|
|专项测试|`tests/test_async_pipeline.py`、`tests/test_async_speculative.py`、`tests/test_cuda_graph.py`、`tests/test_prepared_kv.py`、`tests/test_split_prefill.py`|

本次核对是基于代码、提交记录、文档和测试入口的静态更新，没有在本地重新运行 GPU graph、Inkling checkpoint 或性能 benchmark；因此这里记录的是当前实现的行为和准入关系，不把代码存在等同于所有硬件、模型形状和 workload 都已完成验证。
