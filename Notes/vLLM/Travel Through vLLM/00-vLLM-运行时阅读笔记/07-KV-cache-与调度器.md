## Request、SchedulerOutput 与 KV contract

这一页把 scheduler 和 worker 之间传输的字段逐个拆开。前一页讲物理 block lifetime，本页更关注“一个字段代表哪条 frontier，谁在下一步消费它”。

### 1. NewRequestData：第一次把 request 交给 worker

NewRequestData 在 vllm/v1/core/sched/output.py:40-100。第一次调度 request 时，worker 还没有本地 request state，因此需要完整 payload：

| 字段 | 作用 |
| --- | --- |
| req_id | worker state 的 key |
| prompt_token_ids / prompt_embeds | 原始输入或已准备的 embedding |
| mm_features | 仍需处理的 multimodal feature metadata |
| sampling_params / pooling_params | sampler/pooler 的 request policy |
| block_ids | 当前 request 的每个 KV group block table |
| num_computed_tokens | 从哪个逻辑 token frontier 开始 |
| prefill_token_ids | prompt + resumable streaming 追加 token |
| lora_request | 当前 row 的 adapter |
| prompt_is_token_ids | mixed prompt/embed 输入的 per-position mask |

worker 接收后会把大部分数据缓存到 GPUModelRunner 的 req_states，下一步不再重复发送 prompt 全量，只发送 CachedRequestData diff。

### 2. CachedRequestData：增量更新

CachedRequestData 在 output.py:138-191：

~~~text
req_ids
new_token_ids          # PP 需要的 token diff，非 PP 通常为空
new_block_ids          # append 到已有 block table 的新 blocks
num_computed_tokens    # 每个 request 当前 scheduler frontier
num_output_tokens      # 本 step worker/output 语义
~~~

is_context_phase(req_id) 只根据 num_output_tokens == 0 做统计/worker phase hint。它不意味着 Scheduler 有一个全局 context/decode mode；同一 SchedulerOutput 可以混合不同 request 的 query lengths。

### 3. SchedulerOutput 的字段分类

SchedulerOutput 在 output.py:241-325：

| 分类 | 字段 | 消费者 |
| --- | --- | --- |
| request admission | scheduled_new_reqs | GPUModelRunner.add_requests |
| cached diff | scheduled_cached_reqs | GPUModelRunner.update_requests |
| token budget | num_scheduled_tokens / total_num_scheduled_tokens | ModelRunner input/graph dispatch |
| spec | scheduled_spec_decode_tokens、num_spec_tokens_to_schedule | ModelRunner draft handler |
| encoder | scheduled_encoder_inputs、encoder_input_updates | encoder cache / model state |
| lifecycle | finished_req_ids、preempted_req_ids | worker free_states |
| KV write safety | new_block_ids_to_zero、kv_cache_block_copies | block zeroer / CoW |
| connectors | kv_connector_metadata、kv_connector_block_state、ec metadata | KV/EC connector |
| structured output | grammar flags、pending tokens | EngineCore sampling |
| stats | iteration_details | logger / output processor |

这个对象把“本步要做什么”封装成一个不可变计划。它不保存 Python Future，也不表示 device completion。

### 4. num_scheduled_tokens 的两种解释

对于普通生成 request：

~~~text
num_scheduled_tokens[req_id]
  = 本步将送入 model forward 的 token count
  不等于本步生成 token count
  不等于本步最终交付 token count
~~~

Prefill chunk 可能有数百个 scheduled tokens、没有 sampled token；spec decode 可能有多个 scheduled draft tokens，但最终 accepted token 数更少；pooling model 可能执行 forward、返回 pooling output，而不是 token IDs。

IterationDetails 在 output.py:194-220 同时记录 prefill requests/tokens、decode requests/tokens、encoder inputs/output tokens。它是可观测性快照，不能反过来驱动 scheduler ownership。

### 5. prefix hash 的组成

EngineCore 在 prefix caching 或 KV connector 启用时建立 PrefixHashConfig（core.py:245-264）。hash block 不只依赖 token IDs，还可能包含：

- parent block hash；
- LoRA adapter ID；
- multimodal feature hash；
- cache salt；
- block size / lookahead token 规则；
- KV group identity。

因此同样的文本 token 不一定能共享 block。Frontend 可以根据 PrefixHashConfig 计算 block hashes，但最终命中仍需 EngineCore/BlockPool 验证 local/remote residency。

### 6. null block、holes 与 sliding window

single_type_kv_cache_manager.py:400-430 会在 skipped leading tokens 或 sliding-window 场景用 null block 填充 request block list。null block 只占 logical block-table entry，不代表物理 KV backing：

~~~text
logical token range
  -> skipped range: null block
  -> cached/loaded range: real block
  -> new forward range: allocated real block
~~~

Worker 的 attention metadata 必须同时知道 block table 的 logical position 和 real block address。不能看到 block_id=0 就把它当作一个普通可写 GPU block。

### 7. get_num_blocks_to_allocate 的 admission 计算

single_type_kv_cache_manager.py:284-377 的 get_num_blocks_to_allocate() 会同时考虑：

1. request 总 token slots；
2. 已有 request blocks；
3. prefix hit 的完整/部分 block；
4. skipped/null block 数；
5. partial-hit CoW 额外 block；
6. block pool 当前可 eviction 的数量；
7. recycling-aware capacity 上限。

所以 block admission 不是简单的 ceil(new_tokens / block_size)。partial hit 可能需要“一个共享 block + 一个私有 CoW block”，external KV 可能要先留下 null leading blocks。

### 8. KV connector metadata

KVConnectorBlockState 在 output.py:300-321：

| 字段 | 语义 |
| --- | --- |
| req_ids | 本 step connector 需要查看的 request 集合 |
| resolve_block_ids(req_id) | 延迟读取 scheduler 当前 block table |
| boundary_state_offloads | Mamba/recurrent boundary state 的 handoff |

resolve_block_ids 使用 lazy callable，避免给不读取某 request 的 connector 复制整张 table。connector 不能假设所有 requests 都在 state 中；scheduler 在 request finish、preemption、load failure 时可能改变 registry。

### 9. Request finish 与 connector output

Scheduler.update_from_output() 完成 request 时创建 EngineCoreOutput，带上：

- new_token_ids；
- finish_reason / stop_reason；
- logprobs；
- kv_transfer_params；
- ec_transfer_params；
- routed_experts；
- sampling mask / prompt logprobs；
- connector output。

OutputProcessor 只把这些字段转成 API output；真正的 transfer cleanup 已经在 Scheduler._free_request() 的 connector_finished hook 中发生或被延迟。

### 10. request identity 的 stale 防护

Scheduler 在 update_from_output() 中不仅按 req_id 查找，还会检查：

- request 是否仍在 self.requests；
- request 是否 is_finished；
- num_stale_output_tokens 是否需要消费；
- drop_stale_output 是否打开；
- output 的 batch generation/step seq 是否与当前 request frontier 对得上。

这对 preemption、resumable streaming 和 async scheduling 很重要。相同 req_id 的旧 output 不能因为字典里又出现同名 request 就自动应用到新 generation；EngineCoreRequest 的内部随机 ID 和 Request identity tracking 共同降低了这个风险。

### 11. 结构化输出字段为何会影响 schedule

SchedulerOutput 有：

- has_structured_output_requests；
- has_structured_output_spec_decode；
- pending_structured_output_tokens。

它们分别回答：

1. 这一批是否有 grammar request；
2. grammar request 是否还包含 speculative slots；
3. 是否必须等前一步 token 才能构造下一次 grammar bitmask。

EngineCore.step_with_batch_queue() 会在 pending grammar tokens 时把 sample 放进 deferred_step；这让 forward pipeline 保持 overlap，同时避免用未更新 grammar state 采样。

### 12. cache event 的消费链路

KV events 的链路是：

~~~text
BlockPool.cache_full_blocks()
  -> append BlockStored / BlockRemoved event
  -> KV event publisher / connector
  -> downstream cache index or remote consumer

Scheduler.free / connector_finished
  -> block removed or release event
  -> downstream knows residency changed
~~~

event publisher 只能表达观察到的 cache state；它不是 scheduler output completion signal。物理 write completion 需要对应 GPU/connector event。

### 13. 把字段映射回一次 step

~~~text
schedule:
  Request.num_computed_tokens
    -> SchedulerOutput.num_scheduled_tokens
    -> NewRequestData/CachedRequestData.num_computed_tokens
    -> GPUModelRunner.req_states.num_computed_tokens

worker:
  zero new blocks -> CoW -> forward -> sampled token / pooling output

update:
  ModelRunnerOutput
    -> decrement num_in_flight_tokens
    -> accept/reject spec
    -> append output token
    -> EngineCoreOutput
    -> RequestState / detokenizer
~~~

每条箭头都可能跨 CPU/GPU/process boundary。调试时先定位是哪一条 frontier 不一致，再定位具体 tensor/kernel。

### 14. 这一页的验证入口

可优先查看：

- tests/v1/core/test_scheduler.py、tests/v1/core/test_scheduler_output.py；
- tests/v1/worker/test_kv_block_zeroer.py；
- tests/v1/kv_offload/tiering；
- tests/v1/spec_decode/test_request_acceptance.py；
- tests/v1/streaming_input；
- vllm/v1/core/sched/output.py 的 dataclass contract tests。

如果添加字段，至少要检查 constructor、serialization、worker consumer、output update、preemption、abort 和 test fixture 是否同步变化。
