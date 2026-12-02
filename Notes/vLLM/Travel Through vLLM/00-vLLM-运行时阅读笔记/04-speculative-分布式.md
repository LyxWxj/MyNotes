## Scheduler：admission、budget、preemption 与 update

Scheduler 是 EngineCore 里的逻辑 owner。它不执行 model forward，也不直接读 CUDA tensor；它只维护 request frontier、KV ownership 的计划和 worker 下一步所需的描述。

### 1. 初始化时建立的状态

Scheduler.__init__() 在 vllm/v1/core/sched/scheduler.py:96-260。可以把字段分成四类：

| 类别 | 字段/对象 | 作用 |
| --- | --- | --- |
| request registry | requests、finished_req_ids、reset_preempted_req_ids | request ID -> Request 和本步生命周期集合 |
| admission queues | waiting、kv_holding_waiting、async_kv_waiting、deferred_waiting、running | 表达 request 当前能否进入本步执行 |
| budget | max_num_running_reqs、max_num_scheduled_tokens、max_model_len、encoder budget | 限制本步 token/request/encoder 工作 |
| external state | KV connector、EC connector、KV event publisher、structured output | 远端 KV、encoder cache、grammar 和 events |

Scheduler 还会根据 runner type 设置 num_sampled_tokens_per_step；pooling 或 diffusion 可能不是每步采样一个 token。不要把“decode 一步”硬编码成 sampled token count == 1。

KV connector 的 scheduler role 在 scheduler.py:171-212 附近创建。concurrent batches 大于 1 且 connector 作为 consumer 时，defer_block_free 会阻止 scheduler 在 GPU/connector 仍可能写 block 时立即回收。

### 2. RequestStatus 是调度状态，不是设备完成状态

RequestStatus 在 vllm/v1/request.py:427-475：

| 状态 | scheduler 语义 | 是否可能仍有设备工作 |
| --- | --- | --- |
| WAITING | 尚未选中、等待 admission | 可能无 |
| WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR | grammar/token 条件未满足 | 旧 batch 可能有 |
| WAITING_FOR_REMOTE_KVS | 等 connector load | 可能有远端 transport |
| WAITING_FOR_STREAMING_REQ | 等下一个 input chunk | 通常无新执行，但旧 output 可能未交付 |
| RUNNING | 已进入 worker batch | 是 |
| PREEMPTED | 从 running 移出，等待恢复 | 旧 future 可能还没消费 |
| FINISHED_* | 逻辑终止 | block/connector 可能延迟释放 |

is_finished() 只依据状态枚举，不是 torch.cuda.synchronize()。这也是 update_from_output() 必须处理 request 已 finished、但 output 仍从旧 batch 返回的原因。

### 3. 核心 frontier

对一个生成 request，Scheduler 维护三条容易混淆的线：

~~~text
logical frontier:
  num_computed_tokens
  -> scheduler 认为已可作为上下文的 token 数

in-flight frontier:
  num_in_flight_tokens
  -> 已经放进 SchedulerOutput、等待 worker output 的 token 数

output delivery frontier:
  num_output_placeholder_steps / num_output_placeholders
  -> 已经预留采样/异步输出槽、尚未完全交付的 token 数
~~~

num_tokens_with_spec = len(all_token_ids) + len(spec_token_ids)。有 draft 时，schedule 可以为 target 和 draft 保留 slots，但 draft 仍不是永久逻辑 token。accepted/rejected 要等 update_from_output()。

get_max_cache_hit_length() 会在 prefix cache 查询时限制 hit length，保留最后一个 token 重新算 logits。命中 block 的长度不能直接当成本轮已经可以输出的长度。

### 4. schedule() 的整体阶段

schedule() 在 scheduler.py:702-1816。高层控制流：

~~~text
schedule(throttle_prefills)
  -> 计算 token / encoder / lookahead budget
  -> 如果 pause / DP throttle，调整可用 budget
  -> 处理 running requests
       计算 num_new_tokens
       allocate_slots()
       空间不足 -> _preempt_request()
       写入 scheduled_cached_reqs
  -> 处理 waiting queues
       priority / arrival order
       LoRA admission
       local prefix cache
       KV connector remote match/load
       allocate new blocks
       写入 scheduled_new_reqs
  -> 处理 structured output / encoder input / spec state
  -> 组装 SchedulerOutput
  -> _update_after_schedule()
~~~

源码的注释明确说明：V1 没有一个全局 prefill/decode phase enum，而是让 request 的 computed frontier 追赶 token frontier。prefill 和 decode 的统计信息在 IterationDetails 中保留，但 schedule 的 resource decision 由 token budget 和 request state 驱动。

### 5. running request 分支

running request 已经在 worker 里有 cached request state，所以 SchedulerOutput 通常只发送 diff：

| 输入 | 计算 |
| --- | --- |
| prompt/model max len | 剩余可计算 token |
| num_computed_tokens | 当前 frontier |
| num_in_flight_tokens | 不重复调度仍在途 token |
| spec token ids | target verify + lookahead slots |
| encoder budget | 当前步还能处理多少 multimodal item |
| KV cache manager | 是否有 block/CoW capacity |

schedule 会限制 num_new_tokens 不超过：

1. 本步剩余 max_num_scheduled_tokens；
2. request 的 max_model_len；
3. prompt/decoder input 的可用长度；
4. encoder input budget；
5. connector 还未完成的 remote KV 范围；
6. speculative lookahead 和 max_num_seqs。

如果 running request 因 stop/abort 在上一 output 中已经 finished，schedule 会让它进入 finished_req_ids，worker 下一步通过 SchedulerOutput.finished_req_ids 删除本地 state。

### 6. allocate_slots 失败与抢占

allocate_slots() 从 kv_cache_manager.py:391 起。如果当前 request 需要的 block 没有 capacity，Scheduler 会从 running 选择 preemption candidate：

~~~text
当前 request 需要更多 blocks
  -> 找 policy 允许的 victim
  -> _preempt_request(victim)
       -> auxiliary output hook
       -> 释放 encoder input / KV blocks 或延迟释放
       -> victim.status = PREEMPTED
       -> reset computed/spec/placeholder bookkeeping
       -> stale output accounting
       -> victim 放回 waiting 前端
  -> 再尝试 allocate_slots(current)
~~~

_preempt_request() 在 scheduler.py:1831-1877。它只有在 victim 当前是 RUNNING 时才操作；若所有 running 都不能安全抢占，schedule 会停止继续 admission，而不是过度分配 block。

preemption 不是“删除 request”：prompt token、output token、sampling params 和 external ID 仍保留，之后可以从 waiting 恢复。被抢占 request 的 worker state 会在下一份 SchedulerOutput 中通过 finished/preempted/new/cached diff 重建。

### 7. waiting request 分支

waiting 处理从 scheduler.py:1040 附近开始，重要顺序是：

~~~text
waiting request
  -> 检查 pause / grammar / priority
  -> 检查 LoRA slot 和 max running requests
  -> get_computed_blocks()
  -> get_computed_blocks_for_connector()
  -> 如果有 remote match:
       同步 load -> 可在本步消费
       异步 load -> WAITING_FOR_REMOTE_KVS
  -> allocate local/external/new blocks
  -> 形成 NewRequestData
  -> 进入 running
~~~

local prefix cache hit 会先 touch blocks，避免下一轮 allocation 时把刚命中的 block 当作 eviction candidate。connector remote hit 还要区分“metadata 已匹配”和“KV bytes 已经写入 GPU”。

当 cache usage 超过 watermark 时，_reorder_waiting_by_cached_prefix()（scheduler.py:2843-2881）可以按最长本地 prefix hit 重排 waiting window，tie-break 仍保留 arrival order。它是 admission heuristic，不改变 request 的外部优先级语义。

### 8. SchedulerOutput 的 contract

SchedulerOutput 定义在 vllm/v1/core/sched/output.py:241-325。它是 scheduler 到 worker/connector 的一轮执行描述：

| 字段 | worker 看到的事实 |
| --- | --- |
| scheduled_new_reqs | 第一次出现的 request 完整输入、block IDs、computed tokens、LoRA |
| scheduled_cached_reqs | 已缓存 request 的 req IDs、new token IDs、new block IDs、computed/output counts |
| num_scheduled_tokens | 每个 request 本步要 forward 的 token 数 |
| total_num_scheduled_tokens | 全 batch token count，决定是否 forward |
| scheduled_spec_decode_tokens | 本步要验证的 draft IDs |
| scheduled_encoder_inputs | 当前 step 需要处理的 multimodal indices |
| finished_req_ids | worker 删除本地 request state 的通知 |
| preempted_req_ids | v2 runner/preemption 相关的 request identity |
| new_block_ids_to_zero | worker forward 前清零的 block IDs |
| kv_cache_block_copies | 清零后、forward 前执行的 CoW copies |
| kv_connector_metadata | connector load/save 的 step metadata |
| iteration_details | 统计 prefill/decode/encoder 数量 |

NewRequestData 的字段在 output.py:40-95；CachedRequestData 在 L138-L191。SchedulerOutput 到达 worker 后，scheduler 不再修改这一份对象；下一步会基于 update 后的 Request 重新构造。

### 9. _update_after_schedule 的乐观更新

_update_after_schedule() 在 scheduler.py:1879-1916，提交后立即：

1. 增加 request.num_computed_tokens；
2. 增加 request.num_in_flight_tokens；
3. 设置 last_sched_seq；
4. 记录 prefill chunk / encoder usage；
5. 维护 output placeholders；
6. 清除本轮已经消费的 waiting/preempted/finished 集合。

这里的 num_computed_tokens 是“计划前进”的 frontier，不是 output 已经被 CPU 读取后的事实。若 worker 失败、request 在途期间 abort、spec draft 被拒绝，update_from_output() 必须修正或丢弃这次乐观推进。

### 10. update_from_output 的请求循环

update_from_output() 在 scheduler.py:2334-2660，按 scheduler_output.num_scheduled_tokens 遍历，而不是按 sampled token 数遍历。因为 prefill chunk 可能有 forward token 但没有 output token。

每个 request 的顺序是：

~~~text
subtract num_in_flight_tokens
  -> drain num_stale_output_tokens
  -> failed KV load? skip/reschedule
  -> request missing or is_finished? drop old output
  -> drop_stale_output? discard
  -> read generated_token_ids
  -> decrement output placeholder
  -> speculative acceptance / rejection
  -> encoder input release
  -> _update_request_with_output()
  -> stop / continue
  -> create EngineCoreOutput
~~~

request 可能在 GPU 执行期间被 abort；源码在 scheduler.py:2415-2423 明确说明，这时旧 output 可以到达，但不能重新创建 request。

### 11. token update 与 stop reason

_update_request_with_output() 在 scheduler.py:2933-2959：

- 把 generated tokens 追加到 request；
- 检查 EOS、stop token、stop string 前置条件、max_tokens、repetition；
- 在 stop 时修正 num_computed_tokens 和 output placeholders；
- 对 continuing request 保留下一步所需的 spec/encoder/grammar state。

完成后 _free_request() 会从 scheduler registry 和 queues 移除，具体物理 block 生命周期由第 5 页展开。

### 12. structured output 和 grammar 的特殊点

EngineCore.step() 会先从 scheduler 获取 grammar bitmask；普通路径在 core.py:715-719 先等待 model output，再调用 sample_tokens(grammar_output)。batch queue 路径如果 pending_structured_output_tokens 非空，会把 sample 延迟到 deferred_step。

这意味着 structured output 有两个阶段：

1. scheduler 根据 grammar state 决定哪些 token/logit 需要约束；
2. worker sampler 在 GPU/CPU output path 应用 bitmask。

pending grammar token 可能让 scheduler 已经提交 forward，但不能立刻生成用户可见 token；这正是 output placeholders 和 deferred sampling 存在的原因。

### 13. draft token state 的同步

当 async_scheduling 关闭时，EngineCore.post_step() 会从 executor.take_draft_token_ids() 取 worker 保存的 drafts，再调用 scheduler.update_draft_token_ids()。async scheduling 时 draft state 在 worker 与 scheduler contract 中直接更新，避免另一次同步读取。

update_draft_token_ids() 和 update_draft_token_ids_in_output() 在 scheduler.py:3049-3095：

- prefill chunk 不使用旧 draft；
- draft slots 用 -1 标记空位；
- scheduled slots 保持与 batch row 对齐；
- next step 再由 speculator/worker 填充实际 draft IDs。

### 14. Scheduler 读代码的检查表

每次新增一个 scheduler feature，应该追踪：

1. request 是从哪个 queue 进入；
2. 是否改变 max_num_running_reqs 或 token budget；
3. 是否需要新 block、remote KV 或 encoder budget；
4. SchedulerOutput 是否新增字段；
5. worker 是否消费并在下一步清理；
6. output update 是否能处理 request 已 finished；
7. preemption/resume 是否保留这个状态；
8. free path 是否需要 connector/event fence；
9. 测试是否覆盖真实请求，而不是只 mock Scheduler。

本页是静态控制流阅读，没有把 schedule 的任何分支当作已经通过的行为测试。
