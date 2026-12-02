## Runtime admission 与 scheduling：一个请求如何进入本步

这一页沿着一条请求的运行时路径阅读 scheduler。重点是把“请求已经在系统里”与“请求本 step 获得了 token budget”分开：前者是 admission，后者是 schedule。调度器返回的是一个执行计划，设备执行和请求完成要到后续的 submit/update 阶段才发生。

### 1. 从入口到 waiting queue

请求可以从 LLM.generate、AsyncLLM.generate 或 OpenAI-compatible server 进入。外层入口先做输入解析、tokenize、LoRA/multimodal/structured output 预处理，再把一个规范化请求提交给 EngineCore。

~~~
用户请求
  -> InputProcessor.process_inputs()
  -> Request / NewRequestData
  -> EngineCore.add_request()
  -> Scheduler.add_request()
  -> waiting queue
~~~

EngineCore.add_request 在 vllm/v1/engine/core.py:553-598 中完成三个边界：

| 边界 | 发生的事 | 尚未发生的事 |
| --- | --- | --- |
| 输入接收 | request ID、prompt token、sampling/grammar 元数据进入 EngineCore | 没有 GPU forward |
| scheduler admission | Request 建立，状态通常为 WAITING，进入 waiting queue | 没有 KV block 保证 |
| 本步调度 | schedule() 将 request 放入 running 并分配 token budget | 仍然没有 device completion |

如果输入已经无法通过长度、模态、LoRA 或 structured output 校验，错误应在 admission 侧返回；如果只是 KV 不足，则应该由 scheduler 选择等待或抢占，而不是把“没有 slot”当成请求错误。

### 2. Request 的 frontier 是调度依据

Request 的几个计数器在 vllm/v1/request.py:63-382：

| 字段 | 语义 | 谁推进 |
| --- | --- | --- |
| prompt_token_ids | 原始 prompt 长度 | 创建时固定 |
| num_computed_tokens | scheduler 认为已有 KV 的逻辑前缀 | scheduler 根据完成输出推进 |
| num_tokens | 当前输入中可调度的 token 数 | streaming input 或 request 状态更新 |
| num_output_tokens | 已接受并进入输出语义的 token 数 | EngineCore/update 与 worker 结果共同决定 |
| spec_token_ids | draft/verification 产生的临时 token | speculative path 更新 |
| num_cached_tokens | prefix cache 命中的逻辑长度 | KV cache lookup |

num_computed_tokens 是 schedule 的起点。它不是 GPU 上某个 tensor 的 cursor，也不是“最后一个已生成 token 的位置”。当请求被抢占时，scheduler 可以释放物理 block；恢复时仍从逻辑 frontier 重新计算 cache hit 与可运行 token 数。

### 3. schedule() 的主循环

Scheduler.schedule 位于 vllm/v1/core/sched/scheduler.py:702-1816。可以把它压缩成下面的伪代码：

~~~
每个 EngineCore.step:
  建立 token / encoder / request / KV budgets
  先检查 running requests
    为每个 request 计算本步最多能推进的 token
    检查已有 block、可新分配 block、connector 状态
    能执行 -> append 到 scheduled_running
    不能执行 -> preempt 或保持 running/waiting
  再从 waiting queue 取 request
    做 priority/FIFO、LoRA、encoder、grammar 与 KV 检查
    能装入预算 -> allocate + append scheduled_new
    不能装入 -> 停止或跳过，等待下一轮
  处理 spec decode、structured output、KV connector metadata
  生成 SchedulerOutput
  _update_after_schedule()
~~~

这里的“先 running、后 waiting”是一个公平性和进度约束：已经占用 KV 的请求优先获得继续执行的机会，但 priority policy、prompt limit、LoRA limit、encoder budget 和 preemption 可能改变具体顺序。

### 4. running request 的预算

一个 running request 至少要同时满足：

1. 还有待计算的逻辑 token；
2. 本步 token budget 尚未耗尽；
3. 对应 KV group 有足够的物理 block；
4. encoder/multimodal 输入仍满足本轮预算；
5. speculative path 的 draft/verify 数量不超过本步允许值；
6. grammar 或 structured output 没有把采样推迟到下一轮。

普通 decode 通常需要一个 query token；chunked prefill 可以需要多个 token；spec decode 则可能为同一个 request 准备多个 draft token，再由目标模型一次验证。因而 num_scheduled_tokens 不能直接当作“本轮会生成几个 token”。

SchedulerOutput.num_scheduled_tokens 在 vllm/v1/core/sched/output.py:241-325 中按 request ID 保存本步 forward 数。total_num_scheduled_tokens 是全局 token 数，用于 model runner 的 batch shape、graph dispatch 和统计，不代表最终 accepted 数。

### 5. waiting request 的 admission

waiting queue 中的 request 只有在本轮通过以下检查后才会从 WAITING 变为 RUNNING：

| 检查 | 关注点 | 失败后的动作 |
| --- | --- | --- |
| prompt/token limit | 当前长度是否超过 max_model_len 或模型上限 | 立即终止并返回输入错误 |
| token budget | 本步还能塞多少 token | 留在 waiting，或只调度 chunk |
| KV capacity | block pool 是否能提供所需 block | 留在 waiting，或抢占其他 request |
| prefix cache | 可复用的完整 block 数 | 减少需要新分配的 block |
| remote KV | 外部 connector 是否已经可读 | 进入等待 remote KV 的状态 |
| LoRA limit | 同一 batch 的 adapter 数 | 延后到后续轮次 |
| encoder budget | encoder/multimodal token 数 | 只安排允许的 encoder 输入 |
| grammar state | FSM/grammar 是否可推进 | 可能延迟采样或报 grammar 错误 |

KVCacheManager.allocate_slots() 的返回值表示“本轮可以承诺给 request 的 block 结构”，并不表示这些 block 已经写入了有效 KV。真正写入要等 worker forward，提交后的 block validity 与 cache event 在后续阶段确认。

### 6. prefix cache 与 prompt chunking

命中 prefix cache 时，scheduler 会把已经有 KV 的逻辑前缀归入 num_computed_tokens，本轮只调度未命中部分。命中长度通常按完整 block 计算，尾部不完整 block 不能直接作为可复用 block。

~~~
prompt = [A B C D E F G H I J]
block_size = 4
已有 cache = [A B C D], [E F G H]
本轮 computed frontier = 8
本轮只需要安排 [I J]，并根据 chunk policy 继续推进
~~~

这段逻辑有两个边界：

- cache hit 只降低需要计算的 token 数，不改变用户 prompt 的逻辑位置；
- cache block 的物理 owner 仍由 BlockPool/KVCacheManager 管理，request 只持有 block table 引用。

当 prompt 很长且 enable_chunked_prefill 生效时，request 可以在多个 step 中反复处于 running。每个 chunk 可能只有 scheduled tokens，没有输出 token；EngineCore 不能把“本轮没有输出”解释为 request 停滞。

### 7. preemption 是 schedule 的资源分支

当新 request admission 需要 block，而 block pool 不能满足时，scheduler 会选择可抢占的 running request。_preempt_request() 在 scheduler.py:1831-1877 附近完成：

~~~
选择 victim
  -> 释放或标记 victim 的 KV block
  -> 清理 worker-side request state 的计划
  -> victim 回到 waiting 或保持可恢复状态
  -> 继续尝试当前 request
~~~

抢占改变的是物理资源占用和队列状态，不等于 request 逻辑完成。恢复时需要重新做 cache lookup、重新分配 block，并从 num_computed_tokens 这个逻辑 frontier 继续。若 device 上一个异步输出尚未回收，scheduler 还必须等待对应 output update，避免旧 batch 的结果写回已复用的 request/block。

### 8. connectors、remote KV 与特殊状态

KV connector 把“本地没有但远端可能有”的 KV 引入调度问题。scheduler 会在 output 中带出：

- kv_connector_metadata；
- 需要加载的 block/request 列表；
- connector block state；
- 本轮是否可以等待 remote KV 完成。

请求如果被标记为 WAITING_FOR_REMOTE_KVS，就不能仅凭本地 block 数量把它当成可执行。remote load 完成后，connector 的 finished hook 才能让 scheduler 重新计算可用 frontier。

同一原则适用于 encoder cache、external KV cache 和多模态 feature：scheduler 只生成“可以由 worker 处理的计划”，实际数据可见性由 connector/worker completion 阶段确认。

### 9. SchedulerOutput 是 submit 的输入契约

一个输出计划至少分成四类字段：

| 类别 | 例子 | 下一站 |
| --- | --- | --- |
| request state | scheduled_new_reqs、scheduled_cached_reqs | GPUModelRunner.add/update |
| token shape | num_scheduled_tokens、total_num_scheduled_tokens | input preparation / model forward |
| block mutation | new_block_ids_to_zero、kv_cache_block_copies | block zeroer / CoW |
| lifecycle | finished_req_ids、preempted_req_ids | worker free state |
| speculative | scheduled_spec_decode_tokens、draft metadata | speculator/model runner |
| connector | kv_connector_metadata、block state | KV connector begin/finish |
| observability | iteration_details | stats/logger/output processor |

SchedulerOutput 是当前 step 的计划快照。它不包含 CUDA event、Python Future 或最终输出；这些对象属于 submit/update 侧。

### 10. EngineCore 对 schedule 的消费

EngineCore.step 在 vllm/v1/engine/core.py:701-735 中把 schedule 和执行串起来：

~~~
Scheduler.schedule()
  -> 如果有可执行 work，submit SchedulerOutput
  -> 等待/轮询 worker output
  -> Scheduler.update_from_output()
  -> 生成 EngineCoreOutput
~~~

当没有 request 可运行但存在 connector、abort 或 deferred free 工作时，step 仍可能需要做控制面处理。反过来，如果 schedule 返回空且没有待处理的异步任务，EngineCore 可以等待输入而不是提交一个空 forward。

### 11. DP wave 与 dummy batch

Data parallel 的多个 rank 需要在相同的 collective wave 上推进。某个 rank 没有真实 request 时，EngineCore 可能生成 dummy batch，使它参与必要的同步，而不是提前退出 collective。

因此“本 rank 没有输出”不代表“本 wave 没有执行”。判断一次 step 是否完成要看：

- 所有 rank 是否到达相同 collective；
- PP/TP 通信是否完成；
- async output future 是否 ready；
- scheduler 是否收到对应 output。

这也是 DP dummy request 不能进入用户输出队列的原因：它服务于设备拓扑同步，不具有用户 request 的 output processor。

### 12. 调度阶段的验证问题

阅读或调试 schedule 时，按下面顺序记录每个 request：

1. admission 前：prompt 长度、sampling/grammar、LoRA、multimodal 信息；
2. queue 中：RequestStatus、num_computed_tokens、num_output_tokens；
3. schedule 后：scheduled token 数、block table、是否 remote KV；
4. submit 前：NewRequestData 还是 CachedRequestData；
5. update 后：accepted/generated token、finished/aborted/preempted；
6. 释放后：request state、block owner、cache event 是否都已清理。

最容易误读的地方有三处：waiting queue 不是“尚未创建 request”；scheduled token 不是“最终生成 token”；allocate_slots 不是“KV 已经有效”。后两阶段的 submit/update 细节见下一页和再下一页。

### 13. 源码与验证入口

- admission：vllm/v1/engine/llm_engine.py:231-321，vllm/v1/engine/async_llm.py:411-560；
- request state：vllm/v1/request.py:63-270、427-475；
- scheduler 主循环：vllm/v1/core/sched/scheduler.py:702-1816；
- preemption：vllm/v1/core/sched/scheduler.py:1831-1916；
- output contract：vllm/v1/core/sched/output.py:40-325；
- scheduler 更新：vllm/v1/core/sched/scheduler.py:2334-2660；
- KV allocation：vllm/v1/core/kv_cache_manager.py:278-535；
- 测试入口：tests/v1/engine、tests/v1/core、tests/v1/kv_offload、tests/v1/spec_decode。

本页是静态阅读结果；没有在当前环境启动 EngineCore 或 GPU scheduler。实际验证应同时观察 EngineCore 日志、SchedulerOutput 的 token/block 字段和 worker output 的完成字段。
