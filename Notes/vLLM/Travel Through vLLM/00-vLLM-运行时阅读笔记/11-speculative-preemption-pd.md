## Speculative、preemption 与 P/D：三条跨层路径

这一页把三种容易互相混淆的路径放在一起：speculative decoding 改变每轮的 token 形状，preemption 改变 KV 资源和队列归属，prefill/decode disaggregation 改变 KV 的产生与消费位置。它们都跨越 scheduler、worker、connector 和输出处理，但触发条件与完成边界不同。

### 1. speculative 的基本契约

目标模型负责最终接受或拒绝 token；draft model/speculator 负责提出候选。对单个 request，一轮 speculative step 可以抽象为：

~~~text
已有 accepted prefix
  -> draft model 提出 k 个候选
  -> target model 验证候选
  -> 接受最长 accepted prefix
  -> 必要时产生一个 target fallback token
  -> 把 accepted token 交给 request/output
  -> 为下一轮保留或重建 draft state
~~~

关键规则：

- 只有 accepted token 进入 Request 的生成序列；
- rejected suffix 不能继续占用逻辑 output frontier；
- scheduler 的预算是允许的 draft/verify 数，不是保证的 accepted 数；
- target verification 完成前，draft token 不能发送给用户；
- accepted 数改变下一轮的 block、position 和 speculative budget。

### 2. scheduler 侧的 speculative 字段

SchedulerOutput 在 vllm/v1/core/sched/output.py:241-325 中带有 speculative 相关信息，例如：

| 字段类别 | 作用 |
| --- | --- |
| scheduled_spec_decode_tokens | 本轮允许送入的 draft/verify token |
| num_spec_tokens_to_schedule | batch 级 speculative budget |
| request draft state | 记录每个 request 的候选上下文 |
| accepted/rejected result | update 时修正逻辑 frontier |
| lookahead/extra positions | 为 target verify 准备 attention metadata |

这些字段由 scheduler 生成计划，实际候选和接受数量来自 worker/model runner output。不能从 schedule 阶段推断最终文本长度。

### 3. worker 侧的 draft/target 顺序

BaseSpeculator 和 DraftModelSpeculator 位于 vllm/v1/worker/gpu/spec_decode/speculator.py:74-290。具体实现可能采用独立 draft model、共享 runner 或模型特定路径，但跨实现都有类似的阶段：

1. 读取 request 的 accepted prefix 和现有 draft state；
2. 准备 draft input/positions；
3. 执行 draft forward 和 sampling；
4. 将候选 token 写入 target verify 的输入结构；
5. 执行 target forward；
6. 根据 logits/sampler 计算 accepted count；
7. 返回 accepted/rejected/fallback 信息。

GPUModelRunner 的 speculative 分支在 model_runner.py:2322-2479 附近处理 sampled/spec output。它还要维护 batch row、block table、slot mapping 和临时 positions 的一致性。

### 4. speculative 下的 KV 语义

draft token 是否已经写入 target KV，要看实现和 cache layout。不能把“候选 token 已经出现在临时输入 tensor”理解为“它已经成为可复用的逻辑 KV”：

| 阶段 | 逻辑状态 | 物理状态 |
| --- | --- | --- |
| draft proposal | 候选，尚未 accepted | 可能写入临时/预留位置 |
| target verify | 等待判定 | target attention 读取必要 prefix |
| accepted prefix | 有效生成 token | 对应 KV 可继续使用 |
| rejected suffix | 不属于 request 输出 | 物理位置需回收或被覆盖 |

如果实现先在物理 block 写入候选，再发现 rejected，通常只需要回滚逻辑 block table/frontier，并将物理 block 标记为可重用；不要求立即逐字节擦除，但必须满足安全清零/覆盖规则。

### 5. accepted 与 rejected 的 update

Scheduler.update_from_output 在 scheduler.py:2334-2660 附近处理 worker 结果。一个可靠的顺序是：

~~~text
读取 output row 和 request identity
  -> 取得 accepted count
  -> 追加 accepted token / fallback token
  -> 修正 num_output_tokens
  -> 修正 num_computed_tokens
  -> 丢弃 rejected suffix 的逻辑引用
  -> 更新 draft token ids
  -> 决定是否 finished
~~~

update_draft_token_ids 位于 scheduler.py:3049-3095 附近，更新的是下一轮 proposal 的输入状态。它不把 rejected token 转换成用户输出，也不替代 KV block 的物理回收。

### 6. speculative 与 stop/grammar

speculative 的候选可能跨过 EOS、stop token 或 structured output grammar 边界。因此 update/output processor 要在 accepted token 上重新检查：

- EOS 是否结束 request；
- stop token 是否应该出现在最终文本；
- stop string 是否跨越多个 token；
- grammar 是否接受该 token；
- fallback token 是否需要重新进入 grammar transition。

当 grammar 不能接受候选时，可能提前结束 speculative path，退回普通 target sampling。这个决策属于语义层，不能只根据候选数量判断。

### 7. preemption 的触发条件

preemption 主要由 KV capacity、encoder budget、LoRA batch limit 或更高优先级请求触发。Scheduler._preempt_request 在 scheduler.py:1831-1877 附近执行资源分支。

一个被抢占 request 的状态可以这样表示：

~~~text
RUNNING
  -> 选择为 victim
  -> 释放/解绑部分 KV block
  -> 清理或标记 worker-side state
  -> WAITING 或可恢复状态
  -> 重新 admission
  -> 重新 cache lookup/allocate
  -> RUNNING
~~~

preemption 不等于 abort。request 的输入、已经接受的输出、sampling 参数和逻辑 frontier 仍然存在；变化的是它是否拥有可执行本轮的物理资源。

### 8. 抢占恢复的 cache 语义

恢复时至少重新计算：

1. prefix cache 命中到哪个完整 block；
2. remote KV 是否已可用；
3. block table 是否需要新 block；
4. num_computed_tokens 从哪一位继续；
5. worker-side request state 是否要重新发送 NewRequestData 或 CachedRequestData；
6. speculative draft state 是否仍然有效。

如果 preemption 发生在 speculative verify 的中间，未确认的候选不能作为恢复后的 accepted prefix。恢复必须使用最近一个已确认的逻辑 frontier。

### 9. preemption 与异步 output 的危险窗口

下面的顺序是不安全的：

~~~text
submit batch A
  -> 还未完成
  -> scheduler 释放 A 的 block
  -> block 被 request B 复用
  -> batch A output 写回
~~~

正确做法是让 A 的 output future/stream dependency 到达安全边界，再释放或复用 block；或者由 backend/runner 保证未完成 work 与逻辑 request 的资源隔离。EngineCore 的 in-flight bookkeeping 和 stale identity 检查就是为这个窗口服务的。

### 10. P/D disaggregation 的职责拆分

prefill/decode disaggregation 把 prompt prefill 和 decode execution 放到不同实例、worker 或阶段。其核心不是“两个 scheduler 共享同一个 Request 对象”，而是通过 KV connector 传递可消费的 KV 资源和元数据。

~~~
Prefill worker
  -> prompt forward
  -> KV 写入本地/远端 cache
  -> connector store/export
  -> metadata + block identity

Decode worker
  -> 请求 KV connector load/lookup
  -> WAITING_FOR_REMOTE_KVS
  -> remote KV ready
  -> schedule decode token
  -> target forward/sample
~~~

相关代码和文档入口包括：

- docs/features/disagg_prefill.md；
- vllm/v1/core/kv_cache_manager.py 的 connector lookup/allocate；
- scheduler 的 WAITING_FOR_REMOTE_KVS 分支；
- KV connector 的 begin/load/finished hook；
- worker/model runner 的 external KV 处理。

### 11. P/D 中的 ownership

P/D 场景要区分三个 owner：

| 对象 | 产生者 | 消费者 | 完成证据 |
| --- | --- | --- | --- |
| prompt KV | prefill worker | decode worker | connector store + remote visibility |
| metadata | connector/prefill | decode scheduler | load/lookup 返回状态 |
| decode KV | decode worker | 后续 decode step | local block validity/cache event |

远端 KV 已写入并不代表 decode worker 已经可读。需要 connector load 完成、block state 更新和 scheduler 重新计算 frontier。反过来，decode worker 释放本地 block 也不应删除仍被远端共享的 cache，除非 connector 的引用计数/生命周期允许。

### 12. remote KV 等待与重新调度

当本地 block 不够但远端可能存在 prompt KV 时，request 可以进入等待 remote KV 的状态：

~~~text
waiting request
  -> connector lookup
  -> remote hit but not ready
  -> WAITING_FOR_REMOTE_KVS
  -> connector finished event
  -> update block state
  -> re-run admission/schedule
~~~

等待期间 request 不能消耗普通 decode token budget，也不能被当作已经拥有有效 KV。完成 hook 后必须重新做 cache hit、block allocation 和 token budget 计算。

### 13. DP/TP/PP 与 speculative 的交叉

并行配置会改变 speculative 的提交形状：

- TP：draft/target logits 或 attention 可能在多个 rank 上分片；
- PP：draft/target 的 hidden state 需要按 pipeline stage 传输；
- DP：不同 rank 的 request 数不同，需要 dummy wave 或同步；
- P/D：prefill 和 decode 的 rank/worker 可能完全不同。

因此 accepted count 的可见时刻可能晚于某个单独 rank 的 kernel 完成。只有聚合结果和必要的 communication handle 都 ready，EngineCore 才能进入 scheduler update。

### 14. 资源回收矩阵

| 路径 | 用户输出 | Request 状态 | 本地 KV | 远端 KV |
| --- | --- | --- | --- | --- |
| accepted | 追加 accepted token | RUNNING 或 FINISHED | 保留有效 prefix | 按 connector 规则保留 |
| rejected | 不交付 rejected token | 继续 RUNNING | 回收/覆盖临时位置 | 不应写入无效 cache |
| preempted | 暂不增加输出 | WAITING/可恢复 | 解绑或释放 | 可能继续由远端持有 |
| aborted | 丢弃未交付 output | FINISHED/ABORTED | 释放 | 取消或减少引用 |
| remote wait | 没有新 output | WAITING_FOR_REMOTE_KVS | 保留必要本地 state | 等待 load 完成 |

### 15. 验证路径

静态阅读和测试时，按场景分别验证：

- speculative：accepted/rejected count、draft state、stop/grammar；
- preemption：KV 不足时的 victim、恢复后的 cache hit、request output 不重复；
- P/D：远端 KV lookup/load/finished hook、WAITING_FOR_REMOTE_KVS；
- DP/PP：空 rank 的 dummy wave、collective 顺序、output 聚合；
- abort：异步 output 到达后不会交付给新 request。

可优先查看 tests/v1/spec_decode、tests/v1/kv_offload、tests/v1/worker，以及 docs/features/disagg_prefill.md 和 docs/features/speculative_decoding/README.md。当前环境没有执行这些测试或启动多 GPU/P-D 运行。

### 16. 源码定位

- speculator：vllm/v1/worker/gpu/spec_decode/speculator.py:74-290；
- speculative runner：vllm/v1/worker/gpu/model_runner.py:2322-2479；
- scheduler draft update：vllm/v1/core/sched/scheduler.py:3049-3095；
- preemption：vllm/v1/core/sched/scheduler.py:1831-1877；
- request status：vllm/v1/request.py:427-475；
- KV connector/cache：vllm/v1/core/kv_cache_manager.py:342-535；
- block lifetime：vllm/v1/core/sched/scheduler.py:3150-3284；
- P/D 文档：docs/features/disagg_prefill.md。

这三条路径的共同检查点是“逻辑 frontier 是否只由已确认结果推进，物理 block 是否等到异步 work 安全后复用”。它们的实现细节可能随 backend 变化，但 ownership 和完成边界必须保持。
