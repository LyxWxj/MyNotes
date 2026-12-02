## Runtime submit：从 SchedulerOutput 到设备工作

这一页只回答一个问题：scheduler 产生的计划怎样变成 GPU 上的一次 forward。提交阶段把 CPU 侧的 request/block 描述转换成 model runner 能消费的 batch，并把同步、通信、异步输出和资源回收安排好。submit 返回并不等于请求完成；完成要等 output future、CUDA/通信依赖和 scheduler update 全部可观察。

### 1. EngineCore.step 的提交边界

EngineCore.step 在 vllm/v1/engine/core.py:701-735 附近承担控制面编排：

~~~
Scheduler.schedule()
  -> SchedulerOutput
  -> executor.execute_model(scheduler_output)
  -> worker/model runner 返回 ModelRunnerOutput 或异步句柄
  -> EngineCore 保留 in-flight work
~~~

有 batch queue 时，vllm/v1/engine/core.py:746-871 会把输入和输出拆成更细的队列步骤。这里的队列只表达 EngineCore 当前有哪些工作可以提交或等待，不改变 scheduler 对 request 的 ownership。

提交阶段至少要保存以下关联：

| 关联 | 用途 |
| --- | --- |
| request ID -> batch row | 把 sampled token 对回 Request |
| request ID -> block table | 把 KV 写入和释放对回 block owner |
| scheduler output -> in-flight output | 拒绝旧 output 覆盖新 schedule |
| executor rank -> collective wave | 保持 TP/PP/DP 顺序 |
| async future -> completion callback | 在 worker 完成后进入 update |

### 2. Executor 把提交路由到 backend

Executor 抽象位于 vllm/v1/executor/abstract.py:55-316。它负责选择并调用 backend，通常不拥有 request 语义：

~~~
EngineCore
  -> Executor.execute_model(...)
  -> Worker / GPUWorker
  -> GPUModelRunner.execute_model(...)
~~~

UniProcExecutor 在 vllm/v1/executor/uniproc_executor.py:51-145 中直接调用本进程 worker；多进程或分布式 executor 则把同一计划发送给各 rank。collective_rpc 是控制面广播方式，不能理解为一次用户请求的输出；具体 forward 仍由 execute_model 完成。

Executor 的关键约束：

- 所有 rank 必须以相同顺序进入 collective；
- request 的 Python 对象不会直接跨 rank 共享；
- SchedulerOutput 中的 request/block 信息必须已经序列化为 worker 可消费的数据；
- execute_model 的返回值可能是立即可用的，也可能是 AsyncOutputFuture；
- backend 关闭时要释放 worker、通信组和 pending future。

### 3. GPUWorker 的设备生命周期

GPUWorker 在 vllm/v1/worker/gpu_worker.py 中分成几类操作：

| 阶段 | 代码位置 | 目的 |
| --- | --- | --- |
| memory profile | 724-892 | 测定可用显存与 KV cache 容量 |
| initialize | 937-1015 | 建立 device、model runner、cache |
| compile/warmup | 1055 之后 | 捕获 graph、预热 kernel、准备常量 |
| execute | 1501-1564 | 调用 model runner 做本步 forward |
| sample | 1493-1496 | 需要时执行采样或把采样路由到 runner |
| shutdown | 1864 之后 | 清理 worker 资源 |

profile 和 warmup 的结果影响 scheduler 可用的 block 数，但不会直接改变某个 Request 的 logical token frontier。显存 profile 结束后，KVCacheManager 才可以按 KV group 建立 block pool。

### 4. ModelRunner.execute_model 的前置顺序

GPUModelRunner 的主路径在 vllm/v1/worker/gpu/model_runner.py:1865-2020。可以分为四层。

#### 4.1 request state 同步

先处理 SchedulerOutput 中的状态变更：

~~~
finish/free finished requests
add scheduled_new_reqs
update scheduled_cached_reqs
处理 preempted request 与旧 state
~~~

add/update 把 CPU 侧的 Request 字段同步到 runner-side request state。新请求通常带完整的 NewRequestData；已有请求只带 CachedRequestData 的 token/block diff。这样可以避免每一步重复发送整个 prompt。

#### 4.2 block 写入安全操作

在 forward 前执行 block table 相关操作：

- new_block_ids_to_zero：清理新分配但可能包含旧内容的 block；
- kv_cache_block_copies：处理 copy-on-write 或 block table 变化；
- connector begin/load：准备远端或外部 KV；
- 检查 block table 与 token frontier 是否一致。

“清零完成”与“本次 forward 已经写入有效 KV”是两件事。zeroer 可以在当前 stream 或独立 stream 上排队，后续 attention 必须通过 stream/event 依赖保证不会读到旧数据。

#### 4.3 输入和 attention metadata

ModelRunner.prepare_inputs 在 model_runner.py:1494 附近构造 token、positions、slot mapping、query start locations 和 block tables。prepare_attention 在 1701 附近把这些字段转换为 attention backend metadata。

需要同时维护：

| 输入 | 来源 | 作用 |
| --- | --- | --- |
| token IDs/embeddings | NewRequestData 或 CachedRequestData diff | 本步模型输入 |
| positions | Request 的逻辑 token frontier | rotary/position embedding |
| seq_lens/query_lens | scheduler token budget | prefill/decode layout |
| block table | KVCacheManager 分配结果 | attention 读取 KV |
| slot mapping | token 到物理 KV slot | attention 写入 KV |
| spec metadata | draft token/accepted count | speculative verify |
| encoder metadata | multimodal/encoder cache | cross attention |

num_scheduled_tokens 只决定本步送入多少 token；positions 还要反映 request 的完整逻辑位置。chunked prefill、prefix cache 和 speculative decode 都可能让 token 数与 position 起点不同。

### 5. DP/TP/PP 同步

在输入真正进入模型前，runner 需要满足并行拓扑约束：

- TP rank 使用相同 batch shape 和 collective 顺序；
- PP rank 通过 send/recv 传递 hidden states 或 sampling 需要的数据；
- DP rank 即使没有真实 request，也可能参与 dummy wave；
- collective 前后的 stream/event 必须遵守设备顺序。

PP 的 send/recv handle 在 model runner 和 worker 的分支中保存。发送完成不一定代表接收端已经完成；handle 需要在正确的阶段 wait 或 poll。一个 rank 过早进入下一批会把 collective 顺序破坏，表现为 hang，而不是普通 request error。

### 6. forward、sampling 与 pooling

进入模型后大致顺序是：

~~~
prepare inputs
  -> model forward
  -> PP hidden-state transfer 或结果合并
  -> sampler / pooling head
  -> ModelRunnerOutput
~~~

GPUModelRunner.sample_tokens 与 execute_model 分开，原因是不同配置可能让采样在 runner、独立 sampler 或 structured output 路径完成。pooling 模型可以完成 forward 后直接返回 embedding/score，不产生 next token；EngineCore 仍要把本轮视为一次完成的 model step。

structured output/grammar 可能暂存 sampled token，直到 grammar state 更新后才决定是否向用户交付。不要把“模型已经采样”与“OutputProcessor 已经看到 token”混为同一边界。

### 7. speculative submit 的特殊形状

开启 speculative decoding 时，提交的 batch 可能包含：

1. target model 需要验证的 prompt/decode token；
2. draft model 产生的候选 token；
3. verify 所需的额外 positions 和 attention metadata；
4. 每个 request 的 draft token 数与 lookahead 数；
5. sampler 需要的 accepted/rejected 结果位置。

DraftModelSpeculator 位于 vllm/v1/worker/gpu/spec_decode/speculator.py:165-290。draft forward 与 target verify 可以在同一 worker 计划中有不同阶段，也可以由配置决定是否单独执行。scheduler 只负责提供允许的 draft/verify 数量，accepted 数由 worker output 返回后才确定。

### 8. AsyncOutput 与提交完成

异步输出对象在 vllm/v1/worker/gpu/async_utils.py:117-248。它通常封装：

- GPU 上的 sampled token/hidden state；
- CPU copy stream 或 transfer event；
- 需要等到的 CUDA event；
- PP/TP 通信完成条件；
- request row 与输出 tensor 的映射。

UniprocExecutor 的 AsyncOutputFuture 在 vllm/v1/executor/uniproc_executor.py:32-47。它让 EngineCore 在 worker 计算尚未完成时保留一个可轮询对象。

可以用下面的时间线区分三个状态：

~~~
t0  submit 调用 execute_model
t1  kernel/collective 已在 stream 上排队
t2  output future 可见，但 host tensor 可能仍在 copy
t3  copy/event ready，EngineCore 可以读取 token
t4  Scheduler.update_from_output，推进 Request 并释放可回收资源
~~~

t1 之后不能立即释放本 step 的 block。t2 之后也不能假设所有 GPU 写入已经完成。只有 t3 的输出依赖满足，update 才能安全读取结果。

### 9. stream、event 与 ticket 的职责

把设备同步对象按职责分开：

| 对象 | 保护的内容 | 所属层 |
| --- | --- | --- |
| compute stream | model forward、attention、sampler | GPUModelRunner |
| copy stream | device-to-host 的 output copy | async output |
| CUDA event | stream 间的完成依赖 | worker/backend |
| communication handle | PP/TP send/recv 或 collective | parallel backend |
| Python future | host 轮询与 callback | Executor/EngineCore |
| request/block ticket | 逻辑 ownership 与 update 配对 | scheduler |

Python future ready 只说明 host 侧对应的 completion 条件满足；它不是 KV block 的逻辑完成票据。request ticket 也不能替代 CUDA event。

### 10. CUDAGraph 与 eager 路径

ModelRunner 的 batch shape、token 数和特定模型配置可能决定走 CUDAGraph 或 eager。graph replay 需要固定的静态 buffer 与 shape bucket，eager 路径允许更灵活的 chunk/spec/structured output。

两条路径都必须遵守同一个契约：

- block table 与 slot mapping 指向本轮有效 block；
- output row 能映射回 request ID；
- forward 完成后 output future 的依赖可观察；
- scheduler update 能区分 prompt、decode、spec verify 和 pooling 输出。

性能路径的 graph capture 不改变 scheduler 的 ownership；调试时应先确认逻辑 frontier 和 block table，再看 graph/eager 差异。

### 11. 没有 forward 的提交

某些 step 可能只处理控制面工作：

- connector 完成远端 KV load；
- abort/finish 触发 worker state cleanup；
- block zero/copy 需要先于下一次 forward 排队；
- DP/PP 需要 dummy wave；
- pooling 或特殊 runner 有独立执行路径。

因此 EngineCore 的“提交”不总是一次标准 token forward。判断是否可跳过执行，要结合 SchedulerOutput 是否有 scheduled token、connector metadata、lifecycle updates 和并行同步要求。

### 12. 提交侧失败

提交错误一般分为：

| 失败 | 典型位置 | 后续动作 |
| --- | --- | --- |
| 输入 shape 不一致 | prepare_inputs / attention metadata | 把 request 标记失败，避免部分更新 |
| block table 越界 | block pool / runner | 停止本 step，保持 ownership 可追踪 |
| collective 顺序错误 | TP/PP/DP backend | 可能表现为 hang，需要按 rank 查日志 |
| CUDA kernel 错误 | model forward | EngineCore 进入 error/shutdown |
| output copy 未完成 | AsyncOutput | 继续等待，不能读取未完成 host tensor |
| stale request state | add/update/free 顺序 | 丢弃旧 work 或显式报错，禁止覆盖新 state |

不要在 submit 失败时直接把所有 block 当作可复用。若 kernel 或 copy 可能仍在运行，应先执行 backend 的同步/关闭协议，再由 scheduler/manager 进行资源回收。

### 13. 提交侧源码定位

- EngineCore step：vllm/v1/engine/core.py:701-871；
- executor：vllm/v1/executor/abstract.py:55-316、vllm/v1/executor/uniproc_executor.py:32-145；
- GPU worker：vllm/v1/worker/gpu_worker.py:937-1015、1501-1564；
- model runner：vllm/v1/worker/gpu/model_runner.py:1286-1410、1494-2020；
- async output：vllm/v1/worker/gpu/async_utils.py:117-248；
- speculative runner：vllm/v1/worker/gpu/spec_decode/speculator.py:74-290；
- PP/TP/DP 的通信分支分布在 worker、executor 和 model runner 的并行路径中。

本页描述的是静态调用链，没有在当前环境运行 CUDA kernel、CUDAGraph 或分布式 collective。要验证 submit，应记录 SchedulerOutput、runner 输入 shape、rank 顺序和 AsyncOutput 的 ready 时间，而不能只看最终生成文本。
