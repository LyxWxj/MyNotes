## Runtime update：从设备结果到用户可见输出

submit 之后，系统不能直接把 worker 返回值当成最终结果。update 阶段要先确认异步依赖已完成，再把 sampled/accepted token 对回 Request，更新 scheduler 的逻辑 frontier，处理 stop/abort/grammar/connector，最后由 EngineCoreOutput 和 OutputProcessor 变成流式或非流式响应。

### 1. 完成链有三个层次

一次成功的 decode step 至少经过三条边界：

~~~text
设备完成
  -> AsyncOutput / future 可读
  -> Scheduler.update_from_output()
  -> EngineCoreOutput
  -> OutputProcessor / detokenizer
  -> 用户响应
~~~

这几条边界不必在同一个线程或同一个时间点发生：

| 边界 | 主要 owner | 可以观察到什么 |
| --- | --- | --- |
| device completion | GPU stream、通信 backend、copy stream | output tensor 已经可安全读取 |
| scheduler update | EngineCore/Scheduler | Request frontier、KV owner、finished 状态 |
| user delivery | AsyncLLM、OutputProcessor、server | text、token、finish reason、usage |

设备已经完成但 scheduler 尚未 update 时，request 仍然占用本 step 的逻辑和物理资源。scheduler 已经 update 但 detokenizer 尚未 flush 时，用户仍可能看不到新文本。

### 2. EngineCore 等待和读取 output

EngineCore 的等待路径在 vllm/v1/engine/core.py:1942-2003 附近，负责处理 in-flight output、client request 和 control message。典型流程是：

~~~text
poll input / pending work
  -> 检查 worker output future
  -> future ready 后取 ModelRunnerOutput
  -> 处理 abort 或 error
  -> Scheduler.update_from_output
  -> 生成 EngineCoreOutput
~~~

如果 future 尚未 ready，EngineCore 可以继续处理允许的输入或等待下一个事件，但不能读取未完成的 host tensor，也不能把本 step 的 block 交给下一批 request。

输出句柄可能来自：

- UniProcExecutor 的同步返回；
- AsyncOutputFuture；
- 多进程 client 的输出队列；
- PP/TP 通信完成后的聚合结果。

不同 backend 的传输方式不同，update 的语义必须保持一致：每个 output 只能对应一个已提交的 scheduler plan。

### 3. Scheduler.update_from_output 的入口

Scheduler.update_from_output 位于 vllm/v1/core/sched/scheduler.py:2334-2660。进入前通常需要有本轮的 schedule 记录或可识别的 request ID。update 先建立本轮结果与请求的映射，再分别处理：

1. worker/connector 错误；
2. request 是否仍然存在；
3. speculative accepted/rejected 数；
4. generated token 和 num_computed_tokens；
5. stop/finished 状态；
6. KV block/cache event；
7. 下一轮可调度的 waiting/running 状态。

它不是简单的字典赋值。旧 output、已 abort request、被抢占后重新使用的 request ID，都可能在这里出现，因此 update 必须检查 identity 和当前生命周期。

### 4. 请求 identity 与 stale output

request ID 通常是逻辑 key，但 ID 是否可重用取决于请求生命周期管理。一个安全的 update 需要确认：

| 检查 | 目的 |
| --- | --- |
| output request ID 存在 | 防止写入已释放的 request |
| request 仍处于本轮 in-flight 状态 | 防止旧 step 覆盖新 step |
| scheduler generation/计划匹配 | 防止抢占恢复后的 stale output |
| block table 尚未被复用 | 防止旧 KV 结果写入新 owner |
| output row 与 request row 一致 | 防止 batch compact 后错位 |

如果请求已经被用户 abort，worker 可能仍有一个异步 output。正确行为是让它完成到可安全回收的边界，再丢弃用户可见 token，不能把 token 交给新请求。

### 5. 普通 decode 的计数推进

没有 speculative 时，可以用下面的逻辑关系理解 update：

~~~text
scheduled tokens
  -> model forward
  -> sampled token
  -> append token to Request output
  -> num_output_tokens += accepted count
  -> num_computed_tokens += tokens whose KV is now valid
~~~

其中 scheduled token 数和 sampled token 数不是一一相等：

- prompt prefill 可以 scheduled 多个 token，但不产生用户输出；
- chunked prefill 的最后一个 token 可能在下一步才进入 decode；
- pooling 结果没有 next token；
- grammar 或 connector 可以让结果延迟到下一阶段。

update 需要根据 worker output 的具体 phase 和 request 类型推进对应字段，不能用一个全局加一替代。

### 6. speculative update 的接受与拒绝

speculative decode 的 worker output 可能带有 draft token、target verification 结果、accepted count、rejected token 或 fallback token。update 的逻辑可以概括为：

~~~text
读取 target verify 结果
  -> 确定 accepted prefix
  -> 只把 accepted token 追加到 Request
  -> rejected suffix 回滚逻辑 frontier
  -> 根据 accepted 数更新 KV 可用长度
  -> 按新的 draft state 准备下一轮
~~~

accepted token 才进入用户输出语义。被拒绝的 draft token 可能曾经占据 model runner 的临时位置，但不能继续作为 request 的有效 generated token。

update_draft_token_ids() 位于 scheduler.py:3049-3095 附近，负责把 worker/采样侧的 draft state 与 scheduler 的下一轮计划对齐。它的职责是更新后续 proposal，不是把 rejected token 伪装成已生成 token。

### 7. KV validity 与 block 释放

forward 完成后，KV block 的处理通常分为：

1. 把本轮成功写入的 block 标记为可缓存或可继续使用；
2. 生成 prefix cache/cache event；
3. 对 finished/aborted/preempted request 释放仍由 request 持有的 block；
4. 对 connector 触发 store/finished hook；
5. 把可复用 block 放回 BlockPool 的 free/evict 结构。

num_computed_tokens 可以推进，并不代表整个 request 已经完成；只有 request 的逻辑输出和 stop 条件满足时，才进入 finished 处理。

如果 output 失败或 kernel 报错，不能把本轮 block 当成有效 cache。failure path 应保留足够的信息来清理 worker state、撤销 connector 状态，并避免污染 prefix cache。

### 8. finished、stop 与 abort

Request 完成可能来自不同原因：

| 原因 | 触发者 | 用户侧 finish reason | 资源动作 |
| --- | --- | --- | --- |
| EOS | sampler/output processor | stop | 记录最后 token 并释放 |
| length limit | scheduler/processor | length | 截断后释放 |
| stop token/string | output processor | stop | 可能裁掉 stop 字符串 |
| user abort | AsyncLLM/EngineCore | abort 或 cancelled | 丢弃未交付输出并释放 |
| grammar failure | structured output | error | 终止并报告错误 |
| worker error | backend | error | 关闭或重建 backend |

Scheduler.finish_requests 在 scheduler.py:3150-3218 附近负责把逻辑完成传递到 block free。EngineCore.abort_request 只改变控制面状态；若 worker 已经提交，仍需等安全的 output/update 边界。

### 9. OutputProcessor 是另一个状态机

OutputProcessor 位于 vllm/v1/engine/output_processor.py:554-731 之后。它维护 request 的用户输出状态，常见工作包括：

- 把 output token 追加到已生成序列；
- 调用 detokenizer 更新可显示文本；
- 处理 skip special tokens、spaces 和 stop string；
- 根据 sampling 参数形成 logprobs/top logprobs；
- 生成 streaming delta 或最终 completion；
- 记录 finish reason、usage 和 request metrics。

它不拥有 GPU KV block，也不负责决定 scheduler 的 token budget。EngineCoreOutput 已经包含请求的运行结果，但 OutputProcessor 可能因为 detokenization 缓冲、stop string 跨 token 匹配或 structured output 约束而暂不交付。

### 10. detokenizer 的可见性边界

Detokenizer 位于 vllm/v1/engine/detokenizer.py:115-225。增量 decode 的困难在于一个 token 可能只构成半个 UTF-8 字符、合并词片段或 stop string 前缀。因此：

~~~text
new token
  -> detokenizer.update()
  -> 可见文本增加，或继续缓冲
  -> get_output() 交给 OutputProcessor
~~~

generated token count 已增加与 visible text 已增加可以不同。流式 API 的 flush 策略必须尊重 detokenizer 的安全边界，否则会输出乱码或把 stop string 的前缀提前暴露。

### 11. AsyncLLM 的 output handler

AsyncLLM 的输出 handler 在 vllm/v1/engine/async_llm.py:870-978 附近。它把 EngineCore client 的 output queue 和用户 async generator 连接起来：

~~~text
EngineCore output
  -> AsyncLLM output handler
  -> OutputProcessor.process_outputs()
  -> per-request queue / async generator
  -> caller receives delta
~~~

如果一个 request 有多个 n 或 best-of 分支，handler 要保持每个 completion 的索引和 finish state。一个 completion 完成不一定代表整个 request 结束；只有所有需要的分支和资源都处理完，request 才可以完全回收。

### 12. streaming input 与 update

AsyncLLM.add_request 支持异步输入队列时，prompt token 可能在 request 已经 admission 后继续到达。update 要区分：

- scheduler 已经计算完的前缀；
- 新追加但尚未 schedule 的输入；
- worker 已经看到的 token；
- detokenizer 已经交付的输出。

追加输入不能直接修改已经提交的 batch buffer。下一轮 schedule 应根据新的 num_tokens 和逻辑 frontier 重新产生 CachedRequestData 或相应的 input diff。

### 13. output error 和重试边界

EngineCore 读取 output 时可能遇到：

| 情况 | 可否重试 | 原因 |
| --- | --- | --- |
| future 尚未 ready | 可以等待 | 没有失败 |
| transient connector wait | 可以重新 schedule | 逻辑 request 未失败 |
| stale output | 丢弃旧结果 | 不能重复推进 frontier |
| OOM/显存错误 | 通常不能自动重试 | 物理状态可能不完整 |
| CUDA illegal access | 必须进入 error/shutdown | 继续使用 context 不安全 |
| output decode error | 按 request 失败 | 不应伪造 token |

重试必须重新建立计划和 block ownership。直接重复调用 OutputProcessor 会造成重复 token 或错误 usage。

### 14. 一次 step 的字段核对

调试 update 时，建议把同一 request 的下列字段并排记录：

| 阶段 | 观察字段 |
| --- | --- |
| schedule | num_scheduled_tokens、block table、phase |
| submit | batch row、slot mapping、future/handle |
| worker output | sampled/accepted token、finish flags、error |
| scheduler update | num_computed_tokens、num_output_tokens、status |
| KV release | finished/preempted IDs、free blocks、cache event |
| user delivery | visible text、completion index、finish reason |

任何一个字段提前变化都应被视为风险信号。例如 output text 增加而 scheduler frontier 没变，或者 block 已 free 但 output future 未完成，都说明 ownership 边界被打破。

### 15. 源码与验证入口

- EngineCore 等待与请求处理：vllm/v1/engine/core.py:1942-2003、2185-2290；
- scheduler update/finish：vllm/v1/core/sched/scheduler.py:2334-2660、3150-3284；
- output contract：vllm/v1/core/sched/output.py:241-325；
- OutputProcessor：vllm/v1/engine/output_processor.py:554-731；
- detokenizer：vllm/v1/engine/detokenizer.py:115-225；
- AsyncLLM output handler：vllm/v1/engine/async_llm.py:870-978；
- abort/cancel：vllm/v1/engine/llm_engine.py:226-229、vllm/v1/engine/async_llm.py:967-978。

本页没有启动 server、执行真实采样或验证 CUDA event。当前结论来自源码静态阅读；真实验证需要同时检查 scheduler 状态、worker output 和最终流式事件。
