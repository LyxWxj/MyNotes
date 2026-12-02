## 请求准入与 frontend 状态

这一页把“请求还没有进入 scheduler 之前发生什么”讲清楚。这里的 RequestState 不是 vllm/v1/request.py 里的 scheduler Request；前者属于 frontend，后者属于 EngineCore。

### 1. LLM.generate 的公共语义

LLM.generate() 在 vllm/entrypoints/llm.py:431-495：

~~~text
generate(prompts, sampling_params, ...)
  -> 检查 runner_type == generate
  -> None sampling params -> get_default_sampling_params()
  -> _run_completion(...)
       -> 批量标准化 prompts / params / LoRA / priority
       -> 为每条输入分配 request id
       -> LLMEngine.add_request(...)
       -> 反复 LLMEngine.step()
       -> 收集完成的 RequestOutput
       -> 按输入顺序返回
~~~

generate() 的 API 文档说，多个 prompt 会作为一个 batch 交给 engine；“自动 batching”不是 frontend 一次性把所有 token 送进 GPU，而是把请求逐个 admission 到 EngineCore，之后由 Scheduler 按 token 和 KV 容量重组 batch。

enqueue() 在 llm.py:497-545 只入队并返回 request IDs；wait_for_completion() 在 llm.py:562-585 负责调用 _run_engine() 消费当前队列。这个接口适合区分“请求已被 frontend 接收”和“引擎已产生最终输出”。

### 2. LLMEngine.add_request 的四个动作

LLMEngine.add_request() 在 vllm/v1/engine/llm_engine.py:231-321：

1. 检查外部 request_id 类型和 EngineCoreRequest 的 ownership；
2. 如果输入是 raw prompt/EngineInput，调用 InputProcessor.process_inputs()；
3. 注册 LoRA、应用 watermark、分配内部 request ID；
4. 先更新 OutputProcessor，再调用 EngineCoreClient.add_request()。

最后一点决定了错误处理：frontend 已经知道 request，但 EngineCore 可能因为 pause、shutdown、KV connector 或 validation 拒绝它。OutputProcessor 需要保留这条 request state，直到它收到正常输出、error 或 abort。

对于 n == 1，LLMEngine 只建立一个 RequestState；对于 n > 1，它建立 ParentRequest，并把 sampling params fan-out 到 child requests。parent 负责把多个 child 的结果重新组合，EngineCore 看到的是 child request ID，而不是把 n 当作一个 GPU row。

### 3. InputProcessor：从 prompt 到 EngineCoreRequest

InputProcessor 在 vllm/v1/engine/input_processor.py:41-84 初始化时保存 model/cache/scheduler/spec/structured-output 配置，并创建 process_inputs_async。后者通过 renderer 的线程池运行 blocking tokenization 和 multimodal preprocessing。

process_inputs() 在 input_processor.py:367 起，核心阶段是：

~~~text
process_inputs(request_id, prompt, params, ...)
  -> _validate_params(params, supported_tasks)
  -> _validate_lora(lora_request)
  -> 校验 data_parallel_rank
  -> raw Prompt:
       parse_model_prompt()
       renderer.render_cmpl()/render_chat()
  -> split_enc_dec_input(engine_input)
  -> current_platform.validate_request()
  -> _validate_model_inputs()
  -> 提取 prompt_token_ids / prompt_embeds / mm_features
  -> 组装 EngineCoreRequest
  -> assign_request_id() 前保留 external_req_id
~~~

输入可能是纯 token IDs、prompt embeds、encoder-decoder 分离输入或 multimodal input。InputProcessor 负责验证和结构化，Scheduler 不再负责 tokenizer 或 chat template。

### 4. request ID 的双层映射

assign_request_id() 会把用户给的 ID 放进 external_req_id，再默认生成带随机后缀的内部 request_id。OutputProcessor 维护：

| 状态 | 作用 |
| --- | --- |
| request_states[internal_req_id] | 当前 frontend output/detokenizer/queue |
| external_req_ids[external_id] | 一个外部 ID 对应的一个或多个内部 child |
| parent_requests[parent_id] | n>1 的 child 生命周期 |
| Request.request_id | EngineCore/Scheduler 的内部 key |

用户调用 abort(external_id) 时，OutputProcessor 可以展开到多个内部 child；EngineCore 只收到内部 IDs。反过来，EngineCoreOutput 只带内部 ID，OutputProcessor 再恢复外部 API 语义。

### 5. scheduler Request 的输入边界

EngineCore.add_request() 在 vllm/v1/engine/core.py:553-598 接收的已经是 vllm/v1/request.py:63 的 Request，而不是 frontend 的 EngineCoreRequest。它会：

~~~text
EngineCoreClient preprocess
  -> EngineCoreRequest
  -> EngineCore.add_request()
       -> Request.from_engine_core_request(...)
       -> scheduler.add_request(request)
       -> if abort_immediately:
              scheduler.finish_requests(...)
~~~

EngineCore 会检查 pooling task、kv_transfer_params、ec_transfer_params 是否有对应 connector。没有 connector 时只发 warning，request 仍可继续，只是 transfer 参数被禁用。

### 6. Request 里哪些字段是 scheduler 的事实

Request.__init__() 在 vllm/v1/request.py:65-260，关键字段可以按阶段分组：

| 字段 | 语义 | 更新者 |
| --- | --- | --- |
| prompt_token_ids / prompt_embeds | 输入 payload | admission，streaming update |
| output_token_ids | 已提交到逻辑输出的 token | Scheduler.update_from_output |
| num_computed_tokens | scheduler 的逻辑 frontier | schedule/update/spec rollback |
| num_in_flight_tokens | 已提交但尚未消费 output 的 token | schedule/update |
| num_output_placeholder_steps | 异步/Spec 输出占位 | schedule/update |
| last_sched_seq | 最近一次 schedule 的 fence 序号 | schedule/free |
| spec_token_ids | 下一轮要验证的 draft | worker postprocess/scheduler |
| status | WAITING/RUNNING/PREEMPTED/finished | Scheduler |
| kv_transfer_params | connector 的 transfer context | admission/scheduler/connector |
| streaming_input / input_chunk_queue | 可恢复输入流 | frontend 和 scheduler |

num_tokens_with_spec 和 get_max_cache_hit_length() 在 request.py:342-382。前者把 draft token 纳入可调度长度，后者保留最后一个 token 作为重新计算边界，避免 prefix hit 把最后一个需要 logits 的位置当成已经完成。

### 7. AsyncLLM.add_request 的输入分支

AsyncLLM.add_request() 在 vllm/v1/engine/async_llm.py:411-560：

| 输入类型 | 处理方式 | 是否阻塞 event loop |
| --- | --- | --- |
| EngineCoreRequest | 直接复用并校验 | 否 |
| 已渲染 EngineInput | process_inputs() | 否 |
| raw prompt | await process_inputs_async() | tokenization 在 renderer thread pool |
| AsyncGenerator[StreamingInput] | _add_streaming_input_request() | 首段和后续 chunk 分开 admission |

方法先检查 engine 是否 dead、tracing、pooling 和 prompt_logprobs 兼容性，再分配内部 ID、启动 output_handler、创建 RequestOutputCollector，最后把 request 加到 OutputProcessor 和 EngineCore。

### 8. streaming input 的两层队列

Streaming input 同时存在两个 queue：

1. frontend 的 input_chunk_queue：后续 prompt chunk 尚未应用，或者当前 chunk 仍在输出；
2. EngineCore 的 scheduler waiting/running queue：当前已确认的 token 输入是否等待 KV 和 model execution。

OutputProcessor._update_streaming_request_state() 在 output_processor.py:687 起会区分：

~~~text
resumable=True
  -> apply immediately if previous chunk finished
  -> otherwise append StreamingUpdate to input_chunk_queue

resumable=False
  -> mark last chunk final
  -> if engine already finished, emit STREAM_FINISHED
  -> otherwise let current request finish before final close
~~~

因此一个外部 streaming session 可以只有一个稳定的内部 request ID，多个 input chunk 通过 update message 继续向同一 Request 追加，而不是创建全新的 KV context。

### 9. OutputProcessor 的 frontend state

OutputProcessor 在 output_processor.py:554-665。add_request() 在 L666-L730 建立 RequestState：

~~~text
OutputProcessor.add_request(request, prompt, parent, index, queue)
  -> if request_id exists:
       _update_streaming_request_state()
  -> else:
       RequestState.from_new_request(...)
       request_states[internal_id] = state
       parent_requests / external_req_ids 更新
       detokenizer / output queue 建立
~~~

RequestState 持有 tokenizer、detokenizer、stream interval、lora state、finish state 和 optional queue。它不持有 KV blocks，也不能决定下一次 GPU batch。

### 10. AsyncLLM.generate 的取消语义

AsyncLLM.generate() 在 async_llm.py:740-868：

~~~text
q = await add_request(...)
while not finished:
  out = q.get_nowait() or await q.get()
  yield out

CancelledError / GeneratorExit / validation error / unexpected error:
  await abort(q.request_id, internal=True)
finally:
  q.close()
~~~

abort() 在 async_llm.py:967-978 先让 OutputProcessor.abort_requests() 产生最终 abort output，再 await engine_core.abort_requests_async()。两边必须都做：只清 scheduler 会让 frontend queue 等不到结束；只清 frontend 会让 GPU/KV 仍继续消耗资源。

### 11. n>1 的 parent/child 状态

n>1 的处理链路是：

~~~text
external request id
  -> ParentRequest
  -> child request 0..n-1
       -> each has own internal id
       -> each enters Scheduler independently
       -> each may finish/abort at a different step
  -> OutputProcessor gathers child outputs
  -> parent-level RequestOutput returned
~~~

child scheduler request 的 KV prefix 可以相同，也可以因为 sampling state、LoRA、cache salt 不同而产生不同 hash。不要把 n>1 理解成“同一个 block table 加一个 batch 维度”；它是多 request 的 admission。

### 12. 准入失败的路径

失败可能发生在不同 owner：

| 失败位置 | 例子 | 需要清理 |
| --- | --- | --- |
| InputProcessor | 输入格式、LoRA、prompt embeds、平台约束 | renderer MM cache invalidation |
| EngineCore admission | paused/shutdown、pooling task、connector 缺失 | frontend RequestState、错误输出 |
| Scheduler admission | block capacity、priority policy、remote KV 未完成 | waiting state 或 error |
| worker execute | model/collective/CUDA error | EngineCore failed、所有 async queue |
| OutputProcessor | detokenize/stop parser | request state、child/parent mapping |

InputProcessor 在输入验证异常时会把已排入 renderer 的 multimodal cache miss hash 重新 invalidation（input_processor.py:367 起）。这一步属于 frontend cache cleanup，不能由 Scheduler 代替。

### 13. 这一页的验证入口

静态阅读后，适合用真实入口验证：

- tests/v1/streaming_input：同一 request 的 input chunk 和 final close；
- tests/v1/engine：LLMEngine add/abort/output processor；
- tests/v1/async_engine：AsyncLLM queue、取消和 EngineDeadError；
- tests/v1/entrypoints 或 OpenAI server 测试：外部 ID、n>1、stop string、streaming output；
- tests/v1/worker：EngineCoreRequest 到 SchedulerOutput 的真实构造。

本页没有执行这些测试，也没有启动 tokenizer 或服务。
