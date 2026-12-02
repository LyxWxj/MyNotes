## EngineCore、client 与 transport

这一页把 frontend 与 inner loop 之间的 transport 单独拉出来。这样读 scheduler 时不会把 ZMQ queue、EngineCore input queue、GPU future 混成一种“队列”。

### 1. Client factory：三种调用形态

EngineCoreClient.make_client() 在 vllm/v1/engine/core_client.py:111-183 根据 multiprocess_mode 和 asyncio_mode 选择实现：

| client | EngineCore 所在位置 | frontend 调用 | 输出读取 |
| --- | --- | --- | --- |
| InprocClient | 当前 Python 进程 | 直接调用 core.add_request | core.step_fn() 返回 |
| SyncMPClient | 后台 EngineCore 进程 | ZMQ send | blocking output queue |
| AsyncMPClient | 后台 EngineCore 进程 | await send | asyncio queue/task |

asyncio_mode=True 且 multiprocess_mode=False 会直接拒绝；当前实现不支持“同进程但 asyncio EngineCore”。

### 2. InprocClient 的同步边界

InprocClient 的核心方法在 core_client.py:392-455：

~~~text
add_request(request)
  -> preprocess_add_request(request)
  -> EngineCore.add_request(request)

get_output()
  -> outputs, model_executed = engine_core.step_fn()
  -> engine_core.post_step(model_executed)
  -> save last_step_model_executed
  -> return output for engine index 0

abort_requests(ids)
  -> engine_core.abort_requests(ids)
~~~

get_output() 返回前已经经过 step_fn；但 step_fn 内部是否使用 AsyncOutput、batch queue 或 PP send，仍由 EngineCore/worker 负责。Inproc 只消除了 transport latency，没有改变 scheduler 的状态机。

### 3. SyncMPClient 的输入和输出队列

SyncMPClient 在 core_client.py:988-1110 创建 output socket 线程。其 process_outputs_socket() 负责：

1. 接收 EngineCore output frame；
2. 解码 EngineCoreOutputs、utility output 或异常；
3. 把结果放进 outputs_queue；
4. 记录 ENGINE_CORE_DEAD 和 wave-complete 状态；
5. 让 get_output() 在前台线程重新抛出后台异常。

get_output() 在 core_client.py:1063-1073 是阻塞式的；如果 output socket 线程先发现异常，异常会沿 output queue 传到调用者。add_request() 和 abort_requests() 只负责发送消息：

~~~text
SyncMPClient.add_request
  -> preprocess_add_request
  -> _send_input(ADD, request)
  -> if DP, mark engines_running / current wave

SyncMPClient.abort_requests
  -> _send_input(ABORT, request_ids)
~~~

所以 send 成功只说明 control message 已进入 transport，不说明 scheduler 已经处理 request。

### 4. AsyncMPClient 的 output task

AsyncMPClient 在 core_client.py:1184-1390。第一次需要输出或添加请求时，_ensure_output_queue_task() 启动 process_outputs_socket() 协程：

~~~text
_ensure_output_queue_task()
  -> create_task(process_outputs_socket())
  -> receive ZMQ frames asynchronously
  -> decode output / utility / exception
  -> await output_queue.put(...)

get_output_async()
  -> ensure task
  -> await output_queue.get()
  -> re-raise stored EngineCore exception

add_request_async()
  -> ensure task
  -> send ADD frame

abort_requests_async()
  -> send ABORT frame
~~~

AsyncLLM 的 per-request queue 不在这个 client 中。client 只知道 EngineCoreOutputs；OutputProcessor 再按 req_id 把结果分发到各个 RequestOutputCollector。

### 5. EngineCoreProc 启动

EngineCoreProc.run_engine_core() 在 vllm/v1/engine/core.py:1642-1775，负责在后台进程内：

1. 初始化 distributed environment 和 DP rank；
2. 构造 EngineCoreProc 或 DPEngineCoreProc；
3. 启动 input/output socket 线程；
4. 发送 ready response；
5. 进入 run_busy_loop()；
6. 在 shutdown 或异常时 drain、abort、释放 executor。

后台进程有自己的 Python heap、model executor、Scheduler、KV block metadata 和 GPU context。frontend 传入的 EngineCoreRequest 需要满足 msgspec/pickle/NumPy frame 的跨进程传输约束；不能假设 frontend 的 Request 对象被共享。

### 6. 输入 socket 到 input queue

process_input_sockets() 在 core.py:2185-2290。它的责任是 transport，不是调度：

~~~text
ZMQ input socket
  -> decode request type and payload
  -> ready handshake / client index
  -> ADD: preprocess message -> input_queue.put((ADD, request))
  -> ABORT: input_queue.put((ABORT, ids))
  -> UTILITY: input_queue.put((UTILITY, call))
  -> invalid request: output validation error
  -> MM cache miss / frame error: return error without scheduler admission
~~~

真正改变 Scheduler 的函数是 EngineCore._handle_client_request()（core.py:1971-2003）：

- ADD 先检查 shutdown/pause，再调用 EngineCore.add_request；
- ABORT 调用 EngineCore.abort_requests；
- UTILITY 在 EngineCore 内反射调用，结果回到 output queue；
- EXECUTOR_FAILED 直接让 engine core 失败。

input_queue 的 FIFO 只约束控制消息到达 EngineCore 的顺序。GPU step 运行期间，_wait_for_output() 可能把一部分 message 延后；因此“消息先发送”不代表“状态先更新”。

### 7. output socket 到 frontend

process_output_sockets() 在 core.py:2292 起，读取 EngineCore.output_queue，按 client index 和 output type 编码发送。输出内容包含：

| 输出 | 典型来源 | frontend 消费者 |
| --- | --- | --- |
| EngineCoreOutput | Scheduler.update_from_output | OutputProcessor |
| EngineCoreOutputs.scheduler_stats | Scheduler stats | LLMEngine / logger |
| utility output | EngineCore utility call | API/control caller |
| ENGINE_CORE_DEAD | worker/executor failure | AsyncLLM / server error path |

输出 queue 里的 object 是已由 scheduler 生成的 CPU-side message；它仍可能包含 connector metadata 或 request status，但它不再拥有 GPU tensor 的访问权。

### 8. EngineCore busy loop

run_busy_loop() 在 core.py:1801-1812：

~~~text
while _handle_shutdown():
  _process_input_queue()
  publish pending client/DP counts
  _process_engine_step()
  publish counts / wave completion
~~~

_process_input_queue() 在 core.py:1827-1860：

1. 先处理 deferred inputs；
2. 如果没有 scheduler work，阻塞等待新的 input；
3. 一次取出当前可见的 ADD/ABORT/UTILITY；
4. 将 request 交给 _handle_client_request；
5. 对 DP wave 维护 start/wave-complete 约束。

_process_engine_step() 在 core.py:1869-1887：

1. watchdog feed；
2. 调用 step_fn；
3. 将每个 engine output 放入 output_queue；
4. 调用 post_step()，例如读取 worker draft tokens；
5. scheduler 有请求但没有执行 token 时，短暂 sleep，避免 tight loop。

### 9. shutdown state 和输入拒绝

_handle_shutdown() 在 core.py:1894-1940 会区分：

| 状态 | 新 ADD | 旧请求 | 退出条件 |
| --- | --- | --- | --- |
| RUNNING | 接受 | 正常推进 | 外部 shutdown |
| SHUTDOWN_REQUESTED | 拒绝 | abort 或 drain，按 pause/shutdown 策略 | scheduler、batch queue、connector 无工作 |
| SHUTDOWN | 不接受 | 不再调度 | 资源清理完成 |

输入在 shutdown 期间被拒绝时，OutputProcessor 仍需要收到一个错误/finished 结果，否则 async generate() 会一直等待自己的 queue。

### 10. wait for output 的控制面优先级

EngineCoreProc._wait_for_output() 在 core.py:1942-1969。future 如果支持 poll/wait_briefly，代码会在短暂窗口内：

~~~text
future not ready
  -> poll pending input
  -> ADD / ABORT / FAIL / WAKEUP 立即处理
  -> 其他控制消息进入 deferred_inputs
  -> 超过 spin deadline 后等待 future
future ready
  -> future.result()
~~~

这解释了两个行为：

1. client abort 可以在旧 GPU batch 完成前进入 Scheduler，旧 output 后续会按 request identity、finished status 和 stale token 规则丢弃；
2. utility 或新 request 不一定在同一个 GPU step 内生效，它们先被接收，再在 safe point 参与下一次 schedule。

### 11. DP wave 和 dummy batch

LLMEngine.has_unfinished_requests_dp() 在 llm_engine.py:202-217 做跨 rank 聚合。如果当前 rank 没有本地 frontend request、但其他 DP rank 仍在跑，LLMEngine 设置 should_execute_dummy_batch。dummy batch 的目的只是让 DP collective/graph shape 对齐：

~~~text
DP rank A: real SchedulerOutput
DP rank B: no local request -> dummy run
DP rank C: real SchedulerOutput
  -> all ranks enter collective
  -> only real ranks produce request output
~~~

因此不能从“某个 rank 执行了 dummy model run”推断有用户 request 被采样，也不能把 dummy execution 计入 OutputProcessor 的 request count。

### 12. 这一层的验证入口

继续验证 transport 时，优先看 tests/v1/engine、tests/v1/streaming_input、tests/v1/async_engine，以及 core client 的 error/abort 测试。验证目标不是“queue 是否非空”，而是：

- EngineCore death 是否传播到所有等待的 async generator；
- ADD 后立即 ABORT 是否不会留下 frontend RequestState；
- output queue 的 client index 是否保持请求归属；
- DP wave-complete 是否能让所有 rank 安全离开 busy loop；
- worker future 尚未完成时，控制消息是否按预期延后或立即生效。

本页只做源码追踪，没有执行上述测试。
