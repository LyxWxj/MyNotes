## Executor、GPUWorker 与分布式后端

这一页说明 SchedulerOutput 如何穿过 executor 到设备 worker。模型层只保留调用边界；重点是 RPC、worker 初始化、memory profile、PP/TP/DP 和 future。

### 1. Executor 的抽象边界

Executor 在 vllm/v1/executor/abstract.py:55-150。它拥有 vllm_config、parallel_config 和 worker group，负责把控制调用广播到 worker：

~~~text
EngineCore
  -> Executor.initialize_from_config()
       -> collective_rpc("initialize_from_config", ...)
  -> Executor.determine_available_memory()
       -> worker profile / all-reduce
  -> Executor.compile_or_warm_up_model()
       -> collective_rpc(...)
  -> Executor.execute_model(scheduler_output, non_block)
       -> collective_rpc("execute_model", ...)
       -> first worker / driver output
~~~

Executor 的 collective_rpc() 文档明确建议只传 control messages，大的 data-plane tensor 应通过专用通信路径传输。SchedulerOutput 是 CPU-side metadata contract；PP intermediate tensor 不通过 Python request object 传递。

### 2. get_class 的 backend 选择

Executor.get_class() 在 abstract.py:66-105 根据 ParallelConfig 选择：

| backend | 典型场景 | owner |
| --- | --- | --- |
| uni | 单进程、调试、无分布式 worker | UniProcExecutor |
| mp | 多进程 worker | multiprocessing executor |
| ray | Ray worker group | Ray executor |
| external_launcher | 外部 torchrun/launcher | 外部 rank |
| custom class | 用户提供的 Executor | 用户 class contract |

distributed_executor_backend 的选择必须和 TP/PP/DP、world size、启动方式一致。LLM 构造器对单进程 DP>1 会直接验证失败（llm.py:292-307），避免 frontend 误用导致 collective hang。

### 3. UniProcExecutor 和 AsyncOutputFuture

uniproc_executor.py:25-165：

~~~text
UniProcExecutor._init_executor()
  -> WorkerWrapperBase
  -> set distributed init args
  -> worker.init_worker()

collective_rpc(method, non_block)
  -> direct worker method
  -> if AsyncModelRunnerOutput:
       AsyncOutputFuture(output)
  -> non_block=True -> return future
  -> blocking -> resolve output
~~~

AsyncOutputFuture.result() 不是简单取一个已经完成的 Python value；它会在调用时触发 AsyncModelRunnerOutput.get_output()，后者可能等待 copy event。这个设计让 GPU D2H copy 可以和后续 draft proposal overlap。

### 4. GPUWorker 的启动资源

GPUWorker 构造阶段保存 device、rank、parallel config、model runner 和 PP send work。主要 startup 顺序：

1. init worker distributed environment；
2. load model / initialize model runner；
3. determine_available_memory；
4. EngineCore 汇总每个 rank 的 KV capacity；
5. initialize_from_config 分配 KV cache；
6. compile_or_warm_up_model；
7. ready response。

GPUWorker 不持有 frontend request queue。它只在 execute_model 时接收 SchedulerOutput，更新本地 request state，并把 ModelRunnerOutput 或 IntermediateTensors 返回给 Executor。

### 5. memory profile 的输入与输出

determine_available_memory() 在 gpu_worker.py:724-892 的主要输入：

| 输入 | 影响 |
| --- | --- |
| total/free GPU memory snapshot | 可申请的总上限 |
| gpu_memory_utilization | requested memory |
| loaded weights / quantization | 已占用 memory |
| model_runner.profile_run | activation/workspace peak |
| CUDA graph estimate | graph pool reserve |
| multimodal encoder | encoder output cache reserve |
| extensible KV setting | headroom / commit behavior |

输出 available_kv_cache_memory_bytes，后续由 EngineCore._initialize_kv_caches() 转成 KVCacheConfig。profile 的 batch shape 可能是 dummy shape、capture shape 或 spec shape；不能把 profile output 直接解释为一个用户 request 的 latency。

### 6. initialize_from_config 的 memory pool

GPUWorker.initialize_from_config() 在 gpu_worker.py:937-1015：

~~~text
copy num_gpu_blocks / layout / hash alignment to local cache config
  -> ensure KV transfer initialized
  -> choose CuMem or connector-provided memory pool
  -> choose runtime pool for activation
  -> model_runner.initialize_kv_cache()
  -> if extensible:
       reserve headroom
       all-rank min committable blocks
  -> initialize KV zero metadata outside CuMem pool
~~~

memory pool context 的 owner 不同：KV tensors 可能在 custom pool，runtime bookkeeping tensors 保留在普通 PyTorch allocator。sleep/wake 或 pool release 时，不能只看 model_runner.kv_caches 引用。

### 7. forward 和 pipeline parallel

GPUWorker.execute_model() 在 gpu_worker.py:1501-1564：

~~~text
if previous _pp_send_work:
  wait every handle
  clear handle list

if non-first PP:
  recv intermediate tensor / AsyncIntermediateTensors

output = model_runner.execute_model(scheduler_output, intermediate_tensors)

if output is ModelRunnerOutput / AsyncModelRunnerOutput / None:
  return output

else output is IntermediateTensors:
  nonblocking isend to next PP rank
  save device handles in _pp_send_work
  return None for non-last rank
~~~

PP send 的两个完成点：

1. send 被提交：下一 stage 可以开始接收；
2. send handle.wait() 完成：当前 stage 才能覆盖发送 buffer。

源码在顶部等待上一次 send，正是为了防止下一次 forward overwrite。这里不能用 Python return 作为 buffer reuse 的证据。

### 8. TP 和 DP 的分工

TP 在模型 forward 和 collective tensor layout 内部，Scheduler 不按 TP rank 拆 request；每个 rank 收到同一个 SchedulerOutput 的逻辑 request batch。

DP 则是多个独立 engine/rank 集合，frontend request 可以由内部 load balancer 或 external load balancer 分发。各 DP rank 需要在 model/graph collective 上对齐，没有本地 request 的 rank 使用 dummy batch。LLMEngine 在 llm_engine.py:79-96、202-217 负责 frontend 侧的 DP group 和 unfinished aggregation；GPUModelRunner 的 dispatch_cg_and_sync_dp() 负责 device-side shape/sync。

### 9. sample_tokens 与 execute_model 分离

GPUWorker.sample_tokens() 在 gpu_worker.py:1493-1496 直接委托 model_runner.sample_tokens(grammar_output)。普通 step 中：

~~~text
execute_model(non_block=True)
  -> forward / maybe AsyncOutput
  -> if output is None:
       EngineCore calls sample_tokens(grammar_output)
  -> Scheduler.update_from_output()
~~~

batch queue 或 structured output 场景下，sample_tokens 可能被延迟到上一 forward output 已准备后。不要把 execute_model 返回 None 视为“没有结果”；它可能表示 sampling 是下一次 executor call。

### 10. worker shutdown

GPUWorker.shutdown() 在 gpu_worker.py:1864 起：

1. 停止 EPLB async loop；
2. gc.unfreeze；
3. shutdown KV/EC transfer；
4. shutdown profiler/weight transfer；
5. 调用 model_runner.shutdown；
6. 释放 CuMem allocator pools。

ModelRunner.shutdown() 还会 synchronize accelerator、清理 CUDA graph、KV tensors、speculator、model hooks、extensible cache 和 cuBLAS workspace。Executor.shutdown 需要在这些资源仍可访问时调用，不能让 interpreter finalization 兜底。

### 11. backend 新增路径的检查清单

新增 Executor/backend 时需要同时回答：

- collective_rpc 是否支持 blocking/non_block；
- execute_model 返回的是 ModelRunnerOutput、AsyncModelRunnerOutput 还是 IntermediateTensors；
- PP send/recv handle 由谁等待；
- worker 的 profile 是否包含该 backend 的 activation/graph/connector memory；
- KV layout、dtype、zeroing metadata 是否下发；
- DP dummy run 是否会进入该 backend 的 collective；
- shutdown 是否能在 EngineCore error 和正常 shutdown 两条路径执行；
- tests 是否在 CI marker 中被选中。

适合的现有入口包括 tests/v1/worker/test_gpu_worker.py、tests/v1/worker/test_model_runner.py、tests/v1/worker/test_worker_base.py、tests/v1/distributed 以及 executor backend 相关测试。本页没有执行这些后端测试。
