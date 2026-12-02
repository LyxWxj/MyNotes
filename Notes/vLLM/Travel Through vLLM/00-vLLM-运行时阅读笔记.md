---
title: Travel Through vLLM：从入口、调度到设备完成
tags:
  - vLLM
  - Travel-Through-X
  - runtime
repository: vllm-project/vllm
commit: 6b013f57739fd3d7d3d009921b5391b27825cc49
commit_time: 2026-12-01 20:27:20 +02:00
verified_at: 2026-12-02 22:49:45 +08:00
branch: releases/v0.35.0
scope: v1 runtime；当前 release checkout；静态源码阅读；未执行推理、GPU 测试或 benchmark
---

# Travel Through vLLM：从入口、调度到设备完成

> 这份笔记按 runtime 数据流整理，而不是按 Python 包的字母顺序罗列类。每个章节都尽量回答四个问题：谁拥有状态、收到什么输入、改变什么状态、下一个组件是谁。当前索引和版本说明已更新到 `releases/v0.35.0` 的 `6b013f57`；12 个主线子页沿用此前的详细 walkthrough，第 13 页集中追踪新版本新增和改变的运行时行为。
>
> 代码基准是 commit `6b013f57739fd3d7d3d009921b5391b27825cc49`，分支为 `releases/v0.35.0`；提交时间为 2026-12-01 20:27:20 +02:00，最后核对时间为 2026-12-02 22:49:45 +08:00。当前 checkout 还有未跟踪的 `csrc/libtorch_stable/`、`examples/generate/qwen3_06B.py`、`models/`；它们不在本次阅读范围，也没有被修改。

## 一、先建立运行时模型

一次生成请求的主链路可以压缩成下面这条线：

~~~text
LLM / AsyncLLM / OpenAI-compatible frontend
  -> Renderer + InputProcessor
  -> EngineCoreRequest
  -> OutputProcessor 建立 frontend RequestState
  -> EngineCoreClient.add_request
       -> InprocClient
       -> SyncMPClient / AsyncMPClient + ZMQ
  -> EngineCore.add_request
  -> Scheduler.add_request
       WAITING -> RUNNING / WAITING_FOR_REMOTE_KVS
  -> Scheduler.schedule()
  -> SchedulerOutput
       token budget、block table diff、spec tokens、connector metadata、EC events
  -> Executor.execute_model(non_block=True)
  -> Worker / GPUModelRunner
       finish/free -> add/update state -> prepare inputs -> forward -> sample
       KVConnector transfer poll / held results
  -> Future / AsyncOutput.copy_event / PP communication handle
  -> Scheduler.update_from_output()
  -> EngineCoreOutput
  -> OutputProcessor.process_outputs()
  -> detokenizer -> RequestOutput -> sync return or per-request async queue
~~~

阅读时必须把下面四组概念分开：

| 维度 | 运行时含义 | 典型 owner / 证据 |
| --- | --- | --- |
| 请求逻辑进度 | 已经承诺或确认的 token frontier、stop reason、spec acceptance | Request、Scheduler |
| 物理 KV 生命周期 | block 是否被引用、是否已写入、是否可以复用 | KVCacheManager、BlockPool、connector |
| 设备执行完成 | CUDA stream、copy stream、event、PP send/recv 是否完成 | GPUModelRunner、AsyncOutput、GPUWorker |
| 前端可见输出 | detokenized delta、finished 标记、外部 request ID | OutputProcessor、AsyncLLM |

核心不变量是：提交执行不等于完成执行；逻辑 request finished 不等于物理 block 可以立即回收；一个已入队的异步输出也不等于 CPU 已经可以安全读取 GPU tensor。

## 二、仓库目录与阅读入口

下面只列会改变一次请求运行时行为的目录。模型层的具体 attention/operator 实现只作为 worker 的调用边界，不作为主阅读路径。

~~~text
vllm/
├── entrypoints/
│   ├── llm.py                    # 离线 LLM、enqueue、wait_for_completion
│   ├── openai/                   # OpenAI-compatible HTTP 请求适配
│   └── serve/                    # serve 命令及 server 生命周期
├── engine/
│   └── arg_utils.py              # EngineArgs 和 EngineConfig 创建入口
├── config/
│   ├── vllm.py                   # VllmConfig 聚合对象
│   ├── parallel.py               # TP、PP、DP、executor backend
│   ├── cache.py                  # KV cache、prefix cache、block 约束
│   ├── speculative.py            # speculative config
│   └── kv_transfer.py            # KV connector / P-D 配置
├── v1/
│   ├── engine/
│   │   ├── llm_engine.py         # 同步 frontend adapter
│   │   ├── async_llm.py          # AsyncLLM、stream queue、output handler
│   │   ├── input_processor.py    # prompt / EngineInput -> EngineCoreRequest
│   │   ├── output_processor.py   # EngineCoreOutput -> RequestOutput
│   │   ├── core_client.py        # in-process / MP / asyncio transport
│   │   ├── core.py               # EngineCore inner loop
│   │   └── detokenizer.py        # 增量解码和 stop string
│   ├── core/
│   │   ├── sched/scheduler.py    # admission、schedule、preemption、update
│   │   ├── sched/pp_utils.py     # PP prefill microbatch budget cap
│   │   ├── sched/output.py       # SchedulerOutput worker contract
│   │   ├── kv_cache_manager.py   # 多 KV group 的协调器
│   │   ├── single_type_kv_cache_manager.py
│   │   └── block_pool.py         # block pool、prefix hash、eviction、free
│   ├── executor/
│   │   ├── abstract.py            # executor 选择和 collective_rpc
│   │   └── uniproc_executor.py   # 单进程 worker、AsyncOutputFuture
│   ├── worker/
│   │   ├── worker_base.py         # worker wrapper 和公共 worker 生命周期
│   │   ├── gpu_worker.py          # GPU memory/profile、PP send/recv
│   │   └── gpu/
│   │       ├── model_runner.py    # request state、batch、forward、sampling
│   │       ├── async_utils.py     # GPU copy stream 与 AsyncOutput
│   │       └── spec_decode/       # draft/verify/proposal
│   ├── request.py                 # Request 字段和 RequestStatus
│   ├── outputs.py                 # ModelRunnerOutput、connector output
│   ├── metrics/iteration_workload.py # queued/scheduled workload snapshots
│   └── kv_offload/                # CPU/filesystem/GDS/tiering offload
│       ├── cpu/retention.py       # CPU chunk retention leases
│       └── fs/                    # filesystem/GDS offload path
├── distributed/                   # TP/PP/DP 通信和 KV transfer
├── tests/v1/                      # scheduler、worker、stream、spec、offload
└── docs/features/                 # speculative、disagg prefill、KV offloading
~~~

## 三、按运行时顺序阅读

| 顺序 | 子页 | 关注的问题 |
| --- | --- | --- |
| 1 | [初始化、所有权与配置](00-vLLM-运行时阅读笔记/01-初始化-请求准入.md) | EngineArgs 如何变成 worker、KV cache、Scheduler 和 client |
| 2 | [EngineCore、client 与 transport](00-vLLM-运行时阅读笔记/02-enginecore-调度.md) | 输入队列、busy loop、in-process/MP/async 分界 |
| 3 | [请求准入与 frontend 状态](00-vLLM-运行时阅读笔记/03-kv-worker-输出.md) | prompt、request ID、n>1、streaming input、abort |
| 4 | [Scheduler 的 admission 与 schedule](00-vLLM-运行时阅读笔记/04-speculative-分布式.md) | token budget、running/waiting、prefix、preemption |
| 5 | [KV cache 与资源生命周期](00-vLLM-运行时阅读笔记/05-生命周期-验证.md) | block 分配、写入、CoW、延迟 free、connector lease |
| 6 | [Executor 与 worker backend](00-vLLM-运行时阅读笔记/06-Executor-与后端.md) | RPC、GPUWorker、warmup、PP/TP/DP |
| 7 | [KV cache 细节与调度器字段](00-vLLM-运行时阅读笔记/07-KV-cache-与调度器.md) | Request frontier、SchedulerOutput、cache invariants |
| 8 | [Runtime admission 与 scheduling](00-vLLM-运行时阅读笔记/08-runtime-admission-and-scheduling.md) | 一次请求进入等待队列到选中 batch 的完整过程 |
| 9 | [Runtime submit](00-vLLM-运行时阅读笔记/09-runtime-submit.md) | SchedulerOutput 如何落到 worker state、block table 和 device stream |
| 10 | [Runtime update 与输出](00-vLLM-运行时阅读笔记/10-runtime-update.md) | output completion、spec acceptance、detokenize、stream delivery |
| 11 | [Speculative、preemption 与 P/D](00-vLLM-运行时阅读笔记/11-speculative-preemption-pd.md) | draft/verify、抢占恢复、远端 KV 和分布式组合 |
| 12 | [生命周期、验证与风险](00-vLLM-运行时阅读笔记/12-lifecycle-validation.md) | finish、cancel、shutdown、测试入口和未验证边界 |
| 13 | [当前版本更新：v0.35.0](00-vLLM-运行时阅读笔记/13-当前版本更新-v035.md) | PP admission、async KV poll、EC events、health probe、offload 与新验证入口 |

## 四、固定阅读口径

### 源码事实与推断

源码事实用具体路径、类名和方法名定位，例如 vllm/v1/core/sched/scheduler.py:702 的 schedule()。当一个结论需要把多个模块拼起来时，会明确写成“运行时归纳”或“推断”，避免把观察到的实现细节误写成稳定 API。

### 计数器的语义

num_computed_tokens 描述 scheduler 当前使用的逻辑 frontier；`num_in_flight_tokens` 描述已提交但 output 尚未由 scheduler update 消费的 token；`num_output_placeholders` 描述 async scheduling 为 in-flight step 预留的输出 token 位置。它们都不是 GPU event。当前版本还有 `num_stale_output_tokens`、`drop_stale_output` 和 `next_decode_eligible_step`，处理 preemption/reset 与 PP+async cadence，细节见第 13 页。

### 验证边界

这次版本更新是静态阅读。没有加载模型、启动服务、运行 CUDA/NPU forward、运行 pytest 或 benchmark。子页末尾列出适合后续验证的真实入口；这些入口不是本次已经通过的测试结果。
