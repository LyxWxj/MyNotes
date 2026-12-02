## 生命周期、验证与阅读边界

这一页把请求从创建到销毁的完整生命周期收束起来，并给出可以继续验证源码结论的测试入口。这里的“完成”指逻辑状态、GPU state、KV block、connector 引用和用户输出都到达各自的终态；只看到最终文本并不能证明资源已经释放。

### 1. 请求生命周期总图

~~~text
输入解析
  -> Request 创建
  -> waiting admission
  -> running/scheduled
  -> submit 到 worker
  -> output future ready
  -> scheduler update
  -> 输出交付或继续 running
  -> finished / aborted / error / preempted
  -> worker state 清理
  -> KV block/cache/connector 清理
~~~

状态名称在不同层不完全相同。RequestStatus 在 vllm/v1/request.py:427-475，scheduler 还维护 waiting/running 队列，worker 维护自己的 request state，OutputProcessor 维护用户输出状态。阅读时必须同时记录这些 owner。

### 2. 正常完成

正常 EOS 或 length stop 的顺序通常是：

1. worker/model runner 返回 sampled token 和完成提示；
2. EngineCore 读取 output；
3. Scheduler.update_from_output 推进已接受 token；
4. scheduler 判断 stop/length，并生成 finished request；
5. OutputProcessor/detokenizer 交付最后一段文本；
6. worker free request state；
7. KVCacheManager 释放 request-owned block；
8. connector/cache event 完成后，block 回到可复用集合。

最后一段输出交付与 block free 不一定在同一函数内。实现可以为了异步吞吐延迟物理释放，但必须保证 output 已经不再读取对应的 GPU/host buffer。

### 3. 用户 abort 与取消

abort 可能来自 AsyncLLM、server disconnect、timeout 或上层显式取消。控制面路径会：

~~~text
abort request
  -> EngineCore/Scheduler 标记取消
  -> 从 waiting/running 中移除或禁止继续调度
  -> 通知 worker 清理 request state
  -> 丢弃未交付 output
  -> 等待 in-flight future/stream 到安全边界
  -> free KV/connector resources
~~~

如果 abort 发生在提交之后，不能立即认为 CUDA work 消失。旧 output 到达时应被识别为已取消 request 并丢弃用户结果，但仍要完成必要的同步和资源清理。

相关入口：

- vllm/v1/engine/llm_engine.py:226-229；
- vllm/v1/engine/async_llm.py:967-978；
- vllm/v1/engine/core.py:883-899、1971-2003；
- vllm/v1/core/sched/scheduler.py:3150-3284。

### 4. stop string 与 detokenizer flush

stop string 可能跨 token 边界。OutputProcessor 需要保留一段文本缓冲，确认 stop string 后再裁剪输出。生命周期上的重要顺序是：

~~~text
token accepted
  -> detokenizer update
  -> stop matcher 检查
  -> 最后可见文本/finish reason
  -> scheduler/request finish
  -> release
~~~

如果先释放 request 的输出状态，再由 detokenizer 处理最后 token，可能造成尾部文本丢失；如果先交付全部缓冲文本，再发现其中包含 stop string，则会把不应暴露的片段发送给用户。

### 5. error/shutdown 生命周期

需要区分 request-level error 与 engine-level error：

| 类型 | 示例 | 影响范围 |
| --- | --- | --- |
| 输入错误 | token/length/multimodal 无效 | 单个 request |
| grammar/output 错误 | structured output 无法推进 | 通常单个 request |
| connector 错误 | remote KV load/store 失败 | 相关 request 或 connector |
| worker OOM | batch/KV 超出物理容量 | 当前 step 或 engine |
| CUDA illegal access | kernel 异步错误 | 通常整个 worker/process |
| process/transport 错误 | client/worker 退出 | EngineCore 与所有请求 |

engine-level error 不能只通过逐个 request finish 恢复。必须停止继续提交、同步或关闭 backend，清空 in-flight work，并将仍未完成的请求以一致的错误状态返回。

### 6. shutdown 的资源顺序

EngineCoreProc 的 shutdown/busy loop 在 vllm/v1/engine/core.py:1642-1887、883-899 附近。合理的关闭顺序是：

1. 停止接受新的 client request；
2. 标记 EngineCore 不再提交新的 scheduler plan；
3. 处理或取消 pending input/output；
4. 等待、同步或终止 worker/backend 的 in-flight work；
5. 关闭 connector、communication handle 和 output queues；
6. 释放 scheduler/KV manager 的 Python state；
7. 退出进程并通知 client。

实际 backend 可能有不同的 stop API，但必须覆盖以上依赖。先关闭 Python queue、再让 worker 写回 output，会留下丢失通知或悬挂 future。

### 7. 物理资源清单

| 资源 | 分配者 | 可释放条件 | 释放入口 |
| --- | --- | --- | --- |
| Request 对象 | EngineCore/Scheduler | 终态且不再有 in-flight output | scheduler finish/free |
| worker request state | GPUModelRunner | worker 已处理 finish/preempt | model_runner finish/free |
| KV block | KVCacheManager/BlockPool | 无 request/cache 引用且 device work 安全 | kv_cache_manager.free |
| prefix cache 引用 | BlockPool/cache | 引用计数或 eviction 允许 | cache manager/block pool |
| remote KV 引用 | connector | store/load 生命周期结束 | connector finished hook |
| device output buffer | model runner/async output | copy/event/future 完成 | async output cleanup |
| process/transport | EngineCoreProc/client | 队列已关闭、worker 已退出 | shutdown |

### 8. logical 与 physical 回收

一个 request 的逻辑终态可能早于物理终态：

~~~text
logical finish
  -> 用户结果已确定
  -> request 不再参与 schedule
  -> in-flight GPU/copy work 完成
  -> block/cache/connector 物理资源释放
~~~

反过来，物理 block 被抢占或暂时解绑，也不代表 request 完成。preemption、remote KV wait 和 speculative rejected suffix 都要求把两套状态分开。

### 9. 前缀缓存与 eviction

BlockPool 在 vllm/v1/core/block_pool.py:107-329、681、798 附近维护 free/used/cache block。完成 request 时：

- request-owned 非 cache block 可以直接释放；
- 被 prefix cache 共享的 block 仍需保留；
- cache event 要在 block 内容确实有效之后产生；
- eviction 只能选择当前没有活跃引用的 block；
- 新 owner 复用前必须满足 zero/copy 和 stream dependency。

因此观察 block 数量下降并不能说明 cache 被删除；观察 block 进入 cache 也不能说明当前 request 仍持有它。

### 10. connector 生命周期

KV connector 或 external cache 的生命周期一般包含：

~~~text
lookup
  -> load/store begin
  -> request 等待或继续 schedule
  -> device/host 数据可见
  -> finished hook
  -> 释放临时 buffer / 更新引用
~~~

connector 的 finished hook 是 scheduler 重新判断 request 是否可运行的重要信号。仅有网络或文件层面的 load 完成，不代表 attention stream 已经可以读取 KV。

### 11. 验证矩阵

下面的测试入口对应本笔记的主要断言：

| 断言 | 参考测试 |
| --- | --- |
| EngineCore/client 启动、step、shutdown | tests/v1/engine/test_engine_core.py、test_engine_core_client.py、test_engine_core_shutdown_signal.py |
| AsyncLLM 请求、取消和 shutdown race | tests/v1/engine/test_async_llm.py、test_async_llm_shutdown_race.py |
| admission 与预处理错误 | tests/v1/engine/test_admission_control.py、test_preprocess_error_handling.py |
| scheduler、prefix cache、preemption | tests/v1/core/test_scheduler.py、test_scheduler_e2e.py、test_prefix_caching.py、test_priority_preemption_bug.py |
| KV manager/block allocation | tests/v1/core/test_single_type_kv_cache_manager.py、tests/v1/worker/test_kv_cache_allocation_scope.py |
| output processor、logprobs、最终输出 | tests/v1/engine/test_output_processor.py、test_logprobs_processor.py |
| streaming input/session 更新 | tests/v1/streaming_input/test_scheduler_streaming.py、test_async_llm_streaming.py |
| speculative acceptance/rejection | tests/v1/spec_decode/test_request_acceptance.py、test_rejection_sampler_utils.py、test_speculators_correctness.py |
| speculative runner/worker details | tests/v1/worker/test_draft_tokens_handler.py、test_gpu_rejection_sampler_chunking.py、test_gpu_model_runner.py |
| KV offload/remote connector | tests/v1/kv_offload、tests/v1/simple_kv_offload、tests/v1/kv_connector、tests/v1/ec_connector |
| async output/worker completion | tests/v1/worker/test_async_output_fault_flag.py、test_conf_compute_streams.py |

这些测试的层级不同：core tests 更接近 scheduler contract，engine tests 覆盖真实 EngineCore/AsyncLLM 入口，worker tests 检查 device-side data path，integration tests 才涉及完整 connector/worker 组合。

### 12. 推荐的验证顺序

在具备相应依赖和硬件时，可以按风险从低到高运行：

1. 静态导入与单元测试：request、output、scheduler、KV manager；
2. EngineCore/client 与 AsyncLLM 测试；
3. streaming input 和 abort/shutdown race；
4. worker input batch、block zeroer、async output；
5. speculative acceptance/rejection；
6. KV offload/connector integration；
7. 单卡真实 LLM 请求；
8. TP/PP/DP 或 P/D 多进程运行。

本次阅读没有执行 pytest、GPU forward、CUDAGraph、distributed collective 或 P/D integration。验证命令应使用项目规定的 .venv/bin/python -m pytest 入口，并在记录中保留精确的 pytest summary。

### 13. 当前静态阅读的证据边界

本目录中的结论分为三类：

| 类型 | 判定方式 |
| --- | --- |
| 源码事实 | 直接来自列出的类、函数、字段和控制流 |
| 结构推断 | 根据跨模块字段/状态连接出的生命周期关系 |
| 运行假设 | 需要 GPU、分布式、connector 或真实请求验证 |

涉及 CUDA event、graph replay、跨进程顺序、remote KV 可见性、异常时 block 复用的部分，除源码外还依赖硬件和 backend 行为。因此笔记明确标为静态阅读，不把未运行的路径写成实验结论。

### 14. 最终阅读清单

完成一次端到端复核时，至少回答：

- 谁创建 Request，谁把它放入 waiting；
- 谁把 waiting 变为 running，凭什么分配 token budget；
- 谁分配 KV block，何时内容才有效；
- SchedulerOutput 如何变成 worker input；
- execute 返回和 device/copy 完成的差异是什么；
- accepted/generated token 谁确认，谁交给用户；
- stop、abort、preemption、remote wait 的状态如何分叉；
- logical finish 与 physical free 之间有哪些 fence；
- shutdown 是否覆盖所有 in-flight work；
- 哪些结论只由静态源码支持，哪些需要测试或硬件验证。

这些问题可以作为后续修改 scheduler、KV connector、speculative runner 或输出处理器时的 review checklist。
