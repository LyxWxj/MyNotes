---
type: Note
title: Travel Through AFD — Runtime
repo: afd-plugin
commit: e4ddab1762a4ba5fee5da492fc13b470d1ff872a
---

# 02 — 运行时：请求、元数据、传输与 FFN 执行

运行时从 Attention 侧开始，因为只有 Attention 侧接收用户请求、驱动 vLLM scheduler、维护 KV cache 并最终采样。AFD 的运行时工作是把一次 native ModelRunnerV2 的执行拆成两段：Attention 产生给 FFN 的输入，连接器完成跨 A/F 的 dispatch/combine，FFN 只执行专家计算，Attention 再继续自己的层和输出路径。

## 1. 一次请求的主链路

用户请求进入 vLLM 的 OpenAI/engine 接口后，主路径仍然是 vLLM：

~~~text
request
  -> vLLM EngineCore / scheduler
  -> Attention Worker
  -> native ModelRunnerV2 input preparation
  -> attention + AFD metadata preparation
  -> connector dispatch (A -> F)
  -> FFN connector-driven receive and expert compute
  -> connector combine (F -> A)
  -> Attention resumes native model path
  -> KV-cache update and sampling
  -> output token / request state
~~~

AFD 不自己做 request admission、batch scheduling、preemption 或 output sampling。A 侧的 scheduler 决定本轮 token、sequence、prefill/decode 和 batch；AFD 只能在已经形成的 native batch 上附加 AFD sidecar 和传输 payload。

FFN 侧没有普通用户请求。它的循环输入是一组由 A 侧生成的 connector payload，可能包含 token-aligned hidden states、input ids、router logits、top-k indices、activation scale、split lengths 和 transaction/control metadata。FFN 计算结束后只返回 A 侧需要的 routed expert output 或 combine 结果。

## 2. ModelRunnerV2 和 AFD metadata sidecar

当前 runner 的核心是 vLLM 原生 ModelRunnerV2，而不是旧版 V1 runner。GPU 的 AFDAttentionModelRunnerV2 和 NPU 的 AFDNPUAttentionModelRunnerV2 在原生输入准备、attention metadata、KV cache、sampling、graph replay 等位置增加 AFD-specific context。

AFD metadata 不塞进 vLLM 的 DPMetadata，而是挂到 ForwardContext.additional_kwargs["afd_metadata"]。当前 sidecar 的语义包括：

| 字段语义 | 运行时用途 |
| --- | --- |
| stage token/request starts | 把本轮 token 对齐回请求或 stage |
| padded/unpadded lengths | 让 dispatch、专家计算和 combine 使用相同的 token 布局 |
| stage count/index | 多 stage 或分层执行时定位当前步骤 |
| transaction id | 把一次 A→F→A 往返和 control/data 状态对应起来 |
| connector reference | 让模型 wrapper 和 runner 访问已初始化连接器 |
| optional routed metadata | top-k、router logits、scale、input ids 等模型/连接器 payload |

可以把 sidecar 的安装点理解成：

~~~text
native input batch
  -> build_afd_metadata(...)
  -> install into ForwardContext.additional_kwargs
  -> model wrapper reads metadata
  -> connector methods use the same transaction/layout
~~~

AFDMetadataProviderMixin 负责把 metadata 建出来、发送 DP metadata、安装 MRV2 ubatch metadata，并在 capture/replay 时提供相同的 shape/layout 语义。metadata 不是数据本身；它描述本轮数据在 A/F 两侧如何解释。

## 3. Attention 侧的每层执行

Attention 侧的每一层大致经历以下阶段：

1. vLLM scheduler 已经决定本轮请求和 token，ModelRunnerV2 准备 native input。
2. Attention 原生算子和本地层先运行到 AFD model wrapper 的切分点。
3. wrapper 根据模型集成规则计算或取得 gate/top-k、shared expert 输入、token id 和 activation scale。
4. runner 生成 AFD metadata，调用 connector 的 dispatch/send。
5. connector 返回控制状态或 combine 结果后，Attention 继续 residual/norm、后续层或输出路径。
6. 最后仍由 native sampler、KV cache 和 request state 完成本轮结果。

不同模型的切分点不同：

- DeepSeek V4 CUDA：Attention 负责 attention、mHC/residual/norm/embedding/finalization；向 FFN 发送 normalized 2D activation 和 int32 input ids；FFN 侧保留 native routed-experts hash router。
- DeepSeek V4 Ascend：CAMP2P 可有 gate 在 FFN 的路径，CAM Async 则把 gate/top-k/shared expert 放在 Attention，FFN 执行 routed experts。
- Qwen3 MoE：M2N/DeepEP 和部分 NPU 路径由 Attention 计算 gate/top-k；传统 Qwen3 P2P 可以由 FFN 侧完成 gate。
- Qwen3.5/3.6 CUDA：当前是 text-only、gate on FFN 的路径；多模态、NPU 和 spec decoding 不在支持范围内。

模型切分的完整归属见 docs/design/module/model_integration.md；这里的关键是 connector 协议不应被当成一个“通用 tensor send”，它携带的是特定模型切分约定。

## 4. FFN 侧的执行循环

FFN 侧有两类 loop：传统 vLLM Worker 的 connector-driven loop，以及 standalone FFNModelRunner 的 backend loop。两者都拒绝把普通 scheduler 批次当作输入。

GPU 普通 FFN loop：

~~~text
AFDFFNWorker daemon
  -> wait control/data from P2P connector
  -> GPUFFNModelRunner.execute_connector_driven_step()
  -> local expert / routed expert compute
  -> send output or combine payload
~~~

GPU DeepEP routed loop：

~~~text
DeepEP receive dispatch
  -> collect local rows (some ranks may receive zero rows)
  -> GPUFFNRoutedExpertsModelRunner
  -> local experts / fused or DeepGEMM backend
  -> DeepEP combine
~~~

NPU 同步 loop 使用 AFDNPUFFNModelRunner；CAM Async 使用 AsyncNPUFFNModelRunner。execute_model() 这类 scheduler-facing 入口在 FFN 侧会显式拒绝，避免把“没有用户请求”误写成“可以复用 Attention 的请求状态”。

FFN runner 的所有权可总结为：

| 事项 | FFN 侧负责 |
| --- | --- |
| 专家权重和本地模型实例 | 是 |
| 从 connector receive / session 取输入 | 是 |
| 本地专家、routed experts、graph replay | 是 |
| A 侧请求排队、KV cache、采样 | 否 |
| AFD control/data 的关闭确认 | 与 connector/session 协作 |

## 5. 控制面、数据面和 transaction

connector_contracts.md 将控制面和数据面分开描述：

- 控制面传输 peer handshake、payload schema、rank/domain 能力、transaction 状态、错误和停止信号。
- 数据面传输 activation、input ids、top-k、router logits、scale 和 expert output。
- AFDTransferMetadata 的 split lengths 允许某个 DeepEP rank 收到零行，但列表本身保持非空，使所有 collective rank 都能完成协议。
- control codec 使用 JSON + uint8 载荷，不复用 vLLM 的 DPMetadata 类型。

一层执行可以写成：

~~~text
create transaction
  -> send control/shape/layout metadata
  -> dispatch activation and routing payload
  -> FFN receives and validates transaction
  -> local expert execution
  -> combine / return output
  -> A side verifies transaction and resumes
  -> release or recycle buffers
~~~

transaction id、stage index 和 split lengths 一起保证了“同一轮数据”在多卡、多 DP 或多 stage 下不会被错误复用。buffer 的 owner 是 connector；model wrapper 只调用 connector 的方法，不自行保存跨进程通信 buffer。

## 6. DBO、ubatch 和 graph

当前 vLLM ModelRunnerV2 的 AFD 路径需要处理 native DBO/ubatch，而不是另起一套 batch scheduler：

- GPU 侧使用 MRV2 ubatch preparation、capture input preparation 和 fullgraph replay hook；支持矩阵中的 DBO 通常是 exactly two native microbatches。
- NPU 侧有 ubatch_runner.py 和 V2 metadata；CAMP2P/CAM Async 对 eager、FULL、FULL_DECODE_ONLY、Attention DP 等组合有明确限制。
- DBO 的主要 owner 仍是 Attention；FFN 侧的 two-lane 或 two-microbatch 行为是 connector/session 对输入窗口的适配，不代表 FFN 获得独立的请求调度能力。
- graph capture 前要完成 model load、connector shape/handshake 和必要的 warmup；因此 connector 初始化通常放在 load_model() 的后段，但不能拖到第一次真实请求才隐式创建。

CUDA DeepEP 以 native microbatch lane 处理 dispatch/combine；NPU CAM Async 的 Push/Pull session 则把 DBO 窗口转换成 FIFO 或单个 in-flight window。NPU Async runner 还要在 graph startup/capture 阶段记录 pending state，确保 receiver 退出和 device work 完成后再关闭资源。

## 7. CAM Async：Push、Pull 和 layered/Mega execution

CAM Async 不是简单把 CAMP2P 换成异步 API。connectors/npu/async_cam_runtime/ 拥有 session 生命周期，CAMAsyncAFDConnector 只负责把 AFD connector contract 接到 session：

- Push session：按 stage 维护 FIFO，Attention push 后由 FFN 侧按顺序消费。
- Pull session：维护一个 in-flight window、状态转换、quiet/drain/stopped 等结束语义。
- CAM Async connector 的 control_plane 可以为 None；session 自己承接异步控制和数据状态。
- FFNExecutionSession 是 FFN 侧 runner 与异步接收/执行的共同生命周期接口。
- Mega executor 从 comm_args 取得通信和 graph 参数，layered executor 则按层推进。

CAM Async 的运行时约束来自配置和支持矩阵：async_dp=true、compute_gate_on_attention=true、dynamicQuant=1，并对 DeepSeek V4 W4A8/W8A8、DP、DBO、PP/CP 等组合做校验。CAM Async 关闭时不能只 join Python receiver 线程；必须先让 CAM session 进入 quiet/drain/stopped，再确认 device work 完成。

## 8. 异步、投机和缓存边界

AFD 的异步主要是通信和 FFN execution session 的异步，不等于请求级 speculative decoding。当前支持矩阵明确限制了 Qwen3/3.5/3.6 的 spec decoding；DeepSeek DSpark 的 target/draft 模型属于 NPU 模型集成和 connector payload 的专用路径，不能泛化成所有 AFD 模型都有 speculative support。

缓存可以分成三层：

1. vLLM Attention 的 KV cache：由 A 侧 scheduler/worker 持有，参与请求级 prefill/decode。
2. Connector transport buffer：由 connector 持有，服务于 dispatch/combine、split lengths、lane/window 和 payload 生命周期。
3. FFN graph/activation workspace：由 FFN runner、CAM/DeepEP backend 或 native graph 持有，服务于本地专家计算。

这三类缓存不能互换。FFN 的 empty KV contract 不是请求缓存；connector buffer 也不是 vLLM block manager 的 cache block。回收顺序必须遵循“停止新输入 → drain in-flight → receiver 退出 → device work 完成 → connector/graph/model 释放”。

## 9. 停止、错误和失败可见性

传统 GPU FFN 停止时，worker 会关闭 control plane、解除阻塞并 join daemon；NPU Async runner 要等待 receiver exit、CAM drain 和 device completion。standalone FFNModelRunner.stop() 会调用 backend.cancel_receive()，bounded join receiver；只有 receiver 干净退出后才允许关闭 backend。

如果 pending receive 或 CAM device operation 仍在进行，代码会保留 backend、session、connector 和相关资源的所有权，并把状态标成 failed/pending，而不是强行报告 STOPPED。这样做会增加进程残留的可能性，但避免 use-after-free、后台线程访问已释放 communicator 或下次进程复用旧状态。

需要特别区分：

- HTTP /ready：CPU 管理面认为 backend 已准备好；
- connector handshake ready：A/F 之间的协议、rank 和 payload 能力已对齐；
- device quiescent：所有 stream/event/graph/collective 已完成；
- request completed：A 侧已完成采样和 request state 更新。

它们是四个不同时间点，不能用一个状态名替代。

## 10. 运行时阅读检查表

沿代码追一轮请求时，可以按以下问题定位所有权：

- scheduler 在哪里产生本轮 token 和 sequence？
- AFDForwardContextMetadata 在哪次 forward 前安装，哪些模型 wrapper 读取它？
- gate/top-k 在 Attention 还是 FFN 计算？
- dispatch 的 split lengths 是否允许零行，所有 rank 是否仍参加 collective？
- connector buffer、session、stream/event 的 owner 是谁？
- FFN loop 如何区分 control message、data payload 和 stop？
- DBO 的 two microbatch 是 native vLLM 语义还是 connector lane 语义？
- stop 时是否先 drain，再 join，再 close？
- 错误发生在 handshake、receive、compute 还是 combine，谁能看到它？

如果这些问题能在源码中各自找到明确 owner，才说明已经读懂 AFD 的运行时；只看某个 model wrapper 的 forward 函数，无法判断真正的跨进程生命周期。

