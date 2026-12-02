---
type: Note
title: Travel Through AFD — Connectors and Platforms
repo: afd-plugin
commit: e4ddab1762a4ba5fee5da492fc13b470d1ff872a
---

# 03 — 连接器与平台：P2P、DeepEP、CAMP2P、CAM Async

连接器是 AFD 的真正跨进程边界。Attention model wrapper 负责决定“发送什么”，FFN runner 负责决定“本地怎么计算”，连接器负责把两侧的 payload、rank、buffer、通信状态和生命周期接起来。阅读 connector 时，不要先从某个 kernel 入手，先确认四件事：谁初始化、谁拥有 buffer、谁推进 receive/compute、谁负责关闭。

## 1. 当前公开连接器

| connector | 平台 | 数据路径 | 典型切分 |
| --- | --- | --- | --- |
| P2pNcclAFDConnector | CUDA | P2P/NCCL control + data | 传统 A/F peer；Qwen3 等 gate-on-FFN 路径 |
| DeepEPM2NAFDConnector | CUDA | DeepEP M2N dispatch/combine | Attention 侧 gate/top-k，FFN 侧 routed experts |
| CAMP2pAFDConnector | NPU | CAMP2P | 同步/图模式，F-first 的传统路径 |
| CAMAsyncAFDConnector | NPU | CAM Async Push/Pull | Attention-first，async DP 和异步 FFN session |

源码树里还可以看到 connectors/gpu/async_nvshmem/ 和 csrc/gpu/async_transport.cu。它们属于 transport 实现/实验路径；当前 AFDConfig、factory 和支持矩阵公开的常用四种 connector 仍以上表为准，不能因为目录存在就推导成已支持的 CLI 选项。

## 2. 公共 connector contract

afd_plugin/connectors/base.py 和 docs/design/module/connector_contracts.md 给出的共同抽象包括：

- connector 对象由 Worker/ModelRunner 持有，model 只调用 connector 方法；
- connector 创建时只保存配置和 rank 信息，初始化阶段才创建 process group、communicator、stream、event 和 buffer；
- AFDTransferMetadata 描述 token/row 的 split、padding、stage 和 transaction；DeepEP 某个 rank 可以收到零行，但 collective 的 split 列表仍然非空；
- payload 可以包含 activation、token-aligned int32 input ids、router logits、routed top-k 和 activation scale；
- routed experts 使用 AFDRoutedExpertsConnector 能力标记，GPU FFN worker 依此选择 routed model runner；
- async NPU 使用 FFNExecutionSession，把 receive、execute、quiet、drain 和 stop 的生命周期从普通同步 connector 中抽出来；
- control codec 以 JSON + uint8 表达握手和状态，不把 vLLM 的 DPMetadata 当成 AFD 协议；
- 状态顺序大致是 constructed → initialized → control/state → data → closed，失败路径要显式报告。

这套 contract 让 Attention、FFN 和 connector 可以分别测试。tests/unit/connectors/ 重点覆盖协议和状态，tests/unit/v1/worker/ 覆盖 runner 如何调用它。

## 3. CUDA P2P：简单的 peer 往返

P2P connector 适合 A/F 对齐、连接关系直接的传统路径。初始化后，A 侧按 peer 发送 activation/control，F 侧 receive、执行本地 FFN，再把结果返回。

~~~text
A rank
  -> connector handshake / metadata
  -> send activation and optional routing payload
F rank
  -> receive
  -> local FFN model runner
  -> send result
A rank
  -> receive / combine
~~~

P2P 并不意味着没有 control plane：rank、payload schema、stop、错误和超时仍需协商。它也不拥有 scheduler；P2P 的一次 send 对应的是 A 侧已经形成的一次 native batch 或 microbatch。

Qwen3 的部分 P2P 路径由 FFN 侧计算 gate/top-k，Attention 发送给 FFN 的 payload 因而和 DeepEP 的 gate-on-A 路径不同。模型 integration 和 validation 必须共同决定这种差异，不能只根据 connector 名字猜输入布局。

## 4. CUDA DeepEP M2N：dispatch/combine 和 routed experts

DeepEP M2N 面向 Attention/FFN 规模不同的 routed experts。它允许任意 A/F DP 规模，但有清晰的初始化和执行限制：

- F world 的 FFN TP=1，专家数必须能被 F world 整除；
- 通信域和 transport placement 必须满足 DeepEP 约束，目标 GPU 通常要求 SM90+；
- 当前支持 Qwen3 MoE 和 DeepSeek V2 的指定路径，不支持 DeepSeek V3、GLM、Qwen3.5/3.6；
- 需要 ModelRunnerV2、EP/routing 相关 native 配置，拒绝 PP/CP/SP MoE/EPLB 等组合；
- 默认/支持的 native DBO 以两条 microbatch lane 为边界。

运行时不是“一次广播整个 batch”，而是：

~~~text
A ranks compute gate/top-k
  -> DeepEP dispatch selected rows
  -> each F rank receives local expert rows
  -> routed runner executes local experts
  -> DeepEP combine selected outputs
  -> A ranks resume model
~~~

一个 F rank 可能没有任何 row，但仍需参加 collective；zero-row 语义由 split lengths 和 connector metadata 表达。DeepEPM2NFFNBackend 在 standalone 模式下复用相同的 M2N 逻辑，但其外层没有 vLLM EngineCore 和普通请求调度。

握手阶段会在申请大块 buffer 以前校验 payload format、model/lane/network/SM90+ 和 FFN deployment，减少“模型已启动、通信才失败”的半初始化状态。更多参数和限制见 docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md。

## 5. NPU CAMP2P：同步和图路径

CAMP2P 是 NPU 上的传统 peer connector。它同时支持 eager 和 ACL graph 的若干 FULL/FULL_DECODE_ONLY 组合；DBO、Attention DP 和 compute_gate_on_attention 的组合由 validation 约束。

它的初始化顺序仍然是：

~~~text
AFDNPUAttention/FFN worker
  -> NPU platform and native device
  -> role/model/connector validation
  -> CAMP2P connector initialization
  -> communicator, buffer and graph-related state
  -> synchronized connector-driven execution
~~~

CAMP2P 的 F-first 排列和 CAM Async 的 Attention-first session 不同，rank 计算不能直接复用。DeepSeek V4 在 NPU 上可以出现 gate-on-FFN 和 gate-on-A 的两种模式，具体取决于 connector、TP 和 quantization 条件。

## 6. NPU CAM Async：session 而不是普通 control loop

CAM Async 把异步通信和 FFN 执行封装在 connectors/npu/async_cam_runtime/。CAMAsyncAFDConnector 选择 Push 或 Pull session：

- Push：每个 stage 维护有序 FIFO，适合由 Attention 推送、FFN 消费；
- Pull：维护一个 in-flight window，并通过 quiet/drain/stopped 状态收敛；
- connector 的 control_plane 可以为空，因为 session 自己管理异步状态；
- AsyncNPUFFNModelRunner 通过 FFNExecutionSession 驱动 receive、layered/Mega execute、pending graph 和 close；
- comm_args 把 session 的通信参数传给 Mega executor，避免 model wrapper 自己管理 CAM buffer。

CAM Async 的公开配置要求 async_dp=true、compute_gate_on_attention=true 和 dynamicQuant=1。支持矩阵还限制 DeepSeek V4 W4A8/W8A8、PP/CP、DBO、Attention DP 等组合。关闭时必须按 session 语义 drain；直接销毁 connector 会留下后台 CAM 操作。

CAM Async 的 routed ops 在 docs/design/npu/cam_async_routed_ops.md 描述为 routed-only 协议：它要求 token/row layout、top-k、scale 和 quantization metadata 一致，native operator 的 build/identity/validation 由 NPU 侧完成。

## 7. 资源所有权

| 资源 | owner | 使用者 | 关闭条件 |
| --- | --- | --- | --- |
| process group / communicator | connector | A/F transfer | handshake 已结束且无 in-flight |
| transfer buffer | connector/backend | model wrapper + runner | dispatch/combine 完成、receiver quiet |
| stream/event/graph state | runner/backend | native execution | device work 完成 |
| FFNExecutionSession | async connector/runner | Async FFN loop | stopped/drained/receiver exited |
| model weights | A/F model runner | 本地 forward | process 生命周期结束 |
| vLLM KV cache | Attention Worker | scheduler/model | 仅 A 侧请求生命周期 |

model wrapper 不应缓存 connector 内部的 communicator 或 buffer；FFN worker 也不应绕过 session 直接释放 CAM 资源。这样才能把 graph、transport 和 Python receiver 的结束顺序统一起来。

## 8. 平台 native 代码和 Python 边界

GPU transport 和 NPU Ascend/CAM operator 位于 csrc/，Python connector 负责参数、shape、rank 和生命周期。native op 能够完成传输或专家计算，但不能决定 A/F 的配置是否合法；配置和模型约束仍在 validation.py、connector factory 和 model integration 中执行。

当前边界可以这样读：

~~~text
config / validation
  -> connector factory
  -> Python metadata/layout
  -> native transport/kernel
  -> Python runner/session state
  -> model wrapper continuation
~~~

出错时要沿边界向上追：native op 返回失败，connector 应把它转换成 transaction/session 状态；runner 再把错误暴露给 worker 或 standalone service。只有看 Python 调用和 C++ kernel 的其中一边，会漏掉真正的停机行为。

## 9. 连接器选择的快速判断

- 需要简单 A/F peer、同步路径：先看 P2P 或 CAMP2P。
- 需要 CUDA routed experts、A/F DP 不相等：看 DeepEP M2N，并先检查专家数、FFN TP、SM90+ 和 native DBO。
- 需要 NPU 异步 DP、Attention-side gate/top-k、DeepSeek V4 quantized path：看 CAM Async，并沿 Push/Pull session 追 shutdown。
- 看到 async_nvshmem 或 native transport 文件：先查 factory、config allowlist 和 docs/support，确认它是否是公开连接器，不要仅凭目录名判断。

