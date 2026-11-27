---
type: Note
repo: afd-plugin
commit: e4ddab1762a4ba5fee5da492fc13b470d1ff872a
commit_time: 2026-11-27T09:23:17+08:00
verified_at: 2026-11-27 12:34:59+08:00
upstream: vLLM 0.34.0 @ 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca; vLLM-Ascend @ 7dcdb690caf879a17ab07382880d5773f5202e20
scope: main branch, source walkthrough
---

# Travel Through AFD

> 这是一份面向 afd-plugin 的源码阅读地图。阅读顺序刻意分成“初始化”和“运行时”：先看插件如何进入 vLLM、如何确定 A/F 角色和连接器，再看一层请求如何从 Attention 侧流到 FFN 侧并返回。连接器、验证和生命周期单独展开，便于回查实现边界。

## 先给结论

AFD Plugin 是一个挂在 vLLM 外部插件入口上的 A/F 解耦执行层。它没有把请求入口、调度器、KV cache 和采样器复制到自己的进程里；这些职责仍由 Attention 侧的 vLLM EngineCore、Worker 和 ModelRunner 持有。插件主要增加四类能力：

1. 在 register_afd() 中注册模型、路由策略、配置校验和必要的 vLLM/Ascend 兼容补丁。
2. 把 Attention 侧的输入准备、元数据和路由结果转成连接器协议，发送到 FFN 侧。
3. 在 FFN 侧提供传统 vLLM Worker 路径，以及不依赖 EngineCore/KV cache 的 standalone FFN 服务。
4. 用 P2P、DeepEP M2N、CAMP2P、CAM Async 等连接器承接跨进程、跨卡和异步运行时的资源、握手、传输与清理。

可以把主链路压缩成：

~~~text
vLLM general_plugins
  -> afd_plugin.register_afd()
  -> AFDConfig / validation / model aliases / compat patches
  -> Attention: vLLM scheduler + KV cache + AFDAttentionModelRunnerV2
  -> AFD metadata + connector dispatch
  -> FFN: AFDFFNWorker 或 standalone FFN backend
  -> local experts / routed experts
  -> connector combine
  -> Attention native sampling
~~~

这条链路里的关键约束是：当前 GPU 和 NPU 路径都要求 vLLM ModelRunnerV2；A/F 角色由 VllmConfig.additional_config["afd"] 中的 role 和连接器校验共同确定；FFN 侧不接收普通用户请求，也不拥有请求级 KV cache。

## 仓库地图

~~~text
afd-plugin/
├── afd_plugin/
│   ├── __init__.py                    # general plugin entry, model registration
│   ├── config.py                      # AFDConfig and connector configuration
│   ├── validation.py                  # common/role/connector/platform checks
│   ├── compat/                        # vLLM and vLLM-Ascend compatibility patches
│   ├── connectors/
│   │   ├── base.py, factory.py        # connector contract and selection
│   │   ├── gpu/p2p.py
│   │   ├── gpu/deepep_m2n/
│   │   ├── gpu/async_nvshmem/         # transport implementation
│   │   ├── npu/camp2p/
│   │   ├── npu/async_cam.py
│   │   └── npu/async_cam_runtime/
│   ├── distributed/                   # rank/topology/process-group helpers
│   ├── forward_context.py             # AFD metadata sidecar on vLLM context
│   ├── model_executor/
│   │   ├── ffn/                       # GPU/NPU FFN model runners
│   │   └── models/                    # AFD model wrappers and routing proxies
│   ├── v1/worker/                     # current Worker/ModelRunnerV2 implementations
│   └── ffn_faas/                      # standalone FFN service and backends
├── csrc/
│   ├── gpu/                           # CUDA transport/native kernels
│   └── npu/ascend_kernels/            # Ascend/CAM native operators
├── docs/
│   ├── design/module/                 # module ownership and contracts
│   ├── design/npu/                    # async FFN and CAM routed ops
│   ├── gpu/                           # DeepEP and standalone GPU FFN guides
│   └── npu/                           # standalone NPU FFN guide
├── tests/
│   ├── unit/                          # config, connectors, workers, patches, FFN service
│   ├── gpu/
│   ├── npu/
│   └── e2e/
├── recipe/                            # deployment recipes
├── pyproject.toml / setup.py
└── uv.lock
~~~

目录结构是按当前提交 e4ddab1 观察到的源码组织；它和旧版中把 async CAM 放在 model module、把 forward_context 放在 model_executor/models 下的布局不同。阅读旧链接时，优先以当前文件树和 docs/design/module 的所有权说明为准。

## 阅读索引

- [01 — 初始化：插件如何进入 vLLM、建立 A/F 世界](<Travel Through AFD/01-initialization.md>)
- [02 — 运行时：请求、元数据、传输与 FFN 执行](<Travel Through AFD/02-runtime.md>)
- [03 — 连接器与平台：P2P、DeepEP、CAMP2P、CAM Async](<Travel Through AFD/03-connectors-and-platforms.md>)
- [04 — 验证与生命周期：补丁、支持矩阵、测试和停机](<Travel Through AFD/04-validation-and-lifecycle.md>)

## 重点源码入口

| 问题 | 先看 |
| --- | --- |
| 插件什么时候加载？ | afd_plugin/__init__.py 的 register_afd() |
| 配置怎样决定角色？ | afd_plugin/config.py、afd_plugin/validation.py |
| Attention 负责什么？ | docs/design/module/attention_runtime.md |
| FFN 负责什么？ | docs/design/module/ffn_runtime.md |
| 连接器的协议边界是什么？ | docs/design/module/connector_contracts.md |
| 模型在哪里切开？ | docs/design/module/model_integration.md |
| standalone FFN 如何启动？ | afd_plugin/ffn_faas、docs/gpu/STANDALONE_FFN_SERVICE.md、docs/npu/STANDALONE_FFN_SERVICE.md |
| 当前支持边界是什么？ | docs/support.md |

## 一条带着问题读源码的路线

1. 先读 01-initialization.md，确认 register_afd()、AFDConfig、validation、Worker 和 standalone FFN 的创建顺序。
2. 再读 02-runtime.md，沿着一次 decode microbatch 追 AFDForwardContextMetadata、dispatch、FFN compute、combine 和采样。
3. 遇到“谁拥有 buffer / process group / receiver / graph”的问题，跳到 03-connectors-and-platforms.md。
4. 最后读 04-validation-and-lifecycle.md，把设计描述和测试、支持矩阵、停机失败语义对应起来。

## 证据边界

本笔记以提交 e4ddab1762a4ba5fee5da492fc13b470d1ff872a 的源码和同一提交中的设计文档为准。文中把“源码明确做了什么”和“由调用关系推导出的运行时含义”分开描述；未实际占用 GPU/NPU 执行的路径，不把文档中的支持矩阵当作本地运行结果。测试命令只作为复核入口，不代表本次已经执行过设备级 E2E。

