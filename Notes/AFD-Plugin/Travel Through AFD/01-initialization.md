---
type: Note
title: Travel Through AFD — Initialization
repo: afd-plugin
commit: e4ddab1762a4ba5fee5da492fc13b470d1ff872a
---

# 01 — 初始化：插件如何进入 vLLM、建立 A/F 世界

初始化阶段要回答三个问题：插件何时被 vLLM 发现，配置如何把一个进程判定为 Attention 或 FFN，以及连接器和模型何时真正拥有通信资源。当前实现把“发现插件”和“建立运行时”分开：导入包可以保持 CPU-safe，register_afd() 负责注册补丁和模型；Worker/standalone service 再负责设备、模型和连接器初始化。

## 1. 入口：general plugin 到 register_afd()

安装元数据在 pyproject.toml 中把 afd_plugin:register_afd 暴露给 vLLM 的 vllm.general_plugins。vLLM 启动时加载这个 entry point，执行 afd_plugin/__init__.py 的注册函数。当前函数的顺序可以概括为：

~~~text
import afd_plugin
  -> 可选地准备 AFD_FORCE_SPAWN_MULTIPROCESSING=1
  -> 检测 vLLM 是否存在
  -> 非严格检查 vLLM 版本
  -> best-effort 导入 async_dp_engine、
     async_dp_forward_context、config_validation、engine_core 补丁
  -> 注册必须存在的 afd_balanced 路由策略
  -> best-effort 注册 DBO yield op
  -> NPU 环境下准备 Ascend vendor 和 ascend_config 补丁
  -> 注册 AFD 模型映射
  -> _registered = True
~~~

这里有两个容易混淆的边界：

- 包导入不能假定 GPU、NPU 或完整 vLLM 一定存在。模型映射和 patch import 失败的处理方式不同：核心路由和模型注册是 required，部分兼容补丁是 best-effort。
- register_afd() 是幂等的。第一次成功后再次调用不会重复修改全局 registry；如果 vLLM 不存在，函数会把当前注册状态标记为完成，让 CPU-only 的源码导入和单元测试继续进行。

NPU 还有一条导入前准备路径：__init__.py 会在需要时调用 prepare_afd_ascend950_vendor()，把 AFD 需要的 vendor 侧能力准备好。它属于平台适配准备，不等于模型或连接器已经创建。

源码入口：

- afd_plugin/__init__.py：register_afd()、模型映射、spawn workaround 和 NPU vendor preparation。
- pyproject.toml：vllm.general_plugins 的 entry point。
- docs/design/module/plugin_boundary.md：入口的生命周期、required/best-effort 分类和补丁边界。

## 2. 配置：一个 vLLM world 如何表达 A/F 角色

AFD 配置的规范位置是 VllmConfig.additional_config["afd"]。配置 namespace 的存在本身就是启用信号；顶层未知键会被拒绝，连接器专属参数放在 connector_extra_config 中，由连接器各自解析。

当前 AFDConfig 的核心字段：

| 字段 | 初始化含义 |
| --- | --- |
| role | attention 或 ffn；决定本进程进入哪种 Worker/ModelRunner 路径 |
| connector | P2pNcclAFDConnector、DeepEPM2NAFDConnector、CAMP2pAFDConnector、CAMAsyncAFDConnector |
| async_dp | 是否启用 async data-parallel 相关路径；CAM Async 要求为 true |
| host / port | A/F 控制面或握手地址，默认端口为 1239 |
| attention_dp_size / ffn_dp_size | A/F world 的 DP 规模，最终仍要和实际分布式拓扑匹配 |
| compute_gate_on_attention | gate/top-k 是否在 Attention 侧计算；不同模型/连接器有不同要求 |
| afd_process_group_timeout_s | AFD process group 超时，默认 120 秒 |
| connector_extra_config | DeepEP、CAM、网络、payload、lane 等连接器特有参数 |

验证不是只检查字段类型，而是把配置、平台和模型约束一起收敛：

~~~text
parse additional_config["afd"]
  -> normalize aliases and defaults
  -> check role / connector / host / port / DP sizes
  -> require VLLM_USE_V2_MODEL_RUNNER=1
  -> check platform-specific connector
  -> check model architecture and gate placement
  -> check TP/EP/PP/CP/DBO/quantization constraints
  -> derive worker class and runner class
~~~

当前设计没有 V1 fallback。CUDA Attention 使用 AFDAttentionWorker 和 AFDAttentionModelRunnerV2；NPU Attention 使用 AFDNPUAttentionWorker 和 AFDNPUAttentionModelRunnerV2。FFN 侧也要求 ModelRunnerV2，不能因为没有普通请求就绕过 vLLM 的 V2 部署契约。

## 3. 传统 vLLM Attention 初始化

Attention 进程仍由 vLLM 的 EngineCore、scheduler、Worker 启动。AFD 只在 Worker 和 ModelRunner 的明确边界插入：

~~~text
vLLM Worker construction
  -> AFD config/role/connector validation
  -> native device initialization
  -> AFDAttentionWorker._make_model_runner()
       -> AFDAttentionModelRunnerV2
  -> model config normalized to an AFD model alias
  -> model load and native vLLM backend setup
  -> connector object creation
  -> connector.initialize() at the end of load_model()
  -> graph/profile/KV-cache preparation
~~~

AFDAttentionWorker.init_device() 先让 vLLM 建立设备和基础并行环境，再校验 AFD stack；_make_model_runner() 返回 V2 runner。V2 runner 是对 vLLM 原生 ModelRunnerV2 的薄层扩展，保留原生的 request state、input preparation、attention metadata、KV cache、sampling 和 output path。

连接器对象可以在较早阶段被构造，但真正的 process group、communicator、buffer 和握手通常延迟到 load_model() 的末尾。这样做的原因是模型 backend 和权重加载先完成，连接器初始化失败可以在 profiling/capture 前暴露，同时避免让通信资源与尚未完成的模型 setup 交错。

初始化完成的 Attention 侧所有权：

| 资源 | 所有者 | 说明 |
| --- | --- | --- |
| 请求队列、scheduler、KV cache | vLLM EngineCore / Attention Worker | AFD 不复制请求入口 |
| AFD metadata sidecar | AFDForwardContext 与 V2 runner mixin | 与原生 ForwardContext 一起进入模型执行 |
| AFD connector | Attention runner/worker | 持有 A→F 与 F→A 通道 |
| 模型权重、native graph | vLLM model runner / AFD model wrapper | AFD wrapper 只改变跨层边界 |

## 4. 传统 vLLM FFN 初始化

FFN 进程的启动方式仍可能走 vLLM，但它的职责被压缩成“加载专家、等待 AFD 数据、执行并返回”。它没有普通用户请求，因此也不应该创建一套会驱动请求级 scheduler/KV cache 的路径。

~~~text
FFN role config
  -> AFDFFNWorker or AFDNPUFFNWorker
  -> native device init
  -> choose GPUFFNModelRunner / GPUFFNRoutedExpertsModelRunner
     or AFDNPUFFNModelRunner / AsyncNPUFFNModelRunner
  -> load expert model
  -> initialize an empty KV-cache contract
  -> connector.initialize()
  -> start connector-driven daemon loop
~~~

GPU FFN worker 的 _make_model_runner() 会根据连接器是否实现 AFDRoutedExpertsConnector 选择普通 FFN runner 或 routed-experts runner。NPU worker 的 create_npu_ffn_model_runner() 会在 CAMAsync 下选择 AsyncNPUFFNModelRunner，传统同步连接器则使用同步 runner。

“empty KV cache”是接口兼容和 vLLM 初始化流程的占位，不表示 FFN 侧参与 token 的历史缓存。真正的 FFN 输入来自连接器 payload；FFN 侧的 loop 由 control plane 或 connector session 驱动。

## 5. standalone FFN 初始化

standalone FFN 是第二条初始化路径，入口为：

~~~text
python -m afd_plugin.ffn_faas serve ...
~~~

它绕过 vLLM EngineCore 的普通服务层，保留 AFD 所需的设备、模型和连接器能力：

~~~text
CLI / adapter
  -> FFNLaunch
  -> FFNService (CPU lifecycle + HTTP status)
  -> FFNModelRunner
       -> backend_factory
       -> prepare model/communicator/graph
       -> READY
       -> receiver thread or async session
~~~

FFNService 只负责 CPU 侧生命周期和管理接口：STARTING、LOADING、CONNECTING、WARMUP、READY、STOPPING、STOPPED、FAILED。/status、/ready、/health 和 POST /stop 不能替代设备级握手；READY 表示 backend 已通过准备阶段，不能理解成某一次 A/F 请求已经完成。

GPU standalone 使用 F-only vLLM world 加 AFD M2N world：

- F-only world 负责加载 routed experts；
- AFD world 负责 Attention 到 FFN 的 M2N transport；
- standalone 进程没有普通 Worker、EngineCore、scheduler 或请求级 KV cache；
- GPU backend 使用 DeepEPM2NFFNBackend，底层执行 GPUFFNRoutedExpertsModelRunner。

NPU standalone 使用 CAMFFNBackend 和 AsyncNPUFFNModelRunner：

- CLI 接收 native vLLM 参数，再由 adapter 形成 FFNLaunch；
- runner 独立加载 target/draft 模型需要的层；
- connector 启动 CAM session，再准备 eager/full graph；
- AsyncNPUFFNModelRunner 通过 FFNExecutionSession 驱动 layered 或 Mega executor；
- 如果 receiver 退出前资源未释放，runner 会保留资源所有权并把失败状态报告给上层，避免“状态说 stopped 但 device/CAM 仍在使用”。

## 6. rank、process group 和 A/F 拓扑

初始化阶段的拓扑不是一个单独的 rank 数字，而是三组约束的交集：

1. vLLM 自己的 DP/TP/EP/PP 配置；
2. AFD attention_dp_size、ffn_dp_size 和 role；
3. 具体 connector 对 world 排列、通信域和分片方式的要求。

通用的推理方式是：

~~~text
local vLLM rank
  -> determine role (A or F)
  -> derive A/F DP identity
  -> map peer rank by connector topology
  -> validate world sizes and placement
  -> create process groups / communicator
~~~

P2P 连接器使用相对直接的 A/F peer 配对；DeepEP M2N 允许 A/F 规模不同，但要求 FFN TP=1、专家数能被 F world 整除，并且通信域和 SM90+ 等能力满足约束；CAMP2P 是 NPU 上的 F-first 传统路径；CAM Async 是 Attention-first 的 Push/Pull session，要求 async_dp=true 且通常要求 Attention 侧计算 gate。

连接器初始化前只应保留配置和 rank 信息。具体 communicator、buffer、stream、event 和 session 在 connector.initialize() 或 session.start() 中创建，关闭时由同一连接器负责回收。

## 7. 模型映射与权重所有权

register_afd() 注册的模型别名把同一个架构导向不同的 AFD wrapper。例如 DeepSeek V2/V3/V3.2/GLM 进入 DeepSeek V2 wrapper；DeepSeek V4 根据设备选择 CUDA 或 NPU wrapper；DSpark draft model 进入 NPU DSpark wrapper；Qwen3 MoE 和 Qwen3.5 MoE 分别进入对应 routed/model integration 路径。

模型映射解决“哪个类负责哪一段”的问题，但不把权重复制给另一侧：

- Attention 侧保留 embedding、attention、residual/norm、采样前后的 native 逻辑；
- FFN 侧加载专家层和 routed experts；
- DeepSeek V4、Qwen3、Qwen3.5/3.6 的 gate/top-k 所有权随模型和 connector 改变；
- DSpark 的 target/draft 侧模型和层 id 在 NPU Async runner 初始化阶段明确配置。

具体切分见 docs/design/module/model_integration.md。初始化阅读时应先确认模型、role、connector 三者已经收敛，再进入 runtime；否则同名模型可能在 CUDA/NPU 或 gate-on-A/gate-on-F 路径下表现不同。

## 8. 初始化不变量

完成初始化后，下面这些条件应同时成立：

- plugin entry point 已注册，required 的 routing strategy 和 model mapping 存在；
- AFD namespace 已解析，role/connector/platform/模型约束通过；
- GPU/NPU 两侧都使用 ModelRunnerV2；
- Attention 侧拥有 scheduler、KV cache 和 request state；
- FFN 侧拥有专家模型、empty KV contract 和 connector-driven loop；
- connector 仍是通信资源、payload buffer、session 和 cleanup 的所有者；
- standalone service 的 READY 只在 backend prepare 成功后出现；
- 任一初始化失败都能在 profiling/capture 前或明确的 session 状态中报告。

这些是从当前源码调用关系和设计文档归纳出的运行时不变量；设备级 rank、graph 和通信能力仍需结合实际启动参数和对应 E2E 验证。


## 9. 当前提交的 NPU FFN 启动修复

本次同步到的 HEAD 是 e4ddab1。该提交修复了一个很具体的启动边界：API 启动期间 EngineCore 会发送 reset_mm_cache utility RPC；继承自 NPUWorker 的默认处理会把 RPC 转给 FFN model runner，而 FFN runner 是 activation-only runner，没有 multimodal cache 接口，因而触发 AttributeError。

当前 AFDNPUFFNWorker 在 afd_plugin/v1/worker/npu/ffn_worker.py 中直接实现 reset_mm_cache()，以 no-op acknowledge 结束 RPC。这个处理同时覆盖同步和异步 connector，因为两者都使用同一个 NPU FFN worker；tests/unit/v1/worker/test_npu_runtime.py 增加了启动 RPC 回归测试。

这说明“FFN 不拥有 multimodal/KV cache”不仅是架构描述，也需要在 vLLM 的 utility RPC 边界上显式实现。阅读其他 vLLM worker RPC 时，应先确认它是否假设了 Attention 或 multimodal model 的状态。

