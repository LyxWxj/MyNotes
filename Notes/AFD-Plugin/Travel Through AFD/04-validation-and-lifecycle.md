---
type: Note
title: Travel Through AFD — Validation and Lifecycle
repo: afd-plugin
commit: e4ddab1762a4ba5fee5da492fc13b470d1ff872a
---

# 04 — 验证与生命周期：补丁、支持矩阵、测试和停机

AFD 的验证不是启动前的一次 schema check，而是从 plugin registration 一直延伸到最后一个 connector/graph/receiver 关闭。当前提交把许多失败提前到配置、Worker 和 connector handshake；剩余的设备、graph、collective 和模型行为则由 unit、GPU/NPU 和 E2E 测试分层覆盖。

## 1. 兼容补丁的生命周期

当前上游基线在 docs/design/module/plugin_boundary.md 和 compatibility_and_patches.md 中固定为：

- vLLM 0.34.0，commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca；
- vLLM-Ascend，commit 7dcdb690caf879a17ab07382880d5773f5202e20；
- CANN、torch、torch-npu、Triton Ascend 和 CAM 版本按 docs/installation.md 的 pinned environment。

patch 应按以下顺序理解：

~~~text
plugin registration
  -> import grouped compat patches
  -> patch config/engine/async-DP/ModelRunnerV2 boundaries
  -> validate the resulting vLLM config
  -> Worker/runner executes against the patched contract
~~~

当前 patch inventory 包括 GPU MRV2 ubatching、GPU DeepSeek V4 DBO、NPU ModelRunnerV2 ubatching、NPU ascend_config/platform、async DP engine/forward context、config validation 和 EngineCore。非 patch 的适配层包括 runtime_config、routing simulator、routing_ids、forward_context 和 ops。

这些补丁对 private upstream API 有明确风险：版本漂移、grouped best-effort import 没有事务回滚、签名和 graph/DBO 语义变化。升级上游时，应重新对照 pinned commit 的函数签名和测试，而不是只检查 import 是否成功。

## 2. 支持矩阵的读法

当前 docs/support.md 给出的主要平台边界如下：

| 模型/路径 | CUDA | NPU | 关键限制 |
| --- | --- | --- | --- |
| DeepSeek V2/V3/V3.2 | P2P；V2 可用 DeepEP M2N | sync Ascend | DeepEP M2N 当前只接纳指定 V2 路径 |
| DeepSeek V4 Flash | CUDA P2P | CAMP2P 或 CAM Async | CAM Async 需 async DP、Attention-side gate 等条件 |
| Qwen3 MoE | P2P 或 DeepEP M2N | 不支持 | 不支持 SP MoE、EPLB、PP、spec decoding、LoRA |
| Qwen3.5/3.6 | text-only、language-model-only | 不支持/未验证 | 不支持 GDN DBO、Attention-side routing、PP、async、多模态 |
| DSpark target/draft | — | CAM 专用路径 | 由 NPU Async runner 和模型集成约束 |

DeepEP M2N 还要求 SM90+、FFN TP1、EP、linear placement、allgather/reducescatter、Triton MoE layout 等条件；CAMP2P 对 eager/ACL graph、DBO 和 gate placement 有组合限制；CAM Async 对 DeepSeek V4 W4A8/W8A8、async_dp=true、compute_gate_on_attention=true、dynamicQuant=1 有额外要求。

支持矩阵表示仓库声明的能力边界，不表示当前机器已经通过设备级执行。docs/support.md 也记录了已知验证限制：GSM8K 只选取前 300 条、DeepSeek V4 profile 仍以 smoke 为主、DeepSeek V2 Lite DBO shutdown 可能失败，以及历史 NPU shutdown 问题。

## 3. 配置和单元验证

建议先用 CPU-safe 测试确认初始化契约：

~~~text
uv run pytest tests/unit/config tests/unit/distributed
uv run pytest tests/unit/connectors
uv run pytest tests/unit/compat
uv run pytest tests/unit/v1/worker
uv run pytest tests/unit/model_executor tests/unit/ffn_faas
uv run ruff check .
~~~

这些命令是复核入口，本次笔记整理没有把它们当作已经执行的结果。各层测试关注点不同：

- config/validation：namespace、aliases、role、connector、worker、模型和平台约束；
- distributed：A/F rank、DP/TP/EP 拓扑和 domain；
- connectors：handshake、metadata、buffer、zero-row、状态和异常；
- compat：patch 的导入、生命周期、签名和当前 vLLM baseline；
- worker/model runner：V2 input preparation、DBO、graph、FFN daemon 和拒绝 scheduler 入口；
- ffn_faas：service phase、status/ready、backend prepare、receiver stop、pending resource；
- model tests：DeepSeek/Qwen gate、payload layout、NPU DSV4 和 routed proxy。

## 4. GPU/NPU/E2E 的分层证据

设备验证应按仓库目录和支持矩阵选择，而不是把所有模型放进同一条命令：

- tests/gpu/：CUDA P2P、DeepEP、MRV2、DBO、graph 和 connector runtime；
- tests/npu/：CAMP2P、CAM Async、NPU ModelRunnerV2、graph、async FFN；
- tests/e2e/：DeepSeek、Qwen3、Qwen3.5/3.6 适配器和 accuracy/smoke 场景。

执行设备测试前要确认 docs/installation.md 的 vLLM/CANN/torch-npu/CAM 版本、VLLM_USE_V2_MODEL_RUNNER=1、rank/world/TP/EP 参数和 connector_extra_config。否则测试失败可能来自环境或拓扑，而不是 AFD runtime。

## 5. 从启动到停机的状态机

传统 Attention 侧：

~~~text
configured
  -> worker/device ready
  -> model loaded
  -> connector initialized
  -> graph/profile/KV ready
  -> serving
  -> stop requests
  -> native work quiet
  -> connector close
  -> worker exit
~~~

传统 FFN 侧：

~~~text
configured
  -> device/model/empty-KV ready
  -> connector handshake
  -> daemon waiting
  -> receive -> compute -> send
  -> stop signal
  -> unblock control/receive
  -> join daemon
  -> close connector/model
~~~

standalone FFN 侧：

~~~text
STARTING -> LOADING -> CONNECTING -> WARMUP -> READY
  -> STOPPING -> STOPPED
                         \-> FAILED (if receiver/device resources remain)
~~~

FFNService 的 HTTP 状态是管理面；FFNModelRunner 和 backend 才知道 receiver 是否退出、CAM/DeepEP 是否 drain、device work 是否完成。若 stop timeout 到期但通信还在进行，代码保留资源 owner 并上报失败或 pending，避免在后台仍有工作时释放 communicator、buffer 或 graph。

GPU DeepEP standalone 还存在一个拓扑相关的停机条件：Attention 侧要退出并跨 lane barrier，F-only 进程不能单方面假设 transport 已经 quiet。NPU CAM Async 则必须走 session 的 quiet/drain/stopped，而不是只 join Python 线程。

## 6. 新提交后的架构检查点

当前 HEAD 是 e4ddab1762a4ba5fee5da492fc13b470d1ff872a，提交主题为 [NPU] Handle reset_mm_cache during FFN startup (#659)。因此阅读旧笔记时至少要重新检查：

- NPU FFN startup 是否在 reset_mm_cache 前后有新的初始化顺序；
- 旧版 NPU V1 runner、old async CAM model module 路径是否仍存在；
- forward_context.py、camp2p connector 和 async runtime 的导入路径是否已移动；
- 所有 CUDA/NPU launch 是否仍要求 ModelRunnerV2；
- standalone NPU FFN 的 startup、graph 和 receiver stop 是否与最新 session contract 一致。

这也是本次重写笔记的原因：旧笔记按 4e729524 的目录和 V1 runner 描述，无法准确解释当前提交的启动和运行时所有权。

## 7. 问题定位顺序

遇到一次失败，建议按下面顺序缩小范围：

1. plugin entry point 和 register_afd()：是否导入了正确补丁、routing strategy 和 model mapping？
2. config/validation：role、connector、V2、TP/EP/DBO/quantization 是否匹配？
3. Worker/model runner：是否建立了正确的 A/F runner，是否把 scheduler 入口误用于 FFN？
4. connector handshake：rank、domain、payload schema、split lengths、SM90+/CAM capability 是否一致？
5. native execution：graph、stream、event、expert kernel 或 CAM/DeepEP op 是否报错？
6. cleanup：receiver 是否退出、session 是否 drain、资源 owner 是否仍被保留？

每一步都应能找到一个具体 owner 和可观测状态；只看最终的 HTTP 500 或进程退出码，无法判断问题是在 admission、transport、compute 还是 shutdown。

## 8. 证据与推断

源码明确事实包括：register_afd() 的注册顺序、四种公开 connector、ModelRunnerV2 要求、FFN scheduler 入口拒绝、CAM Push/Pull session、standalone service phase 和 pending resource 处理。由这些事实推断出的运行时结论包括：FFN 不拥有请求级 KV cache、connector 是 buffer/通信的 owner、A 侧是 request admission 的 owner、stop 必须遵循 drain → receiver exit → device completion → close。

如果需要把这些推断变成可执行证据，应补跑对应 unit/device/E2E 测试，并把 world size、模型、connector、graph mode、quantization 和 commit 一起记录。

