# Travel Through vLLM-rlt-plugin2

> 本笔记按当前提交追踪 vLLM-RLT 插件从注册、请求接入、分阶段调度、KV 预留到 Worker 执行和结果提交的链路。

- 仓库：`vllm-rlt`
- 分支：`vllm-rlt-plugin2`
- Commit：`dd650d4fbeb279e238c151d14fe7db1a23376f0a`（`Target vLLM v0.35.0rc0`）
- Commit 时间：`2026-12-02 02:08:24 UTC`
- 整理时间：`2026-12-02 11:21:23 Asia/Shanghai`
- 范围：当前 checkout 中 Git 跟踪的 README、`vllm_rlt/`、`tests/plugin/` 和 `docs/`。工作区另有未跟踪文件，不纳入笔记，也未作修改。
- 验证：静态阅读源码、测试和文档；没有运行测试或模型 benchmark。

## 仓库目录

```text
vllm-rlt/
├── vllm_rlt/
│   ├── compat/       替换 vLLM Request 绑定，让 EngineCore 创建 LoopRequest
│   ├── core/         loop 状态、阶段调度、批构造、KV 预留、输出与异步调度
│   ├── entrypoints/  vllm-rlt serve CLI 和 RLT 参数
│   ├── models/       Inkling-2、Ouro 适配；Inkling 专用状态与图执行
│   ├── ops/          自定义算子扩展加载和 Python 封装
│   ├── worker/       Worker/ModelRunner、输入批、CUDA Graph、自投机
│   ├── plugin.py     vLLM general plugin 注册入口
│   ├── config.py     运行选项和 prefill 混批能力判定
│   └── parallel.py   并行调度相关纯函数
├── tests/
│   ├── plugin/       插件、调度/KV、异步、投机、Worker 与图执行测试
│   └──               serving、精度和算子构建测试
├── docs/
│   ├── accuracy.md           GSM8K-87 精度协议
│   ├── developer-guide.md    开发、性能和重构工作流
│   ├── kernels.md            自定义算子构建与选择
│   └── plugin-development.md 插件开发与历史实验记录
├── csrc/                     CUDA/C++ 扩展源码
├── benchmarks/               GSM8K、聊天模板和算子 benchmark
└── pyproject.toml             vLLM 依赖、CLI 和插件入口
```

## 入口与阅读顺序

```text
vllm-rlt serve
  -> entrypoints/cli.py
  -> vLLM ServeSubcommand + RLT scheduler_cls / worker_cls
  -> plugin.register()
      -> replace_request_class()
      -> 注册 Inkling-2 / Ouro 模型适配器
  -> EngineCore 创建 LoopRequest
  -> LoopScheduler.schedule()
      -> ReadyQueueView / LoopBatchBuilder
      -> KVCacheManager.allocate_slots()
      -> LoopSchedulerOutput(op, spans)
  -> LoopModelRunner.execute_model()
      -> LoopInputBuilder -> LoopExecution ContextVar
      -> 模型 PRELUDE / CORE / CODA forward
      -> 采样或保留设备端状态
  -> LoopScheduler.update_from_output()
      -> 关联提交记录、推进 span、提交 token、释放完成请求
```

阅读顺序：

1. [[Travel Through vLLM-rlt-plugin2/00-架构与边界|00 架构与边界]]：组件、状态归属和能力范围。
2. [[Travel Through vLLM-rlt-plugin2/01-启动与请求接入|01 启动与请求接入]]：CLI、插件发现、`LoopRequest`。
3. [[Travel Through vLLM-rlt-plugin2/02-阶段与调度|02 阶段与调度]]：`LoopSpan`、请求状态和批选择。
4. [[Travel Through vLLM-rlt-plugin2/03-KV与Prefill|03 KV 与 Prefill]]：前缀命中、页预留、回滚、分块 prompt。
5. [[Travel Through vLLM-rlt-plugin2/04-异步执行|04 异步执行]]：占位输出、提前推进、lookahead 和取消。
6. [[Travel Through vLLM-rlt-plugin2/05-Worker与ModelRunner|05 Worker 与 ModelRunner]]：执行分组、输入借用、UVA 和图捕获。
7. [[Travel Through vLLM-rlt-plugin2/06-模型与投机|06 模型与投机]]：Inkling、Ouro、自投机和 pipeline。
8. [[Travel Through vLLM-rlt-plugin2/07-测试与验证入口|07 测试与验证入口]]：按职责定位测试和文档。

## 状态边界

- `LoopScheduler` 拥有 CPU 侧权威进度：`_RequestState`、`_SpanProgress`、KV block 表和关联执行结果的 `_Submission`。
- `LoopModelRunner` 拥有 worker 执行期状态：模型中间态、draft state、prepared input view、异步输出和 UVA 完成事件。
- vLLM `KVCacheManager` 负责 KV block 分配、前缀引用和释放。RLT 决定何时预留，以及何时认为计算已完成。
- `LoopSchedulerOutput` 描述要执行什么；`LoopModelRunnerOutput` 描述执行结果。异步路径中，逻辑阶段已登记不等于 GPU forward 已完成。
- `request.num_computed_tokens` 表示连续已提交前缀。预留中的 prompt chunk、draft token 和 tentative span 不能当成已提交 token。
- 模型中间态按 request 与绝对 token 起点保存；KV 由 vLLM block table 管理，两者相关但不是同一份状态。

## 版本提醒

`README.md` 描述当前公开启动方式和参数。`docs/plugin-development.md` 保存开发过程与旧实验，里面的 RLT 内部参数和命令可能属于历史版本；当前行为以本提交的 `config.py`、`runtime_args.py`、`scheduler.py` 和对应测试为准。