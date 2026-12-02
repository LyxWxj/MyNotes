# 03 KV 与 Prefill

## 所有者和前缀语义

`LoopScheduler.__init__()` 用 vLLM KV config 创建 `KVCacheManager`。RLT 不分配 GPU KV tensor；它声明 request 需要多少 token 位置，再把 block table delta 放入 `LoopSchedulerOutput`。KV 已分配只表示有空间，不说明该区间所有 loop depth 已完成。

`request.num_computed_tokens` 表示连续已提交前缀。刚分配的 prompt block 不能立刻对其他请求作为 prefix hit；只有 terminal operation 完成后才通过 `cache_blocks()` 发布。

## Admission 和 reservation

对无活动 span 的请求，`_get_ready_entry_work()` 从 computed prefix 或已有 span 尾部计算下一个位置，再按 token budget、prefill chunk size 和窗口裁剪。`_reserve_span()` 流程：

```text
确定 start 与 prefix hit blocks
  -> _plan_entry_span() 生成 _SpanProgress
  -> 计算本次 token/block 需求
  -> reserve_slots() 调 KVCacheManager.allocate_slots(
       delay_cache_blocks=True
     )
  -> commit_reservation() 更新 RequestStatus、span、block delta
```

首次 admission 可通过 `get_computed_blocks()` 找 prefix hit。`commit_reservation()` 将 hit token 计入 computed prefix，标记 RUNNING，span 入 `state.spans`，block IDs 等待下次计划送给 Worker。`delay_cache_blocks=True` 避免未写入 block 被作为 prefix 暴露。`update_from_output()` 仅在 prompt terminal 完成后缓存 `min(span.token_end, num_prompt_tokens)`。

## 候选回滚

条件性合批可能先给候选 entry 预留 KV，之后发现另一项失败或 batch 形状不合法。`EntryCheckpoint.capture()` 记录 request status、computed prefix、chunk、block table 长度、new block IDs 和 pending COW；rollback 时释放新 entry 的临时表，或截断 running request 新增的尾页，回退 manager 的 new block IDs/pending COW，删除 span 并恢复 request、chunk、age 和 scheduler block delta。

这是 schedule 阶段回滚；候选还没发出 forward，不是在撤销 GPU 计算。

## Chunk、窗口与 preemption

`prefill_chunk_size` 由最大 scheduled token 数和 `long_prefill_token_threshold` 限制。每个 prompt chunk 要经过模型要求的 loop depths，才进入连续完成前缀。

`prefill_window` 默认约为 `2 * max_num_scheduled_tokens * num_loops`。`_prefill_capacity()` 根据未完成 prompt span 的剩余深度扣减 outstanding 工作；窗口耗尽时暂停新增 prompt work，等现有 chunk 跨过深度前沿再开放 admission。它约束尚未穿过各阶段的 prompt 工作量，不是 GPU KV 总容量。Mixed prefill CORE 还需通过 Runner layout、fast-prefill 和 backend 条件。CODA prompt tail 可由 `_append_split_prefill_coda()` 分段，`coda_remainder` 记录剩余长度。

KV 申请失败后，Scheduler 先尝试其他候选或更小的 legal span；最终才找 victim。`_try_preempt_for_kv()` 只抢占 RUNNING、没有 in-flight span、未在当前 batch 且可安全 replay 的 request。抢占释放 KV、通知 Worker 删除 state，`reset_preempted_request()` 清空 span/computed prefix/chunk 并标记 PREEMPTED，之后从头算。

## 源码与测试

`core/scheduler.py:98` / `435` / `765` / `831` / `913`、`core/kv_reservation.py`、`core/batch_builder.py`。测试：`test_scheduler_lifecycle.py`（prefix/进度）、`test_scheduler_rollback.py`（回滚/preemption）、`test_scheduler_stages.py`（chunk/window）。