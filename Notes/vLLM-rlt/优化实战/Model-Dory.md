---
tags:
  - vllm-rlt
  - dory
  - kernel-optimization
updated: 2026-11-30
---

# Dory MLP 优化实战：从 JustNorm 到 Down Projection

这份记录写的是截至 2026-11-30 的探索过程。目标一直是弄清 Dory MLP 哪些计算可以安全融合，以及融合后是否真的更快；当前保留的 standalone kernel 仍未接入 `DoryMLP.forward`，融合 down-proj 原型在测量发现明显退化后已删除。

## 起点：先从代数结构找机会

当前 `DoryMLP` 先分别计算 gate 和 up 两个线性投影，再乘 `suv_gate` / `suv_up` 和 `suv_factor`，做 SiLU 乘法、justnorm，最后执行 down projection。模型代码见 `vllm_rlt/models/dory.py` 的 `DoryMLP`。

```python
gate = self.gate_proj(hidden)
up = self.up_proj(hidden)
gate = (gate.float() * (self.suv_gate.float() * self.suv_factor)).to(gate.dtype)
up = (up.float() * (self.suv_up.float() * self.suv_factor)).to(up.dtype)
mixed = (F.silu(gate.float()) * up.float()).to(gate.dtype)
return self.down_proj(justnorm(mixed))
```

推理时，加载后的 `suv_gate` 和 `suv_up` 不再变化，可以考虑按输出通道缩放 gate/up 投影权重；gate 和 up 两个投影也可以合成一次联合投影，再切成两半。这个方向看起来能减少算子调用，但投影累加、缩放和 dtype cast 的先后顺序会改变舍入，因此不能只凭代数等价就认为数值完全一致。当前还没有实现这条权重融合路径。

另一个明显边界是 `silu(gate) * up` 和 justnorm。它们只依赖每一行，可以先单独验证 kernel，再考虑和 down projection 一起融合。

## 第一轮：实现 SiLU 乘法和 JustNorm

第一版 CUDA 算子让每个 256-thread block 处理一行。线程先计算并舍入 `silu(gate) * up`，warp 内归约平方和，再把各 warp 的结果写入 shared memory 完成 block reduction。算出 inverse norm 后，输出每个归一化元素。

最初把尚未归一化的乘积写入 `out` 作为暂存，归约后再读出来归一化。这会让每个元素多一次 global-memory 写入和读取，但避免重复计算 SiLU，也不需要为整行保留大量寄存器。

## 第二轮：少一次 global-memory 暂存是否更快

我一开始把“少一次写和读”当成明确的优化方向。按用户建议，我改成在线程寄存器里保留乘积，等 block 得到行范数后再一次性写最终结果。对 hidden=7168、256 个线程，每线程大约要保留 28 个元素；实现按模板容量选了 32 个元素的寄存器数组。更宽的行则回头重算 SiLU 乘积。

A100 BF16 的配对 CUDA Graph 结果没有支持这个假设：

| rows | 暂存路径 | 寄存器路径 |
| ---: | ---: | ---: |
| 1 | 9.50 µs | 9.67 µs |
| 16 | 10.21 µs | 10.24 µs |
| 128 | 10.95 µs | 10.92 µs |
| 512 | 16.17 µs | 22.01 µs |
| 1024 | 54.77 µs | 84.07 µs |

小 batch 几乎没有收益，rows=512/1024 时反而明显变慢。少搬运的数据量没有抵消更高的寄存器压力和潜在 occupancy 损失；后者是合理解释，但这轮没有用 profiler 确认，不能当成已证实的根因。配对报告 `dory/model-optimization/artifacts/silu-mul-and-justnorm/paired-a100-bf16-7168.json` 标记为只测延迟，正确性需要由独立测试确认。

这次实验让我修正了“少一次 global-memory 访问必然更快”的直觉。对这个 kernel，保持固定的每线程工作量、让更多 block 同时驻留，可能比省掉一小段中间流量更重要。按用户要求，CUDA standalone kernel 已回退到 `out` 暂存的两遍实现，避免继续保留这项没有收益的改动。当前代码在 `dory/model-optimization/csrc/activation/silu_mul_and_norm.cu`。

## 第三轮：把 GEMM 作为融合中心

接下来尝试把 SiLU 乘法、行范数和 down projection 放进一个 kernel。这里最关键的等式是：

```text
justnorm(A) @ W.T = (A @ W.T) / sqrt(sum(A * A) + eps)
```

down projection 没有 bias，所以行尺度可以放在 GEMM 之后。用户也提醒不必把完整 A 行块放进 shared memory：按 K 分块生成 A tile，边算 GEMM 边累计平方和即可。当时的 CUDA 原型以 GEMM 为中心，参数为 16 行、64 个输出列、每轮 K=128；A 和 down weight tile 放入 shared memory，WMMA 累加 FP32 输出，最后除以每行范数。该原型刻意省略 normalized A 再舍入回 BF16/FP16 的步骤。

A100 BF16、hidden=7168、output=2560 的新一轮空闲 GPU 测量中，分离路径（native justnorm + PyTorch linear）为 44.49/47.89/59.38 µs，融合 CUDA kernel 为 749.12/1054.38/1086.44 µs（rows=1/16/128）。K+8 padding 版本的 correctness check 已通过，但延迟仍慢约 16.8/22.0/18.3 倍。当前设计每个输出列 tile 都会重新生成对应的 A tile 并重新累计范数；低 rows 时输出 tile 数也不足以充分铺满 GPU。这些是从源码能看见的额外工作和并行度限制，具体占比还没有 profiler 证据。

## 第四轮：Triton 融合 GEMM 原型

随后写了 Triton 版 fused down projection：一个 program 负责一个输出 tile，在 K 循环内生成舍入后的 SiLU 乘积、累计行平方和并执行 `tl.dot`，最后统一缩放输出。它没有把完整 A 写入 global memory。

在同一 A100 尺寸上，空闲 GPU 重测的 Triton 原型为 251.34/253.53/360.00 µs，分离路径为 44.49/47.89/59.38 µs；它比 CUDA WMMA 原型快，但仍慢约 5.3–6.1 倍。rows=2、hidden=65、output=19 的尾块 BF16 smoke case 和 Dory 实际尺寸的 BF16 correctness check 均通过。新的无争用样本稳定，原始结果保存在 `dory/model-optimization/artifacts/dory-20261130/downproj-kpad-bf16-free.json`。

## 第五轮：独立 Triton JustNorm 与 A tile 范数存放

为和回退后的 CUDA 算子直接比较，新增了独立 Triton `silu_mul_and_justnorm`：每个 program 处理一整行，把宽度补到下一个 2 的幂，计算并保留舍入后的乘积，归约平方和，再写归一化结果。它支持 FP32、FP16、BF16，以及最后一维连续的 packed projection chunk view。代码在 `dory/model-optimization/vllm_rlt/kernels/dory_triton.py`，对比 Torch eager、native CUDA 和 Triton 的 benchmark 在 `dory/model-optimization/benchmarks/kernels/silu_mul_and_justnorm.py`。本轮在 A100 上完成 BF16/FP16、separate/packed 的 correctness 与延迟测试，数据见下方。

最近又尝试把 fused GEMM kernel 的 `row_sums` 放入 A tile 每行的 padding。直接把 stride 从 K 改成 K+1 有两个问题：A tile 元素是 16-bit，一个 padding 元素装不下 FP32 范数；而 WMMA 的 16-bit leading dimension 需要满足 8-element 对齐，129 不合法。因此实现改成每行 `K+8`、stride=136；A 数据仍占前 128 列，最后两个 16-bit 槽位按位存放一个 FP32 `row_sum`，其余 padding 用于满足 WMMA stride 对齐。独立的 `row_sums` shared array 已移除。该布局已在服务器编译，并通过本轮 Dory 实际尺寸 BF16 correctness 与延迟测试；结果仍然表明 fused CUDA kernel 远慢于分离路径。

## GPU 空闲后的延迟与正确性结果

测试设备为 NVIDIA A100 80GB PCIe（GPU 0）；测试前 `nvidia-smi` 显示两张卡均为 0 MiB、0% 利用率。服务器环境为 PyTorch 2.14.0+cu130、CUDA 13.0、Triton 3.8.0。所有延迟均通过 CUDA Graph 测量，justnorm 每个配置 5 个样本、每个 graph 20 次调用并重放 20 次；down-proj 每个配置 5 个样本、每个 graph 10 次调用并重放 20 次。表中是样本中位数，单位 µs。benchmark 的 correctness check 均通过；这轮没有采 profiler 数据。

JustNorm 中 `S/P` 分别表示 separate 投影张量和 packed projection chunk view。三个数字列依次是 Torch eager、回退后的 CUDA staging kernel 和 Triton kernel：

| dtype | rows | eager S/P | CUDA S/P | Triton S/P |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 1 | 25.10 / 25.05 | 9.50 / 9.48 | 3.43 / 3.46 |
| BF16 | 16 | 41.72 / 43.54 | 10.24 / 10.17 | 3.68 / 3.64 |
| BF16 | 128 | 60.54 / 63.69 | 10.99 / 11.02 | 5.37 / 5.32 |
| BF16 | 512 | 157.94 / 161.36 | 15.83 / 16.96 | 10.03 / 9.97 |
| BF16 | 1024 | 391.46 / 397.75 | 54.76 / 54.64 | 33.18 / 33.08 |
| FP16 | 1 | 24.91 / 24.86 | 9.40 / 9.36 | 3.23 / 3.23 |
| FP16 | 16 | 41.60 / 43.33 | 10.10 / 10.03 | 3.42 / 3.39 |
| FP16 | 128 | 60.67 / 63.65 | 10.92 / 10.92 | 4.90 / 4.89 |
| FP16 | 512 | 157.94 / 161.18 | 15.80 / 16.84 | 9.36 / 9.24 |
| FP16 | 1024 | 391.14 / 397.05 | 54.77 / 54.77 | 33.02 / 33.11 |

在这些尺寸上，Triton 相对 native CUDA staging kernel 提升约 1.58–2.96 倍，相对 Torch eager 提升约 7.24–17.45 倍。separate 和 packed 的结果接近，说明这个实现可以直接处理连续的 chunk view。该结果只覆盖独立算子，不代表完整 Dory MLP 的端到端收益。BF16 和 FP16 原始样本及 source hash 分别保存在 `dory/model-optimization/artifacts/dory-20261130/silu-bf16-k8-free.json`、`dory/model-optimization/artifacts/dory-20261130/silu-fp16-k8-free.json`。

K+8 A tile 版本和 Triton fused down-proj 的 BF16 latency：

| rows | separate native | fused CUDA K+8 | fused Triton |
| ---: | ---: | ---: | ---: |
| 1 | 44.49 | 749.12 | 251.34 |
| 16 | 47.89 | 1054.38 | 253.53 |
| 128 | 59.38 | 1086.44 | 360.00 |

K+8 布局通过运行时 correctness，但没有改善融合 CUDA 延迟。融合 Triton 同样慢于 separate 路径，因此暂时不应把 fused down-proj 接入 `DoryMLP.forward`。原始五次样本、correctness 状态、版本和源文件 hash 在 `dory/model-optimization/artifacts/dory-20261130/downproj-kpad-bf16-free.json`。

### 与完整语义的 naive PyTorch 路径直接比较

修正后的 naive 路径保留 Dory 的全部算子顺序：

```python
mixed = (F.silu(gate.float()) * up.float()).to(gate.dtype)
mixed32 = mixed.float()
normalized = (
    mixed32 * torch.rsqrt(mixed32.square().sum(-1, keepdim=True) + 1e-6)
).to(gate.dtype)
output = F.linear(normalized, weight)
```

之前不带 JustNorm 的结果来自我对表达式的误读，只能作为历史诊断数据，不代表 Dory 路径；对应 JSON 文件仍保留，但不纳入以下对比。本轮用空闲的物理 GPU 1 重跑了完整路径；GPU 0 当时有其他进程占用。每配置 5 次 CUDA Graph 测量，环境与前述相同，correctness 检查覆盖所有路径。表格给出样本中位数，单位 µs：

| dtype | rows | naive Torch（含 JustNorm） | Triton JustNorm + linear | fused Triton | fused CUDA | CUDA JustNorm + linear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 56.87 | 31.19 | 252.12 | 749.94 | 44.49 |
| BF16 | 16 | 76.53 | 33.92 | 254.07 | 1054.34 | 47.90 |
| BF16 | 128 | 110.02 | 45.10 | 361.45 | 1088.24 | 58.87 |
| FP16 | 1 | 56.75 | 31.12 | 271.08 | 761.56 | 44.39 |
| FP16 | 16 | 76.41 | 33.73 | 269.06 | 1066.66 | 47.85 |
| FP16 | 128 | 109.37 | 46.20 | 363.08 | 1081.97 | 60.30 |

所有路径现在计算同一功能。Triton JustNorm + `F.linear` 是这组配置中最快的分离实现，比 naive PyTorch 路径快约 1.8–2.4 倍。融合 Triton 相对 Triton JustNorm + linear 慢约 7.5–8.7 倍；融合 CUDA 慢约 23–32 倍。融合省下的 kernel launch 和归一化中间张量读写没有抵消 GEMM 融合原型的额外工作。

源码上能确认一项主要的重复计算：输出宽度 2560、`BLOCK_N=64` 产生 40 个 N tile。融合 Triton 的每个 `[BLOCK_M, BLOCK_N]` program 都会重新加载 gate/up、重新计算 SiLU 乘积并累计相同行块的范数，所以同一 M 行块的激活工作在 40 个 N tile 中重复；K=7168、`BLOCK_K=64` 还让每个 program 循环 112 次。分离路径只计算一次 JustNorm，再把结果交给 PyTorch `F.linear`。源码可确认重复工作存在，但本轮没有 profiler，不能精确归因各项耗时占比。Triton fused 与 CUDA fused 相对 Dory 参考均在 benchmark 容差内；naive PyTorch 路径也通过了与 Dory 参考的比较。

完整对照的每次样本、环境和 source hash 在 `dory/model-optimization/artifacts/dory-20261130/downproj-equivalent-bf16-gpu1.json` 和 `dory/model-optimization/artifacts/dory-20261130/downproj-equivalent-fp16-gpu1.json`。测量时使用的 benchmark 是 `benchmarks/kernels/dory_fused_down_proj.py`；由于其中的融合实现随后删除，这个临时 benchmark 文件也已移除。

## 当前状态和下一步

- `DoryMLP.forward` 仍保持原路径；standalone kernel 没有做端到端收益验证。
- standalone CUDA JustNorm 已回到 output staging 路径。寄存器版本在小 batch 没带来收益，在 rows=512/1024 明显变慢。
- standalone Triton JustNorm 已通过 A100 BF16/FP16 correctness，并在 rows=1–1024、width=7168 上快于 CUDA staging kernel 约 1.58–2.96 倍；尚未做 FP32 测量或 DoryMLP 端到端验证。
- fused CUDA/Triton down projection 在空闲 A100 上比完整语义的分离路径慢约 7.5–8.7 倍和 23–32 倍，因此已删除对应 kernel、Python API、Torch 注册、测试、文档和 benchmark 接线。相关 latency JSON 留作历史证据，不再有可在当前 checkout 中运行的 fused benchmark。
- A tile padding 的 `K+8` 方案随融合 CUDA kernel 一并删除；此前通过的编译和 correctness 结果只记录该原型的历史状态。
- 权重吸收 `suv_gate/up`、联合 gate/up projection 仍是尚未验证的方向；如推进，要单独记录投影数值误差和完整 MLP 延迟。

这轮性能测试在服务器 GPU 空闲时完成。设备是否空闲会随时间变化；复现前应重新检查可用设备，并保留原始 JSON 结果以便核对样本、版本和源码 hash。

## 复现实验入口

在 `dory/model-optimization` 仓库根目录中，扩展构建完成且 GPU 未被其他任务争用时：

```bash
CUDA_VISIBLE_DEVICES=<allocated_gpu> python -m benchmarks.kernels.silu_mul_and_justnorm \
  --rows 1,16,128,512,1024 --widths 7168 --dtypes bfloat16,float16 \
  --layouts separate,packed --repeats 5 --graph-calls 20 --graph-replays 20 \
  --output artifacts/dory-20261130/silu-results.json

```

融合 down-proj 的历史 raw JSON 保存在 `dory/model-optimization/artifacts/dory-20261130/`，其实现与 benchmark 源码已从当前工作树移除。结果应保留每次样本、正确性状态、源文件 hash 和 GPU/框架版本。单算子收益与完整 `DoryMLP` 收益应分开报告。
