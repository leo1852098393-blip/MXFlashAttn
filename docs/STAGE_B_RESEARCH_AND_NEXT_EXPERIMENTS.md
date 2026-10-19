# Stage B Research and Next Experiments

更新时间：2026-10-19

## 当前证据边界

本项目已经证明两件事：

1. C500 M1 Split-KV kernel 可以在真实 vLLM 0.17.0、Qwen3-4B 生成链路中执行。
2. 当前固定 launch 选择在已测 batch=16、32 输出 token 配置下仍比参考路径慢约 6.4%，
   且小样本输出一致性未达到 promotion gate。

因此，下一轮目标不是把 M1 强行设为默认，而是找到“在哪些精确 shape 上值得使用”，
并先解决输出一致性，再谈默认 dispatch。

## 论文到工程决策

### FlashAttention-2

FlashAttention-2 的核心启发是工作划分、单头跨 thread block 并行，以及减少
shared-memory 通信。对本项目的直接映射是：

- 把 `batch、KV length、GQA、head_dim、NP、ROWS` 作为一个联合 shape；
- 对每个 shape 测量 occupancy、kernel latency 和 combine 开销；
- 不假设一个 `NP` 或一个 `ROWS` 对所有 C500 workload 都最优；
- 保留当前 `mov_shfl`/寄存器归约探针，继续确认 wave64 下的归约成本。

### FlashDecoding++

FlashDecoding++ 说明 split-KV 的统一 max、异步 softmax 和启发式 dataflow
可以减少 partial softmax 的同步开销。项目当前的 UM/UM2 已经是这一方向的
C500 适配，但必须继续做三件事：

- 对 UM、UM2、online 三种模式逐 shape 测量，而不是只看单一长序列；
- 把溢出、极端 logits、BF16 和长上下文作为 correctness gate；
- 把 dataflow/profile 选择和 kernel 结果分开记录，避免把论文中的通用收益
  直接套成 C500 性能承诺。

### FlashInfer

FlashInfer 强调 paged KV、动态 serving、负载均衡和 CUDA Graph 兼容。对本项目
最有价值的不是复制完整框架，而是：

- 让 vLLM graph capture 的 padded query 与真实 decode 子集有明确契约；
- 记录每次请求的实际 decode token 数、KV 长度和 page 数；
- 用请求形状 profile 选择 split 或 vendor，而不是仅用 batch 阈值；
- 为未来的动态 batch 做固定 capture shape 与真实工作量的分离。

### LeanAttention

LeanAttention 把 decode 的 split/fix-up 设计成硬件感知的精确 attention，
提醒我们当前 `grid.z=NP + combine` 只是一个基线。若 C500 上 M1 继续落后，
下一项值得研究的是减少 combine 中间状态和不必要的同步，而不是先扩大
Python 调度层。

## 下一轮上机实验矩阵

每一个候选必须用独立进程运行，且保存 dispatch histogram、输出 token ids、
wall time、token/s、显存和 kernel 参数。

### M1 profile sweep

- `batch`: 1, 4, 8, 16, 32
- `KV length`: 512, 1024, 2048, 4096, 8192, 16384
- `GQA`: 2, 4, 8
- `head_dim`: 64, 128
- `dtype`: FP16, BF16
- `UM`: 0, 1, 2
- `NP`: 1, 2, 4, 8, 16, 32, 64

最低验收：

- 参考输出与 M1 token ids 完全一致，或记录明确的数值/采样差异；
- `m1_split_decode` 事件数大于零；
- 统计 split kernel 和 combine 的总时间；
- 每个 shape 至少 3 次稳定测量；
- 未达到收益门槛的 shape 标记为 vendor，而不是加入 profile。

### Correctness stress

- `seq_len`: 1 到 16384；
- 随机 logits 放大、全零 KV、单页和跨页 KV；
- page table 非连续物理页；
- FP16/BF16；
- GQA 2/4/8；
- 生成 128 token 以上，并比较 token ids 与逐步输出。

### M2 prefill

只有在具备真正的 MACA/C500 native kernel 设计和编译入口后才继续。当前
Python prototype 已经确认慢 8--32 倍，不再投入 Python 层微优化，也不接入
默认 dispatcher。

## 实施顺序

1. 使用 `MXFA_M1_NP` 和 `MXFA_M1_CHUNK_LEN` 做独立进程 profile sweep。
2. 先定位输出不一致的最小 shape，再检查 split combine、UM 缩放和 page 边界。
3. 形成精确 profile；只有 profile 标记 `calibrated=true` 且通过一致性 gate
   的点才允许选择 M1。
4. 对 graph capture 单独设计单 token decode 子集，不把 padded query 直接塞入
   M1 `[B, 1, H, D]` contract。
5. 最后才考虑默认 dispatcher 和对外性能表述。

## 实验结果汇总

profile sweep 完成后，先运行汇总器：

```bash
python scripts/summarize_c500_m1_profile.py artifacts/m1-profile \
  --head-dim 128 --gqa-ratio 4 \
  --output artifacts/m1-profile/summary.json
```

汇总器只把“v7 和 M1 都有真实 dispatch 证据、且吞吐提升达到门槛”的
点标为候选；输出的 profile 仍然是 `calibrated=false`，因为 token-level
一致性、重复运行稳定性和跨形状参数仍需单独验收。

## 参考资料

- FlashAttention-2: https://arxiv.org/abs/2307.08691
- FlashDecoding++: https://proceedings.mlsys.org/paper_files/paper/2024/file/5321b1dabcd2be188d796c21b733e8c7-Paper-Conference.pdf
- FlashInfer: https://arxiv.org/abs/2501.01005
- LeanAttention: https://proceedings.mlsys.org/paper_files/paper/2025/hash/16ec6494e9b5a4138de7238761d715b4-Paper-Conference.pdf
