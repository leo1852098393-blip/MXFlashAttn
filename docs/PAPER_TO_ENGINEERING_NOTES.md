# 论文到 MXFlashAttn 的工程路线

更新时间：2026-10-23

这份笔记不是把论文结果直接套到 C500，而是把可迁移的机制拆成可验证的
工程假设。所有性能结论都必须重新在 C500 上测量。

## 1. FlashAttention-2：先优化工作划分

FlashAttention-2 指出，attention 的瓶颈不只在访存，还包括 thread block
之间的工作划分、单头并行度，以及 warp 间不必要的 shared-memory 通信。
这与 MXFlashAttn 当前 M1 的主要风险高度相关：一个固定 NP/ROWS 配置不可能
覆盖 batch、KV 长度、GQA 和 head_dim 的全部组合。

对本项目的直接动作：

- 把 `batch、KV length、GQA、head_dim、dtype、NP、rows_block、UM` 作为完整
  workload key，而不是只按 batch 选择；
- 单独记录 split、combine、launch 和总 attention 时间；
- 对低并发 shape 检查是否真的增加了有效并行度；
- 对高并发 shape 检查 split 数是否已经超过收益点，避免 combine 反噬；
- 把 wave/warp 归约和 shared-memory 读写作为独立探针，不用 E2E token/s
  反推它们的时间。

论文：FlashAttention-2, arXiv:2307.08691。

2026-10-23 在 C500 上完成了 query-head CTA 实验：单独增加每个 query head
的 CTA 后，direct 路径在 18 个短上下文 shape 中均慢于 vendor。与 split-KV
结合后，`B=1/S=128/GQA=4` 和 `GQA=8` 在 25 轮测量中快于 vendor；其中
GQA=8 又做了 100 轮复测，中位数约 1.13x，且优于现有 grouped split。
该结果只保留为低层研究入口，不进入 dispatcher，也没有证明 vLLM
端到端收益。完整数据见
`docs/C500_20261023_QHEAD_CTA_EXPERIMENT.md`。

2026-10-23 进一步拆分测量了 split 和 combine 的 kernel 时间，并验证了独立的
编译期 NP combine。C500 上 34 个 dense FP16 形状/NP 记录均与原版输出逐元素
一致；profile 中 split 时间基本不变，combine 在已测短/中上下文形状降低约
24%-60%。完整两-kernel 调用的中位数改善约 0.04%-15.1%，下限视为测量噪声内
的持平；收益主要集中于 batch 16 的短上下文，8192 token 下普遍低于 2.3%。
因此新增入口只作为 opt-in 实验，默认 dispatcher 和 vLLM 路径不变。没有跑
serving A/B，不能把该结果写成 TTFT 或吞吐收益。完整配置、profile 和证据文件见
`docs/C500_20261023_SPLIT_COMBINE_EXPERIMENT.md`。

## 2. FlashDecoding++：优先验证 online softmax 合并

FlashDecoding++ 将 split-KV 的 partial softmax 合并视为主要开销来源之一，
并提出统一 max、异步 softmax、double buffering 和硬件感知的数据流选择。
这与 M1 的 split/combine 路径直接对应。

对本项目的直接动作：

- 用同一组 Q/K/V 固定输入，分别测 `UM=0/1/2`，隔离数值差异和时间差异；
- 统计每个 split 的 max、sum 和输出累积，检查极端 logits、全零 KV、BF16
  是否出现溢出或累积漂移；
- 在 kernel 层比较 wait-all、counted-wait 和双缓冲候选；
- 让 NP 和数据流选择由 shape profile 决定，不把 UM2 的默认值当成普适结论；
- 对 128、1024、8192、32768 以上 KV 长度分别做稳定性测试。

论文：FlashDecoding++, arXiv:2311.01282。

## 3. LeanAttention：把 combine 设计成可扩展归约

LeanAttention 的核心启发是利用 online softmax 的结合性，把 decode attention
转化为可并行的 reduction，而不是把所有 partial state 交给一个固定 combine
阶段。它更接近 M1 的长期升级方向，而不是一次参数调优。

值得在 C500 上验证的两个候选：

1. **树形 combine**：多个 split 先在局部归并，再做少量全局归并，减少单一
   combine block 的压力；
2. **stream-K 分工**：按 KV tile 让不同执行单元承担连续工作，比较固定
   `NP` 与按 KV 长度动态分块。

验收必须同时记录：

- split 和 combine 的独立时间；
- 中间状态显存；
- 不同 NP 下的数值误差；
- 短序列和长序列的交叉点。

论文：Lean Attention, arXiv:2405.10480。

## 4. FlashInfer：把动态 serving 作为第二阶段

FlashInfer 的工程重点不是单个 dense attention kernel，而是 paged KV、动态
请求负载、负载均衡和 CUDA Graph 的静态配置约束。对 MXFlashAttn 最有价值的
启发是：M1 不应只接受一个抽象的 batch 数，而应知道真实请求的 query token
数、KV page 数和每条请求的 KV 长度。

对本项目的直接动作：

- 在 vLLM adapter 中记录每次调用的 `query_lens、seq_lens、page_count、
  block_table` 摘要；
- 将 graph capture 的 padded query 与真实 single-token decode 分开处理；
- 对混合短请求/长请求的 batch 做负载不均衡测试；
- 设计 fallback 原因分类：shape 不支持、page 不连续、graph shape 不支持、
  native kernel 失败；
- 只有在 dispatch 事件和请求形状同时留档后，才允许生成 profile。

论文：FlashInfer, arXiv:2501.01005。

## 5. 对 MXFlashAttn 的优先级排序

### P0：恢复可靠硬件基线

- 每个 path 独立进程；
- vendor、v7、M1 都有成功 dispatch 证据；
- 完整保存输入 token、输出 token、wall time 和事件直方图；
- 先完成 Qwen3-4B 的 batch 1/16、KV 128/2048 smoke。

### P1：定位 M1 的真实收益区间

- 扩展 batch 1/4/8/16/32；
- 扩展 KV 512/1024/2048/4096/8192/16384；
- 每个 shape 测 NP 1/2/4/8/16/32/64；
- UM 先固定为 2，确认 shape 区间后再对获胜点比较 UM 0/1/2；
- 只把“输出一致、重复稳定、两条基线都胜出”的 shape 标成候选。
- C500 的 query-head CTA 只在 `B=1/S=128/GQA=8/NP=4` 有可重复的算子级
  crossover；在完成匹配负载的 vLLM A/B 前，不加生产 dispatch 规则。

### P2：减少 combine 和访存等待

- 先做 kernel 时间分解；
- 再比较 counted-wait、double buffering、树形 combine；
- 没有 kernel 时间证据时，不新增 Python 层 heuristics。

### P3：prefill

当前 Python prefill 原型只能作为 correctness reference。只有拿到 C500
native 编译入口、固定输入的 kernel latency 和 vendor 对照后，才开始 M2
native 实现；不要把 Python 原型继续包装成生产优化。

## 6. 历史实例状态（2026-10-20，已被后续验证取代）

2026-10-20 的实例检查结果：

- `mx-smi` 能看到 1 张 C500，显存 65536 MiB；
- PyTorch `2.8.0+metax3.5.3.9` 返回 `torch.cuda.is_available() == False`；
- `torch.cuda.device_count() == 0`；
- 因此不能启动 vLLM 或 M1 benchmark。

该实例阻塞于 2026-10-20 的检查。2026-10-23 新 C500 实例已验证 PyTorch
device 可用、M1 native build 成功，并完成 kernel benchmark 和变长 correctness
probe。不要将 10 月 20 日的状态当成当前情况；具体环境和结果见
`docs/C500_20261023_QHEAD_CTA_EXPERIMENT.md`。

后续遇到新实例时第一条命令仍应是：

```bash
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'
```

只有输出 `True 1` 才继续执行
`docs/C500_STAGE_B_RUNBOOK.md` 中的 smoke sweep。

## 参考论文

- FlashAttention-2: https://arxiv.org/abs/2307.08691
- FlashDecoding++: https://arxiv.org/abs/2311.01282
- Lean Attention: https://arxiv.org/abs/2405.10480
- FlashInfer: https://arxiv.org/abs/2501.01005
