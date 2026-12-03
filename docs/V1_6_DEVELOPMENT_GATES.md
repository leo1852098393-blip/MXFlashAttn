# MXFlashAttn v1.6.0 开发门槛

状态：开发中，不是发布说明  
基线：v1.5.0（`1b8b143`）  
更新日期：2026-10-31

> **文档定位**：本文是 2026-10-31 那一轮的门槛记录，正文按当时的阶段撰写，
> 因此"本轮没有端到端性能对照"等句子描述的是那一轮，而不是今天的候选。
> v1.6.0 之后的实际结果、发布范围和当前状态见
> [`V1_6_RELEASE_VALIDATION.md`](V1_6_RELEASE_VALIDATION.md)，
> 每轮会话的完整记录见
> [`C500_CEILING_STAGING_PATH_20261127.md`](C500_CEILING_STAGING_PATH_20261127.md)。
> 下文的门槛条目本身仍然有效：发布 tag、推送和发包都需要用户明确同意。

## 目标

v1.6.0 只在出现可复核的技术进展后发布。代码整理、测试增加、文档完善和
单个 shape 的偶然领先都属于工程质量改进，不单独构成版本级性能突破。

当前研究主线是扩大 C500 上 MMA Split-KV decode 的有效精确形状范围，并让
split 选择有完整、可复现的测量依据。实验结论必须区分算子级结果、dispatch
命中和端到端模型收益。

## 本地阶段

本阶段不依赖 C500：

- 实验配置与执行手册见
  [`V1_6_PHASE1_LOCAL_RUNBOOK.md`](V1_6_PHASE1_LOCAL_RUNBOOK.md)；
- 使用 `benchmarks/configs/v16_mma_phase1.json` 和
  `scripts/prepare_mma_v16_manifest.py` 冻结每一轮实验矩阵；
- 使用 `scripts/run_mma_v16_sweep.py` 按逻辑 shape 增量保存并支持实例中断
  后续跑；
- 使用 `scripts/audit_mma_v16_sweep.py` 在 profile 生成前独立审计原始 sweep。
- profile 生成前验证 sweep 状态、声明的 shape 轴、每个 shape 的 split 组合、
  shape 元数据、轮数和数值记录。
- 拒绝重复 shape、重复配置、漏测配置、超出声明矩阵的配置，以及互相矛盾的
  quality 记录。
- profile 候选必须 finite、达到配置的最大绝对误差门槛，并达到配置的最低
  性能收益门槛。默认误差门槛为 `1e-2`，默认性能门槛为 5%；两者是保守的
  profile 生成策略，不替代项目针对具体 dtype、模型和 workload 制定的精度
  验收标准。
- profile 记录逻辑 shape 数、split 配置数、矩阵摘要 SHA-256 和误差门槛。
- 使用已公开的 Qwen3-4B C500 sweep 做回归，确保已发布的精确 shape 结论不变。
- 使用 `scripts/audit_mma_candidate.py` 核对候选 manifest、profile、500 轮复测
  摘要、候选 `.so` 身份和 native 源码哈希。manifest 必须保持
  `publish_allowed=false`，直到用户明确批准发布；v1.6.0 于 2026-12-03 获批
  并发布，从发布提交起为 `true`。

这里的 `calibrated=true` 仅表示输入 sweep 通过结构与数据校验，并且 profile
只保留有实测依据的精确 shape；它不表示已覆盖整个 workload，也不表示策略可
推广到未测形状或其他设备。

## C500 阶段

截至 2026-10-31，本轮 C500 验证已完成。详细数字、候选构建身份和限制见
[`V1_6_C500_VALIDATION_20261031.md`](V1_6_C500_VALIDATION_20261031.md)。

本轮结果摘要：

- 完成单缓冲、NWARP、warp 级 staging barrier、原生 FP16 转换和 V 转置方向
  对照；不稳定或退化的方向保留为否决结果。
- 使用 `NWARP=4 + single buffer + warp barrier + native FP16 conversion`
  构建候选，并将 exact-shape profile 绑定到候选 `.so` 的 SHA-256。
- Qwen3-4B 的 C500 算子级 profile 保留 4 个点：FP16、GQA=4、
  `kv_heads=8`、`head_dim=128`、`KV=128`、split=1、batch 为 1/2/4/8。
- 4 个点均完成 500 轮独立复测，均达到至少 5% 的中位延迟改善，最大
  vendor 输出差异为 `2.44e-4`。
- vLLM 0.17.0 真实 worker 完成 profile 命中和下一步未标定 shape 安全回退
  验证；事件记录重复问题已修复并复测。
- 本轮没有端到端性能对照，因此不宣称吞吐或 TTFT 收益；CUDA Graph、
  BF16、GQ=7 和 prefill 仍未验证。

本轮 C500 执行内容：

1. 固定运行环境和待测构建身份，记录 C500、MXMACA、PyTorch、vLLM 与编译产物。
2. 开跑前冻结实验 manifest：batch、KV 长度、GQA、KV heads、head dimension、
   page size、split 数、warmup、测量轮数、随机种子和对照方法。报告中分别列出
   逻辑 shape 数与实际 split 配置数；不得把不同 manifest 的结果合并成同一分母。
3. 同一设备、同一输入和同一进程内交错运行 vendor 与候选 kernel，记录完整
   timing samples、finite 状态、最大绝对误差和每个 shape 的结果。
4. 对有希望的 shape 做独立复测。只有超过预先声明的收益门槛且复测稳定的点，
   才能进入 exact-shape profile；未达门槛、精度不合格或数据不完整的点回退
   vendor。
5. 对新增 dispatch 行为做真实 vLLM 0.17 验证，核对请求完成、dispatch 事件、
   命中次数与回退原因。生成文本不作为逐位数值正确性的证明。
6. 若要宣称端到端收益，另行进行同模型、同配置的 vendor/MXFlashAttn 对照，
   报告吞吐与 TTFT 等端到端指标，不从算子延迟推算模型收益。

实验发现没有稳定可扩展的收益时，保留负面结果并停止该优化分支；不为发布
版本强行接入候选 kernel。

## v1.6.0 发布判定

至少满足以下条件，才讨论发布候选：

- 相比 v1.5.0，形成明确的新能力或有实际意义的性能覆盖扩展，而不只是增加
  一个孤立的获胜点。当前四个稳定的 `KV=128` 精确 batch 点满足这项候选
  依据，但仍需用户审阅。
- 结果有冻结 manifest、vendor 同轮对照、数值正确性、独立复测和可复算的
  原始数据。当前 C500 证据已满足这项验证要求。
- 新增运行路径有明确的适用范围、精确 dispatch 条件和安全回退。当前
  profile 与候选 `.so` SHA-256 绑定，真实 vLLM 请求已验证命中后回退。
- 已完成目标 vLLM 版本的真实请求验证；若涉及端到端性能宣传，仍必须有
  独立的端到端对照数据。本轮没有端到端性能宣传。
- 更新测试、英文与中文技术文档、证据索引和变更记录；本地完整测试通过。
- 在 C500 上按 `build_mma_v16_candidate.sh` 重新构建一次，实际提供 `.so` 给
  候选审计，并核对文件大小与 SHA-256。当前只记录到两次构建大小一致，尚未
  完成 byte-for-byte 哈希复现。
- 用户审阅并明确同意后，才允许创建发布 tag、推送或发布包。

## 当前不作出的承诺

本轮 C500 验证之外，不宣称 BF16、GQ=7、CUDA Graph scratch 生命周期、
head_dim=128 资源占用优化、KV=512/2048 或更长范围的 MMA 性能、新的 vLLM
版本兼容、prefill 加速或端到端吞吐/TTFT 收益已完成。它们仍是待验证事项，
不视作 v1.6.0 已有能力。
