# v1.5 双缓冲 warp 变体与精确 profile 记录

日期：2026-10-24

设备：MetaX C500

运行时：PyTorch `2.8.0+metax3.5.3.9`，vLLM `0.17.0`

本记录对应的原始证据在上层工作区 `02_evidence/`，不是发布包的一部分。
它描述的是开发期算子实验和候选 profile，不代表默认发布配置。

## 1. 实验问题

前一轮已经确认：

- 单 CTA 使用两个 warp 能明显补足单 warp 的并行度；
- KV split 的正确性缺陷已经修复；
- 双缓冲 K/V staging 已经存在，但不同 warp 数的收益依赖 batch、KV 长度、
  GQA、head_dim 和 split 数；
- 不能因为某个变体在少数 shape 上获胜，就把它直接设成全局默认 kernel。

本轮将 `NWARP=2/3/4/5/6` 的双缓冲编译变体放在同一进程中交错对比。
每个变体使用独立的 `.so` 文件，避免覆盖已有构建结果。

## 2. 结果摘要

### 2.1 HD=64 初筛

证据：`02_evidence/c500_mma_w23456db_hd64_matrix_20261024.json`

覆盖 135 个 shape，包含：

- `GQ={2,4,8}`
- `batch={1,4,16}`
- `KV={512,2048,4096}`
- `splits={1,2,4,8,16}`
- 同一进程、随机交错 CUDA event 计时

所有变体的输出都通过 finite 检查。达到“相对 vendor 至少快 5%”的 shape 数量如下：

| 变体 | 达到 5% 门槛的 shape | 最好相对延迟 |
|---|---:|---:|
| W2 | 9 / 135 | 0.82x |
| W3 | 15 / 135 | 0.79x |
| W4 | 19 / 135 | 0.76x |
| W5 | 20 / 135 | 0.74x |
| W6 | 23 / 135 | 0.75x |

这里的“0.75x”表示 MMA 变体延迟约为 vendor 的 75%，不是端到端模型吞吐
提升 1.33 倍。初筛只用于发现候选点，不能单独用于更新 profile。

### 2.2 W5/W6 高轮数复测

证据：

- `02_evidence/c500_mma_w56db_hd64_recheck_20261024.json`
- `02_evidence/c500_mma_w56db_repeat_*.json`

W5 和 W6 各完成 90 个 shape、每个 shape 100 轮交错复测：

- W5：20 个 shape 达到至少 5% 相对 vendor 收益；
- W6：20 个 shape 达到至少 5% 相对 vendor 收益；
- W6 所有复测输出均 finite；
- W6 对 vendor 的最大绝对误差为 `1.2207e-4`，处于当前 FP16 对拍的已知量级；
- 收益主要集中在 `batch=1`、`head_dim=64`，少量 `batch=4, KV=512` 也有收益；
- 大 batch 或长 KV 不能按 W6 统一外推。

W6 复测中的获胜点按 KV 长度分布为：

| KV 长度 | 达到 5% 门槛的 shape |
|---:|---:|
| 512 | 11 |
| 2048 | 6 |
| 4096 | 3 |

这张表只描述复测矩阵中的候选数量，不表示这些点都已经进入生产
profile；进入 profile 还需要单点重复性证据和运行时二进制身份匹配。

## 3. 当前 W6 开发 profile

输入证据：`02_evidence/c500_mma_profile_w6db_hd64_20261024.json`

该 profile 的身份信息：

```text
schema_version = 2
calibrated = true
device = MetaX C500
torch = 2.8.0+metax3.5.3.9
mma_so = mxmmadec_w6db.so
mma_variant = nwarp6
```

profile 共包含 18 个精确 shape 的 vendor 点和 11 个精确 shape 的 MMA 点。
这 11 个 MMA 点全部带有：

- `mma_variant=nwarp6`
- `mma_so=mxmmadec_w6db.so`
- 明确的 `mma_splits`
- 逐点 20 次稳定性检查

当前保留的 MMA 点是：

| batch | KV | GQ | split |
|---:|---:|---:|---:|
| 1 | 512 | 2 | 8 |
| 1 | 512 | 4 | 8 |
| 1 | 512 | 8 | 8 |
| 1 | 2048 | 2 | 8 |
| 1 | 2048 | 4 | 16 |
| 1 | 2048 | 8 | 8 |
| 1 | 4096 | 2 | 16 |
| 1 | 4096 | 4 | 16 |
| 1 | 4096 | 8 | 16 |
| 4 | 512 | 2 | 4 |
| 4 | 512 | 4 | 4 |

profile 的选择规则是精确 shape 匹配，并同时检查 `.so` 的变体身份。
未知 shape、profile 没有 vendor 对照、收益达不到 5%、profile 与运行时
变体不一致时，都回退 vendor。profile 不做邻近 shape 外推。

## 4. head_dim=128 的共享内存边界

在默认双缓冲、非转置 V staging 配置下，launch 代码使用：

```text
STRIDE = head_dim + 16
SMEM = (
    2 * NWARP * 16 * STRIDE
  + 2 * NWARP * 16 * STRIDE
  + 16 * STRIDE
) * sizeof(uint16_t)
```

当 `head_dim=128`、`NWARP=4` 时：

```text
STRIDE = 144
SMEM = (2*4*16*144 + 2*4*16*144 + 16*144) * 2
      = 78,336 bytes
```

C500 当前每 block 的 shared-memory 上限是 `65,536 bytes`，因此
`NWARP=4 + head_dim=128 + 双缓冲` 不能 launch。编译成功不代表该配置可运行。

这也是为什么 W4 的 HD=128 结果不能从 HD=64 外推。若要继续研究这条组合，
必须先改变资源布局，例如：

- 单缓冲作为单独研究变体；
- 缩小 staging 或改变 V 布局；
- 降低每 CTA warp 数；
- 或改成不同的 tile/CTA 分工。

这些方案都必须重新做 finite、误差、重复性和 vendor 对照，不能直接复用
当前 profile。

## 5. 运行边界

当前建议：

1. 默认发布行为继续使用现有安全路径，不默认启用 W6；
2. W6 只通过 `MXFA_MMA_SO=mxmmadec_w6db.so` 和对应 profile 显式启用；
3. profile 只接受精确 shape，不进行插值或最近邻选择；
4. BF16、CUDA Graph scratch 生命周期、GQ=7 仍不纳入 W6 profile；
5. vLLM 真实生成只能证明接线和 dispatch 命中，不能替代 kernel-level 数值
   对拍；
6. 端到端收益必须单独报告，不能把 kernel 的 `0.75x vendor` 直接改写成
   模型吞吐提升。

## 6. 运行时验证状态与下一步

### W6 的模型级状态

- 当前 C500 实例可用的 Qwen3-0.6B、Qwen3-4B、Qwen3-8B 和
  PaddleOCR-VL checkpoint 都是 `head_dim=128`；本 W6 profile 只覆盖
  `head_dim=64`，因此没有合适的真实因果语言模型用于 W6 的 vLLM 模型级
  命中验证。
- 先前 Qwen3-0.6B、512-token、FP16 请求已完成，但其形状为
  `head_dim=128、GQA=2`，不可能匹配本 W6 profile。取回的 dispatch
  证据显示它走的是 prefill vendor + decode vendor；这不是 W6 接线失败，
  而是精确 shape 守卫按预期回退。
- 因此 W6 仍只保留算子级 finite/误差/重复性/vendor 对照证据，不把它
  写成真实 vLLM W6 加速。

### HD=128 Qwen3-4B 真实 profile 的有效边界

早先本节记录的 Qwen3-4B `KV=128/512, split=8` 命中使用了
`kv_heads=4` 的通用算子 profile，与模型实际的 `kv_heads=8` 不符；
旧的模型级命中结论已经 superseded，不作为有效证据。

按 `kv_heads=8` 重建并复核后的结果：

- Qwen3-4B 的真实模型形状为 32 Q heads / 8 KV heads，即 GQA=4；
- 100 轮算子扫参仅在 `batch=1, KV=128, GQA=4, head_dim=128` 找到超过
  5% 门槛的点：vendor `0.046592 ms`，MMA `0.043520 ms`，split=4；
- vLLM 0.17 FP16、127-token prompt、生成 6 token 的请求记录到 36 次
  `mma_split_decode`（split=4）、72 次 prefill/vendor-blocked，以及 288
  次 vendor-direct decode；其余 decode shape 未命中该 profile 并安全回退；
- KV=512 在当前 `kv_heads=8` profile 中只有 vendor 点，没有有效 MMA 点。

证据目录：

```text
02_evidence/c500_mma_hd128_hkv8_qwen3_recheck_20261024.json
02_evidence/c500_mma_profile_hd128_hkv8_qwen3_recheck_20261024.json
02_evidence/c500_qwen3_4b_hkv8_kv128_multistep_20261024/
```

该记录只证明 KV=128 精确 profile 的真实 vLLM 接线和 dispatch 命中，不把
生成文本当作逐位正确性证明，也不把包含 Prefill/调度的 wall time 改写成
端到端加速。W6 profile 仍是 HD=64 算子级研究结果，与这里的 NWARP=2
Qwen3-4B 运行时证据是两条不同的实验线。
