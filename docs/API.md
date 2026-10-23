# MXFlashAttn API 说明

## 当前稳定接口

以下接口来自 v1.3.0 基线，v1.4.0 不改变它们的默认行为：

- `flash_attn_func(q, k, v, ...)`
- `flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, ...)`
- `flash_attn_with_kvcache(q, k_cache, v_cache, ...)`
- `get_last_dispatch_info()`

公开张量布局是 `[batch, sequence, heads, head_dim]`。当前 M1 真实验证边界是
`GQ in {2, 4, 8}` 和 `head_dim in {64, 128}`；不满足边界的 vLLM 路径必须回退，
公共 API 仍会明确拒绝不支持形状。

## v1.4 研究接口

### `prefill_chunked_reference`

这是正确性优先的 Prefill 分块原型：

```python
from mxflashattn import prefill_chunked_reference

output = prefill_chunked_reference(
    q,
    k,
    v,
    chunk_size=256,
    causal=True,
)
```

它使用在线 softmax 累积跨 KV chunk 的结果。当前实现用于本地参考测试，
不接入 runtime dispatcher，也不代表 C500 生产性能 kernel。

### `AdaptiveDispatchPolicy`

这是无设备访问的候选调度策略：

```python
from mxflashattn import AdaptiveDispatchPolicy, DispatchPolicyConfig, WorkloadShape

policy = AdaptiveDispatchPolicy(
    DispatchPolicyConfig(enabled=True, calibrated=True)
)
decision = policy.select(
    WorkloadShape(
        phase="prefill",
        batch_size=16,
        query_len=1024,
        kv_len=1024,
        head_dim=128,
        gqa_ratio=4,
    )
)
```

默认 `enabled=False`，即使显式启用，在 `calibrated=False` 时也会回退到
`vendor`。阈值只有在 C500 微基准标定后才能进入运行时集成。

### `summarize_error`

用于生成长上下文误差摘要，包括最大绝对误差、均值、P95、P99、最大相对误差
以及是否出现 NaN/Inf。

## v1.5 本地实验接口

### `mxflashattn.metrics`

`percentile`、`summarize_latency` 和 `summarize_streaming_records` 用于统一
Prefill benchmark 与流式 TTFT 报告的统计口径。流式记录缺少首 token 时间时，
会保留在请求总数中，并通过 `first_token_count` 和
`all_requests_have_first_token` 暴露，不会静默丢弃。

### `PerformanceProfile`

`PerformanceProfile` 和 `ProfilePoint` 用于保存未来 C500 标定结果。profile
必须显式标记 `calibrated=true`，并且必须包含同一 workload shape 下的 vendor
对照点。当前只允许精确 shape 匹配，未知 shape 不会外推。

```python
from mxflashattn import AdaptiveDispatchPolicy, DispatchPolicyConfig
from mxflashattn.profile import load_profile

profile = load_profile("artifacts/c500-profile.json")
policy = AdaptiveDispatchPolicy(
    DispatchPolicyConfig(enabled=True, calibrated=True),
    profile=profile,
)
```

本地阶段生成的 profile 必须保持 `calibrated=false`，不能直接作为生产配置。

### C500 MMA decode（v1.5 开发接口）

`dev/v1.5.0` 增加了 C500 MACA 张量核 decode 原型。它是实验接口，默认关闭，
不改变 v1.4 稳定路径：

```bash
export MXFA_MMA_DECODE=auto
export MXFA_MMA_PROFILE=/path/to/c500_mma_profile.json
```

模式含义：

- 未设置、`0`：关闭 MMA，走既有 vendor/M1 回退链；
- `1`、`true`、`force`：强制尝试 MMA，`MXFA_MMA_SPLITS` 指定分片上限；
- `auto`：只在 profile 中找到完全相同的 decode shape，且 MMA 相对 vendor
  至少快 5% 时启用，否则回退 vendor。

profile shape 包含 `batch_size`、`query_len`、`kv_len`、`head_dim` 和
`gqa_ratio`。`auto` 不做邻近 shape 外推；分片数以 profile 的
`mma_splits` 为准。`scripts/merge_mma_profiles.py` 只合并不同的精确
shape/backend 点，重复点或 C500/torch/MMA warp 变体环境不一致会直接失败。
新生成的 profile 还会记录 `kv_heads` 与 `page_size`；运行时不匹配时直接
回退 vendor。默认加载 `csrc_native/mxmmadec.so`（NWARP=2），研究变体只能
显式指定，例如：

```bash
export MXFA_MMA_SO=/path/to/csrc_native/mxmmadec_w4.so
export MXFA_MMA_VARIANT=nwarp4
```

如果 profile 记录了 `mma_variant`，adapter 会拒绝把它用于另一种编译变体。
这样可以分别保存 NWARP=2/3/4 的实验结果，而不会因文件名或 profile 复用
把研究数据误接到默认扩展。

当前 C500 标定边界：

- FP16 输入和输出；
- 单 token decode；
- `head_dim` 为 64 或 128；
- `gqa_ratio` 为 1、2、4、8，但已标定的公开候选点仍以 profile
  实际内容为准；
- BF16、Prefill、GQ=7、CUDA Graph auto capture 和未标定 shape 不进入
  MMA 路径，安全回退 vendor。

当前高轮数 C500 profile 只表示算子级标定结果，不会自动成为默认运行时配置：

- HD=64：48 个 shape、100 轮复测，保留 28 个至少快 5% 的 MMA 点；
- HD=128：70 个 shape、100 轮复测，保留 9 个至少快 5% 的 MMA 点；
- 合并 profile：155 个精确 shape/backend 点，其中 37 个 MMA 点；
- 两个 profile 的所有结果均 finite，最高绝对误差为 `2.4414e-4`；
- HD=64 当前没有匹配的真实模型 checkpoint，不能写成 vLLM 模型级
  E2E 加速；HD=128 也不能把算子级收益外推到未标定的 serving shape。

复测数据和 profile 位于上层工作区 `02_evidence/`：

```text
c500_mma_hd64_recheck_20261024.json
c500_mma_hd128_recheck_20261024.json
c500_mma_profile_full_recheck_20261024.json
```

profile 通过环境变量显式指定时才会被读取；即便 `calibrated=true`，它仍是
开发线实验配置，不能据此宣称跨硬件、全场景或默认路径加速。

dispatch 事件会包含：

```json
{
  "path": "mma_split_decode",
  "operation": "mma_decode_paged",
  "fallback": "false",
  "kv_splits": 4,
  "selection": "profile_exact_shape_match"
}
```

`integrations/vllm/smoke_generate.py` 中的 `mma_dispatch_verified` 才表示
日志中确实出现了成功的 MMA decode 事件；`candidate_dispatch_verified`
本身不能证明 MMA 命中。生成文本也不能替代内核级数值对照。

### Autograd（开发预览）

`dev/v1.5.0` 为 `flash_attn_func` 和 `flash_attn_varlen_func` 增加了实验性的
一阶梯度路径。C500 上验证过的路径调用 MetaX 提供的 FlashAttention backward，
并非 MXFlashAttn 自研反向 kernel，也没有训练性能承诺。

在已部署 MetaX C500 环境中显式启用：

```powershell
$env:MXFLASHATTN_AUTOGRAD_BACKEND = "metax"
```

或者在 Linux shell 中：

```bash
export MXFLASHATTN_AUTOGRAD_BACKEND=metax
```

若 provider 不可用或前向调用失败，默认会报错；只有显式设置
`MXFLASHATTN_ALLOW_FALLBACK=1` 才会改走未优化的 PyTorch reference 路径。该路径会
构造稠密 attention 中间张量，长序列可能占用大量显存。provider 的 backward 阶段错误
会直接向调用方抛出，不会在反向过程中自动重试 reference。
`flash_attn_with_kvcache` 仍不支持梯度，零 `softmax_scale` 尚未进入 MetaX backward
验证范围，高阶梯度也不在此预览范围内。

## 版本兼容

- vLLM 0.17.0：当前已验证。
- vLLM 0.30.x：只做版本识别和 API probe，不宣称兼容。
- 其他版本：未验证。
