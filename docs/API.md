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

没有完成目标 C500 标定的本地 profile 必须保持 `calibrated=false`，不能直接
作为运行时配置。完成标定的 profile 也不会自动启用，必须通过环境变量显式指定。

### C500 MMA decode profile

`dev/v1.5.0` 增加了 C500 张量核 decode 原型。它是 vLLM 适配层的实验接口，
默认关闭，不改变稳定 API：

```bash
export MXFA_MMA_DECODE=auto
export MXFA_MMA_PROFILE=/path/to/c500_mma_profile.json
```

模式含义：

- `0`、未设置：关闭 MMA，走既有 vendor/M1 回退链；
- `1`、`true`、`force`：强制尝试 MMA，`MXFA_MMA_SPLITS` 指定分片上限；
- `auto`：只在 profile 中找到**完全相同**的 decode shape，且 MMA 相对 vendor
  至少快 5% 时启用，否则回退 vendor。

profile 的 shape 包含 `batch_size`、`query_len`、`kv_len`、`head_dim` 和
`gqa_ratio`。`auto` 不做邻近 shape 外推；`MXFA_MMA_SPLITS` 在 auto 模式下
不会覆盖 profile 选择的分片数。当前 C500 标定覆盖 GQ=4/8 的 70 个 shape，
实际保留 7 个 MMA 点，其他 shape 有意回退 vendor。

MMA 的输入契约是 C500、单 token decode、FP16 query/key/value、`head_dim` 为
64 或 128，且 GQA 比例属于当前内核守卫范围。BF16、Prefill、GQ=7 和未标定
shape 不进入该扩展；BF16 会安全回退 vendor。CUDA Graph 捕获期间，auto 会
保守回退，force 模式也不会在 capture 中首次分配 split scratch。

dispatch 事件会写入：

```json
{
  "path": "mma_split_decode",
  "operation": "mma_decode_paged",
  "fallback": "false",
  "kv_splits": 4,
  "selection": "profile_exact_shape_match"
}
```

`integrations/vllm/smoke_generate.py` 同时输出 `candidate_dispatch_verified` 和
`mma_dispatch_verified`。前者只说明候选桥接产生了 dispatch/fallback 证据，
后者才表示日志中确实出现了成功的 MMA decode 事件。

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
