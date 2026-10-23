# V1.5.0 集成层修复：M1 内核一旦启用就会打死 EngineCore

日期：2026-10-23
实例：`140.207.205.81:32222`（vLLM 0.17.0 / MACA 3.5.3.20）
模型：Qwen3-4B（32 q heads / 8 kv heads / head_dim 128 / GQ=4）

---

## 0. 一句话

**在 vLLM 里打开我们自己的 M1 decode 内核（`MXFA_M1_DECODE=1`），EngineCore 会直接崩**：
worker 抛 `RuntimeError: MXFlashAttn decoder returned without dispatch evidence`，
整个引擎挂掉。修完之后，**M1 内核第一次真正接管了 vLLM 的 decode 路径**（实测 2160 次派发）。

这个 bug 之前没被发现，是因为我们所有的端到端证据都是在
`MXFLASHATTN_GRAPH_OFFICIAL_SPLIT=1`（走官方 split 内核）或者
`MXFA_NATIVE_DECODE=1`（走官方 native decode）下跑出来的——**我们自己的内核在端到端路径上从来没被真正执行过**。

---

## 1. 根因

`integrations/vllm/vllm_plugin.py` 的 `MXFlashAttnImpl.forward` 里有一个 fail-closed 守卫：

```python
dispatch_info = get_last_dispatch_info()
if dispatch_info is None:
    raise RuntimeError("MXFlashAttn decoder returned without dispatch evidence")
```

`get_last_dispatch_info()` 来自 **`mxflashattn.dispatch`**，那个模块只有走公共 API
（`flash_attn_with_kvcache` / `flash_attn_func` / `flash_attn_varlen_func`）时才会写入。

而我们的 M1 路径是**直调原生扩展**（`csrc_native/mxmmain.so` 的 `paged_decode_split`），
**绕过了公共 API** → `mxflashattn.dispatch` 从来不知道这一次调用被谁服务 →
守卫看到 `None` → 抛异常 → worker 死 → 引擎死。

两条证据链各写各的：

| 证据 | 写入方 | M1 路径下是否有 |
|---|---|---|
| `integrations.vllm.backend` 的 dispatch 事件（JSONL） | `decoder_adapter._try_m1_split_decode` | 有 |
| `mxflashattn.dispatch` 的 `DispatchInfo`（进程内 thread-local） | 公共 API 的 `dispatch()` 包装 | **没有** ← 守卫看的就是这个 |

## 2. 修复

* `mxflashattn/dispatch.py` 新增 `set_last_dispatch_info(backend, operation, fallback_reason=None)`：
  绕过公共 API 的调用方可以自己发布证据。
* `integrations/vllm/decoder_adapter.py`：M1 成功时发布 `m1_split_decode` /
  `m1_split_decode_unrolled`，与 vllm 层事件用同一个 path 名。
* `integrations/vllm/vllm_plugin.py`：守卫认识 `m1_*` backend，并且**不再为同一次调用记第二条事件**
  （M1 层已经带 `nparts` 记过一次了）。
* `integrations/vllm/backend.py`：**采样因子为 1 的 bug**。旧逻辑是
  `if _event_count % _SAMPLE_EVERY != 1: return`，当 `SAMPLE_EVERY == 1` 时
  `count % 1` 恒为 0 → **一条事件都不写**，日志是空的——看起来和"内核从没跑过"一模一样。
  这次调查一开始就被它带偏了（以为 M1 路径没被进入）。现在 `> 1` 才采样。
* `tests/test_m1_dispatch_evidence.py`：两条回归用例（M1 成功必须发布证据；关闭开关时不得触碰原生内核）。

## 3. 验证（C500 实测）

```
MXFA_M1_DECODE=1 MXFLASHATTN_DISPATCH_SAMPLE=1 \
python integrations/vllm/smoke_generate.py --model /mnt/moark-models/Qwen3-4B \
   --suite --prompt-count 4 --max-tokens 16 --candidate --output artifacts/m1_final/cand.json
```

结果：

```
dispatch: {('vendor_prefill_or_blocked', ''): 288, ('m1_split_decode', 'paged_decode_split'): 2160}
verdict: candidate_dispatch_verified verified= True
```

* **2160 次 `m1_split_decode`**：4 prompts × 16 tokens × 36 layers 的每一个 decode step 都由我们自己的内核服务 ✓
* **288 次 `vendor_prefill_or_blocked`**：prefill 被形状守卫正确拦截并交给官方（我们的内核只支持单 token decode）✓
* 引擎存活，smoke 判定 `candidate_dispatch_verified` ✓

## 4. 顺带查清的一件事：`VLLM_ATTENTION_BACKEND` 不影响我们的派发

之前怀疑"只有 `FLASH_ATTN` 档才会派发我们的 split 内核"。实测**不成立**：
`FLASH_ATTN` / `FLASHINFER` / `TRITON_ATTN` 三个后端的行为完全一致
（我们的 `MXFlashAttnImpl` 在三个后端下都会被进入，派发策略相同）。
差异的真正来源是**环境变量组合**：

| `MXFLASHATTN_GRAPH_OFFICIAL_SPLIT` | `MXFA_NATIVE_DECODE` | `MXFA_M1_DECODE` | 实际服务者 |
|---|---|---|---|
| 1 | 1 | 任意 | 官方 split（`official_split_mx`）+ 官方 native decode |
| 1 | 0 | 任意 | 官方 split（`official_split_mx`） |
| 0 | 0 | **1** | **我们的 M1 split 内核**（修好后） |
| 0 | 0 | 0 | 官方 direct（`vendor_direct`） |

**注意第一行**：`MXFLASHATTN_GRAPH_OFFICIAL_SPLIT=1` 会在我们的 M1 路径**之前**拦截，
所以在既有脚本（`run_017_matrix.sh`、`bench_e2e.py` 等）里，我们的内核**从来没有被真正执行过**。
这一点必须写进文档，否则"我们跑过端到端"这句话是不成立的。

## 5. 申报口径影响

现在可以说：

> "在 vLLM 0.17 的真实 worker 进程里，我们自己的 decode 内核接管了每一个 decode step
> （实测 2160 次派发，形状守卫把 prefill 正确交回官方），并且这条证据链是可复现的
> （`integrations/vllm/smoke_generate.py --candidate` 的 dispatch JSONL）。"

而**不能**说"我们跑过端到端"就完事——在这次修复之前，端到端跑的其实一直是官方内核。
