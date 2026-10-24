# V1.5.0 张量核 decode 原型：KV 分片路径的缺陷定位、修复与实测

日期：2026-10-23
设备：MetaX C500（104 SM，warp=64，64KB smem/block）
实例：`140.207.205.81:32222`（vLLM 0.17.0 / MACA 3.5.3.20）
证据目录：上层工作区 `02_evidence/c500_mma_split_20261023/`

---

## 0. 结论先行

1. **KV 分片此前是坏的，而且坏得"不可复现"**。上一轮留下的判断是"per-split 的
   最大值不可复现，原因未查清"，因此在 binding 层直接禁用了 `num_splits > 1`。
   本轮把根因定位到了**一行代码**：张量核把每个分片的 softmax 统计量写进
   `lse_scratch` 时，**写越了一个 slot**，把下一个 slot 的数据覆盖了。
2. **根因**：`cq`（query slot）取值 0..15，但 `GQ` 只有 {1,2,4,8}。
   `cq >= GQ` 的 lane 对应不存在的 query head，它们的 Q 片段被清零，
   于是统计量恒为 `m = 0`、`l = 256`。而发布代码写的是
   `lp[cq * 4 + ...]`，**没有 `cq < GQ` 的守卫**，
   `lp[cq*4]` 在 `cq = 8` 时正好落到**下一个 slot** 的开头。
3. **为什么"不可复现"**：slot `s` 的越界写和 slot `s+1` 自己的正确写是两个并发
   CTA 的写，谁后写完谁赢。**每次运行被破坏的 slot 集合都不一样**
   （见下面两份 `slot_scan_before.log`，两次运行的破坏集合完全不同）。
4. **修复后**：
   - 8 个 slot 的 per-split `(m, l)` **全部精确**（d(m)=0.0000，d(l)=0.00）；
   - 合并后的输出对 fp32 参考的最大误差从 **2.99e-2 降到 6.81e-5**，
     与不分片路径的 6.10e-5 **同一量级**（fp16 噪声）；
   - 三方对拍（原型 / M1 / vendor）中，原型与 M1 对 vendor 的误差**逐位相同**。
5. **性能**：KV 分片 + 每 CTA 两个 warp，把原型从"比 vendor 慢 2.3-12.7x"
   变成"**b1 场景与 vendor 持平，长上下文仍慢 1.3-3.9x**"。
   这是本项目迄今在 C500 上第一次让张量核原型**追平**官方内核。

---

## 1. 缺陷是怎么被定位的

上一轮留下的现象是：`dbg_split.py` 报告 "per-split 的 m 不可复现"。
本轮按下面四步收敛，每一步都有可复现的脚本：

| 步骤 | 动作 | 得到的事实 |
|---|---|---|
| 1 | 跑 `dbg_split.py` | 合并结果对参考的误差 2.99e-2；per-split 的 `m` 误差 ~0.26（自然对数域）、`l` 误差 ~57 |
| 2 | 跑 `dbg_ref.py`（新增探针） | 对**单个** `(b,kvh,g)`，published 的 `m`/`l` 与参考**完全相等**；但 published 的 `m` 是 **log2 域**，参考是自然对数域 |
| 3 | 跑 `dbg_slots.py`（新增探针） | 逐 slot 扫描：8 个 slot 里有 **4 个**的 `m` 被写成 `0.0000`、`l` 被写成 `256.00`——**恰好是"Q 被清零"的 lane 的统计量** |
| 4 | 对照 slot 索引 | `slot = (sp·B + bid)·Hkv + kvh`，每个 slot 占 `GQ·4 = 32` 个 float；`cq = 8` 的偏移正好是 32 → **下一个 slot 的第 0 个 float** |

第 3 步的 `m = 0.0000 / l = 256.00` 是决定性指纹：
`l = 16 个 tile × 16 key = 256` 正是"每张 tile 的 16 个 key 的分数全是 0"的结果。

### 1.1 两次运行的破坏集合不同（竞态的直接证据）

```
第一次：
  sp0 kvh0 OK   sp0 kvh1 BAD   sp0 kvh2 OK   sp0 kvh3 BAD
  sp1 kvh0 OK   sp1 kvh1 OK   sp1 kvh2 BAD   sp1 kvh3 OK

第二次（slot_scan_before.log）：
  sp0 kvh0 OK   sp0 kvh1 BAD   sp0 kvh2 OK   sp0 kvh3 BAD
  sp1 kvh0 BAD  sp1 kvh1 OK   sp1 kvh2 OK   sp1 kvh3 BAD
```

被破坏的 slot 每次都不同 → **不是确定性的逻辑错误，而是竞态**。
这也解释了为什么上一轮无法稳定复现、也无法用"重跑一次"来验证。

### 1.2 顺带发现的越界

最后一个 slot（`sp = splits-1, bid = B-1, kvh = Hkv-1`）的越界写会越过
**整个 `lse_scratch` 张量的末尾**。在 PyTorch 的 caching allocator 下这不会立刻
报错，但会静默污染相邻的显存分配——这是一个真实存在的内存安全缺陷，
不是只影响数值。

---

## 2. 修复

`csrc_native/mma_decode_kernel.cpp`，两处：

```c
/* 1) 只有拥有真实 query head 的 lane 才有资格发布统计量。
 *    cq 取 0..15 而 GQ 只有 {1,2,4,8}，所以 cq >= GQ 的 lane 必须被排除，
 *    否则它们会写到下一个 slot 的开头。 */
-    if (lp != nullptr && lane < 16) {
+    if (lp != nullptr && lane < GQ) {

/* 2) 分片的范围要以本分片的右边界为准，而不是整条序列的 tile 数。
 *    否则当 ntiles 不能被 num_splits 整除、或 NWARP > 1 时，
 *    一个分片会去处理属于下一个分片的 tile（重复计算）。 */
-      if (tb < ntiles) {          /* 发布 tile */
+      if (tb < tile_hi) {
-      if (tbn < ntiles) {         /* 预取下一个 tile */
+      if (tbn < tile_hi) {
-    if (tb >= ntiles) {           /* 本 warp 这一轮没有活 */
+    if (tb >= tile_hi) {
```

`csrc_native/mma_decode_binding.cpp`：把"一律禁止 `num_splits > 1`"换成
"只有当调用方没有提供 scratch 指针时才报错"——即把不变量从"禁止这个功能"
改成"禁止这个用法"。

---

## 3. 修复后的正确性

### 3.1 逐 slot 扫描（`slot_scan_after.log`）

8 个 slot 的 `d(m)` 全部为 `0.0000`、`d(l)` 全部为 `0.00`——逐位精确。

### 3.2 合并误差（`dbg_split_after.log`）

| 指标 | 修复前 | 修复后 |
|---|---|---|
| 合并结果 vs fp32 参考 | **2.99e-2** | **6.81e-5** |
| per-split `m` 误差 | 2.4e-1 | 7.5e-8 |
| per-split `l` 误差 | 5.4e+1 | 3.1e-5 |

修复后的合并误差与不分片路径的 6.10e-5 同一量级，即 **KV 分片没有引入任何
额外的数值误差**。

### 3.3 三方对拍（`bench_mma_vs_m1.py`）

`num_splits` 取 1/2/4/8 时，原型对 vendor 的 `max_abs_err_vs_vendor`
**逐个形状完全相同**（6.10e-5 / 3.05e-5 / 1.22e-4），
并且与 M1 对 vendor 的误差相同。

---

## 4. 性能：分片把原型推到了 vendor 持平

同一 harness（同一份 paged KV、同一份 block table、8-10 轮取中位数），
单位 ms，越小越好；括号内是"原型耗时 / vendor 耗时"。

### 4.1 每 CTA 1 个 warp（`splitfix_s{1,2,4}.json`）

| gq | batch | S | splits=1 | splits=2 | splits=4 |
|---|---|---|---|---|---|
| 4 | 1 | 512 | 0.274 (4.53x) | 0.151 (2.47x) | **0.093 (1.66x)** |
| 4 | 1 | 2048 | 0.990 (12.72x) | 0.509 (6.52x) | **0.273 (3.46x)** |
| 4 | 16 | 512 | **0.280 (3.88x)** | 0.173 (2.34x) | 0.181 (2.49x) |
| 4 | 16 | 2048 | 1.005 (9.44x) | 0.558 (5.25x) | **0.561 (5.19x)** |
| 8 | 1 | 512 | 0.278 (4.61x) | 0.155 (2.57x) | **0.096 (1.79x)** |
| 8 | 1 | 2048 | 0.991 (12.69x) | 0.519 (6.69x) | **0.279 (3.51x)** |
| 8 | 16 | 512 | **0.283 (3.86x)** | 0.175 (2.40x) | 0.189 (2.54x) |
| 8 | 16 | 2048 | 1.013 (9.36x) | 0.562 (5.21x) | **0.568 (5.21x)** |

### 4.2 每 CTA 2 个 warp（`splitw2_s{1,2,4,8}.json`）

| gq | batch | S | splits=1 | splits=2 | splits=4 | splits=8 |
|---|---|---|---|---|---|---|
| 4 | 1 | 512 | 0.163 (2.63x) | 0.095 (1.76x) | 0.066 (1.25x) | **0.053 (1.00x)** |
| 4 | 1 | 2048 | 0.540 (6.87x) | 0.285 (3.63x) | 0.161 (2.07x) | **0.100 (1.28x)** |
| 4 | 16 | 512 | 0.168 (2.31x) | 0.184 (2.53x) | **0.163 (2.27x)** | 0.168 (2.31x) |
| 4 | 16 | 2048 | 0.555 (5.21x) | 0.561 (5.24x) | 0.451 (4.19x) | **0.413 (3.84x)** |
| 8 | 1 | 512 | 0.164 (2.68x) | 0.099 (1.85x) | 0.069 (1.31x) | **0.055 (1.04x)** |
| 8 | 1 | 2048 | 0.540 (6.84x) | 0.289 (3.66x) | 0.164 (2.08x) | **0.102 (1.31x)** |
| 8 | 16 | 512 | 0.171 (2.32x) | 0.189 (2.56x) | **0.169 (2.30x)** | 0.179 (2.42x) |
| 8 | 16 | 2048 | 0.559 (5.17x) | 0.567 (5.25x) | 0.460 (4.26x) | **0.428 (3.95x)** |

**结论**：`NWARP=2` 的 KV 分片显著缩小了原型与 vendor 的差距；在
`batch=1, S=512` 时 `splits=8` 可达到 1.00x--1.04x vendor（持平量级），
在 `batch=1, S=2048` 时仍约慢 1.28x--1.31x。`batch=16` 的短 KV
有时以 `splits=4` 更优，长 KV 的 `splits=8` 仍约慢 3.84x--3.95x。
因此固定 `splits=8` 不是全场景最优，后续必须使用精确 shape profile。

**并行度就是原型的瓶颈**：分片把"每 CTA 一条序列"变成"每 CTA 一段 key"，
CTA 数乘以 splits，恰好补上了原型相对官方缺的那部分占用率。
这也印证了 `V1_5_MMA_DECODE_PROTOTYPE.md` 的结论：
原型的差距是**内存并行度**，不是算法。

---

## 5. 接线

- `csrc_native/build_mma_decode.sh`：`MXFA_NWARP` 默认 **2**（实测最优配置）。
- `integrations/vllm/decoder_adapter.py`：
  - 新增 `MXFA_MMA_SPLITS` 环境变量，指定把一条序列切成几段；
    `0`/`1` = 关闭（默认，保持原有行为），`8` = 切成 8 段。
  - 切分数会被序列长度夹住：`min(limit, ceil(max_seqlen / 16))`，
    保证每段至少有一个 16-key 的 tile。
  - 分片时分配两块 fp32 scratch（`[splits,B,Hkv,GQ,D]` 和 `[splits,B,Hkv,GQ,4]`），
    调 `decode(...)` 后再调 `combine(...)` 合并。
  - dispatch 事件新增 `kv_splits` 字段，便于事后核对实际生效的切分数。
- 端到端（vLLM 0.17.0，Qwen3-4B，`smoke_generate.py --suite`）：
  这是早期 force-mode wiring smoke，不是当前严格 auto-profile 证据；
  - `MXFA_MMA_DECODE=1 MXFA_MMA_SPLITS=8` → 2160 次 `mma_split_decode` 事件，
    `kv_splits` 字段为 1 或 2（该 smoke 的 prompt 只有几十 token，
    所以按长度夹到了 2），`candidate_dispatch_verified = true`。

---

## 5.1 2026-10-24 交错扫参与 auto dispatch

本轮先完成了 5 轮初筛，随后对 HD=64 和 HD=128 分别做了 100 轮复测。
初筛只用于发现候选点，高轮数结果才用于当前 provisional profile。
本节的通用 HD=64/128 矩阵使用 `kv_heads=4`，属于算子级研究；不能直接
当作实际 `kv_heads=8` 的 Qwen3-4B 模型证据。Qwen3-4B 的严格复核见
下方 5.1.2。

初筛在同一台 C500 上完成了交错基准和精确 shape profile：

- 矩阵覆盖 `GQ={4,8}`、`batch={1,2,4,8,16,32,64}`、
  `KV={128,512,2048,4096,8192}`、`splits={1,2,4,8}`，共 70 个 shape，
  每个配置 5 轮，所有 vendor/MMA 输出均 finite；
- 对 vendor 的最大绝对误差最高为 `2.4414e-4`，仍在 FP16 量级；
- profile schema 为 2，包含 70 个 vendor 点和 7 个 MMA 点，只有至少快 5%
  的 MMA 点才会被保留；
- 保留的 MMA 点为：

  | GQ | batch | KV | splits |
  |---:|---:|---:|---:|
  | 4 | 1 | 128 | 4 |
  | 4 | 1 | 512 | 8 |
  | 4 | 2 | 128 | 4 |
  | 4 | 2 | 512 | 8 |
  | 4 | 4 | 128 | 4 |
  | 8 | 1 | 128 | 4 |
  | 8 | 1 | 512 | 8 |

`MXFA_MMA_DECODE=auto` 只接受 profile 的精确 shape 匹配，且必须有 vendor
对照和至少 5% 的实测收益；未知 shape、收益不足或 profile 无法加载时回退
vendor，不做邻近点外推。`MXFA_MMA_SPLITS` 只影响 force 模式，auto 模式以
profile 中的 `mma_splits` 为准。

### 5.1.1 高轮数复测结果

#### HD=64

- 48 个 shape，100 轮；
- 所有 vendor/MMA 输出 finite；
- 最高绝对误差 `2.4414e-4`；
- 28 个 shape 达到至少 5% 相对 vendor 收益；
- 按 KV 长度统计，候选数量为 `KV=128: 12`、`512: 10`、`2048: 6`、
  `4096: 0`；
- 最佳点为 `GQ=2, batch=1, KV=128, split=4`，相对延迟下降约 `29.41%`。

#### HD=128

- 70 个 shape，100 轮；
- 所有 vendor/MMA 输出 finite；
- 最高绝对误差 `2.4414e-4`；
- 9 个 shape 达到至少 5% 相对 vendor 收益，全部位于 `KV=128/512`；
- 最佳点为 `GQ=4, batch=1, KV=128, split=8`，相对延迟下降约 `18.11%`。

两个高轮数 profile 合并后得到 155 个精确 shape/backend 点，其中 37 个
`mma_split_kv` 点。这个结果说明当前 MMA 原型的可用收益区间比初筛更窄：
短 KV、低 batch 是主要交叉区，`KV>=2048` 的 HD=128 结果没有一个跨过
5% 门槛。未标定 shape 仍必须回退 vendor。

### 5.1.2 vLLM 0.17 真实 FP16 命中：按实际 KV heads 复核

早期 HD=128 profile 是用 `kv_heads=4` 构造的通用算子矩阵。它曾在
Qwen3-4B smoke 中被报告为 `KV=128/512`、`split=8` 命中，但 Qwen3-4B
实际是 `32` 个 Q heads / `8` 个 KV heads（GQA=4）。该 profile 的
`kv_heads` 元数据与模型不符，因此这些旧的模型级命中记录已被 supersede，
仅保留为历史调试材料。

最新复核专门按 Qwen3-4B 的实际 `kv_heads=8` 建立 profile，环境为 C500 /
PyTorch `2.8.0+metax3.5.3.9` / vLLM `0.17.0`。算子 sweep 中唯一达到
5% 门槛的点为 `batch=1, KV=128, GQA=4, head_dim=128, split=4`：

| 后端 | 中位延迟 | 轮数 |
|---|---:|---:|
| MetaX vendor | 0.046592 ms | 100 |
| MMA split-KV | 0.043520 ms | 100 |

MMA 中位延迟低约 6.6%。同一请求下，Qwen3-4B 使用 `--dtype float16`、
127 个 prompt token，生成 6 个 token。dispatch 共 396 条：

| dispatch | 次数 | 含义 |
|---|---:|---|
| `vendor_prefill_or_blocked` | 72 | Prefill 由 vendor 处理 |
| `mma_split_decode` | 36 | 首个精确 decode shape 命中 profile |
| `vendor_direct` | 288 | 其他未标定 decode shape 回退 vendor |

每个 MMA 事件均符合：

```text
path=mma_split_decode
selection=profile_exact_shape_match
kv_splits=4
fallback=false
```

原始 profile 的环境绑定 `kv_heads=8`、page size 16、`nwarp2` 和
`mxmmadec_w2.so`；candidate JSON 记录 profile 与 `.so` 的 SHA256。
这证明一个精确 shape 的真实 vLLM 接线和 dispatch 命中，不证明整个生成过程
都使用 MMA，也不证明端到端吞吐提升。生成文本不是内核数值正确性的判据。

旧的 `KV=512 / split=8` Qwen3-4B 命中记录也来自 `kv_heads=4` profile，
现有 `kv_heads=8` profile 在 KV=512 只有 vendor 点，没有 MMA 点。因此
Qwen3-4B 的 KV=512 MMA 命中尚未验证，不应沿用旧结论。

有效证据位于上层工作区：

```text
02_evidence/c500_mma_hd128_hkv8_qwen3_recheck_20261024.json
02_evidence/c500_mma_profile_hd128_hkv8_qwen3_recheck_20261024.json
02_evidence/c500_qwen3_4b_hkv8_kv128_multistep_20261024/
```

## 5.2 安全边界

- MMA 内核当前只支持 FP16 输入/输出；adapter 在加载扩展前拒绝 BF16，
  因而 BF16 模型自动走 vendor，不会把 BF16 bit pattern 当成 FP16 写出。
- CUDA Graph 捕获期间，auto 模式保守回退以避免 host sync；force 模式最多
  使用单 split，首次 scratch 分配在 capture 期间被禁止。
- `GQ=7` 暂不支持。当前已验证的 profile 只有 GQ=4/8，不能把 Qwen2-VL
  的 GQ=7 当成可用形状。

---

## 6. 已知限制

1. **`smoke_generate.py` 的生成文本不是逐位一致性的判据**。
   该 harness 用 `temperature=0.0`（贪心），vendor 自己两次运行可复现，
   但本 smoke 的输出是退化的数字串（`00.00.00.00.00.0`），
   说明该 prompt 下分布接近均匀，**任何 fp16 量级的数值差异都会翻转 argmax**。
   实测：vendor 不等于 原型(splits=1) 不等于 原型(splits=8)，三者文本互不相同。
   **判据必须用内核级误差（第 3 节），不能用这段文本。**
2. **MMA 仍是 FP16-only 原型**。BF16 不会进入 MMA 扩展，而是由 adapter
   回退 vendor；因此 BF16 已有安全行为，但没有 MMA 性能结论。
3. **分片策略是 shape-dependent 的**。第 4 节和高轮数复测都说明最优
   `splits` 依赖 batch、KV 长度、GQA 和 head_dim；通用 `kv_heads=4` auto
   profile 只接受 155 个精确标定点，不能外推到全矩阵；Qwen3-4B 使用独立
   的 `kv_heads=8` profile。
4. **prefill 仍由 vendor 处理**。MMA 只接管单 token decode，不能据此宣称
   Prefill 加速。
