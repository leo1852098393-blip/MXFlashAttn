# V1.5.0 张量核 decode 原型：实测契约、成本模型与差距分解

日期：2026-10-23
设备：MetaX C500（104 SM，warp=64，64KB smem/block，HBM 实测 1.05 TB/s）
软件栈：vLLM 0.17.0 / MACA 3.5.3.20 / PyTorch `2.8.0+metax3.5.3.9`

> **证据状态（2026-10-24）：**本文是张量核原型和早期强制接线实验的历史
> 记录。文中端到端 dispatch 数字不等同于当前 `auto` profile 的模型级证据；
> 最新严格的 Qwen3-4B `kv_heads=8` 复核以
> `docs/V1_5_RELEASE_VALIDATION.md` 和 `docs/V1_5_MMA_KV_SPLIT.md` 为准。

---

## 0. 结论先行

1. **MACA 的张量核可以在 decode 场景直接用**：我们实测确定了 `__builtin_mxc_mma_16x16x16f16` 的完整 fragment 契约，
   并用它写出了一个可运行的 GQA decode 内核原型（QK + online softmax + PV，全部在张量核/寄存器里完成）。
2. **数值精度已经超过官方 vendor 内核**：b16/S2048/GQ=8 下 `max_abs_err = 3.58e-5`，
   官方 `flash_attn_with_kvcache` 是 `3.76e-5`（同一 fp32 参考、同一输入）。
3. **但速度仍落后 5.5 倍**：原型 0.535 ms，官方 0.097 ms（连续 KV 布局，同一 harness）。
   差距**不是算法性的**：分段测量显示瓶颈是内存并行度（实测 125 GB/s vs 1.05 TB/s 屋顶）
   与 shared memory 指令条数（PV 段 2.07 μs/tile，成本模型预期 0.16 μs/tile）。
4. **官方内核在长上下文已经贴着 HBM 屋顶**：b16/S2048 下官方耗时 71–97 μs，
   对应 0.67–0.94 TB/s 的有效带宽。**这意味着在长上下文我们最多打平，不可能超越**；
   超越只可能出现在官方仍处于 compute-bound 的区间（低 GQ、短上下文）。
   换句话说：**"在 C500 上比官方快"这个口径本身要改成"在官方没有贴住带宽的区间追平/超越"。**
5. 对项目定位的直接含义：**内核不是我们相对官方的优势来源**（官方已是张量核 + 带宽屋顶）；
   我们的价值必须落在**集成层**（worker 进程接管、dispatch 证据链、形状守卫契约）与**证据层**
   （可复现的公平对照矩阵、根因定位、伪影修复），内核路线继续做，但只作为"我们已经验证过、并且知道差在哪"的技术资产。

---

## 1. MACA 张量核契约（实测，非推测）

MACA 暴露 `__builtin_mxc_mma_16x16x16f16`（`/opt/maca/include/cute/arch/mma_sm80.hpp`、
`/opt/maca/include/mcflashinfer/mma.cuh`），但官方头文件只给出 wrapper，没有 fragment 布局。
我们用两个探针在 C500 上把契约钉死：

### M0 探针（`csrc_native/mma0_kernel.cpp` / `test_mma0.py`）
32 种 (aMode × bMode × packA × packB × argSwap) 假设一次性跑完，host 端与 numpy 参考取最接近者。

```
warpSize = 64
M0-PROBE PASSED (best=1.325e-07, aMode=0 bMode=0 pkA=0 pkB=0 argSwap=0 out=1 ref=At@B)
```

结论：MACA 的 warp 是 **64 线程**（不是 32）；线程 `t` 持有 tile 的一列条带。

### M1 探针（`csrc_native/mma1_probe_kernel.cpp` / `test_mma1.py`）
把两种累加器布局 × 8 种候选乘积一次性比对，得到**决定性**契约：

```
M1-PROBE PASSED (best=1.565e-07, blk0[m=4q+j][n=c], ref=Xt@Y)
```

**契约（可直接照抄实现）**

记 `q = t >> 4`（0..3），`c = t & 15`（0..15）：

| 约定 | 内容 |
|---|---|
| 片段装载 | 线程 `t` 从行主序 16×16 矩阵 `X` 取 `X[4q+0][c] .. X[4q+3][c]`，打包成 `reg0 = {v0,v1}`、`reg1 = {v2,v3}`（各 2×uint32 = 4 个 fp16） |
| 乘积 | `builtin(X, Y, C)` 计算 `D = Xᵀ·Y`，即 `D[m][n] = Σ_k X[k][m]·Y[k][n]`（row.col 布局：两个操作数的行都是收缩维 k，列分别是输出的 m / n） |
| 累加器 | 线程 `t` 的第 `j` 个累加器落在 `D[4q+j][c]`（**行 = 线程的条带，列 = 线程的 lane**） |
| 精度 | 累加器为 fp32（16 项点积误差 1.6e-7） |

由此得到两条对本项目最关键的推论：

* **QK 方向**：要算 `S[key][query] = Σ_d K[key][d]·Q[query][d]`，必须取 `X = Kᵀ`（存储 `[d][key]`）、
  `Y = Qᵀ`（存储 `[d][query]`）。于是线程 `t` 需要 `K[key=c][d=4q+v]` 与 `Q[query=c][d=4q+v]`
  ——**两个操作数都是"取同一行/同一列的 4 个连续元素"**。
* **PV 方向**：要算 `Oᵀ[dim][query] = Σ_key V[key][dim]·P[query][key]`，取 `X = V`（存储 `[key][dim]`）、
  `Y = Pᵀ`（存储 `[key][query]`）。`Y` 的片段 `Y[4q+v][c] = P[query=c][key=4q+v]`
  **恰好就是本线程在 QK 阶段算出的 4 个分数** → P 的转换是**零搬运**（只需 fp32→fp16 + 打包）。

### MACA shuffle 语义（`csrc_native/shfl_probe.cpp` / `test_shfl_probe.py`）

| 调用 | 语义 | 耗时 |
|---|---|---|
| `__shfl_xor_sync(-1, x, 16)` | **跨 16-lane 组正确**（得到 lane^16） | 16.2 ns |
| `__shfl_xor_sync(-1, x, 32)` | **跨 16-lane 组正确**（得到 lane^32） | 16.2 ns |
| `__shfl_up_sync_16(-1, x, 1)` | 组内正确 | 5.8 ns |
| `__shfl_sync_16(-1, x, 3)` | 常量源广播正确 | 5.6 ns |
| `__shfl_sync_16(-1, x, lane^8)` | **动态源 lane → 返回 0（坏的）** | **990 ns** |

**这直接否掉了一条常见路线**：FA2 在 tensor core 上的 P 片段转置依赖"动态源 lane 的 butterfly"，
MACA 上这条路径既不正确又快 170 倍地慢。**我们能用的只有"常量源"与"跨组 xor"**。
这解释了为什么官方 xcore1000 内核要用 `Is_perm_4x4` + `lds_Tuple`（走 LDS 的置换）而不是普通 shuffle。

---

## 2. 成本模型（`csrc_native/mma_cost_kernel.cpp` / `bench_mma_cost.py`）

单 warp 64 线程，2000 次迭代取中位数，减去空循环基线：

| 原语 | 代价 | 备注 |
|---|---|---|
| MMA（8 次独立） | **11.8 ns/次** | 吞吐上限 |
| MMA（8 次依赖链） | **17.0 ns/次** | QK 的 dim 循环是依赖链 |
| 16-lane shuffle（常量源） | 5.6–5.8 ns | |
| 64-lane xor（跨组） | 16.2 ns | 我们的组内 max 归约用这个 |
| `__builtin_exp2f` | 16.3 ns | 已知会打断软件流水（见 m1_kernel 注释） |
| 标量 FMA | 3.6 ns/次 | M1 标量路径的瓶颈 |
| smem 行条带读（8B） | 1.14 ns | K 片段模式 |
| smem 列条带读（2B） | 0.41 ns | V 片段模式（但要 4 条指令） |

**由此得到 M1 标量路径为什么赢不了**：单个 (batch, kv_head) 在 S=2048、GQ=8、D=128 下要做
`2048 × 8 × 128 × 2 = 4.2M` 次 FMA，摊到 64 线程是 65536 次/线程 → 按 3.6 ns 算 **236 μs/CTA**，
而官方整批只要 71–97 μs。**标量路径在数学上就不可能赢**，与 shuffle 数量无关。

---

## 3. 原型实现（`csrc_native/mma_decode_kernel.cpp` / `bench_mma_decode.py`）

* 一个 CTA = 一个 (batch, kv_head)，64 线程 = 一个 MACA warp；head_dim 固定 128，GQ ∈ {1,2,4,8}。
* QK：8 次 MMA（dim 维分 8 片，依赖链）。
* softmax：**每个线程持有同一 query 的 4 个连续 key**（由累加器布局决定），所以 key 维归约在**线程内**完成。
* PV：8 次 MMA（dim 维分 8 片，彼此独立），P 片段**零搬运**。
* K/V tile：16B 向量化装载 + **双缓冲预取**（下一 tile 的 global load 先发出，与当前 tile 的数学重叠）。
* Q 片段常驻寄存器。

### 3.1 正确性

| 形状 | 原型 max_abs_err | 官方 max_abs_err |
|---|---|---|
| b16 / S2048 / GQ=8 | **3.58e-5** | 3.85e-5 |
| b16 / S2048 / GQ=1 | 3.31e-5 | 3.47e-5 |
| b16 / S512 / GQ=8 | 7.46e-5 | 7.77e-5 |

原型在全部 16 个组合上都不劣于官方（误差量级 = fp16 输出舍入）。

### 3.2 性能

连续 KV 布局（`[B][S][HKV][D]`），b16 / S2048 / kv_heads=4：

| GQ | q_heads | 原型 (ms) | 官方 (ms) | 比值 |
|---|---|---|---|---|
| 1 | 4 | 0.528 | 0.0927 | 5.70× |
| 2 | 8 | 0.529 | 0.0954 | 5.55× |
| 4 | 16 | 0.532 | 0.0960 | 5.54× |
| 8 | 32 | 0.535 | 0.0968 | 5.53× |

**原型耗时与 GQ 几乎无关（0.528 → 0.535 ms，1.3%）**，这正是"16×16 的 MMA tile 只能装下同一个 KV head 的
GQ 个 query head"的直接后果：**GQ<16 时 tile 利用率只有 GQ/16，官方则用"GQ 越多、每个 KV head 被复用越多"来摊薄带宽。**

对照：现有标量 M1 内核（分页 KV 布局，同一形状，`bench_c500_decode_paired.py`）
官方 0.0712 ms vs M1 0.905 ms → 12.7×。**换张量核后原型已经比标量 M1 快 1.69×**（0.535 vs 0.905，布局不同，方向明确）。

### 3.3 分段测量（b16 / S2048 / GQ=8 / 64 CTA）

| 阶段 | 累计 (ms) | 增量 |
|---|---|---|
| stage2：只做 K/V 装载 | 0.167 | — |
| stage3：+ QK MMA + softmax | 0.247 | +0.080 |
| stage4：+ PV MMA | 0.512 | **+0.265** |
| stage5：+ 末尾归约 | 0.534 | +0.015 |

* **PV 段独占一半**：0.265 ms / 128 tile = **2.07 μs/tile**，而成本模型预期只有 0.16 μs/tile。
  段内可数的东西只有：8 次 MMA（≈94 ns）、32 条 2B smem 读（V 片段是"4 个 key × 1 个 dim"的列条带，
  只能逐元素读）、4 次 fp32→fp16 转换。**32 条独立 smem 读如果不能被流水线掩盖，就是 ~1000 cycles 级别**，
  量级完全吻合。
* **装载段 0.167 ms**：67 MB / 0.167 ms = **400 GB/s**，而 HBM 实测 1.05 TB/s → 仍是 2.6 倍差距，
  原因是每个 CTA 在飞行的 load 太少（64 CTA × 64 线程 × 2 条 16B ≈ 256 KB 在飞行），
  **内存并行度不足**，不是带宽不够。

---

## 4. 五个必须写进文档的坑

这五个 bug 每一个都会让"看起来能跑"的实现静默地错或者直接崩，未来任何人都可能重踩。

1. **softmax 的底数必须是 e**。
   `exp2(s-m) ≠ exp(s-m)`，而且**换底数不改变比值这件事是错的**（分母同样被换底数影响，
   只有在"参考点 m 同步改变"时才抵消，而 m 变了抵消关系不成立）。
   我们用 `exp2` 又忘了把分数预乘 `log2(e)`，结果误差恒为 ~2%，且与输出幅度无关——
   典型症状是"结构对、数值差一点"。修法：分数先乘 `scale * log2(e)`，再统一 `exp2`。
2. **指数参考点（running max）必须在 4 个线程之间共享**。
   PV 的 MMA 在**张量核内部**把 16 个 key 求和，而 16 个 key 分属 4 个线程（lane `c, c+16, c+32, c+48`）。
   每个线程用各自的 max ⇒ 同一 query 的不同 key 被乘上不同的指数因子 ⇒ 结果静默错误（误差 ~2%）。
   必须用跨组归约（`__shfl_xor_sync` mask 16/32，实测可用）。
3. **QK 的两个操作数都要"转置"理解**。
   契约是 `D = Xᵀ·Y`，`X` 的列对应输出的行、`Y` 的列对应输出的列。
   QK 里输出是 `[key][query]`，于是 `X = Kᵀ`、`Y = Qᵀ`，两个片段都是"同一行/列取 4 个连续元素"。
   第一次实现把 `Y` 当成自然 `[query][d]` 读，读出来是错的值但**不越界、不崩溃**，只是结果不对。
4. **launch 的 smem 大小必须和内核里的 stride 一致**。
   我们把 smem 行 stride 从 `D+4` 改成 `D+16`（为了 16B 对齐 + 避免 bank conflict），
   忘了同步改 `launch_mma_decode()` 里的 `SMEM` 计算 → 内核越界访问 smem → `Memory violation(0x4)`。
   现象是"改了 stride 就崩"，很容易误判成向量装载的问题（我们确实先怀疑了 `uint2`/`V4` 装载，白查一轮）。
5. **torch CUDA event 的 `elapsed_time` 在 MACA 上返回毫秒**。
   我们的成本模型第一次跑出来全是"空循环 26 μs/次"这种明显不可能的数，根因是多乘了 1000。
   顺带发现 **单次 event 计时有 ~17–20 μs 的固定开销**，所以任何"空 kernel"都要扣掉这个基线，
   否则 2000 次迭代以下的微基准全部失真。

---

## 5. 下一步（按性价比排序，都有量化目标）

| # | 动作 | 目标 | 依据 |
|---|---|---|---|
| 1 | **V 在 smem 里转置**（`VT[dim][key]`，stride 20 halves） | PV 段 2.07 → <0.5 μs/tile | 32 条 2B 读 → 8 条 8B 读 |
| 2 | **提高内存并行度**：预取深度 2→4 tile，或 KV-split（flash-decoding 式） | 装载段 400 → 1000 GB/s | 67 MB / 1.05 TB/s = 64 μs 是硬地板 |
| 3 | Q/V 片段常驻寄存器 + 消除 `acc_o` 的 32 次条件重标定 | 计算段再降 20–30% | 成本模型 |
| 4 | paged KV（block_table）支持 | 才能进 vLLM 真实路径 | 当前原型是连续布局 |
| 5 | 与现有 M1 分页内核放同一 harness 重测 | 三方同口径（MMA / M1 / 官方） | 现在跨布局，结论方向可信但需同口径 |

**量化后的天花板**：装载 64 μs（带宽地板）+ 计算 ~50 μs/CTA ⇒ **下界约 70–90 μs**，
官方是 71–97 μs。**也就是说：把上面 1、2 做完，我们大概率能在官方已经贴住带宽的区间追平，
在官方仍 compute-bound 的区间（低 GQ / 短上下文）反超。** 这是一个可写进申报的、带数字的路线。

---

## 6. 对申报口径的影响（必须改）

* ❌ 不能写"比官方快"。实测：**长上下文下官方已贴住 HBM 屋顶，我们最多打平**。
* ✅ 可以写：
  * "我们在 C500 上实测确定了 MACA 张量核的 fragment 契约与 shuffle 语义（附探针与数据）"；
  * "我们实现了 GQA decode 的张量核原型，精度已优于官方 vendor 内核（3.6e-5 vs 3.8e-5）"；
  * "我们把与官方的差距分解到具体指令与带宽项，并给出可验证的收敛路线（地板 ~70 μs vs 官方 71–97 μs）"；
  * "我们证明了 M1 标量路径在数学上不可能赢（236 μs/CTA 的 FMA 下界 vs 官方 71–97 μs），
    并因此把项目重心从内核转向集成层与证据层"。
* 这套材料同时满足"技术深度"和"诚实"两条线，而且每一条都有可复现的脚本与产物。

---

## 7. 复现方式

```bash
# 0.17 实例上
cd /root/mxfa_17/csrc_native
bash build_mma1.sh      && /opt/conda/bin/python test_mma1.py        # MMA 契约
bash build_shfl_probe.sh&& /opt/conda/bin/python test_shfl_probe.py  # shuffle 语义
bash build_mmacost.sh   && /opt/conda/bin/python bench_mma_cost.py   # 成本模型
bash build_mma_decode.sh&& /opt/conda/bin/python dbg_min.py          # 最小复现（数值）
bash build_mma_decode.sh&& /opt/conda/bin/python bench_mma_decode.py \
    --output artifacts/mma_decode_matrix.json \
    --batches 1 16 --seqlens 512 2048 --gq 1 2 4 8 --kv-heads 4     # 完整矩阵
```

证据目录：`mx/02_evidence/c500_mma_decode_20261023/`（矩阵 JSON、成本模型 JSON、M1 对照 JSON）。

---

## 8. 追加：paged KV、三方同口径对照、性能根因定位、端到端接管

### 8.1 paged KV 与三方同口径

原型原来只能读稠密的 `[batch, seq, kv, dim]`，无法和 M1/vendor 公平比较。现在它也支持
vLLM 真正交给 backend 的 **paged 布局**（`[page, slot, kv, dim]` + 每序列 block table），
`bench_mma_vs_m1.py` 让三个内核读**同一份 paged cache**：

| GQ | batch | seq | MMA (ms) | M1 (ms) | vendor (ms) | MMA/vendor | M1/vendor | MMA/M1 |
|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 512 | 0.206 | 0.080 | 0.061 | 3.37× | 1.30× | 2.58× |
| 4 | 1 | 2048 | 0.720 | 0.208 | 0.078 | 9.25× | 2.68× | 3.46× |
| 4 | 16 | 512 | 0.210 | 0.155 | 0.072 | 2.91× | 2.16× | 1.35× |
| 4 | 16 | 2048 | 0.730 | 0.480 | 0.107 | 6.84× | 4.50× | 1.52× |
| 8 | 1 | 512 | 0.208 | 0.109 | 0.061 | 3.39× | 1.78× | 1.91× |
| 8 | 1 | 2048 | 0.724 | 0.325 | 0.078 | 9.25× | 4.15× | 2.23× |
| 8 | 16 | 512 | 0.213 | 0.276 | 0.073 | 2.90× | 3.75× | **0.77×** |
| 8 | 16 | 2048 | 0.735 | 0.921 | 0.109 | 6.76× | 8.48× | **0.80×** |

三个内核与 vendor 的最大误差都是 6.1e-5（fp16 输出舍入量级）。
**在最大形状上，张量核原型已经比标量 M1 快 1.25 倍**；但仍落后 vendor 6.8 倍。

### 8.2 性能根因（分段 + 变体 + 占用率三重测量）

| 测量 | 结果 | 结论 |
|---|---|---|
| 分段（b16/S2048/GQ8） | 装载 0.167 ms、QK+softmax 0.080 ms、**PV 0.265 ms** | PV 占一半 |
| 变体：V 片段不走 smem | PV 段 −0.43 ms | smem 读只占 PV 段的 21% |
| 变体：去掉 acc_o 重标定 | PV 段 −0.15 ms | 重标定只占 6% |
| 变体：PV 只做 1 个 tile | PV 段固定开销 **1.51 μs/tile** | 与 tile 数无关的固定开销 |
| 变体：PV 1 tile + 无 V 读 + 无重标定 | 仍 **1.54 μs/tile** | 不是 MMA、不是 smem、不是重标定 |
| tile 数扫描 | 每多 1 个 MMA +0.069 μs（≈103 周期） | 真实内核里一次 MMA 要 ~100 周期（微基准只有 22–30） |
| 占用率扫描 | 64 CTA 0.535 ms、128 CTA 0.544 ms、256 CTA 1.074 ms | 聚合吞吐饱和在 ~250 GB/s |
| kv_heads 扫描 | 流量 16.8→134 MB（8×），MMA 耗时 0.722→0.804 ms（+11%） | **MMA 内核几乎不耗带宽** |
| 同形状 vendor | 216→847 GB/s 随流量线性增长 | vendor 贴着 HBM 屋顶 |
| 双缓冲 A/B | 有/无预取只差 6% | 预取已生效，staging 是 **MLP 受限**（在飞 512 KB → ~346 GB/s） |

**结论：瓶颈不是访存，是并发度。** 每个 CTA 只有一个 warp（64 线程），
所以 (a) 装载阶段的在飞字节数太少（MLP 受限），(b) MMA 的操作数从 smem 取、
编译器无法预取，其延迟完全暴露（真实 ~100 周期 vs 隔离测量 22–30 周期）。

**可执行的下一步**（按性价比）：
1. **每 CTA 2 个 warp，各处理不同的 key tile** → 延迟被另一个 warp 掩盖，
   同时在飞字节翻倍；smem 需 2×16 KB（双缓冲 32 KB）+ Q 4.6 KB ≈ 41 KB，仍在 64 KB 限内。
   代价是末尾要跨 warp 合并 (m, l, O)。
2. **预取深度 2 tile** → 在飞字节再翻倍（staging 段 0.167 → ~0.1 ms）。
3. **KV-split（flash-decoding 式）** → CTA 数 64 → 256，同时把 CPU 式 split 的
   合并逻辑复用 M1 已有的实现。
4. 由此推算：做完 1+2，地板约 70–90 μs（带宽），**但 vendor 在长上下文已经是 71–109 μs**，
   所以目标应当定为"**在官方仍 compute-bound 的区间打平/反超**"，而不是全面超越。

### 8.3 端到端接管（已验证）

张量核原型已经接进 vLLM worker（`MXFA_MMA_DECODE=1`），读真实的 paged KV cache：

```
dispatch: {('vendor_prefill_or_blocked', ''): 288, ('mma_split_decode', 'mma_decode_paged'): 2160}
verdict: candidate_dispatch_verified verified= True
```

即：**4 prompts × 16 tokens × 36 层，每一个 decode step 都由我们自己的张量核服务**，
prefill 被形状守卫正确交回官方，引擎存活，证据链可审计。

这条链路上顺手修掉两个问题：
* fail-closed 守卫不认识 `mma_` 后端，把每一次张量核调用都标成 `reference` 回退并重复记事件；
* `smoke_generate.py` 的"项目自有路径"白名单里没有 `mma_split_decode`，导致判定为 not_verified。
