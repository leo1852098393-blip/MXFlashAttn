# 突破尝试：exp 路径（Gate4 §八 的 "expadd" 路线）实测评估

日期：2026-10-23
环境：MetaX C500 64 GiB，MACA 3.5.3.20，vLLM 0.17.0，Qwen3-4B
代码：`03_versions/MXFlashAttn_v1.5.0-dev`（新增 `csrc_native/exp_probe.cu`）
证据：`02_evidence/c500_017_explorepoch_20261023/`

---

## 0. 结论

1. **Gate4 §八 写的下一步打法（把 M1 的 online-softmax 重缩放换成 `expadd`）在端到端几乎不值钱：
   同一二进制、同一模型、只换指数实现，M1 只快 0.5% ~ 1.5%。**
2. **但原因不是"exp 不重要"，而是项目当年的实验对象选错了**：它们测的是 `exp2f`
   （libdevice 外部调用），而应该测的是 `__builtin_exp2f`。**自己手写的多项式
   `exp2_fast` 在 9 个候选里是最慢的一个（2436 ns/exp vs 1084 ns）。**
3. **换掉多项式仍然是净改进**：端到端快 0.5~1.5%，同时**精度更高**（多项式截断误差
   ~1.5e-6，`__builtin_exp2f` 接近 1 ulp），并且 IR 少了 993 次 `llvm.floor.f32`。
   → **保留这个改动**（`MXFA_EXP_MODE=1` 为默认，模式 0 保留供 A/B）。
4. **真正的关键路径是 4231 次 `llvm.mxc.mov.shfl.i32`**（每个 score 元素约 4 次跨 lane
   归约）。**下一轮该攻这里，不是 exp。**

---

## 1. 先把 `expadd` 到底是什么解码清楚

Gate4 记录 v7 命中 1005 处 `llvm.mxc.expadd.f32.i32`、M1 是 2408 处 `llvm.exp2.f32`，
但没有解释这条指令的语义。实测 v7 的 IR：

```llvm
%44 = tail call contract float @llvm.exp2.f32(float %43)              ; %43 = fma(sub, log2e, %42)
%conv = fptosi float %41 to i32
%45 = tail call contract noundef float @llvm.mxc.expadd.f32.i32(float %44, i32 %conv)
```

以及编译器的溢出保护写法：

```llvm
%8 = tail call noundef float @llvm.mxc.expadd.f32.i32(float %conv6.i.i, i32 -24)
```

**语义：`llvm.mxc.expadd.f32.i32(X, Y)` = 2^X · 2^Y**——一次硬件 exp，外加一个**整数幂次**
的缩放因子。编译器用它表达两类模式：

* `exp(a - b)`：把 `2^-b` 折进整数幂次槽（所以第二个操作数是 `i32`）；
* 溢出保护：先 `2^(x-24)` 再在后面乘回 `2^24`。

**v7 为什么能拿到它**：v7 写的是 `__expf(sc[s] - m)`，其中 `sc[s] = dot * scale`（自然域）、
`m` 是该位置的 max。`exp(sc - m) = exp(sc)·2^-m` 这个形式正好能被折成 expadd。
**M1 的 `exp2_fast` 是自己写的多项式，永远不可能被折成 expadd。**

---

## 2. 隔离探针：9 个指数实现的真值

`csrc_native/exp_probe.cu`：一条**依赖链**（每次指数消费上一次的结果），因此测的是延迟；
所有变体共用同一个 `floorf` 包围，差异只在指数本身。262144 线程 × 128 次迭代，取 7 次中位数。

| 变体 | 写法 | ns/exp | vs 现行 | IR |
|---:|---|---:|---:|---|
| 0 | **`exp2_fast`（M1 现行多项式）** | **2436** | 1.00× | 内联算术 + 993 次 `floor.f32` |
| 1 | `__expf(x*ln2)` | 1276 | **1.91×** | `llvm.exp.f32` |
| 2 | `__expf(natural)`（v7 形态） | 1180 | **2.06×** | `llvm.exp.f32` |
| 3 | **`__builtin_exp2f`（FA2 形态）** | **1084** | **2.24×** | `llvm.exp2.f32` |
| 4 | `__expf(v - m)`（v7 写法） | 1288 | 1.89× | `llvm.exp.f32` |
| 5 | `__expf(v*log2e)` | 1278 | 1.91× | `llvm.exp.f32` |
| 6 | `expf(v - m)` 精确版 | 1864 | 1.31× | `llvm.exp.f32` |
| 7 | `__expf(v - int(m))` | 1282 | 1.90× | `llvm.exp.f32` |
| 8 | `__builtin_exp2f((v-m)*log2e)` | 1284 | 1.90× | `llvm.exp2.f32` |

**最重要的一条：项目当年的结论建立在一个函数名的混淆上。**
"exp2f 是 libdevice 外部调用、打断软件流水" → 对 `exp2f` 成立；
但 `exp2f` 与 `__builtin_exp2f` 是**两个不同的函数**，后者是 FlashAttention-2 用的形态，
**快 2.24 倍**，而且精度更高。

---

## 3. 端到端 A/B（决定性）

同一实例、同一模型、同一进程结构，只换 `MXFA_EXP_MODE` 编译出来的 `mxmmain.so`。
prefix cache 关闭，`--um 2`（只跑生产模式 UM2），`vendor / v7 / m1_um2` 三档。

| shape | batch | M1 mode0（多项式） | M1 mode1（硬件） | 增益 | M1/vendor mode0 | M1/vendor mode1 |
|---|---:|---:|---:|---:|---:|---:|
| t256 | 128 | 4260.4 | 4323.7 | **+1.5%** | −16.4% | −15.4% |
| t256 | 64 | 2495.5 | 2517.1 | +0.9% | −11.4% | −12.0% |
| t256 | 32 | 1292.6 | 1302.4 | +0.8% | −11.3% | −13.1% |
| t256 | 16 | 678.8 | 682.3 | +0.5% | −11.4% | −12.5% |

**探针里 2.24× 的差距，端到端只兑现 0.5% ~ 1.5%。**

**为什么**：M1 里指数的输入是点积结果，**不同 jj、不同迭代之间的指数是相互独立的**，
延迟被 ILP 掩盖；多项式的额外指令在流水里被别的工作盖住。
指数在这条 kernel 上**不是关键路径**。

**这条结论直接改写了 Gate4 §八 的"下一步打法"**——那条路线端到端只值 1% 上下。

---

## 4. 真正的关键路径：跨 lane 归约

IR 计数（同一文件、同一编译选项）：

| | `llvm.mxc.expadd.f32.i32` | `llvm.exp2.f32` | `llvm.mxc.mov.shfl.i32` | `llvm.floor.f32` |
|---|---:|---:|---:|---:|
| v7 `dec_kernel.cpp` | **1005** | 10 | **0** | — |
| M1 mode0（多项式） | 0 | 2408 | **4231** | 993 |
| M1 mode1（硬件） | 0 | 3400 | **4231** | **0** |

v7 的归约结构与 M1 完全不同：v7 是**两阶段**（128 个线程各算一个位置的指数，指数阶段完全并行，
`__shfl_xor_sync` 只用于求 max），所以它的归约次数是 0；M1 是单阶段融合循环，
**每个 score 元素约 4 次跨 lane 归约**（`log2(BDX)` 步扫描 + 1 次广播）。

### 4.1 三条候选（按性价比排序）

**(A) 把每个 lane 的向量宽度从 8 提到 16**（`VEC: 8 → 16`）
归约深度从 `log2(BDX)` 降到 `log2(BDX/2)`：

| HD | GQ | 现行 shfl/jj | 改后 shfl/jj | 估计降幅 |
|---:|---:|---:|---:|---:|
| 128 | 4 | 5 | 4 | −20% |
| 128 | 8 | 5 | 4 | −20% |
| 64 | 8 | 4 | 3 | −25% |

代价：每 lane 多 8 个 float 寄存器（q_vec 与 k 缓冲），有溢出风险；smem 读取从 16B/lane
变成 32B/lane（对带宽是好事）。
**这是改动最小的一条：只动 VEC 和归约步数。**

**(B) 按 GQA 分组重排 lane 布局**
把 BDX 个 lane 划分成 GQ 组，每组 BDX/GQ 个 lane 负责一个 jj，组内归约：

| HD | GQ | 现行 shfl/jj | 分组后 shfl/jj | 估计降幅 |
|---:|---:|---:|---:|---:|
| 128 | 4 | 20 | 12 | −40% |
| 128 | 8 | 40 | 16 | −60% |
| 64 | 8 | 32 | 8 | −75% |

代价：**smem 读取的连续性变差**（每个 GQA 组读 64B 而不是整行 128B），可能反而更慢。
**必须实测，不能只看指令数。**

**(C) 用蝶形归约替代上扫，省掉广播**
蝶形（XOR）归约的结果落在**所有** lane，因此不需要最后一次广播 → 每 jj 少 1 次 shfl（−20%）。
前提：`__builtin_mxc_mov_shfl` 支持任意 lane 置换（现在只封装了 `__shfl_up_sync_16` /
`__shfl_sync_16`）。**这是一次 10 分钟的探针就能回答的问题。**

### 4.2 建议顺序

1. **(C) 探针**：确认 `__builtin_mxc_mov_shfl` 能否做 XOR 置换 → 若是，先做，最省事
2. **(A) VEC=16**：改动小，先测
3. **(B) GQA 分组**：收益最大但风险最高，需要同时盯 smem 带宽

**预期**：即使 (A)+(B)+(C) 全做，shfl 指令数大约能砍到 1/3 ~ 1/2。
按 Gate4 的口径（"每个 score 元素多出约 4 次 shfl"），这对应的是**内核级差距的
一部分**，端到端能兑现多少取决于 shfl 在整体里的占比——**同样需要实测，不能外推**。

---

## 5. 保留的改动

* `csrc_native/m1_kernel.cpp`：新增 `MXFA_EXP_MODE` 编译期开关（0 = 历史多项式，
  1 = `__builtin_exp2f`，**默认 1**），并把热路径的 5 处 `exp2_fast` 换成 `m1_exp2`。
* `csrc_native/build_m1.sh`：接受模式参数，并保留 `mxmmain_exp{0,1}.so` 供 A/B。
* `csrc_native/exp_probe.cu` + `exp_probe_binding.cpp` + `build_exp_probe.sh`：指数路径探针。

**理由**：更快（0.5~1.5%）、更准（1 ulp vs 1.5e-6 截断）、IR 少 993 次 floor，
**没有任何代价**，且保留了旧实现可随时对照。
