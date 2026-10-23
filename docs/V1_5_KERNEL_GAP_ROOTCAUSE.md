# 内核差距的真正根因：算法代差，不是指令细节

日期：2026-10-23
结论等级：**已核实**（源码 + IR + 端到端测量三方交叉）

---

## 0. 一句话

**M1 用的是前张量核时代的算法（标量 FMA + 跨 lane shuffle 归约），而官方内核用张量核
（MMA）算 QK^T，跨 lane 归约次数为 0。3.2× ~ 7.43× 的内核级差距来自这个算法代差，
不是来自 exp 实现、split 份数或调度策略。**

这条结论**否掉了本仓库此前两份计划里"继续优化 shuffle / 换 expadd"的路线**，
并把"内核"这一层的可行路线收敛成两条（见 §4）。

---

## 1. 三方交叉证据

### 1.1 源码：官方内核的结构

`MetaX-MACA/flashattn`（分支 `2.25.2`）→
`csrc/flash_attn/flash_kernel/fwd_kernel/xcore1000/flash_fwd_split_kernel.h`（777 行）：

| 特征 | 计数 |
|---|---|
| MMA / 张量核（`TiledMma`、`partition_fragment_A/B`、CUTLASS 风格） | **82 处** |
| 跨 lane shuffle / 归约（`__shfl`、`reduce`） | **0 处** |
| `exp` 相关 | 0（softmax 在 `feature/softmax.h`，被 include 进来） |

### 1.2 IR：同一口径下编译三个文件

`mxcc -x maca -offload-arch native -S -emit-llvm` 的指令计数：

| 文件 | `llvm.mxc.expadd.f32.i32` | `llvm.exp2.f32` | `llvm.mxc.mov.shfl.i32` | `llvm.floor.f32` |
|---|---:|---:|---:|---:|
| v7 `dec_kernel.cpp` | **1005** | 10 | **0** | — |
| M1 `m1_kernel.cpp` | 0 | 2408 | **4231** | 993（多项式） |
| M1（换 `__builtin_exp2f` 后） | 0 | 3400 | **4231** | **0** |

**v7 的归约次数是 0，M1 是 4231。** v7 用两阶段结构（128 线程各算一个位置的指数，
指数阶段完全并行，`__shfl_xor_sync` 只用于求 max）；M1 是单阶段融合循环，
每个 score 元素约 4 次跨 lane 归约。

### 1.3 端到端：M1 在所有已测形状上落后官方 10% ~ 21%

vLLM 0.17（Qwen3-4B / 8B，prefix cache 关闭）与 vLLM 0.28（Qwen3-8B）：

| 形状 | M1 / vendor |
|---|---|
| 0.17 短 KV b128×256 | −16.4% |
| 0.17 中 KV b32×1024 | −14.4% |
| 0.17 长 KV b128×256 | −21.3% |
| 0.28 短 KV b128 | −7.8% |
| 0.28 中 KV b128 | −19.3% |
| 0.28 长 KV b128 | −46.1% |

（详见 `docs/V1_5_017_RECHECK.md` 与 `docs/V1_5_028_MATRIX.md`。）

---

## 2. 为什么 expadd 路线救不了

Gate4 §八 曾建议"把 M1 的 online-softmax 重缩放换成 `expadd`"。本轮已把它做成受控实验
（`docs/V1_5_EXP_BREAKTHROUGH.md`）：

* 隔离探针里手写多项式 `exp2_fast` 是 9 个候选里**最慢**的（2436 ns vs
  `__builtin_exp2f` 的 1084 ns）——当年的结论混淆了 `exp2f` 与 `__builtin_exp2f`；
* 换成硬件 builtin 后端到端**只快 0.5% ~ 1.5%**，因为 M1 各 jj、各迭代的指数相互独立，
  延迟被 ILP 掩盖，**指数不在关键路径上**。

**关键路径是跨 lane 归约（4231 次 mov.shfl），而那一项的差距来自算法本身，不是指令选择。**

---

## 3. 硬件的快速 shuffle 原语没有 XOR 置换

MACA 工具链的 `__clang_maca_device_functions.h` 暴露的 `mov_shfl` 模式族只有三种：

| 模式码 | 语义 |
|---|---|
| `0x150 + k`（k=0..15） | `__shfl_sync_16`：从**固定** lane k 广播 |
| `0x111 + k`（k=1..15） | `__shfl_up_sync_16`：上移 k |
| `0x101 + k`（k=1..15） | `__shfl_down_sync_16`：下移 k |

**没有"每 lane 不同源"的置换模式**，所以蝶形归约（XOR）在快速原语上不可表达；
用 BSM 版 `__shfl_xor_sync` 则是 62 ns/条（Gate4 实测），4 条 = 248 ns，
反而劣于现在的"上扫 4 步 + 1 次广播"= 5 × 16 ns = 80 ns。

**⇒ "省掉广播的蝶形归约"这条路在硬件上关闭。**

---

## 4. 于是内核层只剩两条路

### 路线 A：用张量核重写 QK^T（唯一能追上/超过官方的路）

关键点：**decode 阶段 Q 只有 1 个 token，直接用 MMA 会浪费 15/16 的张量核。**
解法是 FA2 decode 的做法——**把同一 KV head 对应的 GQ 个 query head 打包进 MMA 的 M 维**，
一次 MMA 同时算出 GQ 个 query head 与 K tile 的乘积，K tile 从 smem 读一次即可服务全部 GQ 个 head。

参考实现就在手边：
* `MetaX-MACA/flashattn` 的 xcore1000 split kernel（82 处 MMA）
* `MetaX-MACA/mcTlass`（CUTLASS 的 MACA 移植）
* `MetaX-MACA/McFlashInfer` 的 `include/flashinfer/attention/decode.cuh`：
  `DISPATCH_GQA_GROUP_SIZE` + `get_heuristic_num_threads(group_size, sizeof_dtype)`——
  **它的并行度就是按 GQA 分组大小设计的**，正是这个思路

代价：M1 的 QK^T、smem 布局、归约、split-KV 状态全部要重写，是**数周级**工程，
不是补丁。

### 路线 B：承认内核不是竞争力来源，把项目重心移到集成层

本项目在**集成层**的东西是真实的、且是官方没有的：

* 在 vLLM **真实 EngineCore worker 进程**里可靠接管 attention backend
  （`vllm.general_plugins` entry point 交付，已在 0.17 / 0.28 两台机器上验证）
* **dispatch 证据链**：每次调用的后端、算子、fallback 状态可审计
* **形状守卫契约**：GQ∈{2,4,8} × HD∈{64,128} 之外的形状显式拒绝并安全回退
* **与官方内核的公平对照矩阵**（含两个已修的测量伪影）
* 0.17 / 0.28 两个契约的实测覆盖

**把 M1 定位成"官方张量核之外的补充路径"**，由 dispatch 策略按形状选择用哪条：
官方张量核覆盖不到或退化的形状（极端 GQA、超长上下文、vendor 路径的 guard/fallback 场景）由 M1 兜底。
这样 M1 的价值从"比官方快"变成"**官方路径之外还有一条可审计、可回退的自研路径**"。

---

## 5. 对申报口径的影响

**不能写**：M1 比官方快（任何形状都不成立）。

**可以写，而且更有分量**：
* 我们在国产 GPU 上自研了一个 split-KV paged-decode 内核，**在 vLLM 0.17 与 0.28
  两个契约下都能在真实 worker 进程里被选中并派发**（`m1_split_decode` 可查）
* 我们**公开了与官方张量核的公平对照矩阵**，并**如实给出"自研内核尚未超过官方"的结论**
* 我们**定位了差距的根因并写清楚了**（算法代差：标量+shuffle vs 张量核），
  给出可执行的追赶路线（含 GQA 分组打包的 MMA 方案）
* 我们**记录并修复了两个会污染 E2E 对照的测量伪影**

> 这条路线的前提是：**愿意把"我们没赢"写进材料。**
> 在这个项目已有的证据纪律下，这恰恰是它最强的地方。

---

## 6. 仍未解决 / 需要更多取证

| 问题 | 需要什么 |
|---|---|
| MMA 重写到底能追平多少 | 路线 A 的原型（小规模，只覆盖 GQ=4/HD=128） |
| 官方张量核路径覆盖不到哪些形状 | 对 vllm_metax 的 `supports_*` / `validate_configuration` 做穷举，列出它的边界 |
| mcoplib 的 `paged_attention_v1/v2` 是否也可作为补充路径 | 它是 FasterTransformer 血统的标量实现，性能上不占优，但接口是 vLLM 兼容的 |
| M1 在哪些形状真的优于官方 | 需要在更大的形状空间里扫，而不是只测 batch × KV 长度两个维度 |
