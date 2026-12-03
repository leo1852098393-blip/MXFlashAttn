# C500 占用率模型、厂商 decode 几何解码与瓶颈定位（20261127）

本文件记录一次针对 MXFlashAttn decode 内核天花板的自查过程：先测清 C500 的
真实资源上限，再解码厂商 `mcflashinfer` 的 paged decode 内核几何，最后用
"数学剥离"实验把自家内核的时间拆成搬运路径与数学路径两部分。

所有数字均为同一台 C500（`MetaX C500`，104 PEU，驱动 3.5.3）实测，测量口径
与既有天花板表一致：`bench_mma_split_sweep.py` / `bench_c500_vgeom.py`
（每变体独立进程、随机化交错轮次、seed 20261130、rounds>=10、warmup>=10）。

---

## 1. C500 的真实资源上限（此前未测）

`torch.cuda.get_device_properties(0)` 实测：

| 项 | 值 |
|---|---|
| PEU 数 | 104 |
| 共享内存 / PEU | **65536 B**（block 与 optin 上限相同） |
| 寄存器 / PEU | 131072（32-bit） |
| 线程 / PEU | 2048 = **32 warp**（warp = 64 lane） |
| L2 | 8 MB |
| warp 宽度 | **64 lane**（不是 32） |

由此得到本文件的核心换算式：

> **每 warp 的共享内存预算 = 65536 B / 32 warp = 2 KB**（满占用时）。

这条式子直接解释了为什么"MMA 路径"和"厂商点积路径"的结构差异是决定性的
（见 §3）。

## 2. 厂商 paged decode 内核解码（`mcflashinfer/attention/decode.cuh`）

厂商 `BatchDecodeWithPagedKVCacheDispatched`（`attention_decode.cuh:734-746`）
在 fp16 / head_dim=128 下的几何是：

```
vec_size = max(16/sizeof(fp16), HEAD_DIM/32) = 8
bdx      = HEAD_DIM / vec_size = 16          // 一行 head_dim 恰好 16 个 lane
bdy      = GQA                                  // 8
num_threads = max(256, bdx*bdy) = 256          // 4 warp/CTA
bdz      = num_threads / (bdx*bdy) = 2         // 把 KV 序列在 CTA 内劈成 2 份
tile_size_per_bdx = 1
smem = 2*NS*1*bdy*bdz*HEAD_DIM*2 + max(1*256*8, 2*bdy*bdz*4)
     = 8192 + 2048 = 10240 B   (NS=1)
     = 16384 + 2048 = 18432 B  (NS=2)
```

四个与自家实现不同、且互相耦合的点：

1. **共享 tile 无行 padding**（行距 = head_dim = 256 B）。这与 C500 的 bsm
   语义严丝合缝：一条 bsm 指令把 64 lane 的 16 B 写成从 lane 0 目标地址起的
   **连续 1024 B**（本仓库 `docs/C500_BSM_COPY_SEMANTICS_20261127.md` 实测），
   而厂商的 lane 编号使一个 warp 的 64 个 lane 目标地址恰好是连续 1024 B。
   ⇒ **padded tile 用不了 bsm**（这正是 v6 变体 NaN 的根因）。
2. **计算侧是点积 + shuffle 归约，不是 MMA 片段收集**：
   `k_vec.cast_load(smem + (j*bdx + tx) * vec_size)`，再 `shfl_xor` 在 16 lane
   内归约（`attention/decode.cuh:85-96`）。
3. **4 个 warp 共用同一份 tile**：每 warp 只处理 16 行 tile 中的 4 行。
   ⇒ 每 warp 的共享占用 = 16 行 × 256 B × 2(K/V) / 4 warp = **2 KB**，
   正好卡在 §1 的 2 KB 预算线上 → 可驻留 6 个 CTA/PEU = **24 warp/PEU**。
4. **没有 MMA 片段收集** ⇒ 共享 tile 不需要为 bank conflict 做 padding
   ⇒ 每 warp 只占 2 KB，而不是 MMA 路径的 8 KB。

## 3. 结构差异的量化：为什么 MMA 路径吃不到高占用率

自家 v4（MMA 路径）的共享占用（head_dim=128、GQ=8、3 warp/CTA、单缓冲、
Q 放 K 缓冲、STRIDE_PAD=16）：

```
staging = (1*3*16*144 + 1*3*16*144 + 16*144) * 2 B = 32256 B
reduction = (64*3*8*4 + 3*16*2) * 4 B          = 24960 B
SMEM = 32256 B   ->  65536 / 32256 = 2 CTA/PEU = 6 warp/PEU
```

`-resource-usage` 实测寄存器：**194 MT + 60 ST，栈帧 0 B（无 spill）**；
131072 / (192 × 254) = 2.68 → 寄存器同样把 CTA 数压到 2。

即：**MMA 路径每个 warp 必须独占 16 个 key 的 K/V tile（8 KB），这是结构性的**，
无论怎么调 padding/缓冲数，每 warp 8 KB → 满打满算 8 warp/PEU。
厂商的点积路径每 warp 只占 2 KB → 24 warp/PEU，**差 3~4 倍的内存并行度**。

## 4. 瓶颈定位：v4 卡在搬运路径，不是数学、也不是 exp2

在 b64/s8192/gq8/hd128（2 GiB K+V）上，用三个诊断构建分离时间：

| 构建 | 耗时 | 含义 |
|---|---|---|
| base | 3.196 ms | 完整内核 |
| `MXFA_STRIP_COMPUTE=1`（只做搬运，不做 MMA/softmax） | **2.540 ms** | 搬运路径上限 = **845 GB/s** |
| `MXFA_EXP2_NOP=1`（把热循环里的 exp2 换成常数） | 3.198 ms | **exp2 成本 < 0.1%** |
| `-use-fast-math` | 3.200 ms | 无变化 |

结论：
- **exp2 不是瓶颈**。（此前 `exp_probe.cu` 头部注释里"143 cycle/次"的说法，
  在真实内核里不成立；`bench_stream.py` 里那条 `[op] exp2f` 打印的是
  `torch.exp2`，不是设备端实现，不能作为依据。）
- `__builtin_exp2f` 在 C500 上比 `__expf(x*ln2)` **更快**（2.88 ms vs
  3.20 ms），所以内核保留 libdevice 的 exp2f。
- **v4 的天花板是 global→shared 的搬运路径**（约 845~930 GB/s），数学部分只占
  26%。厂商在同一形状是 1385~1415 GB/s ⇒ **搬运路径差 1.64×**。

## 5. 搬运路径能到多少：流式探针给出的上界

`bench_stream.py` 的 `stream_probe`（同样的 paged 遍历 + bsm 发射，256 线程、
16 行 tile、无注意力数学）实测：

| 变体 | B=96/s1024 | B=96/s2048 | **B=64/s8192（512 CTA）** | B=8/s2048（64 CTA） |
|---|---|---|---|---|
| bsm + 计数等待 | 1053 GB/s | 1090 GB/s | **1034 GB/s** | 313 GB/s |
| bsm + wait-all | 902 GB/s | 930 GB/s | 844 GB/s | 247 GB/s |
| 纯全局加载 | 256 GB/s | 257 GB/s | 268 GB/s | 127 GB/s |

⇒ bsm 发射在**同一网格**（512 CTA）下能到 1034 GB/s，是纯全局加载的 3.9×。
（早先看到的 1090 GB/s 是 768 CTA 的结果；小网格下只有 313 GB/s，**跨网格
直接比较会得出错误结论**。）

## 6. 点积路径（M1）的两处缺口：占用率与 shuffle

在关键形状（b64/s8192/gq8/hd128，512 CTA，2 GiB K+V）上：

| 实现 | 带宽 | 备注 |
|---|---|---|
| 厂商 decode（完整） | **1415 GB/s** | 1.52 ms |
| stream probe（bsm，仅搬运） | 1034 GB/s | 2.08 ms |
| v4 完整（MMA） | 817 GB/s | 2.63 ms |
| v4 仅搬运（strip 诊断） | 845 GB/s | 2.54 ms |
| M1 厂商几何，仅搬运（mode 30/32） | 378 GB/s | 5.67 ms |
| M1 厂商几何，完整（mode 20/21） | 92~97 GB/s | 22~23 ms |
| M1 历史几何（512 线程），仅搬运（mode 9） | 345 GB/s | 6.23 ms |
| M1 历史几何，完整（mode 3/11） | 92 GB/s | 23.3 ms |

### 6.1 搬运缺口 = 寄存器压力导致的占用率

`-resource-usage` 实测 `paged_decode_v3<128, 8, 1, 0, 0, false, 256>`：

```
Used 118 MTregisters, 68 STregisters, 0 bytes stack frame
```

即每线程 186 个寄存器。厂商几何是 256 线程/CTA，于是

```
131072 / (256 * 186) = 2.75  ->  每 PEU 只驻留 2 个 CTA = 8 warp/PEU
```

而流式探针的寄存器少得多，可以吃满共享预算（8 KB/CTA → 8 CTA/PEU →
32 warp/PEU）。**8 vs 32 warp/PEU 正好解释了 378 vs 1034 GB/s 的 2.7×。**

⇒ 修复手段是 `__launch_bounds__(threads, minBlocksPerMultiprocessor)` 反压
寄存器：6 CTA/PEU 需要 ≤ 131072/(6*256) = **85 寄存器/线程**。

### 6.2 softmax 的 3.7× 不是 exp2

依次排除（同一形状、同一内核，只改一处）：

| 假设 | 实验 | 结果 |
|---|---|---|
| exp2 指令本身慢 | `MXFA_EXP_NOP`（把 exp2 换成常数） | 不是 |
| CUDA 级 `exp2f` 慢于 `__builtin_exp2f` | 全量替换后重测 | **完全无变化**（92.3 → 92.3） |
| bsm 的运行时谓词走慢路径 | `MXFA_BSM_NOPRED`（谓词恒真 + 位置钳位） | **完全无变化**（378.5 → 379.7） |

⇒ 剩下的唯一差异是 **归约用的 shuffle 实现**：`MF==3` 分支用 64-lane
`__shfl_xor_sync`（快），`MF==0` 分支用 16-lane 的 `__shfl_up_sync_16` /
`__shfl_sync_16` 包装（慢 3.7×）。仓库注释里"mov_shfl 比 bsm_bpermute 快"
的说法针对的是 `__builtin_mxc_mov_shfl` 原语，而不是这两个 CUDA 兼容包装。

修正：MF==0 分支改用与 MF==3 相同的 xor 归约（数值等价，仅浮点加法次序不同），
并用 `__launch_bounds__` 压寄存器。**这两项是本轮最后一组实验（mode 40/41/42/43）。**


## 7. 本轮改动清单

| 文件 | 改动 |
|---|---|
| `csrc_native/m1_kernel.cpp` | ①`paged_decode_v3` 增加 `NTHV` 模板参数（0=历史几何，256=厂商几何）；②删除**从未被使用**的 16 KB `red` 归约死区（它把每 PEU 的 CTA 数从 6 压到 1）；③新增 mode 20/21/22（厂商几何 NS=1/2/3）与 30/31/32/33（厂商几何 + 数学剥离诊断）；④`m1_exp2` 增加 `MXFA_EXP_NOP` 诊断开关 |
| `csrc_native/m1_binding.cpp` | 新增 `paged_decode_split_vgeom`（split-KV 路径的厂商几何，um=3） |
| `csrc_native/mma_decode_kernel_v4.cpp` | ①抽出 `fa_exp2()` 包装并加 `MXFA_EXP2_NOP` / `MXFA_NAT_DOMAIN` 诊断开关；②默认实现保持 `__builtin_exp2f`（实测更快），**数值行为不变** |
| `csrc_native/build_m1_g.sh` | 通用 M1 构建脚本（可带额外 `-D`，模块名与 .so 名匹配以便直接加载） |
| `csrc_native/build_m1_fm.sh` | fast-math 对照构建 |
| `csrc_native/bench_c500_vgeom.py` | 厂商几何 A/B 基准：厂商 / M1 各 mode / split 各档，同形状同口径，直接出 GB/s 与最大误差 |

## 8. 硬红线（不变）

- 算子级收益 ≠ 端到端收益；自家基线 ≠ MetaX vendor；Phase 0 单变体 ≠ 本次多变体。
- 冻结二进制源码 `csrc_native/mma_decode_kernel.cpp` 一字未改。
- 所有结论以本仓库可复核的文件与脚本为准；本文记录的是 v1.6.0 发布线开发期的一次测量。
