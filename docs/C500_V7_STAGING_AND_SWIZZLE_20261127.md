# C500 天花板再标定与 v7 搬运实验（2026-11-27）

> 口径：全部是**算子级**、**单卡 C500**、**fp16 paged decode** 的测量。
> 自家基线（v4/v7）与 MetaX vendor（`flash_attn_with_kvcache`）是**两套口径**，
> 不可混用；文中"缺口"一律指自家 vs 厂商在**同一形状、同一网格口径**下的比值。

---

## 0. 一句话结论

| 结论 | 数字 | 证据 |
|---|---|---|
| 硬件读峰值（标定） | **1611 GB/s** | `bench_peak_bw.py`（torch.sum 2 GiB） |
| 厂商解码核（MetaX FA2） | **1374 GB/s**（峰值 85%） | `bench_split_headtohead.py` |
| 自家 v4 冠军（本轮之前） | 665 GB/s（峰值 41%） | 上一轮天花板 sweep |
| **自家 v4 冠军（本轮）** | **798 GB/s（峰值 50%）** | §3：去掉 CTA 级 `__syncthreads()`，**+20%** |
| 自家 vs 厂商缺口 | **1.72×**（原 2.06×） | 同上 |

**本轮关闭的三条路线（都有量化证据，不是猜测）：**

1. **bsm 批量拷贝路线**：在自家 MMA 算术下**实测更慢**（最高 559 GB/s，见 §5），
   文档 `C500_BSM_COPY_SEMANTICS_20261127.md` 里"批量拷贝是快路"的推论**只对
   厂商的点积路线成立**，对我们这套 16×16 MMA 片段收集不成立。
2. **无 padding + XOR swizzle tile**：实测 **704 GB/s**，比 v4 的 padded 布局
   （798）**慢 12%**。共享读路径**不是瓶颈**，这条路线到此为止。
3. **更深的寄存器预取（PFD=2）**：649.9 vs 664.7 GB/s，**证伪**了
   "带宽随每线程在途字节线性缩放"的假说。

**本轮唯一的正收益**：CTA 级屏障是纯浪费，去掉即 +20%。

---

## 1. 厂商解码核的身份（更正上一轮的结论）

`nm -C` 于
`/opt/conda/lib/python3.10/site-packages/flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so`：

```
run_flash_splitkv_fwd_template<128, 16, 16, 1, true, true, mctlass::half_t, 128>
```

模板序（由同文件里的全部实例交叉确定）：

```
<kHeadDim, kBlockM, kBlockN, kNWarps, isAlibi, isLocal, T, kMaxK>
```

hd128 的全部实例：

| 实例 | 读法 |
|---|---|
| `<128, 16, 16, 1, ...>` | **decode 核**：blockM=16（一个 kv head 的 query 组），blockN=16 key，**1 wave** |
| `<128, 16, 32, 1, ...>` | blockN=32，1 wave |
| `<128, 32, 32, 2, ...>` / `<128, 64, 32, 4, ...>` / `<128, 64, 64, 4, ...>` | prefill 家族 |
| `<128, 128, 64, 4, ...>` | 大 M 家族 |

编译单元名对齐：`flash_fwd_splitkv_hdimqk128_hdimv128_m16n16_1wave_True_True_fp16_sm80.cpp`。

**入口链**：`vllm_metax/v1/attention/backends/fa_utils.py` →
`from flash_attn import flash_attn_with_kvcache` ⇒ 厂商走 **MetaX 自研 FA2 移植**，
不是 `mcflashinfer`。

⇒ **上一轮"厂商几何 = mcflashinfer decode.cuh 的 256 线程 / 6 CTA / 点积+shuffle"
整套推导作废**（那是另一个内核族）。厂商在 hd128 decode 上确实用 16×16 MMA 家族，
而且它的 tile 布局能同时满足"批量拷贝要连续"和"MMA 片段收集要不冲突"。

---

## 2. 硬件读峰值（标定）

`csrc_native/bench_peak_bw.py`（本轮新增）：

| 读法 | 带宽 |
|---|---|
| `torch.sum` 只读 2 GiB | **1611.4 GB/s**（1.3327 ms） |
| `copy_` 4 GiB 移动 | 1436.4 GB/s |
| `torch.add` 三元组 6 GiB | 1516.2 GB/s |

设备属性：104 PEU、2048 threads/PEU、131072 regs/PEU、65536 B shared/PEU。

**注意口径**：`copy_` 与 `add` 都低于纯读，说明峰值 1611 GB/s 是**只读**上限，
decode 是纯读场景，所以 1611 GB/s 是这一族形状的天花板基准。

---

## 3. CTA 级屏障是真凶（+20%，本轮唯一正收益）

v4 的结构：CTA 内 NWARP=3 个 warp，**每个 warp 独占自己的 16-key tile 和自己的
staging buffer**（`cur = warp`）。也就是说 tile 循环里**根本不需要 CTA 级
`__syncthreads()`**，只需要 warp 级 `__syncwarp()`。但 v4 默认走的是
`__syncthreads()`（`MXFA_WARP_BARRIER` 未定义时）。

同一个 C500、同一形状（b64/s8192/gq8/hd128/page16）、每个变体独立构建：

| 变体 | split1 | split2 | split4 | split8 | split16 | split32 |
|---|---|---|---|---|---|---|
| v4 基线（CTA 屏障） | 592.7 | 665.0 | 658.7 | 628.0 | 576.8 | 487.5 |
| **+ `__syncwarp()`（NWARP=3）** | **729.2** | **798.0** | 775.0 | 743.7 | 670.5 | 551.5 |
| + `__syncwarp()`（NWARP=1） | 433.8 | 552.1 | 630.9 | 617.8 | 592.0 | 551.8 |
| + `__syncwarp()`（NWARP=2） | 555.5 | 630.4 | 619.9 | 600.2 | 559.1 | 497.8 |
| + `__syncwarp()` + 双缓冲 | 728.4 | 798.6 | 775.6 | 743.1 | 670.5 | 551.3 |
| + `__syncwarp()` + 标量页号 | 730.5 | 797.8 | 775.4 | 743.2 | 670.3 | 551.3 |

（GB/s；厂商同场 split0 = 1370.6、split8 = 1374.0，err ≤ 3.05e-05）

**结论**：
- 去掉 CTA 屏障 = **+20%**（665 → 798 @ split2），是本轮唯一确定的正收益；
- **双缓冲、标量页号都无效**（798.6 / 797.8，与基线同）；
- NWARP=3 仍是最优（与占用率真值表一致：NWARP=3 → 2 CTA/PEU → 6 warp/PEU）；
  NWARP=1/2 更差，说明**每 warp 的在途字节**比 CTA 数量更重要。

复现：`bash build_mma_v4.sh _a3 -DMXFA_WARP_BARRIER=1`（**一个宏**）。

### 3.1 与上一轮口径的对齐（必须说清楚）

上一轮报出来的"自家冠军 665 GB/s"是在 **head-to-head 的 base 构建**上测的，
那个构建**没有** `-DMXFA_WARP_BARRIER`；本轮的 798 GB/s 是**同一份源码**加上这个
宏之后测的。今天三次独立复现：798.0 / 798.1 / 797.7 GB/s（无屏障的对照三次：
592.7 / 665.0 / 665.0 附近）。

而**天花板 sweep 的准备脚本**（`_cache/ceiling_v2_prep_v4.sh`）本来就传了
`-DMXFA_WARP_BARRIER=1`。但 dispatch profile 里记录的 `.so` 摘要
（nwarp2/3/4/6 四条 SHA256）与今天任何一个构建都对不上，**无法用摘要反推
每个 profile 点是由哪个变体产生的**。

⇒ 结论只写实测到的：**同一源码，加宏 = 798 GB/s，不加宏 = 665 GB/s**；
引用"自家冠军"数字时必须带构建宏。**天花板 sweep 与 dispatch profile 的
重跑尚未完成**，profile 里的大形状仍是 vendor 获胜（b64/s8192/gq8/hd128：
vendor 1.57 ms）。

---

## 4. 批量拷贝语义：8 字节版探针 #7

`docs/C500_BSM_COPY_SEMANTICS_20261127.md` 已记录 16 字节版（一条指令写
**连续 1024 B**，起点 = lane 0 的目标地址，per-lane 源地址有效，假谓词清零）。
本轮补测 8 字节版（`csrc_native/bsm_probe7_kernel.cpp`）：

| 问题 | 实测 |
|---|---|
| 落点 | lane L → 字节 `8*L`（连续），lane 63 → 504 ⇒ **一条指令写 512 B 有数据** |
| 块大小 | **仍然写满 1024 B**（512 B 之后不是哨兵值）⇒ 8 B 版本会踩到 512 B 垃圾 |
| 假谓词 | 目标 8 B **清零** ✓（与 16 B 版一致） |
| 多指令 | 每条指令各写自己的一段（起点 = lane 0 的目标）✓ |

⇒ **16 B（8 half）粒度是唯一实用粒度**：8 B 版本一条指令要占 1024 B 空间却只填
一半，共享内存直接翻倍。

---

## 5. v7 内核：bsm 搬运 + 无 padding + XOR swizzle tile

`csrc_native/mma_decode_kernel_v7.cpp`（本轮新增）。它把 v4 的 tile 换成
**无行 padding + 单元 XOR 交换**的布局，并且把**搬运引擎**做成唯一变量：

```
stored half of (row r, logical unit u) = r*D + (u ^ (r & mask)) * UNIT
```

- 拷贝指令的 64 个 lane 必须写**连续**的一段 ⇒ lane l 只能去取
  `unit = (l % UPR) ^ (row & mask)` 那个单元（交换把它放回连续位置），
  而同一行的 lane 仍然覆盖整行 ⇒ **全局读仍然合并**；
- MMA 片段收集时 16 个 lane 落在 16 个不同单元 ⇒ **不再 16-way 冲突**
  （v4 的 padded 布局是 16 个 key 落进 4 个 bank，4-way 冲突）。

两条搬运路径共享同一套布局、同一套片段收集、同一套流水线：

| 路径 | 宏 | 最好结果（b64/s8192/gq8/hd128） |
|---|---|---|
| bsm 批量拷贝（16 B 单元） | `MXFA_V7_STAGING=0` | **559 GB/s**（NWARP=3, 2 tile 在途=1） |
| 寄存器 staging（v4 路径） | `MXFA_V7_STAGING=1` | **704 GB/s**（NWARP=3, 1 tile 在途） |
| v4 padded 布局 + warp 屏障 | — | **798 GB/s** |

### 5.1 bsm 路线为什么反而慢

| 变体 | split1 | split2 | split4 | split8 |
|---|---|---|---|---|
| bsm, NWARP=3, 2 tile 在途 | 314.9 | 311.1 | 303.5 | 285.2 |
| bsm, NWARP=3, 1 tile 在途 | 509.7 | **559.1** | 549.6 | 529.9 |
| bsm, NWARP=4, 1 tile 在途 | 412.8 | 408.2 | 396.2 | 374.8 |
| bsm, NWARP=1, 2 tile 在途 | 273.7 | 275.6 | 306.2 | 304.3 |

- **计数等待 `arrive_gvmcnt(N)` 的收益在这里是负的**：2 tile 在途（要等更少）比
  1 tile 在途（等全部落地）**慢近一倍** ⇒ 在 C500 上这条等待路径本身有可观开销，
  批量拷贝省下的寄存器往返补偿不了它；
- CTA 越大越慢（NWARP 1→3→4 单调变差）⇒ 拷贝队列/计数在 CTA 内是共享的，
  多 warp 互相拖慢；
- **量化结论：在自家 MMA 算术下，批量拷贝实测比"载入寄存器 + 写共享"慢
  30%（559 vs 798）。** 上一轮文档里"批量拷贝在 C500 上是快路"的推论，
  只在厂商的点积+shuffle 路线成立，对 16×16 MMA 片段收集不成立。
  ⇒ **本轮把 bsm 路线按量化证据关闭**（代码保留为可复现的负向资产）。

### 5.2 swizzle 布局为什么反而慢

无 padding + XOR swizzle 的寄存器路径 **704 GB/s < v4 padded 798 GB/s（-12%）**。
两个原因都被测过：

1. 片段收集从"4 次 16-bit 读"变成"1 次 64-bit 读"在 C500 上是**负收益**
   —— 与上一轮 v5 变体的独立测量一致（"64 位共享读比四次 16 位读慢 7.5%"）；
2. 共享写地址被交换打散后，16 个 lane 的 16 B 写落在同一组 bank 上，
   而 padded 布局的写是按行对齐的。

⇒ **共享读写路径都不是瓶颈**，瓶颈在**全局读**本身；这条路线到此为止。

---

## 6. 天花板表（b64 / s8192 / gq8 / hd128 / page16，单卡 C500）

| 实现 | GB/s | 占 1611 GB/s | 口径 |
|---|---|---|---|
| 硬件只读峰值 | 1611 | 100% | 标定 |
| **厂商 MetaX FA2（split8）** | **1374** | 85% | vendor |
| **自家 v4 + warp 屏障（split2）** | **798** | 50% | 自家 |
| 自家 v4（CTA 屏障，旧冠军） | 665 | 41% | 自家 |
| 自家 v7 bsm 路线（最好） | 559 | 35% | 自家 |
| 自家 v7 swizzle 寄存器路线 | 704 | 44% | 自家 |
| 自家 M1 点积族 | 92–100 | 6% | 自家 |

**缺口：798 → 1374 = 1.72×**（本轮之前 2.06×）。

---

## 7. 复现

```bash
# 冠军（v4 + warp 屏障），一个宏
MXFA_NWARP=3 bash build_mma_v4.sh _w3 -DMXFA_WARP_BARRIER=1

# 厂商 vs 自家同场对比
PYTHONPATH=<repo> python bench_split_headtohead.py \
  --output hh.json --mma-so mxmmadecv4_w3.so --mma-nwarp 3 \
  --batch 64 --seqlen 8192 --gq 8 --kv-heads 8 --head-dim 128 --page-size 16

# 硬件峰值标定
PYTHONPATH=<repo> python bench_peak_bw.py --output peak_bw.json

# v7 双搬运路径
MXFA_V7_STAGING=0 bash build_mma_v7.sh _bsm    # 批量拷贝
MXFA_V7_STAGING=1 bash build_mma_v7.sh _reg    # 寄存器 staging + swizzle
```

设备：MetaX C500，104 PEU，驱动 3.5.3，`140.207.205.81:32222`，
工作目录 `/root/mxfa_ceiling_20261126/`。

---

## 8. 仍未解释的部分（诚实记录）

**为什么厂商能到 1374 而我们停在 798？** 本轮把以下全部**实测排除**：

| 假说 | 排除方式 |
|---|---|
| CTA 级屏障拖慢流水线 | 已消除，+20%（但仍有 1.72×） |
| 每线程在途字节不够 | PFD=2（两 tile 在途）→ 更慢 |
| 占用率不够 | 占用率真值表；NWARP 扫描 1/2/3/4/6/8 |
| 共享读 bank 冲突 | swizzle 布局 → 更慢 |
| 共享写冲突 | 同上 |
| 批量拷贝引擎更快 | bsm 路线 → 更慢 |
| 每 warp 的 MLP 不够 | NWARP=1/2/3/4/6 扫描 |
| 矩阵算术 / exp2 | strip / NOP 消融：搬运 845 vs 完整 817 |
| 页表依赖加载 | 标量页号：无效 |
| 双缓冲 | 无效 |

⇒ 剩下的差异**不在我们已知的可控旋钮里**。下一步唯一未被排除的方向是
**逐条反汇编厂商 FA2 的 SASS**（本机无 `cuobjdump`/`nvdisasm`，只有 `objdump`，
需先确认 MetaX ISA 的反汇编可用性），看它到底怎么取 K/V、每个 CTA 的形状是多少。

---

## 9. 口径声明

* 以上全部是**算子级**、**单卡 C500**、**fp16 decode** 的测量，不是端到端收益。
* 自家基线（v4 / v7 / M1）与 MetaX vendor 是**三套口径**，不可混用。
* Phase 0 单变体 ≠ 本次多变体；同一形状的 v4 数字在 CTA 屏障修好之前是
  665 GB/s，之后是 798 GB/s，引用时必须带构建宏。
* 探针与 v7 代码是研究用资产，不链进 MXFlashAttn 任何运行时。
