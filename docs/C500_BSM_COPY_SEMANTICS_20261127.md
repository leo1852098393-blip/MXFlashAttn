# C500 bulk shared-memory copy: measured semantics (2026-11-27)

**结论一句话**：`__builtin_mxc_ldg_b128_bsm_predicator` **忽略每个 lane 的共享内存目标地址**。
一条指令把 64 个 lane 的 16 字节数据写成**从该指令基址（lane 0 的目标地址）开始的一段连续 1024 字节**；
per-lane 的**源**地址是有效的。

这条结论推翻了我们此前"cp.async 在 C500 上不可用"的表述：那不是原语限制，是**用法错误**，而且错误机制已经定位到指令级。

---

## 1. 为什么要测这个

v3（cp.async 路线）在 C500 上全部输出 NaN。当时的结论是"cp.async 原语在 C500 上不可用"。
v6 换了实现（v4 张量核 + bsm 直搬 + 计数等待）后仍然全错，于是重新做二分：

| 变体 | 拷贝原语 | 等待方式 | 11 个形状正确数 |
|---|---|---|---|
| `_v6_sync` | 16B **同步**拷贝 | 计数 | **11/11 PASS** |
| `_v6_n3_p1` | bsm 直搬 | 计数 | 0/11 FAIL |
| `_v6_bar` | bsm 直搬 | 计数 + `barrier_inst` | 0/11 FAIL |
| `_v6_wfull` | bsm 直搬 | 等全部落地 | 0/11 FAIL |
| `_v6_wfull_bar` | bsm 直搬 | 等全部落地 + `barrier_inst` | 0/11 FAIL |
| `_v6_simple` | bsm 直搬 | 完全串行 | 0/11 FAIL |
| `_v6_n1_p1` (NWARP=1) | bsm 直搬 | 计数 | 0/11 FAIL |
| `_v6_n1_sync` (NWARP=1) | 16B **同步**拷贝 | 计数 | **11/11 PASS** |

同一套流水线结构、同一套共享布局、同一套 MMA 与 softmax，只有拷贝指令不同。
NWARP=1 也一样失败 → **不是跨 warp 竞态**。等全部落地（`arrive_gvmcnt(0)`）也失败 → **不是等待计数问题**。
故障被压缩到**拷贝指令本身**。

## 2. 探针与实测

四个探针，全部在真机 C500 上跑（源码在 `csrc_native/`）：

| 探针 | 回答的问题 | 结果 |
|---|---|---|
| `bsm_probe_kernel.cpp` | 谓词为假时目标留下什么？ | 清零（非残留垃圾） |
| `bsm_probe_kernel.cpp` | `arrive_gvmcnt(N)` 等什么？ | "至多 N 条仍在途"（GCN vgmcnt 读法） |
| `bsm_probe2_kernel.cpp` | 目标地址模式有没有要求？ | **有，见下** |
| `bsm_probe3_kernel.cpp` | 数据实际落到哪里？ | 见下 |
| `bsm_probe4_kernel.cpp` | 多条指令之间连续性是否延续？ | 每条指令各自一个连续 1024B 块 |

### 2.1 目标地址模式（探针 2）

同一个源，64 lane 各写 16 字节，只改目标地址模式：

| 模式 | lane L 的目标 | 错误 lane |
|---|---|---|
| CONTIG | 字节 `16*L`（连续） | **0 / 64** ✓ |
| ROWPAD | `row = L/16, col = (L%16)*8`，行距 288B（v6 的 padded 布局） | **48 / 64** ✗ |
| ALIGNED | 同上但行距 384B（128B 对齐） | **48 / 64** ✗ |

两种 row-major 布局都失败，且失败 lane 数完全一样 → **与 128 字节对齐无关，只与"是否连续"有关**。

### 2.2 数据实际落点（探针 3）

lane L 期望写到 `row*288 + (L%16)*16`，实测落点：

| lane | 期望偏移 | 实际偏移 | 差 |
|---|---|---|---|
| 0–15 | 0…240 | 0…240 | 0 |
| 16–31 | 288…528 | 256…496 | −32 |
| 32–47 | 576…816 | 512…752 | −64 |
| 48–63 | 864…1104 | 768…1008 | −96 |

**实际落点 = `16 * L`，完全连续**。硬件把 lane 0 的目标地址当基址，按 `16*lane` 顺次写，
**完全不理会我们给每个 lane 算出来的目标地址**。

### 2.3 多条指令（探针 4）

| 模式 | G=4 的结果 |
|---|---|
| 每条指令用同一个基址 | 后一条指令覆盖前一条：只有最后一条的数据留在 `0…1008` |
| 每条指令用 `基址 + j*1024` | 指令 j 的数据完整落在 `j*1024 … j*1024+1008`，lane 间连续 |

**即：每条指令独立地写一个连续 1024 字节块，块起点由该指令 lane 0 的目标地址决定。**

## 3. 这解释了此前所有的失败

* **v3 的 NaN**：KV tile 在共享内存里是 `[row][D+16]` 的 padded 布局，bsm 把数据压紧写到了别处，
  MMA 读到的是错位的 K/V → `0 × 垃圾 = NaN`。
* **v6 的全错**：同样的布局问题，另外还有一处独立的 bug（prologue 目标地址漏 `+ warp`，
  3 个 warp 互相踩踏），已修。
* **M1 为什么是对的**：M1 的共享 tile **无 padding**，且 lane→块映射恰好连续
  （`dst = (stage*ROWS + tz*GQ + ty)*HD + tx*8`，HD = head_dim，`BDX = HD/8`，
  于是线性块号 = `ty*BDX + tx` = lane 号）。**M1 是无意中满足了这个约束的。**

## 4. 拷贝路径本身有多快（探针 6）

探针 6 在同一份数据、同一份共享内存几何下比较三种把 4 KiB KV tile 搬进共享内存的方式
（grid=64，3 warp/CTA，64 次迭代，48 MiB 流式读取）：

| 路径 | GB/s | 相对同一探针里的载入+存储 |
|---|---|---|
| bsm + row-major 源（每条指令 4 个 256B 请求） | 565.0 | 0.48× |
| bsm + block-major 源（每条指令 16 个 128B 请求） | 351.7 | 0.30× |
| 载入寄存器 + 写共享（v4 路径） | 1170.3 | 1.00× |

**这组数字不能用来判断两种拷贝引擎谁更快。** 探针 6 的 bsm 分支每次迭代都用
`arrive_gvmcnt(0)` 把在途拷贝全部排空，内存延迟完全暴露；而载入+存储分支由编译器把下一轮
的全局读提前发射，延迟被部分掩盖。换句话说，这个微基准比的是"排空式 bsm 循环"和
"被流水线掩盖的载入+存储循环"，不是两个拷贝引擎。

**反证来自厂商自己**：MetaX vendor 的 decode 内核（`mcflashinfer/attention/decode.cuh`）
用的就是同一个批量拷贝原语 `cp_async::load_128b_bsm_pred`，并且它在 hd128 大形状上跑到
**1381 GB/s**（峰值 1600 GB/s 的 86%），比我们 v4 冠军的 824 GB/s 快 1.68×。
**所以批量拷贝在 C500 上是可用且高效的，前提是用法正确。**

## 5. 厂商是怎么用它的（这条是最有价值的部分）

厂商内核的关键三件事，都能在 `mcflashinfer/attention/decode.cuh` 与
`mcflashinfer/attention/decode.cuh:compute_qk` 里对上：

1. **共享 tile 不带行 padding**。厂商的拷贝目标是
   `k_smem + (row_index) * head_dim + tx * vec_size`，行距就是 `head_dim`，
   没有 v4 用的 `D+16` 那一截 padding。
2. **每个 warp 的 64 个 lane 正好覆盖连续的若干行**。`head_dim = 128` 时一行是 256 字节
   ＝ 16 个 lane × 16 字节，于是 warp 里的 4 组 lane 写的是**连续的 4 行**，
   而硬件的连续写语义正好是 `基址 + 16*lane`——两者严丝合缝。
   **这就是探针 3 测到的"忽略每 lane 目标地址"的正确用法：让每 lane 的目标地址
   恰好等于 `基址 + 16*lane`。**
3. **计算侧不用 16x16 MMA 的片段收集，而是点积 + shuffle 归约**：
   `k_vec.cast_load(smem + (j*bdx + tx)*vec_size)` 读的是**连续的** 16 字节，
   再用 `shfl_xor_sync` 在 16 个 lane 之间归约。这样无 padding 的行距不会造成 bank 冲突，
   因为每个 lane 读的本来就是一段连续地址。

我们的 v4 走的是另一条路：16x16 MMA 要求 lane `l` 持有 `A[l&15][4*(l>>4)..+3]`，
也就是**跨 lane 收集**。在带 padding 的布局下这是 4 lane/bank；一旦去掉 padding
（批量拷贝的要求），行距变成 256 字节，16 个 key 落在同一组 bank 上，冲突退化到 **16 lane/bank**。
**所以对我们这套 MMA 算术，批量拷贝与无 padding 布局在结构上是互斥的；
能同时用上批量拷贝和 MMA 的前提，是一种让片段收集仍然无冲突的新块序，
而这样的块序会让拷贝的源地址变成每条指令 16 段 128B（探针 6 实测再慢 1.6×）。**

## 6. 这解释了此前所有的失败

* **v3 的 NaN**：KV tile 在共享内存里是 `[row][D+16]` 的 padded 布局，bsm 把数据压紧写到了别处，
  MMA 读到的是错位的 K/V → `0 × 垃圾 = NaN`。
* **v6 的全错**：同样的布局问题，另外还有一处独立的 bug（prologue 目标地址漏 `+ warp`，
  3 个 warp 互相踩踏），已修。
* **M1 为什么是对的**：M1 的共享 tile **无 padding**，且 lane→块映射恰好连续
  （`dst = (stage*ROWS + tz*GQ + ty)*HD + tx*8`，HD = head_dim，`BDX = HD/8`，
  于是线性块号 = `ty*BDX + tx` = lane 号）。**M1 是无意中满足了这个约束的**——
  它和厂商一样走点积路线，所以天然对得上批量拷贝的语义。

## 7. 结论

* **批量拷贝在 C500 上不是死路**，但它对共享布局有硬约束：
  tile 必须连续，每 lane 的目标地址必须正好是 `基址 + 16*lane`。
* **我们 v6 的用法违反了这个约束**，所以它必然算错——这是用法错误，不是原语限制。
  纠正后的结论是：**v3/v6 的 NaN 是用法错误，机制已定位到指令级。**
* **在这套 MMA 算术下，把 v4 改造成能用批量拷贝的布局，收益要先付 4× 的 K 片段 bank 冲突
  和 1.6× 的拷贝源请求数**；要同时拿到两者的唯一已知可行形态，是改用厂商那样的点积 +
  shuffle 路线（我们的 M1 就是这个形态）。
* **下一步该做的不是再改 v6，而是把 M1/点积族按厂商的块序、级数和等待阈值重新做一遍，
  再和 v4 在同一网格上比。** 现状是：M1 族（冻结 v1 族）在 hd128 大形状上只有 551 GB/s，
  厂商同形状 1385 GB/s，v4 823 GB/s——**点积族本身离厂商还有 2.5×，这才是真正待测的天花板缺口。**

## 8. 复现方式

```bash
cd csrc_native
bash build_bsm_probe.sh
python run_bsm_probe.py     # 谓词清零 + arrive_gvmcnt 语义
python run_bsm_probe2.py    # 三种目标地址模式 + 混合谓词
python run_bsm_probe3.py    # 数据实际落点
python run_bsm_probe4.py    # 多指令连续性
python run_bsm_probe6.py    # 拷贝路径微基准（注意第 4 节的适用范围说明）
```

设备：MetaX C500，`/opt/maca` MXMACA 3.9.1，`mxcc -offload-arch native`。
厂商源码：`/opt/maca-3.5.3/include/mcflashinfer/attention/decode.cuh`。

## 9. 口径说明

* 以上全部是**算子级**、**单卡 C500**、**fp16 decode**的测量，不是端到端收益。
* 基线是 MetaX vendor 的 `flash_attn_with_kvcache`（vllm_metax），
  与自家 M1 / v4 是三套口径，不可混用。
* 探针代码是研究用，不链进 MXFlashAttn 任何运行时。

