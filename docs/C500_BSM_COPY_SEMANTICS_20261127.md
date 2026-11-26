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

## 4. 对我们的设计意味着什么

要用 bsm 直搬，共享 tile 必须满足两条：

1. **拷贝连续**：一个 warp 的 64 lane 写的那块必须是连续的 1024 字节；
2. **MMA 读取无 bank 冲突**。

第二条和第一条会打架：v4 的 padded 行距（`STRIDE = D+16`）正是为了消除 bank 冲突，
而 padding 一加，行就不再连续。

可行的解是**改 tile 的物理块序**：把 tile 存成"列块优先"（chunk 序号 `= 16*block + row`，
`block = col/8`），则

* 拷贝连续：chunk `p = j*64 + lane`，逻辑 `(row = lane&15, block = p/16)`；
* K 读 `cK[cq*STRIDE + dt*16 + 4*q4 + v]` 的 bank 分布回到 `(4*cq + 2*(q4&1)) mod 32`，
  32 个 bank 各 4 lane → 与 v4 同样无冲突；
* 共享占用还少 512 字节/tile（16×288B → 16×256B）。

代价：MMA 读取下标、拷贝源映射都要重写，且 V tile 的读取模式（4 个不同 key 行、同一列）
要单独排一次。

## 5. 复现方式

```bash
cd csrc_native
bash build_bsm_probe.sh
python run_bsm_probe.py     # 谓词清零 + arrive_gvmcnt 语义
python run_bsm_probe2.py    # 三种目标地址模式
python run_bsm_probe3.py    # 数据实际落点
python run_bsm_probe4.py    # 多指令连续性
```

设备：MetaX C500，`/opt/maca` MXMACA 3.9.1，`mxcc -offload-arch native`。

## 6. 口径说明

* 以上全部是**算子级**、**单卡 C500**、**fp16 decode**的测量，不是端到端收益。
* 基线是 MetaX vendor 的 `flash_attn_with_kvcache`（vllm_metax），
  与自家 M1 / v4 是三套口径，不可混用。
* 探针代码是研究用，不链进 MXFlashAttn 任何运行时。
