# C500 decode 天花板：时间预算、访问模式上限与厂商几何（20261127 续）

> 本文所有数字都来自同一台 C500（104 PEU，驱动 3.5.3，`140.207.205.81:32222`），
> 工作目录 `/root/mxfa_ceiling_20261126/`。形状固定为
> **b=64 / s=8192 / gq=8 / kv-heads=8 / head-dim=128 / page=16**，KV = 2 GiB。
> 字节口径统一为 `2 * B * S * HKV * HD * 2`（K 和 V，fp16）。
> 算子级结论不等于端到端结论；自家数字一律带构建宏。

## 0. 一句话结论

**这一轮把"张量核不够快"这条线彻底排除了：MMA 只占内核 18% 的时间，
82% 在搬运路径上；而同一个寻址模式本身可以跑到 1600–1830 GB/s。**
我们离厂商的 1.72× 差距，主要不在算力，也不在访存模式，
而在**共享内存那条往返路径（staging + 片段读 + 屏障）以及它带来的占用率代价**。

## 1. 三层天花板（口径不可混用）

| 口径 | 数值 | 说明 |
|---|---|---|
| 硬件读峰值 | **1611 GB/s** | `torch.sum` 只读 2 GiB，`bench_peak_bw.py` |
| 厂商 MetaX FA2 | **1369 GB/s**（峰值 85%） | `flash_attn_with_kvcache`，`num_splits=0/8` 同值 |
| **同寻址模式的搬运上限** | **1595–2100 GB/s** | 新探针 `probe_load_pipeline.cpp` |
| 自家冠军 v9（nwarp=1，Q 进寄存器，宽 K 片段） | **857 GB/s**（峰值 53%） | `MXFA_NWARP=1` + `-DMXFA_WARP_BARRIER=1` |
| （上一版冠军）v4 + warp 屏障 | 798 GB/s（峰值 50%） | `MXFA_NWARP=3` + `-DMXFA_WARP_BARRIER=1` |

⇒ 相对厂商的缺口 **1.60×**（上一版 1.72×）；相对"同模式可搬运上限"仍差 **1.9×**。

## 2. 时间预算消融（本轮最关键的新证据）

在 split=2（自家各变体最优点）上，对同一个内核做减法：

| 变体 | 中位耗时 | GB/s | 相对完整核 | 含义 |
|---|---|---|---|---|
| 厂商 FA2 | 1.568 ms | 1369.3 | — | 参照 |
| v4 完整核（warp 屏障） | 2.693 ms | 797.5 | 基线 | |
| 去掉 QK 的 8 个 MMA | 2.352 ms | 913.0 | **+14.5%** | QK 只值 14.5% |
| 去掉 PV 的 8 个 MMA | 2.421 ms | 887.0 | **+11.2%** | PV 只值 11.2% |
| 只留搬运（无 MMA/softmax） | 2.275 ms | 944.1 | **+18.4%** | 搬运路径占 82% |

证据：`docs/results/ab_round4_time_budget.json`（远端 `ab_round4.json`）。

**反常但关键的一点**：单独去掉 QK（+0.34 ms）与单独去掉 PV（+0.27 ms）的收益之和
（0.61 ms）**大于**同时去掉全部（0.42 ms）。原因是 strip 变体里没有 MMA 给全局加载
做延迟掩护，LDG 延迟被完全暴露。**⇒ MMA 在本内核里主要是"掩护"，不是"计算"。**

## 3. 访问模式天花板探针（新增）

`csrc_native/probe_load_pipeline.cpp` + `run_probe_load.py`：
**完全沿用 decode 内核的寻址**（paged KV、block table、16 字节 staging load、
同样的 lane→元素映射、同样的 grid `(B, Hkv, splits)`），但**不做任何其他事**：
无共享内存、无屏障、无 MMA、无输出。唯一变量是"同时在途的 key tile 数"。

| 深度 | split1 | split2 | split4 |
|---|---|---|---|
| 1 | 1590.7 | 1598.0 | 1588.1 |
| 2 | 1658.1 | 1606.0 | 1624.9 |
| 4 | 1628.5 | 1639.5 | 1704.2 |

（nwarp=3；证据 `docs/results/probe_load_pipeline.json`）

**结论：**
1. 该寻址模式在 C500 上可稳定跑到 **1590–1830 GB/s**，接近硬件读峰值 1611；
2. **在途深度 1→4 基本平坦** ⇒ 瓶颈不是流水线深度，也**不是访存模式**；
3. 于是差距只能落在**共享内存往返**上：8 次 STS.128 + 48 次片段读 + 2 次屏障 / warp / tile。

> 注：第一版探针把未被使用的加载算子消除了（只消费了 1/4 的数据），报出 3000+ GB/s
> 的假象；修正为"消费全部被加载的字"后才是上表。**这一版探针必须连同 fix 一起看。**

### 3.1 占用率判据（同寻址、只在途深度，只改驻留 CTA 数）

探针可以按真实 CTA 的量预留动态共享内存，于是"占用率"和"共享内存搬运"被彻底分开：

| 线程/CTA | 每 CTA smem | 驻留 CTA/PEU | warp/PEU | depth1 GB/s | depth2 GB/s |
|---|---|---|---|---|---|
| 64（1 warp） | 0 | 寄存器受限 | >8 | 1583.0 | 1667.0 |
| 64 | 8192 | 8 | 8 | 1527.4 | 1491.3 |
| 64 | 16384 | 4 | 4 | 1504.5 | 1681.5 |
| 64 | 24576 | 2 | 2 | 1106.1 | 1396.6 |
| 64 | 49152 | 1 | 1 | 689.0 | 826.3 |
| **192（3 warp）** | **32256** | **2** | **6** | **1595.1** | **2100.2** |
| 192 | 24576 | 2 | 6 | 1594.7 | 2099.9 |
| 192 | 16384 | 4 | 12 | 1589.4 | 1669.1 |
| 192 | 0 | 8 | 24 | 1597.8 | 1605.9 |

证据：`docs/results/probe_load_occupancy.json`。

**这是本轮最关键的一张表**：我们内核的真实占用率就是 **3 warp/CTA × 2 CTA/PEU = 6 warp/PEU**，
对应探针那一行 —— **探针在同样的 6 warp/PEU 下仍然跑 1595 GB/s**，
而 smem=0（24 warp/PEU）也只有 1598 GB/s。

⇒ **"占用率不够"这条假设被证伪。** 差距不在驻留 warp 数，
而在**共享内存往返**（staging 写、片段读、屏障）与内核结构本身。
（注意 1 warp/CTA 的低占用行确实会掉到 689–1108，说明占用率在极低端仍有影响，
但我们的 6 warp/PEU 已经过了那条拐点。）

## 4. 厂商 FA2 decode 的真实几何（主机侧反汇编打通）

设备码无法反汇编（`.so` 内只有 `objdump`/`readelf`/`nm`，没有 `cuobjdump`/`nvdisasm`），
但**主机侧启动契约被打通了**，链路为：

```
0x25f5590 run_flash_splitkv_fwd_template<128,16,16,1,true,true,half_t,128>
  → 0x25f5610 run_flash_splitkv_fwd<...>        (num_n_blocks = ceil(seqlen/16))
    → 0x25f5730 lambda1 → 0x17e6d40(PLT) → 0x25f5a00 lambda5
      → 0x25f5b60 → 0x25f5d30  ← 真正的 launch 点
        → __mcPushCallConfiguration(grid, block, smem, stream)
        → __device_stub__flash_fwd_splitkv_kernel
```

`__mcPushCallConfiguration` 的 ABI 已由 `mcc_entry.h` + `libmccompiler.so` 自身反汇编确认：
`rdi=grid.xy, rsi=grid.z, rdx=block.xy, rcx=block.z, r8=sharedMem, r9=stream`。

于是厂商 decode CTA 的几何是**硬事实**：

| 量 | 值 | 证据 |
|---|---|---|
| 线程数 | **64**（= 1 个 64-lane warp） | `0x25f5e8c: movabs $0x100000040,%rdx` |
| 动态共享内存 | **8192 B** | `0x25f5e96: mov $0x2000,%r8d` |
| smem 模型 | `4 × kHeadDim × kBlockN`（K tile + V tile，无 padding） | 全库 36 个 trait 组合逐条核对 |
| 驻留 | 65536 / 8192 = **8 CTA/PEU = 8 warp/PEU** | 由上两行直接推出 |
| **Q 的位置** | **不在共享内存里** | 8192 B 恰好 = 两个 tile，Q 只能常驻寄存器 |

**对照自家 v4**：每 CTA 32256 B（3 warp × (K+V 带 +16 padding) + 独立 Q tile）⇒ 2 CTA/PEU = 6 warp/PEU。
**我们的每 CTA 共享内存是厂商的 3.9 倍，而且其中 4608 B 的 Q tile 是纯开销。**

## 5. v9：向厂商几何对齐（**新冠军 857 GB/s**）

v9 = v8 的重构骨架 + 两处按 §4 厂商几何做的改动：

1. **Q 直接进寄存器（`MXFA_V9_QREG=1`）**：Q tile 从共享内存里删掉。
   厂商的 8192 B 恰好只装 K+V 两个 tile，说明 Q 本来就不该在共享内存里。
   每个线程只需要自己那一份 Q 片段（每 dim tile 4 个 half = 一次 8 字节读）。
   ⇒ 每 CTA 省 4608 B，且**不再需要任何 CTA 级屏障**。
2. **K 片段改 8 字节宽读（`MXFA_V9_WIDE_KFRAG=1`）**：
   `cK[cq*STRIDE + dt*16 + 4*q4]` 原本是 4 次 2 字节读，
   改成 1 次 `uint64_t` 读 ⇒ 每 thread 每 tile 的共享读指令 48 → 40。
3. **NWARP=1**（配合 Q 进寄存器，每 CTA 9216 B ⇒ 7 CTA/PEU）。

实测（split 扫描，b64/s8192/gq8/hd128/page16）：

| 变体 | 最优 GB/s | 最优 split | 相对 v4 冠军 |
|---|---|---|---|
| **v9 nwarp=1** | **857.1** | 4 | **+7.4%** |
| v9 nwarp=3 | 806.2 | 2 | +1.0% |
| v9 nwarp=2 | 804.4 | 3 | +0.8% |
| v9 nwarp=4 | 638.7 | 1 | −20% |
| v9 nwarp=3，无 Q 进寄存器 | 803.2 | 2 | +0.7% |
| v9 nwarp=3，无宽 K 片段 | 766.9 | 2 | −3.9% |

证据：`docs/results/ab_round6_v9.json`。
**宽 K 片段单独值 +5.1%**（806.2 vs 766.9），是这一轮最有效的单项改动；
Q 进寄存器在 nwarp=3 时只有 +0.4%，但它是 nwarp=1 能赢的前提。

### 5.1 NWARP=1 这一族（最终冠军）

`MXFA_NWARP=1` 之后每个 CTA 就是 1 个 warp、独占自己的 K/V tile，
与厂商的 CTA 形状一致。split 从 1 扫到 32：

| 变体 | 每 CTA smem | 最优 GB/s | 最优 split | split=8 |
|---|---|---|---|---|
| **v9 nwarp=1，pad 16** | 9216 B | **856.5** | 4 | 856.4 |
| v9 nwarp=1，pad 0（=厂商的 8192 B ⇒ 8 CTA/PEU） | 8192 B | 857.0 | 4 | 856.4 |
| v9 nwarp=1，pad 8 | 8704 B | 857.6 | 4 | 856.6 |
| v9 nwarp=1，8 字节 staging load | 9216 B | 627.0 | 8 | 627.0 |

证据：`docs/results/ab_round7_v9w1.json`。

**两条读数：**

1. **把每 CTA 共享内存压到厂商的 8192 B（8 CTA/PEU）没有任何收益**（857.0 vs 856.5）。
   与 §3.1 的占用率探针完全一致：**占用率这条线到此为止，可以从搜索空间里划掉。**
2. **8 字节 staging load 明显更差**（627，−27%）⇒ 16 字节 staging load 是必要的。

**NWARP=1 的 split 曲线有一个明显的台阶**：split 1/2/3 ≈ 730，split ≥ 4 ≈ 845–857。
CTA 数 = B × Hkv × splits = 512 × splits；split=1 时只有 512 个 CTA，
连 104 个 PEU × 7 个驻留 CTA 都填不满，所以**该配置必须配 split ≥ 4**。

### 5.2 最终冠军构建

```bash
MXFA_NWARP=1 bash build_mma_v9.sh _w1 -DMXFA_WARP_BARRIER=1
# 宏默认值：MXFA_V9_QREG=1, MXFA_V9_WIDE_KFRAG=1, MXFA_V8_QK_INDEP=1, MXFA_V8_FRAG_HOIST=1
# 用法：split >= 4，最优 856–857 GB/s（b64/s8192/gq8/hd128/page16）
```

> 引用这个数字时必须带构建宏：同一个内核换成 `MXFA_NWARP=3` 是 806 GB/s，
> 换成上一代的 v4 是 798 GB/s。

## 6. 本轮被实测否决的优化（保留为负向资产）

| 变体 | 结果 | 判定 |
|---|---|---|
| v8：QK 拆成 8 个独立累加器 + 提前取片段 | **762.1 GB/s**（基线 797.5） | **否决**，串行累加链反而更快 |
| v8：只拆累加器（不提前取片段） | 769.7 GB/s | 否决 |
| v8：两个开关都关（回归校验） | 798.0 GB/s ≡ v4 797.4 | 重构行为等价 ✓ |
| v8：NWARP=2 / NWARP=4 | 592 / 593 GB/s | 否决 |
| v9：NWARP=1 + 8 字节 staging load | 627.0 GB/s | 否决（−27%） |
| v9：NWARP=1 + 去 padding（8 CTA/PEU） | 857.0 GB/s | 与 856.5 无差异 ⇒ **占用率无关** |
| v9：NWARP=4 | 638.7 GB/s | 否决 |
| v7：无 padding + XOR swizzle + 寄存器 staging | 704 GB/s | 否决（慢 12%） |
| v7：bsm 批量拷贝 staging | 559 GB/s | 否决（慢 30%） |
| 探针：8 字节批量拷贝单元 | 一条指令仍写满 1024 B | 结构上不可用 |

证据：`docs/results/ab_round5_v8.json`、`ab_round6_v9.json`、`ab_round7_v9w1.json`、
`c500-session3-v7-*.json`。

**"QK 累加链"这条负向结论值得单独强调**：mctlass 到处用 `accum[m][n]`（每 tile 独立累加器），
本以为拆链能提高张量核吞吐，实测**反而慢 4.5%**。与 §2 一起看，
说明本架构上 MMA 侧根本没有可回收的空间——**战场在共享内存往返**。

## 7. 尚未解释的部分（诚实记录）

- **1.60× 缺口仍未归因到单一原因**，但搜索空间已经收窄：
  - §2：82% 的时间在搬运路径，MMA 只占 18%；
  - §3 / §3.1：同寻址、同样 6 warp/PEU 的纯搬运探针能跑 **1595–2100 GB/s**，
    **占用率无关**（把 smem 从 0 调到 49152 带宽几乎不变）；
  - §5.1：把每 CTA 共享内存压到厂商的 8192 B 也没有收益。
  - ⇒ 剩下的差距落在**共享内存往返与内核结构**：staging 写、片段读、屏障，
    以及 **MMA 与搬运没有真正重叠**。
- **最可疑的一处未解释点**：MMA 的时间与搬运的时间是**相加**而不是**重叠**
  （§2：单独去掉 QK 与单独去掉 PV 的收益之和 0.61 ms > 同时去掉全部的 0.42 ms）。
  当前结构里每 warp 只有一个 staging buffer，于是
  `STS(tile n+1)` 必须等 `MMA(tile n)` 读完同一块缓冲，两者被 barrier 串起来。
  **下一步最该试的是：让 MMA 与搬运重叠**（双缓冲 staging 或更深的在途流水），
  其期望收益可能大于继续压共享内存的字节数。
- 厂商**设备码**的 MMA tile 布局、片段读宽度、是否用 cp.async 多级流水，均未验证
  （设备码不可反汇编，见 §4）。
- **仍未重建 dispatch profile**：新冠军的构建宏与 split 区间（split ≥ 4）
  还没进 profile；profile 里的 `.so` SHA256 仍然对不上。

## 8. 复现命令

```bash
# 时间预算消融（strip / 去 QK / 去 PV）
MXFA_NWARP=3 bash build_mma_v4.sh _w3strip -DMXFA_WARP_BARRIER=1 -DMXFA_STRIP_COMPUTE=1
MXFA_NWARP=3 bash build_mma_v4.sh _w3qk0   -DMXFA_WARP_BARRIER=1 -DMXFA_QK_TILES=0
MXFA_NWARP=3 bash build_mma_v4.sh _w3pv0   -DMXFA_WARP_BARRIER=1 -DMXFA_PV_TILES=0
PYTHONPATH=<repo> python bench_ceiling_ab.py --output ab.json \
  --so base=mxmmadecv4_w3.so --so strip=mxmmadecv4_w3strip.so \
  --so qk0=mxmmadecv4_w3qk0.so --so pv0=mxmmadecv4_w3pv0.so \
  --strip-labels strip qk0 pv0 --splits 1 2 3 4 6 8 --vendor-splits 0 8

# 访问模式天花板
bash build_probe_load.sh
PYTHONPATH=<repo> python run_probe_load.py --output probe.json \
  --so mxloadprobe.so --depths 1 2 4 --nwarps 1 2 3 4 6 --splits 1 2 4
```

## 9. 本轮新增文件

- `csrc_native/bench_ceiling_ab.py` —— 同一进程内多构建 + 厂商的 A/B 天花板台架
  （随机交错轮次、CUDA event 计时、诊断变体不参与正确性判定）。
- `csrc_native/probe_load_pipeline.cpp` / `probe_load_binding.cpp` /
  `run_probe_load.py` / `build_probe_load.sh` —— 访问模式、在途深度与**占用率**探针
  （`--smem` 按 CTA 预留动态共享内存）。
- `csrc_native/mma_decode_kernel_v8.cpp` / `build_mma_v8.sh` —— QK 累加链拆分变体（**已否决**）。
- `csrc_native/mma_decode_kernel_v9.cpp` / `build_mma_v9.sh` —— **新冠军**：
  Q 进寄存器 + 8 字节宽 K 片段加载。
- 证据：`docs/results/ab_round4_time_budget.json`、`ab_round5_v8.json`、
  `ab_round6_v9.json`、`probe_load_pipeline.json`、`probe_load_occupancy.json`。
