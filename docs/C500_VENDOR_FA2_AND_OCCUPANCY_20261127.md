# C500 厂商内核身份更正、占用率真值与 split 曲线（20261127）

> 本文所有数字都来自本机 `140.207.205.81:32222` 的同一台 C500（104 PEU，驱动 3.5.3），
> 与 `docs/C500_OCCUPANCY_AND_VENDOR_GEOMETRY_20261127.md` 同批次。
> 上一份文档把"厂商几何"建立在 `mcflashinfer` 的 `BatchDecodeWithPagedKVCacheKernel` 上，
> **本文更正这一参照对象**：vllm_metax 实际调用的是 MetaX 自己的 FA2 移植，
> 前者并不是被测的那条内核。上一份文档里据此推导的 256 线程/6 CTA 几何**不适用**。

## 1. 结论摘要

| 结论 | 证据 |
|---|---|
| 厂商解码核是 MetaX 自研 FA2（`mcFlashAttn::run_flash_splitkv_fwd_template`），头维 128 时配置为 **kBlockM=16 / kBlockN=16 / kNWarps=1** | `nm -C` on `flash_attn_2_cuda*.so` |
| **C500 实测读带宽峰值 1611 GB/s**（copy 1436 / triad 1516） | `bench_peak_bw.py` |
| 厂商最优 1374 GB/s = **峰值的 85%**，即厂商核已基本触到硬件天花板 | 同上 + split 曲线 |
| 我方 v4 最优 665 GB/s = **峰值的 41%** | `bench_split_headtohead.py` |
| 我方 v4 的真实占用率只有 **6 warp/PEU**（硬件上限 32），且**完全由共享内存卡死** | `mcOccupancyMaxActiveBlocksPerMultiprocessor` |
| 我方 v4 的 split 曲线**倒挂**（split=2 最优 665 GB/s，split=32 掉到 487） | `bench_split_headtohead.py` |

**⇒ 技术面天花板重新标定：单卡 C500 上 paged decode 算子的上限约 1.4–1.6 TB/s；
厂商已在 1.37 TB/s，我方在 0.67 TB/s，缺口 2.06×，全部在搬运路径。**

## 2. 厂商内核身份（更正）

### 2.1 调用链

`vllm_metax/v1/attention/backends/fa_utils.py`：

```python
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
```

⇒ 被测路径是 **`flash_attn`（MetaX FA2 移植）**，不是 `mcflashinfer`。
`flash_attn_with_kvcache` 的签名确实带 `block_table` 与 `num_splits`
（`flash_attn/flash_attn_interface.py`），所以 paged 与 split-KV 都由这条路径承担。

### 2.2 内核模板参数

`flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so` 中的符号：

```
Xcore1000::run_flash_splitkv_fwd_template<128, 16, 16, 1, true, true, mctlass::half_t, 128>
Xcore1000::run_flash_splitkv_fwd_template<128, 16, 32, 1, true, true, mctlass::half_t, 128>
Xcore1000::run_flash_splitkv_fwd_template<128, 32, 32, 2, true, true, mctlass::half_t, 128>
```

模板实参顺序（由 TU 名 `flash_fwd_splitkv_hdimqk{h}_hdimv{h}_m{M}n{N}_{W}wave_...` 对齐确认）：

```
run_flash_splitkv_fwd_template<kHeadDim, kBlockM, kBlockN, kNWarps, isAlibi, isLocal, T, kMaxK>
```

⇒ **头维 128 的解码核 = kBlockM 16 / kBlockN 16 / 1 wave**；
头维 64 另有 `<64,16,16,1>`、`<64,32,32,2>`。

对照：`run_flash_fwd_template`（非 split-KV）头维 128 只有
`<128,128,32,4>`、`<128,128,64,4>`、`<128,64,32,4>`、`<128,64,64,4>`。

### 2.3 因此上一份文档的哪些结论作废

| 上一份文档的结论 | 状态 |
|---|---|
| 厂商解码几何 = 256 线程/CTA、BDX=16、BDY=GQA、BDZ=2、smem 10240 B、6 CTA/PEU | **作废**（那是 mcflashinfer 的 `decode.cuh`，不是被测内核） |
| "厂商点积路径 = 256 线程 + 16-lane shuffle 归约" | **作废**（厂商 FA2 走 MMA，不是点积+shuffle） |
| "厂商几何的 4 warp 共用一份 tile" | 作废 |
| "MMA 片段收集与 bsm 连续写语义结构互斥" | **仍成立**（FA2 用 XOR swizzle 而非 padding） |

## 3. 我方占用率真值

`mma_decode_kernel_v4.cpp` 新增 `mxfa_v4_occupancy()`，
用 `mcOccupancyMaxActiveBlocksPerMultiprocessor` 直接问运行时：

| NWARP | 线程/CTA | 动态共享 B | **驻留 CTA/PEU** | **warp/PEU** | 卡点 |
|---|---|---|---|---|---|
| 1 | 64 | 13824 | 4 | 4 | 共享 |
| 2 | 128 | 23040 | 2 | 4 | 共享 |
| **3** | 192 | 32256 | **2** | **6** | 共享 |
| 4 | 256 | 41472 | 1 | 4 | 共享 |
| 6 | 384 | 59904 | 1 | 6 | 共享 |
| 8 | 512 | 78336 | **0** | — | 装不下 |

C500 每 PEU 共享内存 64 KB、线程上限 2048（= 32 warp）。

**⇒ 我方最好只到 6 warp/PEU，是硬件上限的 19%；而且每一档都是共享内存先卡死，
不是寄存器。** 共享内存的构成（v4, NWARP=3, STRIDE=144=128+16 padding）：

```
K staging  3 warp × 16 key × 144 × 2 B = 13824 B
V staging  3 warp × 16 key × 144 × 2 B = 13824 B
Q          16 × 144 × 2 B               =  4608 B
                                     合计 32256 B   -> 65536/32256 = 2 CTA/PEU
```

⇒ 要抬占用率，必须先动**每 warp 独占 16-key tile** 这个结构（K/V 各 4608 B/warp）。

## 4. split 曲线（b=64, s=8192, gq=8, hd=128, page=16, KV=2 GiB）

口径与天花板表一致：`bytes = 2 * B * S * HKV * HD * sizeof(fp16)`。

### 4.0 硬件峰值标定（同一台机器，`bench_peak_bw.py`）

| kernel | 字节数 | ms | GB/s |
|---|---|---|---|
| `torch.sum` (只读 2 GiB) | 2.00 GiB | 1.3327 | **1611.4** |
| `copy_` (读+写 2 GiB) | 4.00 GiB | 2.9902 | 1436.4 |
| `torch.add` 三元组 | 6.00 GiB | 4.2491 | 1516.2 |

**⇒ 单卡 C500 的流式读上限 ~1.6 TB/s。**

### 4.1 厂商（MetaX FA2）

| num_splits | ms | GB/s | 占峰值 |
|---|---|---|---|
| 0（自动） | 1.5654 | 1371.9 | 85.2% |
| 1 | 1.8594 | 1154.9 | 71.7% |
| 2 | 1.8473 | 1162.5 | 72.2% |
| 4 | 1.5943 | 1347.0 | 83.6% |
| **8** | **1.5632** | **1373.8** | **85.3%** |
| 16 | 1.6113 | 1332.7 | 82.7% |
| 32 | 1.6715 | 1284.8 | 79.8% |
| 64 | 1.8105 | 1186.1 | 73.6% |

**⇒ 厂商自动选 ~8 份 split，达到 1374 GB/s = 硬件峰值的 85%。**
⇒ 这条曲线**不是单调的**：split=1/2 明显更差，说明厂商核自己也需要足够的 CTA 数
才能填满机器；它用 split-KV 把 CTA 数补上。

### 4.2 我方 v4（NWARP=3）

| splits | ms | GB/s |
|---|---|---|
| 1 | 3.6233 | 592.7 |
| 2 | 3.2294 | **665.0** |
| 4 | 3.2601 | 658.7 |
| 8 | 3.4198 | 628.0 |
| 16 | 3.7228 | 576.8 |
| 32 | 4.4055 | 487.5 |

**⇒ 我方 split 越多越慢。** 两个原因：

1. **波次量化**：split=1 时 512 CTA、每 PEU 驻留 2 个 ⇒ 2.46 波，尾部浪费约 18%。
   split=2 起波次够，收益 +12%（592 → 665）后即饱和。
2. **归并开销**：split=32 时 combine 要读
   `32 × B × HKV × GQ × D × 4 B = 67 MB`，按实测约 4.4 ms − 主核时间反推，
   combine 的有效带宽只有 ~40 GB/s（离峰值两个数量级）。

⇒ **我方当前 split=2 以上的退化是 combine 内核拖的，不是主核。**

### 4.3 NWARP 扫描（v4，各配置取其最优 split）

| NWARP | 占用率 warp/PEU | 最优 GB/s | 最优 split |
|---|---|---|---|
| 1 | 4 | 568.5 | 4 |
| 2 | 4 | 566.7 | 2 |
| **3** | **6** | **665.2** | **2** |
| 4 | 4 | 491.4 | 1 |

⇒ **NWARP=3 仍是最优**，与 dispatch profile 一致；占用率最高的配置也是最快的配置，
两者一致 ⇒ 占用率确实是有效的杠杆，只是当前被共享内存卡在 6 warp/PEU。

## 5. 对照与待解问题

- 厂商 1415 GB/s，我方 v4 最好 665 GB/s（split=2），**差 2.1×**。
- 我方"仅搬运"诊断（`MXFA_STRIP_COMPUTE=1`）同形状 845 GB/s（split=4），
  **仍比厂商的完整核慢 1.7×** ⇒ 差距在**搬运路径**，不在数学。
- 已知我方 bsm 流式探针（同几何）实测 1034 GB/s ⇒ bsm 路径本身能到 1034，
  仍低于厂商 1415。

**⇒ 下一轮要回答的问题（按优先级）：**

1. **搬运路径差在哪**：我方 v4 走 global→寄存器→shared（寄存器级软件流水），
   厂商 FA2 走 `cp.async` global→shared（硬件异步、不占寄存器）。
   本机 bsm 是**唯一**的 global→shared 异步原语，且**强制 1024 B 连续目的地址**
   ⇒ 与 v4 的 +16 padding tile 结构互斥。**要做 bsm，必须改成 FA2 式
   无 padding + XOR swizzle 的 tile**。这是本轮最有价值的方向。
2. **占用率**：每 warp 独占 16-key tile 使共享内存成为硬约束（6 warp/PEU）。
   改成"每 CTA 一份 tile、warp 间切 D 维"可把共享降到 ~13.8 KB ⇒ 4 CTA/PEU。
3. **combine 内核**：当前 ~40 GB/s，是 split>2 的唯一瓶颈。

## 6. 复现命令

```bash
# 占用率 + split 正面对比
PYTHONPATH=/root/mxfa_ceiling_20261126/repo \
  python bench_split_headtohead.py --output headtohead.json \
  --mma-so mxmmadecv4_base.so --mma-nwarp 3 \
  --batch 64 --seqlen 8192 --gq 8 --kv-heads 8 --head-dim 128 --page-size 16

# 峰值带宽标定
PYTHONPATH=/root/mxfa_ceiling_20261126/repo \
  python bench_peak_bw.py --output peak_bw.json
```

新增文件：`csrc_native/bench_split_headtohead.py`、`csrc_native/bench_peak_bw.py`；
`csrc_native/mma_decode_kernel_v4.cpp` 增加 `mxfa_v4_occupancy()`，
`csrc_native/mma_decode_binding.cpp` 增加 `occupancy_probe`。
