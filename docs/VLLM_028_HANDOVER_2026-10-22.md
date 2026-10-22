# vLLM 0.28.0 兼容工作交接

日期：2026-10-22
分支：`dev/v1.5.0`
工作目录：`03_versions/MXFlashAttn_v1.5.0-dev`

## 当前结论

当前 C500 实例为 MACA 3.8.2.6、PyTorch 2.10、vLLM/vllm-metax 0.28.0。
stride-aware native API 已通过 C500 FP16/BF16 correctness，并在真实 vLLM
0.28 Qwen3-0.6B 的 16-token 生成中执行。Vendor-only 与 M1 候选生成文本
逐字一致；候选 dispatch 有 420 次 `m1_split_decode`（`np=64`）及 448 次
官方 vendor split 调用。

因此，**vLLM 0.28.0 在当前 C500 软件栈、该模型和该 decode 路径上的 M1
兼容 smoke 已通过**。这不等于全面生产支持，不证明性能提升，也不覆盖
更多模型、长上下文或 CUDA Graph。M1 保持 opt-in，vendor 仍为默认。

详细 C500 数据见 [C500_20261022_STAGE_B_REPORT.md](C500_20261022_STAGE_B_REPORT.md)，最终候选日志为：

- `artifacts/c500_20261022/vllm028_mxflashattn_candidate_v4.json`
- `artifacts/c500_20261022/vllm028_mxflashattn_candidate_v4.dispatch.jsonl`
- `artifacts/c500_20261022/vllm028_mxflashattn_candidate_v4.plugin.log`
- `artifacts/c500_20261022/vllm028_mxflashattn_candidate_v4.log`

以上 v4 路径是 stride 支持完成前的历史候选记录；下面“中断时的工作区”
与“接手建议”同样是当时快照，已经由后续续测结果取代。请以文末续测进展和
当前结论为准。

## 中断时的工作区

分支最近提交：

- `e3c22fd fix: disable unsafe C500 register decode path`
- `903ff0a fix: adapt MetaX packed KV cache and record C500 validation`

中断时 `git status --short`：

```text
 M csrc_native/m1_kernel.cpp
?? csrc_native/bench_c500_softmax_modes.py
```

这些本地改动尚未验证，必须保留并先审阅，不要 reset、checkout 或覆盖。

`m1_kernel.cpp` 目前只给 `paged_decode_v3` 增加 K/V stride 参数，并将 `issue_kv` 的全局地址改为按 stride 计算。以下链路仍未接通：

- `launch_split`、dispatch 和 C ABI 的 stride 参数
- binding 中接受非连续 K/V 的新 API
- Python vLLM plugin/adapter 对 strided split API 的调用
- packed KV view 与 contiguous 拷贝结果的数值对比测试
- C500 编译和设备验证

当前 binding 和 plugin 仍拒绝非连续 K/V，因此这段未完成的 kernel 改动尚未使 vLLM 0.28 使用 M1。

`bench_c500_softmax_modes.py` 是新增消融脚本，对应远端结果 `artifacts/c500_20261022/softmax_modes_um012.json`。结果显示 UM1 在 `q_scale=128` 压力样例出现 NaN；UM0/UM2 保持 finite。UM1 只能作为实验选项，不能设为默认。

## 接手建议

1. 先审阅 `git diff -- csrc_native/m1_kernel.cpp`，确认 stride 计算与 kernel 模板/调用约定一致；不要直接上传或编译未经本地检查的版本。
2. 完整接通 split launch、C ABI、PyTorch binding 和 plugin。保留现有 contiguous API；只为 vLLM 0.28 的 non-contiguous packed KV split 路径新增 strided API，direct kernel 继续要求 contiguous。
3. 添加 native correctness 测试：由 packed `[blocks, kv_heads, page_size, 2*head_dim]` 构造 K/V 非连续 view，与 `contiguous()` 结果比较；覆盖 FP16/BF16、随机 block table、ragged seq_lens 和 GQA。
4. 保持 0.17.0 历史支持，不要把旧验证记录改写成 0.28 结果。版本配置、依赖 extras 与文档需明确支持版本及各自验证状态。
5. 本地测试通过后再在 C500 编译。先跑 native packed-view 对照，再做一次限时 vLLM 0.28 fresh-process 生成；只有 dispatch 明确出现 `m1_split_decode` 且 correctness 通过，才能称 M1 路径接通。
6. 记录新的独立 evidence 文件，不覆盖已有 v2/v3/v4 或旧版本证据；跑完后及时停止付费实例。

实例 Conda 启动方式和运行栈见 Stage B 报告。凭据没有写入本文件。

## 2026-10-22 stride 与 vLLM 0.28 续测进展

续费后继续验证，stride-aware 路径现已贯通 `paged_decode_v3`、split launcher、
C ABI、PyTorch binding、decoder adapter 和官方 KV-cache wrapper。连续缓存仍使用旧
API，packed 非连续缓存走新增 `paged_decode_split_strided`。

- C500 `mxcc` kernel 编译通过。
- binding 首次编译因脚本硬编码 Python 3.10 头文件路径失败；构建脚本现从激活的
  Conda/PyTorch 环境读取 include 和 library 目录，Python 3.12 环境下已完整编译成功。
- 新增 FP16/BF16 packed-view 对照，两种 dtype 输出 finite；strided 与 contiguous
  M1 输出最大差异均为 0，和 vendor 最大绝对误差分别为 0.0002441、0.0019531。
- 证据在 C500：`artifacts/c500_20261022/m1_strided_correctness.json`。
- 本地全量测试：132 passed、10 skipped；其中 vLLM/C500 相关 skip 由本机无对应运行时导致。

随后已完成真实 vLLM 0.28 多步验证：

- 同一提示词、greedy sampling、16-token 限制，vendor 与 M1 两侧均生成
  16 token，文本逐字一致。
- M1 候选 worker dispatch：420 次 `m1_split_decode`，均为 `np=64`；
  448 次 `vendor_direct` 官方 split 调用。
- 无 `M1_FIRE` 后异常或 native fallback 记录；生成 JSON 状态为
  `candidate_dispatch_verified`。
- 远端证据：`vllm028_m1_ab_baseline.json`、
  `vllm028_m1_ab_candidate.json`、`vllm028_m1_ab_candidate.dispatch.jsonl`、
  `vllm028_m1_ab_candidate.plugin.log`。初次单 token smoke 的独立文件以
  `vllm028_m1_stride_v1` 为前缀。

本地 `smoke_generate.py` 的 dispatch 判定现已包含 `m1_split_decode`，
backend 报告名也从历史专用的 `MXFLASHATTN_V017` 调整为版本中性的
`MXFLASHATTN`。旧 vLLM 0.17 证据仍保持独立，不与本轮 MACA 3.8 结果混并。

### 剩余验证

1. 已完成本地全量测试：132 passed、10 skipped；skip 原因是本机无 vLLM/C500
   运行时。新增 M1 dispatch 判定有独立单测覆盖。
2. 扩大 packed KV 随机页表、ragged lengths、GQA 与长 token correctness。
3. 若继续使用实例，再做严格交错次序、多请求的 streaming A/B；当前 16-token
   A/B 只用于正确性，不作为 TTFT/吞吐结论。
4. 更新用户支持矩阵和 PyPI 文案前，应区分 vLLM 0.17 历史验证与 0.28
   当前 smoke 级验证；勿宣称全面生产支持。
