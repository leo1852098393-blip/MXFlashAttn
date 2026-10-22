# C500 vLLM 0.17 复核记录

日期：2026-10-23

## 环境

- 设备：单张 MetaX C500，64 GiB。
- MACA：`3.5.3.20`。
- PyTorch：`2.8.0+metax3.5.3.9`。
- vLLM：`0.17.0`。
- 模型：`/mnt/moark-models/Qwen3-0.6B`。
- Conda：`/opt/conda` base。

本轮使用独立部署目录 `/root/MXFlashAttn_v1.5.0-dev`。没有更改模型文件或
Conda 依赖。

## M1 packed/strided correctness

在 C500 上重新编译 M1 native extension，并对照 packed、非连续 KV view 与
contiguous KV 输入：

| dtype | 最大绝对误差（M1 vs vendor） | strided 与 contiguous M1 输出差异 | 结果 |
|---|---:|---:|---|
| FP16 | `2.44e-4` | `0` | PASS |
| BF16 | `1.95e-3` | `0` | PASS |

另有低 batch packed-KV 探针覆盖 FP16/BF16、NP `{1, 4, 16, 64}`，均完成且输出
有限。原始证据：

- `artifacts/c500_vllm017_20261023/m1_strided_correctness.json`
- `artifacts/c500_vllm017_20261023/m1_strided_correctness.log`
- `artifacts/c500_vllm017_20261023/probe_b1_strided.log`

## vLLM 0.17 生成复测

实例环境可被 PyTorch 访问，`torch.cuda.is_available()` 为 true，设备名为
MetaX C500。vLLM 能初始化引擎并加载 Qwen3-0.6B 权重。但以下请求路径都没有
完成首 token：

- vendor baseline，单条 prompt，150 秒上限；
- vendor 路径，批量 prompt 列表，约 80 秒后人工中止；
- 补齐 `.bashrc` 中记录的 MACA、OMPI、UCX、MXDriver 库路径后，vendor 路径
  批量请求达到 60 秒上限，仍停在 `Processed prompts: 0/8`。

最后一次完整环境运行在退出前记下 56 次 `vendor_direct` 和 56 次
`vendor_prefill_or_blocked` attention dispatch。由于请求未完成，这些只说明执行
进入了 attention 调用，不证明生成成功。candidate 日志另有 1 次
`m1_split_decode`；其请求同样没有完成，不能视为 M1 真实生成验证。

日志同时报告 vLLM 的 FA2 探测因找不到 `libcudart.so.12` 而不可用。模型权重
仍成功加载；当前证据不能确定该警告是否导致请求卡住，因此不据此归因。

原始记录：

- `artifacts/c500_vllm017_20261023/vllm017_vendor_baseline.log`
- `artifacts/c500_vllm017_20261023/vllm017_m1_candidate.log`
- `artifacts/c500_vllm017_20261023/vllm017_m1_candidate.dispatch.jsonl`
- `artifacts/c500_vllm017_20261023/vllm017_candidate_nom1.log`
- `artifacts/c500_vllm017_20261023/vllm017_candidate_nom1.dispatch.jsonl`
- `artifacts/c500_vllm017_20261023/vllm017_batch_list_fullenv.log`
- `artifacts/c500_vllm017_20261023/vllm017_batch_list_fullenv.dispatch.jsonl`

所有测试进程均已退出，检查时没有遗留 vLLM 任务，C500 显存占用回到约
`846 MiB / 64 GiB`。

## 结论

本轮确认 M1 对这类 packed/strided KV 输入的独立算子正确性，但没有完成
vLLM 0.17 的真实生成验证，也没有产生可用的 E2E 吞吐或文本质量数据。后续若要
重开付费验证，应先单独定位该容器的 vendor-only 请求停滞问题，再运行
MXFlashAttn candidate；当前记录不支持任何 vLLM 性能结论。
