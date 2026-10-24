# MXFlashAttn

> 面向 **MetaX C500 / MXMACA** 的 FlashAttention 兼容层与可观测
> paged-decode 优化工程。

中文说明 · [English](README.en.md)

[![CI](https://github.com/leo1852098393-blip/MXFlashAttn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/leo1852098393-blip/MXFlashAttn/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/mxflashattn.svg)](https://pypi.org/project/mxflashattn/)

国产 AI GPU 上的 attention 优化不只是一段 kernel：它还要适配 paged KV cache、
进入真实推理引擎 worker、识别输入边界、留下实际派发证据，并在不支持的场景中安全
回退。MXFlashAttn 围绕这条完整链路建设，提供 FlashAttention 风格前向 API、
自研 M1 Split-KV decode 内核、精确 shape 标定的 MMA Split-KV 路径，以及
vLLM 0.17 / 0.28 适配。

围绕 MetaX C500 / MXMACA 推理生态，MXFlashAttn 已把自研 Attention 优化从
独立算子推进到真实 vLLM 执行链路：内核进入 worker、请求按 shape 路由、
不支持场景回退到 vendor、每次候选派发留下证据。由此形成一套**可运行、
可测量、可审计、可持续演进**的 C500 Decode 加速方案。

## 核心贡献

| 能力 | 项目实现 |
| --- | --- |
| 自研 paged decode | M1 Split-KV kernel，直接读取 vLLM paged KV cache，覆盖 FP16 / BF16、head dimension 64 / 128、GQA 2 / 4 / 8 |
| 真实引擎接线 | 通过 vLLM general plugin 进入 EngineCore worker；已在 vLLM 0.17.0 与 0.28.0 的 C500 环境记录真实 dispatch |
| 可观测运行时 | 每次候选派发记录 backend、operation、fallback、split 等字段，避免“注册成功但内核没有运行”的误判 |
| 守卫与回退 | dtype、shape、layout、profile 或原生调用不满足条件时回到 MetaX vendor 路径，不让实验内核静默处理未知输入 |
| 精确 profile | MMA 路径只接受相同 batch、KV 长度、GQA、head dimension、KV heads、page size 和二进制变体的标定点 |
| 可复现实验 | 基准脚本、图表数据、测量方法和边界报告随仓库公开，性能结论均绑定设备、软件栈、模型与基线 |

项目把“内核可以运行”推进到了“真实 worker 确实命中、每项性能都能归因、
不支持输入有明确去向”。这是 MXFlashAttn 当前最重要的工程价值。

## 实测结果

下面的数据均来自 MetaX C500 64 GiB。不同 MACA、PyTorch 和 vLLM 软件栈分别
报告，不做跨版本混算。

### 真实 vLLM 0.17 长 decode

![vLLM 0.17 C500 end-to-end throughput comparison](docs/results/readme-vllm017-e2e-2026-10-23.png)

测试环境为 MACA 3.5.3.20、PyTorch `2.8.0+metax3.5.3.9`、vLLM 0.17.0；
Qwen3-4B / 8B 每组生成 1024 token，关闭 prefix caching。四组 workload 均有
`m1_split_decode` 记录：

- M1 吞吐为项目自有 v7 路径的 **2.67–3.54 倍**；
- M1 达到 MetaX vendor 吞吐的 **79.2%–86.5%**，仍低 **13.5%–20.8%**；
- v7 是项目历史自研基线，不是 MetaX vendor。图中三条路径同时列出，避免把
  “超过旧内核”写成“超过官方内核”。

这组结果说明，Split-KV 把原本明显受限的项目自研 decode 路径推进到了接近
vendor 的区间，同时也量化了继续优化内核的真实空间。

数据与方法：[vLLM 0.17 复测报告](docs/V1_5_017_RECHECK.md) ·
[图表原始数据](docs/results/readme-data-2026-10-24.json)

### C500 MMA 精确 shape

![C500 MMA operator latency for one exact shape](docs/results/readme-mma-operator-2026-10-24.png)

在 Qwen3-4B 的实际配置上，FP16、batch=1、KV=128、GQA=4、
head_dim=128、split=4，100 轮算子计时中：

- MetaX vendor 中位延迟：`46.592 us`；
- MXFlashAttn MMA Split-KV 中位延迟：`43.520 us`；
- 该精确 shape 下 MMA 中位延迟低约 **6.6%**。

同一 profile 已在真实 vLLM 请求中命中 36 次 `mma_split_decode`。这证明了
精确 shape 从标定到 worker 派发的完整链路；它是算子级结果，不等同于整个请求
获得 6.6% 的端到端提升。

数据与方法：[MMA Split-KV 技术记录](docs/V1_5_MMA_KV_SPLIT.md) ·
[收尾复核](docs/V1_5_CLOSEOUT_20261024.md)

## 运行路径

![MXFlashAttn vLLM C500 dispatch and fallback path](docs/results/readme-runtime-routing.png)

MXFlashAttn 采用带守卫的按需路由，在适合的 shape 选择自研路径，其余请求
保留 MetaX vendor：

1. vLLM worker 将 attention 请求交给 MXFlashAttn adapter。
2. Adapter 检查 phase、dtype、layout、shape 和 profile。
3. 精确 profile 命中时可选择 MMA；满足 M1 合约且显式启用时可选择 M1。
4. Prefill、未标定 shape、不支持输入或原生执行失败时回到 MetaX vendor。
5. 候选路径写入 dispatch 记录，性能数据只有在目标内核确实派发后才归因于它。

这种设计让项目既能继续迭代自研内核，也能保持上层 vLLM 工作流可用。

## 支持范围

| 项目 | 当前能力 |
| --- | --- |
| Python API | `flash_attn_func`、`flash_attn_varlen_func`、`flash_attn_with_kvcache` |
| M1 decode dtype | FP16 / BF16 |
| M1 shape | head dimension 64 / 128；GQA 2 / 4 / 8 |
| vLLM | 0.17.0 与 0.28.0 均完成 C500 worker 接线和 dispatch 验证 |
| MMA decode | FP16 单 token decode；只对精确标定 shape 启用 |
| Prefill | 生产路径使用 MetaX vendor；仓库中的 chunked prefill 是正确性研究原型 |
| Backward | 可显式调用 MetaX backward provider；不是项目自研反向 kernel |
| 不支持 shape | 不进入自研 kernel，回到 MetaX vendor 或明确报错 |

更完整的 dtype、shape、软件栈和 fallback 说明见
[支持矩阵](docs/support-matrix.md)与 [API 文档](docs/API.md)。

## 性能边界

### vLLM 0.28 形状矩阵

![vLLM 0.28 C500 throughput delta versus MetaX vendor](docs/results/readme-vllm028-delta-2026-10-23.png)

这组结果来自另一套独立软件栈：MACA 3.8.2.6、PyTorch 2.10.0、
vLLM 0.28.0、Qwen3-8B。它揭示了当前 M1 的适用边界：

- 短 KV 结果波动较大，差异与重复测量方差处于同一量级；
- 中 KV、大 batch 样本低于 vendor 约 15%–19%；
- 长 KV、batch >= 16 的样本低于 vendor 约 28%–46%；
- batch=4 长 KV 的 `+22.7%` 是单个观测点，不作为通用 crossover。

进一步的 NP 扫描把 batch=16、序列容量 1024 的一个 workload 收敛到
vendor 的 `-2.2%`，但 batch=128 下所有已测 NP 仍落后 17.6%–24.2%。
这说明 shape 标定可以减少调度损失，但大 batch 扩展性仍需要内核级访存、
softmax / reduction 和 split / combine 优化。

完整矩阵与测量伪影修复记录见
[vLLM 0.28 测量报告](docs/V1_5_028_MATRIX.md)。

## 快速开始

### Python API

```bash
python -m pip install mxflashattn
```

```python
import os
import torch

from mxflashattn import flash_attn_func, get_last_dispatch_info

# 无原生 provider 时，reference 路径必须显式开启。
os.environ["MXFLASHATTN_ALLOW_FALLBACK"] = "1"

q = torch.randn(1, 32, 8, 64, dtype=torch.float16)
k = torch.randn(1, 128, 2, 64, dtype=q.dtype)
v = torch.randn_like(k)

out = flash_attn_func(q, k, v, causal=True)
print(out.shape)
print(get_last_dispatch_info())
```

Reference fallback 用于接口调试和正确性对照，不是 C500 性能路径。

### C500 / vLLM

原生扩展需要在与目标 MetaX PyTorch / MACA 匹配的 C500 环境中编译：

```bash
git clone https://github.com/leo1852098393-blip/MXFlashAttn.git
cd MXFlashAttn
python -m pip install --no-build-isolation -e .

export MACA_PATH=/opt/maca
bash csrc_native/build_m1.sh

export MXFA_M1_DECODE=1
export MXFLASHATTN_DISPATCH_SAMPLE=1
python integrations/vllm/smoke_generate.py \
  --model /path/to/Qwen3-4B \
  --suite --prompt-count 4 --max-tokens 16 \
  --candidate --output artifacts/m1-smoke.json
```

验收时同时检查结果 JSON 和同目录的 `dispatch.jsonl`。只有出现成功的
`m1_split_decode` / `mma_split_decode` 事件，相关吞吐或延迟才能归因于
MXFlashAttn 自研路径。

MMA 路径的构建、profile 和精确匹配方式见 [API 文档](docs/API.md)。

## 项目结构

```text
mxflashattn/       Python API、参数校验、reference、dispatch 与 profile
csrc_native/       M1、v7、MMA device kernel 及构建、正确性和基准工具
csrc/mxmac/        ATen bring-up / 正确性对照路径，不是融合优化 kernel
integrations/vllm/ vLLM backend、worker 注册、layout adapter 与 dispatch 记录
benchmarks/        固定 workload 的基准与报告工具
scripts/           profile、结果汇总、发布审计和 README 图表生成
tests/             CPU/reference 回归与按环境启用的 C500 测试
docs/results/      脱敏结果、图表及图表数据
docs/              支持边界、实验方法和技术记录
```

## 可复现与审计

- README 图表由
  [`scripts/plot_readme_results.py`](scripts/plot_readme_results.py)
  从
  [`docs/results/readme-data-2026-10-24.json`](docs/results/readme-data-2026-10-24.json)
  生成。
- 每组公开数字都链接到记录设备、软件栈、模型、workload、基线和限制的报告。
- vLLM 0.17 与 0.28 使用不同软件栈，结果单独解释。
- 原始模型权重、租用实例日志和凭据不进入公开仓库；公开摘要保留复现配置与
  可审计结论。

## 发展路线

### 1. M1 内核与调度联合优化

- 建立 `(batch, KV length, GQA, head_dim)` 的可复现 profile，替换未标定启发式；
- 优化 KV staging、softmax / reduction 和 split / combine 开销；
- 以“相同输入、独立进程、dispatch 命中、重复测量、vendor 对照”为合入门槛。

### 2. 扩展 MMA 的有效覆盖

- 补充 BF16、长 KV、更多真实模型 shape 和误差压力测试；
- 解决 CUDA Graph 下 scratch 生命周期与 capture 约束；
- 只有在真实请求中取得稳定端到端收益后，才扩大自动 dispatch 范围。

### 3. Prefill 与服务指标

- 研究 C500 专用融合 Prefill kernel，不把 Python reference 原型当作生产实现；
- 建立可归因的 TTFT P50 / P95 / P99、吞吐与显存联合测量；
- 将 Prefill、Decode 和调度开销分开报告。

### 4. 生态扩展

- 持续验证新的 vLLM / MACA 组合；
- 在同一证据门槛下评估 FP8 KV cache、多卡和 SGLang；
- 将可复用的 profile、测试协议和 dispatch 证据格式沉淀为 C500 attention
  优化基础设施。

研究依据与实验映射见
[研究笔记](docs/V1_5_RESEARCH_20261024.md)。

## 参与贡献

Issue 与 Pull Request 请附带最小复现、设备与软件栈版本、输入 shape，以及
dispatch 记录。开发与测试约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

本项目采用 [Apache License 2.0](LICENSE)。MXMACA runtime、MetaX vendor
wheel、vLLM、模型权重和数据集分别遵循各自许可证。
