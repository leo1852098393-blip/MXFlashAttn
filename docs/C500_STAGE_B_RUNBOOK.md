# C500 Stage B Runbook

这份文档只描述下次租到 C500 后如何做一次可复核的最小实验。它不把本地
测试结果当成 C500 结果，也不把 E2E token/s 当成 kernel latency。

## 1. 先确认环境

在实例内确认模型路径、PyTorch/MACA、vLLM 版本和显存可用量。先做 PyPI
导入烟测，再确认工作区源码优先：

```bash
python scripts/c500_preflight.py
python -c "import mxflashattn; print(mxflashattn.__version__)"
export PYTHONPATH=/workspace/mxflashattn_stageb
```

`c500_preflight.py` 返回非零时不要启动任何 benchmark。尤其要注意：
`mx-smi` 能看到 C500 不等于当前 Python 进程能使用 C500；必须同时看到
`torch.cuda.is_available() == True` 且 `torch.cuda.device_count() >= 1`。
脚本还会直接调用 `libmcruntime.so` 的 `mcGetDeviceCount`；如果出现
`error_code=100` / `no MACA-capable device is detected`，应重启或更换实例，
不要修改 MXFlashAttn 代码来规避。

不要在同一 Python 进程里切换 vendor、v7、M1 环境变量。每个 path 都要
由新的进程启动。

## 2. 先做最小四进程 smoke sweep

```bash
python scripts/run_c500_m1_profile_sweep.py \
  --model /mnt/moark-models/Qwen3-4B \
  --batches 1 \
  --seqlen 128 \
  --np 1 16 \
  --max-tokens 32 \
  --repeats 3 \
  --timeout 900 \
  --output-dir artifacts/c500_stageb_smoke_01
```

脚本会为每个 workload 运行 vendor、v7 和 M1 参数，并在每条 case 完成后
保存 manifest。任一 case 失败或超时会停止后续队列。超时会终止直接子进程；
vLLM 子孙进程是否退出仍须在实例检查，脚本不会关闭租赁实例或停止计费。
最小四进程验证通过后，再分批扩展 batch 和上下文长度。
脚本不会设置 `MXFA_M1_CHUNK_LEN`，因为 decode 期间 KV cache 会增长；显式
chunk 必须覆盖整个容量，否则配置会被拒绝。

正式扫测前可只生成计划，不启动模型：

```bash
python scripts/run_c500_m1_profile_sweep.py \
  --model /mnt/moark-models/Qwen3-4B --output-dir artifacts/c500_dry \
  --dry-run
```

## 3. 汇总和判定

```bash
python scripts/summarize_c500_m1_profile.py \
  artifacts/c500_stageb_smoke_01 \
  --minimum-gain-pct 5 \
  --output artifacts/c500_stageb_smoke_01/summary.json
```

只有同时满足以下条件才算“候选点”：vendor、v7、M1 都有成功 dispatch
证据；prompt 配置一致；重复输出 token 一致；吞吐和 wall time、生成 token
数自洽；M1 相对两个参考都达到收益门槛。

汇总器输出的 `profile.calibrated` 永远是 `false`。因为当前输入是包含
prefill、decode 和调度的 E2E 测量，不能直接推导固定 KV shape 的 kernel
profile。要打开默认 dispatcher，还需要独立的 kernel latency、数值一致性
和跨 shape 回归证据。

## 4. 证据文件

每个 JSON 保存 prompt token 长度/hash、完整输出 token ids、重复编号、wall
time、token/s、dispatch 总计和成功 dispatch 总计；同目录的 `.dispatch.jsonl`
保存逐次 dispatch 记录，`.log` 保存进程输出。不要覆盖已有 evidence 目录。
