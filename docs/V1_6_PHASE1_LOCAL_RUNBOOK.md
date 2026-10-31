# v1.6.0 阶段一：本地实验准备与 C500 执行手册

状态：开发中，仅用于本地准备；不代表 v1.6.0 已发布。
基线：v1.5.0。
本阶段不改版本号、不创建 tag、不合并 `main`、不推送远端、不上传 PyPI。

## 1. 阶段目标

阶段一要解决的是实验过程的可复核性和可恢复性，不在没有 C500 的情况下
虚构性能结论：

1. 先冻结 batch、KV 长度、GQA、KV heads、head dimension、page size、split、
   warmup、测量轮数、随机种子、候选 `.so` 和验收阈值。
2. 粗扫、连续 KV 密扫、边界复测分成独立 manifest；不同 manifest 的结果不
   合并成同一分母。
3. 每个逻辑 shape 独立运行。每完成一个 shape 立即写入 aggregate JSON，实例
   中断后只重做当前未完成 shape。
4. profile 生成前，先独立审计结果的完整性、shape 身份、样本数量、数值误差
   和性能门槛。
5. 未实测的 KV 长度不进入 profile；不对相邻 KV 长度做插值或外推。

这里的“逻辑 shape”是 `(batch, KV length, GQA)`；每个逻辑 shape 下还有多个
`split` 配置。报告必须同时写出逻辑 shape 数和 split 配置数。

## 2. 本地生成冻结 manifest

先在仓库根目录执行：

```bash
python scripts/prepare_mma_v16_manifest.py \
  --config benchmarks/configs/v16_mma_phase1.json \
  --stage coarse \
  --output artifacts/v16_phase1/coarse_manifest.json
```

本地配置中的粗扫计划是 35 个逻辑 shape、140 个 split 配置。它只生成 JSON，
不会导入 PyTorch，也不会访问 GPU。

本地计划初始会把候选 `.so` 的 SHA-256 标为 `unknown`，因此只能 dry run。
在 C500 上完成构建后，先取 hash，再用同一配置重新生成一个绑定后的 manifest：

```bash
sha256sum csrc_native/mxmmadec_w4sbwbnh.so
python scripts/prepare_mma_v16_manifest.py \
  --config benchmarks/configs/v16_mma_phase1.json \
  --stage coarse \
  --candidate-sha256 <上一步输出的64位小写SHA256> \
  --output artifacts/v16_phase1/coarse_manifest_bound.json
```

只有 `candidate.sha256` 是 64 位小写 SHA-256 的 manifest 才能启动真实
sweep；这一步不能省略。

密扫和 500 轮复测分别生成自己的 manifest：

```bash
python scripts/prepare_mma_v16_manifest.py \
  --config benchmarks/configs/v16_mma_phase1.json \
  --stage dense \
  --output artifacts/v16_phase1/dense_manifest.json

python scripts/prepare_mma_v16_manifest.py \
  --config benchmarks/configs/v16_mma_phase1.json \
  --stage recheck \
  --output artifacts/v16_phase1/recheck_manifest.json
```

当前本地密扫模板是 `batch=1, KV=128..512`、步长 16。实际启动前，应先根据
粗扫结果冻结需要密扫的 batch/区间；必要时先修改配置并重新生成 manifest。
不要把“粗扫计划”和“密扫结果”混写。重新生成后 manifest SHA-256 会变化，
旧结果不能挂到新 manifest 上。

检查 manifest：

```bash
python -c "import json; p=json.load(open('artifacts/v16_phase1/coarse_manifest.json')); print(p['manifest_sha256'], p['expected'])"
```

## 3. C500 开工前检查

以下命令必须在同一个已确认的 C500 实例中执行：

```bash
python scripts/c500_preflight.py
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))"

bash csrc_native/build_mma_v16_candidate.sh
sha256sum csrc_native/mxmmadec_w4sbwbnh.so
```

`c500_preflight.py` 非零时不要开始 sweep。`mx-smi` 能看到设备，不等于当前
Python 进程能使用设备；PyTorch 可见性和设备名称都必须核对。

构建后必须把实际 `.so` 文件名和 SHA-256 记录下来。候选 `.so` 不进入 Git，
但它的身份必须随 sweep 的 `source.mma_so_sha256` 和最终 profile 保存。

## 4. 可恢复运行

先做一次 dry run，确认命令矩阵，不启动模型：

```bash
python scripts/run_mma_v16_sweep.py \
  --manifest artifacts/v16_phase1/coarse_manifest_bound.json \
  --output artifacts/v16_phase1/coarse_dry_run.json \
  --work-dir artifacts/v16_phase1/coarse_cases \
  --dry-run
```

dry run 会把待执行命令写入 `coarse_dry_run.json`，但不会启动 benchmark。
它只用于核对命令矩阵；真实 sweep 必须使用另一个输出文件：

```bash
python scripts/run_mma_v16_sweep.py \
  --manifest artifacts/v16_phase1/coarse_manifest_bound.json \
  --output artifacts/v16_phase1/coarse_sweep.json \
  --work-dir artifacts/v16_phase1/coarse_cases \
  --timeout 1800
```

首次运行不要加 `--resume`。如果输出文件已存在，脚本会拒绝覆盖；不要把
dry-run 的 JSON 当作真实 sweep 的输出文件。

每个子任务只覆盖一个 `(batch, KV length, GQA)`，并在子 JSON 和 `.log` 中留
下结果。实例中断、SSH 断开或进程被杀后，使用同一 manifest 和 output：

```bash
python scripts/run_mma_v16_sweep.py \
  --manifest artifacts/v16_phase1/coarse_manifest.json \
  --output artifacts/v16_phase1/coarse_sweep.json \
  --work-dir artifacts/v16_phase1/coarse_cases \
  --resume \
  --timeout 1800
```

不要删除 aggregate JSON 或已经完成的子 JSON；它们就是续跑依据。若候选
`.so`、源码 commit、settings 或 manifest 发生变化，必须新建输出目录，不能
在旧结果上续跑。

## 5. 结果审计与 profile

完整 sweep 结束后先审计：

```bash
python scripts/audit_mma_v16_sweep.py \
  --manifest artifacts/v16_phase1/coarse_manifest_bound.json \
  --sweep artifacts/v16_phase1/coarse_sweep.json \
  --output artifacts/v16_phase1/coarse_audit.json
```

审计失败时不能运行 profile 生成。审计会拒绝：

- sweep 未完成、manifest 身份不一致或 settings 被修改；
- 漏掉逻辑 shape、重复 shape 或漏掉 split 配置；
- timing samples 数量不等于声明的 rounds；
- median 与原始 samples 不一致；
- 输出非 finite、误差超过阈值或性能收益低于阈值。

审计通过后，才生成 exact-shape profile：

```bash
python scripts/build_mma_profile.py \
  --input artifacts/v16_phase1/coarse_sweep.json \
  --output artifacts/v16_phase1/coarse_profile.json \
  --minimum-improvement-pct 5 \
  --max-abs-error 0.001
```

profile 只包含实际测量且通过门槛的 shape。其他 shape 必须保持 vendor
fallback。`calibrated=true` 只代表输入矩阵通过结构校验和 profile 策略，
不代表覆盖整个 workload，也不代表端到端加速。

## 6. 后续阶段的边界

阶段一完成后，仍不能直接写“v1.6.0 已发布”或“模型吞吐提升”。还需要在
C500 上完成：

- 候选 `.so` 的重新构建和 SHA-256 复核；
- 粗扫发现的候选区间逐 KV 长度密扫；
- 500 轮独立复测和最差点复测；
- vLLM 0.17.0 真实 worker 的 exact-profile 命中与未标定 shape 回退；
- 若要对外宣传收益，另做 vendor/MXFlashAttn 同模型、同 prompt、同生成
  长度的端到端吞吐/TTFT 对照。

生成文本不能作为逐位数值正确性的判据；数值正确性使用 kernel-level
误差、finite 检查和独立复测结果。

## 7. 关机前清单

实例停止计费前，至少保留并备份：

```text
候选 .so 及 SHA-256
构建命令和源码 commit
manifest JSON
aggregate sweep JSON
每个 shape 的子 JSON
每个 shape 的 .log
审计 JSON
profile JSON（如果审计通过）
vLLM dispatch JSONL 和 registration/plugin 日志
```

压缩或复制原始证据前先检查其中没有实例凭据、token、内网路径或模型访问
信息。原始实例日志不直接进入公开仓库；公开材料只使用脱敏后的摘要。
