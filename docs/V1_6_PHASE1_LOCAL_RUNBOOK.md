# v1.6.0 阶段一：本地实验准备与 C500 执行手册

状态：开发中，仅用于本地准备；不代表 v1.6.0 已发布。
基线：v1.5.0。
本阶段不改版本号、不创建 tag、不合并 `main`、不推送远端、不上传 PyPI。

> 本手册中的 `benchmarks/configs/v16_mma_phase1.json` 是后续筛选模板，不是
> Phase 0 的主分母。Phase 0 已冻结的主矩阵是
> `docs/results/v16-phase0-hd128-hkv8-matrix70-manifest-20261031.json`：
> 70 个逻辑 shape、280 个 split 配置、GQ `{4,8}`。不得用下面 35-shape、
> GQ=4 的模板替代它，也不得把两者结果合并成同一分母。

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

## 2. Phase 0 主矩阵与后续筛选 manifest

Phase 0 主矩阵已经冻结。先核对它，不重新生成：

```bash
python -c "import json; p=json.load(open('docs/results/v16-phase0-hd128-hkv8-matrix70-manifest-20261031.json')); print(p['manifest_sha256'], p['expected'], p['candidate'])"
```

期望值：

```text
manifest SHA-256:
1fedc94e364cf114f2448953620906de20fc487aad1a8a080db3e47d561fb0cc
logical shapes: 70
split configurations: 280
candidate SHA-256:
09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa
```

在 C500 重建 W4 后，只有实际 `.so` SHA-256 与上面候选值完全相同，才能直接
运行该 manifest。若不同，保留原 manifest，使用实际 SHA-256 生成新的独立
manifest，并使用新的 aggregate 和 work 目录。

以下 35-shape 配置只用于 Phase 0 主矩阵之后的 GQ=4 筛选或密扫准备：

先在仓库根目录执行：

```bash
python scripts/prepare_mma_v16_manifest.py \
  --config benchmarks/configs/v16_mma_phase1.json \
  --stage coarse \
  --output artifacts/v16_phase1/coarse_manifest.json
```

本地配置中的后续粗扫计划是 35 个逻辑 shape、140 个 split 配置。它只生成
JSON，不会导入 PyTorch，也不会访问 GPU。它不是 70-shape 发布门槛的替代物。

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

Phase 0 主矩阵先做一次 dry run，确认 70 条单-shape 命令，不启动 benchmark：

```bash
python scripts/run_mma_v16_sweep.py \
  --manifest docs/results/v16-phase0-hd128-hkv8-matrix70-manifest-20261031.json \
  --output artifacts/v16_phase0/matrix70_dry_run.json \
  --work-dir artifacts/v16_phase0/matrix70_cases \
  --dry-run
```

确认候选 SHA-256 与重建结果一致后，真实主矩阵使用另一个输出文件：

```bash
python scripts/run_mma_v16_sweep.py \
  --manifest docs/results/v16-phase0-hd128-hkv8-matrix70-manifest-20261031.json \
  --output artifacts/v16_phase0/matrix70_sweep.json \
  --work-dir artifacts/v16_phase0/matrix70_cases \
  --timeout 1800
```

实例中断时，对同一 manifest、output 和 work-dir 加 `--resume`。如果重建 hash
不同，禁止使用上述真实运行命令，必须先生成新 manifest 并更换两个输出路径。

后续 35-shape 筛选同样先做 dry run：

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
  --manifest artifacts/v16_phase1/coarse_manifest_bound.json \
  --output artifacts/v16_phase1/coarse_sweep.json \
  --work-dir artifacts/v16_phase1/coarse_cases \
  --resume \
  --timeout 1800
```

不要删除 aggregate JSON 或已经完成的子 JSON；它们就是续跑依据。若候选
`.so`、源码 commit、settings 或 manifest 发生变化，必须新建输出目录，不能
在旧结果上续跑。

若在 C500 重建得到的候选 SHA-256 与绑定 manifest 中的值不同，不要运行该
manifest。用新 SHA-256 重新生成独立的绑定 manifest，并为它使用全新的
aggregate 输出和 work 目录；旧 manifest 与旧结果保留不动。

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
