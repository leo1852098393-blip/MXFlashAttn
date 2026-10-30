# v1.6.0 本地候选核验

状态：仅本地开发候选，不允许发布

日期：2026-10-31

分支：`dev/v1.6.0`

核验起点：`fce0bc1`

发布版本仍为：`1.5.0`

## 结论

本轮把 v1.6 C500 结果整理成了可在 CPU 环境复核的候选证据链，但没有把项目
改成 v1.6.0 发布状态，也没有创建 tag、合并 `main`、推送远端或上传 PyPI。

当前可以确认：

- 精确 profile 的 SHA-256 与 C500 记录一致；
- profile 为 schema 2、`calibrated=true`，并绑定候选 `.so` 的文件名、
  变体和 SHA-256；
- profile 只有 4 个 MMA 点，分别是 batch 1/2/4/8、KV=128、GQA=4、
  `kv_heads=8`、`head_dim=128`、split=1；
- 每个 MMA 点都有对应 vendor 点；
- 500 轮复测的 4 个点均不少于 5% 延迟改善，最大 vendor 输出差异为
  `2.44e-4`；
- 当前 native 源码和候选构建脚本与 manifest 中记录的哈希一致；
- manifest 明确写有 `status=development_candidate_not_released` 和
  `publish_allowed=false`。

## 本地候选文件

| 文件 | 用途 |
| --- | --- |
| `docs/results/c500-mma-v16-candidate-manifest-2026-10-31.json` | 候选二进制、profile、复测摘要和源码哈希的总清单 |
| `docs/results/c500-mma-profile-qwen3-4b-hkv8-v16-candidate-2026-10-31.json` | 从 C500 证据目录逐字节复制的精确 profile |
| `docs/results/c500-mma-v16-candidate-recheck-2026-10-31.json` | 脱敏后的 500 轮复测摘要 |
| `scripts/audit_mma_candidate.py` | CPU 可运行的候选一致性审计 |
| `tests/test_audit_mma_candidate.py` | manifest、哈希、阈值和可选 `.so` 校验测试 |

运行命令：

```bash
python scripts/audit_mma_candidate.py \
  docs/results/c500-mma-v16-candidate-manifest-2026-10-31.json
```

当前结果为 `pass=true`，所有数据和源码身份检查通过。由于本地没有候选 `.so`，
结果同时明确记录：

```text
candidate_binary_checked=false
rebuild_reproducibility_verified=false
publish_allowed=false
```

这三个字段不能被解释为发布通过。

## 本地校验结果

当前树完成以下检查：

```text
pytest: 228 passed, 10 skipped, 1 warning
compileall: PASS
candidate audit: PASS
release audit: PASS
twine check (sdist + wheel): PASS
git diff --check: PASS
```

跳过项包括需要真实 C500 的测试和当前 Windows 环境未安装 vLLM 的桥接测试。
唯一 warning 来自测试显式触发 PyTorch reference fallback，不是候选 kernel 的
C500 运行结果。

## 发行包探针

本地使用当前树构建了发行探针，生成：

```text
mxflashattn-1.5.0.tar.gz
mxflashattn-1.5.0-py3-none-any.whl
```

两个文件均通过 `twine check`。版本保持 1.5.0 是刻意的，因为 v1.6.0 尚未获准
发布。

包内容检查：

| 产物 | 总条目 | `csrc_native/` | `scripts/` | `docs/` |
| --- | ---: | ---: | ---: | ---: |
| sdist | 162 | 0 | 0 | 63 |
| wheel | 42 | 0 | 0 | 0 |

wheel 只提供 Python API 和集成层，符合当前 PyPI 页面要求用户从 Git 仓库构建
native kernel 的使用方式。但 sdist 同样不包含 `csrc_native/` 和候选审计脚本，
因此它不能单独复现 v1.6 native 候选。

未来讨论 v1.6 发布前必须明确二选一：

1. 继续把 Git 仓库定义为 native 构建的唯一正式源码入口，并在发布文档中明确
   sdist 不承担 native 候选复现；
2. 在 sdist 中加入经过筛选的 native 源码、构建脚本和候选审计脚本。

本轮不擅自改变打包边界。

## 仍未完成的发布门槛

1. 在 C500 上重新运行 `csrc_native/build_mma_v16_candidate.sh`，将生成的 `.so`
   传给 `audit_mma_candidate.py --candidate-so ...`，核对文件名、大小和 SHA-256。
2. 记录重编译结果。两次构建大小同为 1,544,856 字节不能替代 byte-for-byte
   哈希一致性。
3. 用户决定 sdist 是否应包含 native 复现源码。
4. 若未来要宣传端到端收益，必须另做同模型、同配置的 vendor 对照；当前只有
   算子级结果和真实 worker dispatch/fallback 验证。
5. 用户审阅后另行决定是否更新版本号、CHANGELOG、README、tag、远端和 PyPI。

## 禁止动作

在用户另行明确批准前：

- 不把 `pyproject.toml` 或 `mxflashattn.__version__` 改为 1.6.0；
- 不创建 `v1.6.0` tag；
- 不合并到 `main`；
- 不推 GitHub 或 GitLink；
- 不上传 PyPI；
- 不把本地候选描述为已发布版本。
