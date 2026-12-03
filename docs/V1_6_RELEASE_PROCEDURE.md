# MXFlashAttn v1.6.0 三平台发布流程

状态：**已发布**（2026-12-03）  
基线：v1.5.0（`1b8b143`）  
更新日期：2026-12-03

## 0. 闸门

三平台发布（GitHub tag + Release、PyPI 包、GitLink 镜像）只在项目负责人明确
下令后执行。本次发布于 **2026-12-03** 由负责人下令，按第 4 节的顺序执行。

放行之前的状态，也就是这次闸门的前提：

- campaign manifest `benchmarks/configs/v16_mma_phase1.json` 的
  `publish_allowed` 是 `false`；
- 仓库里没有 v1.6.0 的 tag；
- PyPI 上只有 1.4.0 / 1.4.1 / 1.5.0；
- GitHub 与 GitLink 的 `main` 都停在 `1b8b143`。

发布之后这四项都翻转了：`publish_allowed` 是 `true`，tag `v1.6.0` 在两个
远端上，PyPI 上有 1.6.0，`main` 前进到发布提交。下一版还要走同一道闸门。

## 1. 通道现状（2026-12-03 实测）

| 平台 | 通道 | 状态 |
| --- | --- | --- |
| GitHub | HTTPS `origin`，`gh` 已登录 `leo1852098393-blip`（token 有 `repo` 权限） | **可用** |
| GitHub | 走全局代理 `http://127.0.0.1:7890` | **不可用**：本机代理当前没有在监听，直连反而是通的 |
| GitLink | SSH `gitlink`，Gitea 账号 `Leo77`，密钥认证通过 | **可用**，镜像停在 `1b8b143` |
| PyPI | `twine 7.0.0`、`build 1.5.0` 已安装 | **缺凭据**：没有 `~/.pypirc`，需要环境变量 |

GitHub 这一条有个坑：git 的 `http.proxy` 指向 `127.0.0.1:7890`，代理客户端没开，
所以直连可通、走代理失败。发布时用

```bash
git -c http.proxy= -c https.proxy= push ...
```

或者先把代理客户端拉起来，二选一。

## 2. 文本开关

以下几处都已在 **2026-12-03 的发布提交**里改完，与 tag 是同一个提交：

| 文件 | 发布前 | 发布后 |
| --- | --- | --- |
| `README.md`、`README.en.md` 的版本行 | `v1.6.0（发布候选，尚未上传；最新已发布 v1.5.0）` | `v1.6.0` |
| `README.md`、`README.en.md` 的 PyPI 徽章 | 实时的 `pypi/v` 徽章（发布前显示 1.5.0） | 静态 `pypi-v1.6.0` |
| `README.md`、`README.en.md`、`README_PYPI.md` 的安装命令 | 装 1.5.0，候选版从仓库装 | `python -m pip install mxflashattn==1.6.0` |
| `CHANGELOG.md` 的 v1.6.0 段 | `(unreleased)`，开头写 "It is not published: no tag, no PyPI upload..." | `(2026-12-03)`，改成已发布 |
| `benchmarks/configs/v16_mma_phase1.json` | `"publish_allowed": false` | `true` |

为什么 README 可以提前写成发布形态，而 CHANGELOG 日期和 `publish_allowed`
必须留到当天：GitHub 与 PyPI 在同一次发布里上线，两者相隔只有几分钟，读者
按 README 装 1.6.0 不会落空；发布日期是事实，`publish_allowed` 是闸门，两者
都不能提前写。

下一次发版时，PyPI 徽章随版本号一起 bump。

## 3. 构建与自检（必须在干净导出里做）

```bash
# 干净导出 = 已跟踪的树；setuptools 是按磁盘文件收包的，
# 磁盘上没跟踪的文件会静默进包
git archive --format=zip -o src.zip HEAD
unzip -q src.zip -d src
cd src
python -m build                                   # sdist + wheel
twine check dist/*
python <repo>/scripts/verify_release_package.py <repo> dist/mxflashattn-1.6.0.tar.gz
python <repo>/scripts/release_audit.py . --output /tmp/release-audit.json
```

判定标准：

- `verify_release_package.py` 两个方向都必须是 0（唯一允许的差异是 setuptools
  有意不打包的 `.gitignore`）；它发现包里有未跟踪文件时返回非零；
- `release_audit.py` 的 `pass` 必须是 `true`，`sensitive_findings` 必须为空；
- 记下 sdist 和 wheel 的 SHA-256，连同 `dist/` 留在本地，不要放进仓库。

## 4. 三个平台的顺序

顺序是有意的：**先打不可变的 tag，再发包，最后刷镜像**。

### 4.1 GitHub

```bash
git -c http.proxy= -c https.proxy= push origin dev/v1.6.0
git -c http.proxy= -c https.proxy= push origin main
git -c http.proxy= -c https.proxy= push origin v1.6.0
gh release create v1.6.0 --title "v1.6.0" --notes-file <release-notes>
```

Release notes 取 `CHANGELOG.md` 的 v1.6.0 段。`main` 是否由 `dev/v1.6.0` 推进，
在发布前确认一次；本仓库的约定是公开稳定线只通过已复核的版本改动更新。

### 4.2 PyPI

```bash
export TWINE_USERNAME=__token__
# token 只放进环境变量：用 Set-Item Env:TWINE_PASSWORD <你的 PyPI API token> 设置，
# 不要写进仓库，也不要写进命令历史
python -m twine upload dist/mxflashattn-1.6.0.tar.gz dist/mxflashattn-1.6.0-py3-none-any.whl
```

PyPI 的版本号不可重用，传错了只能再发一个版本号上去。token 用 `pypi-` 开头的
API token，权限只要本项目范围。

### 4.3 GitLink

```bash
git push gitlink main
git push gitlink v1.6.0
```

种子计划的第 6 条要求入选后镜像到 GitLink，所以每发一版都要刷新镜像，
并确认镜像上的 tag 与 GitHub 上的 tag 是同一个 sha。

## 5. 发布后的核验

```bash
python -c "import json,urllib.request; d=json.load(urllib.request.urlopen('https://pypi.org/pypi/mxflashattn/json')); print(d['info']['version'])"
git ls-remote --tags origin | tail -2
git ls-remote --tags gitlink | tail -2
```

三条都要指向 v1.6.0，且 GitHub 与 GitLink 的 tag sha 相同。GitHub 页面上的
README 由仓库文件渲染，不需要额外的动作。

## 6. 不发布的东西

- 编译产物 `.so`（`.gitignore` 忽略，用户在自己的 MetaX/MACA 环境里编译）；
- 模型权重、租卡实例日志、凭据（发布审计会拦，干净导出审计必须为空）；
- 磁盘上未跟踪的文件（包必须从干净导出构建，这条规则就是为此存在的）；
- 内部逐会话交接记录（按《发布布局》留在上层工作空间，不进公开树）。
