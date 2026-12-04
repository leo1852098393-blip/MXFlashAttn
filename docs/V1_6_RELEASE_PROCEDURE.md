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

## 1. 通道现状（2026-12-03 实测，发布后更新）

| 平台 | 通道 | 状态 |
| --- | --- | --- |
| GitHub | HTTPS `origin`，`gh` 已登录 `leo1852098393-blip`（token 有 `repo` 权限） | **可用**（读直连也行，**上传必须走代理**） |
| GitHub | 走全局代理 `http://127.0.0.1:7890` | **可用，而且是推送的必需路径** |
| GitLink | SSH `gitlink`，Gitea 账号 `Leo77`，密钥认证通过 | **TUN 关闭时可用**；TUN 开着会被对端关连接 |
| GitLink | HTTPS `https://www.gitlink.org.cn/Leo77/MXFlashAttn.git` | **可用**：凭据管理器里已有这个凭据 |
| PyPI | `twine 7.0.0`、`build 1.5.0` 已装 | **可用**：token 注入环境变量，不落盘 |

GitHub 这一条有个坑，而且是反直觉的：**直连会失败**。git 的 `http.proxy`
指向 `127.0.0.1:7890`，本次发布时代理客户端还没开，直连 `github.com:443`
的读操作能通，但**上传包会被 reset**（`curl 55 Send failure` /
`send-pack: unexpected disconnect`）。开着代理推就一次成功：

```bash
git -c http.proxy=http://127.0.0.1:7890 -c https.proxy=http://127.0.0.1:7890 push ...
```

GitLink 这一条也是坑：clash 的 **TUN 模式**把 `172.19.0.12`（GitLink 的
Gitea）也接管了，SSH 连接建立后被对端关闭（`Connection closed by ... port
22`）。两个办法二选一：

```bash
# 办法一：关掉 TUN，SSH 照常用
git push gitlink main

# 办法二：走 HTTPS，凭据管理器里已有 git:https://www.gitlink.org.cn
git push https://www.gitlink.org.cn/Leo77/MXFlashAttn.git dev/v1.6.0:main
git push https://www.gitlink.org.cn/Leo77/MXFlashAttn.git v1.6.0
```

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

本次没有 `~/.pypirc`：token 直接注入到上传进程的环境变量里，没有写进任何
文件、命令行或仓库。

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

### 2026-12-03 的实际结果

| 检查 | 结果 |
| --- | --- |
| PyPI 最新版 | `1.6.0`（版本列表 1.4.0 / 1.4.1 / 1.5.0 / 1.6.0） |
| PyPI 产物 | wheel 90641 B / `43211da4b11e81307265d62a0dcae55a53d621e875086a15a68eaf593ef9b755`；sdist 2692557 B / `d3748aaedad57abce5da664618493d3949629a06cc7a5f3a3fdd03f7d939e095` |
| GitHub `main` / `dev/v1.6.0` | 都是 `2e4e53f` |
| GitHub tag | `v1.6.0` = 注释 tag `8ef6b96`，指向 `2e4e53f` |
| GitLink `main` | `2e4e53f` |
| GitLink tag | `v1.6.0` = **同一个** tag 对象 `8ef6b96`，指向 `2e4e53f` |
| GitHub Release | <https://github.com/leo1852098393-blip/MXFlashAttn/releases/tag/v1.6.0>，已挂 sdist 与 wheel |
| PyPI 页面 | <https://pypi.org/project/mxflashattn/1.6.0/> |
| CI | tag `v1.6.0` 的那次运行**红灯**：runner 没装 numpy，合并数值测试在收集阶段报错；tag 之后的提交 `a72da3e` 把 numpy 加进 `dev` extra，3.10 / 3.11 / 3.12 三档随即全绿 |
| 决定 | v1.6.0 就此定版，**不补发补丁版**：每个已发布 tag 的树与它的 PyPI 包严格一致，代价是 v1.6.0 的检查记录里留着一盏灯，原因写在同一处 |

PyPI 的 JSON 索引会短暂滞后：上传成功后 `pypi/mxflashattn/json` 仍可能返回
1.5.0，约一分钟后才刷新；要立刻确认用 `pypi/mxflashattn/1.6.0/json`。

### 2026-12-04 的实际结果（v1.6.1）

| 检查 | 结果 |
| --- | --- |
| 流程 | 同一份流程再走一遍：文本开关（版本串与表名）→ 干净导出构建 → 三项自检 → tag → GitHub → PyPI → GitLink |
| 干净导出 | 从 tag 的提交导出，与包逐文件比对，两个方向 0 差异 |
| 自检 | `twine check` 双 PASSED；发布审计 `pass: true`、`sensitive_findings: []` |
| 表 | `docs/results/graph_profile_v1_6_1.json`：batch 1 的两个类，split 48，KV 128..12288 |
| 端到端（8128 token） | 第二个实例：厂商 100.643 tok/s，v1.6.0 的表 +10.14%，刷新的表 +9.88% |
| 端到端（128 token） | 第二个实例：厂商 118.203 tok/s，v1.6.0 的表 +7.30%，刷新的表 +7.68% |
| 三端 | GitHub tag `v1.6.1`、PyPI `mxflashattn==1.6.1`、GitLink 镜像，两端 tag 是同一个 sha |
| 标识 | tag `e57eca66` → 提交 `06cd4d1`；wheel `1b23d61ef4771bbc352242711b2729a72ca20b4b1edc67271ab2e2a30c55da69`；sdist `4a70eefd04982d30175cc9c9bf702088cf37b2a078105d430072e2016ee98dc2` |
| 公开侧 | GitHub 3 个 tag、2 个 Release、最后 push 2026-12-04；GitLink 3 个 tag、196 个提交、最后提交与 GitHub 同 sha；PyPI 最新 1.6.1 |

## 6. 不发布的东西

- 编译产物 `.so`（`.gitignore` 忽略，用户在自己的 MetaX/MACA 环境里编译）；
- 模型权重、租卡实例日志、凭据（发布审计会拦，干净导出审计必须为空）；
- 磁盘上未跟踪的文件（包必须从干净导出构建，这条规则就是为此存在的）；
- 内部逐会话交接记录（按《发布布局》留在上层工作空间，不进公开树）。
