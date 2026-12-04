# MXFlashAttn Progress: v1.6.0 Development Record

更新时间：2026-11-26

本文件是按时间累积的进展记录。**v1.6.1 已发布**（2026-12-04）：tag `v1.6.1`
（GitHub 与 GitLink 镜像），PyPI 包 `mxflashattn==1.6.1`。上一个已发布版本是
v1.6.0（2026-12-03）。

## v1.6.1 路由表刷新（2026-12-04，第二个 C500 实例）

- ✅ **出厂表第一次带着自己的实测数字发布**。v1.6.0 那张表把两个形状类路由到一个
  "最差值从未被测过"的二进制上：gqa 4 类的 split 是为 count 轴强制的，基表的数字被
  删掉了；gqa 8 类的数字来自另一个构建。v1.6.1 发的是**测出来**的那张表：
  batch=1 的两个类（GQA 4 / GQA 8），split 数 **48**（原 52），KV **128..12288**，
  最差值 **+20.61%** 与 **+12.26%**，lifetime **+21.98%** 与 **+14.20%**。
- ✅ **gqa 8 类的覆盖下探到 128 token**（原表从 512 起）：旧基表在 128 处是 -4.73%，
  换成实际部署的这个二进制后是 **+11.40%**。
- ✅ **端到端结果没有被刷新改变，这是结论本身**：同一台卡、同一组轮换的臂、同一个
  厂商臂，旧表 **+10.14%**、新表 **+9.88%**，0.26 个点在噪声内（厂商臂自身跨度
  1.6 个点）；第一个实例上 v1.6.0 是 **+9.47%**。也就是说**结果在第二个实例上复现**，
  刷新改变的是表对自己的了解，不是它交付的东西。
- ✅ **短上下文也端到端测了**：128 token 提示词下新表 **+%.2f%%**（旧表 +%.2f%%），
  dispatch 记录是 class match。
- ✅ **二进制是同一个**：新实例把 v1.6.0 的冠军构建**逐字节重建**出来了，sha256
  仍是 `1bfe91b4…`，所以表里钉的指纹没变，旧部署不用重新 pin。
- ✅ **扫描是冻结的**：形状类、KV 长度、count、轮数、种子、候选身份、门槛、提交全部
  在跑之前定死（manifest `52aca0dc…`），独立审计 `status: pass`（20 个逻辑形状、
  140 个配置里 109 个过门槛、31 个低于门槛、0 个非有限、0 个误差超标）。
- ✅ **顺手补上了 v1.6.0 的 CI 缺口**：numpy 进了 dev extra，这次发布的 CI 在
  3.10 / 3.11 / 3.12 三档全绿。
- ✅ **三平台发布核验**（2026-12-04）：tag `v1.6.1` = `e57eca66` → `06cd4d1`，
  GitHub 与 GitLink 两端**同一个 tag 对象 sha**；PyPI `mxflashattn==1.6.1` 已上线
  （wheel `1b23d61e…`、sdist `4a70eefd…`，与本地构建逐字节一致）；GitHub Release
  页已挂上两个产物；`main` 的 CI 在 3.10 / 3.11 / 3.12 三档全绿。
- ✅ **公开侧审计已重跑**（[public_maintenance_audit_20261204.json](docs/results/public_maintenance_audit_20261204.json)）：
  GitHub 3 个 tag、**2 个 Release**、最后 push 2026-12-04；GitLink 镜像 3 个 tag、
  196 个提交、最后提交与 GitHub 的 `main` 同 sha；PyPI 最新 **1.6.1**。
- **下一步**：v1.7.0（count 跟着调用走，约 +2 点）与 v1.8.0（int8 KV，约 +8 点），
  开工前先定部署请求画像（长上下文还是截断），它决定路由门限是 5% 还是 1%。

## v1.6.0 发布（2026-12-03）

- ✅ **三平台已发布**，同一个提交 `2e4e53f`，同一个注释 tag `v1.6.0`
  （tag 对象 `8ef6b96`）：
  - **GitHub**：`main` 与 `dev/v1.6.0` 都指向 `2e4e53f`，tag `v1.6.0` 已推，
    Release 页已建并挂上 sdist 与 wheel：
    <https://github.com/leo1852098393-blip/MXFlashAttn/releases/tag/v1.6.0>
  - **PyPI**：`mxflashattn==1.6.0` 已上传。wheel 90641 B /
    `43211da4b11e81307265d62a0dcae55a53d621e875086a15a68eaf593ef9b755`，
    sdist 2692557 B /
    `d3748aaedad57abce5da664618493d3949629a06cc7a5f3a3fdd03f7d939e095`：
    <https://pypi.org/project/mxflashattn/1.6.0/>
  - **GitLink 镜像**：`main` 与 tag `v1.6.0` 已同步，**两端是同一个 tag
    对象 sha**（种子计划公告第 6 条）。
- ✅ **发布前的检查**：402 测试通过 / 10 跳过；174 条相对链接全部可解析；
  头条数字逐条回查证据文件；包从**已跟踪树的干净导出**构建，与树逐文件
  比对 735 tracked / 734 packaged、两个方向 0 差异；发布审计 `pass: true`、
  `sensitive_findings: []`；`twine check` 双 PASSED。
- ✅ **发布当天修掉了会自相矛盾的文案**：CHANGELOG 的 v1.6.0 段改为
  `(2026-12-03)` 与已发布；EVIDENCE / 支持矩阵 / 技术要点 / 发布校验 /
  开发记录的状态行改成真实状态；manifest 的 `publish_allowed` 改为 `true`；
  CHANGELOG「Not established」里四条与本次发布冲突的说法按证据改正——
  按精确 shape 的 dispatch profile 不是本次发布的产物、形状级路由表已接线
  并在 session 41 的请求里被选中、+9.47% 是本次发布的端到端结论、BF16 只在
  天花板轴上测过。
- ⚠️ **通道的两个坑**（已写进发布流程第 1 节）：
  - GitHub **直连会失败**：`github.com:443` 的读操作能通，但**上传包被
    reset**（`curl 55`），推送必须走本机代理 `127.0.0.1:7890`。
  - clash 的 **TUN 模式**接管后，GitLink 的 SSH（172.19.0.12:22）连接会被
    对端关闭，镜像改走 HTTPS（凭据管理器里已有 `git:https://www.gitlink.org.cn`）；
    关掉 TUN 后 SSH 仍然可用。
- ⚠️ **v1.6.0 tag 上那次 CI 红灯**：推送后 CI 第一次在这棵树上跑，暴露出
  开发线新增的两个合并数值测试模块（`tests/test_combine_v8.py`、
  `tests/test_sim_merge.py`）在模块级 import numpy，而 CI workflow 只装
  torch 与包本身，**没装 numpy**，于是收集阶段直接报错
  （`ModuleNotFoundError: No module named 'numpy'`，三个 Python 版本全中）。
  代码本身没问题——本地 402 通过；是 CI 环境缺一个开发依赖。修复在 tag 之后
  的第一个提交 `a72da3e`：把 numpy 加进 `dev` extra，CI 随即在 3.10 / 3.11 /
  3.12 三档全绿。tag `v1.6.0` 指向的提交不可变，所以那次红灯留在它的记录里。
- ✅ **决定：v1.6.0 就此定版，不补发补丁版。** tag 上那次 CI 红灯留在它的记录
  里，numpy 的开发依赖修复留在 `main`（`a72da3e`）；下一次发版（v1.6.x 刷新
  路由表）会把它带进发布产物。这样每个已发布 tag 的树与它的 PyPI 包严格一致，
  代价是 v1.6.0 的检查记录里留着一盏灯，原因写在旁边。
- **下一级台阶**：v1.6.x 刷新路由表（真维护）→ v1.7.0 count 跟着调用走
  （约 +2 点）→ v1.8.0 int8 KV（约 +8 点）。种子计划要求至少每季度一版，
  并每版刷新 GitLink 镜像。

## v1.6.0 当前状态（2026-11-30）

- ✅ **天花板战役收口（2026-11-30，24 场会话，一台 C500）**：注意力与权重两条
  内存线都测到了卡片的读屋顶——
  - 注意力算子 **1433 GB/s**，读峰值 1611 GB/s，**88.9%**；
  - 权重 GEMV **1408 GB/s**（每步 8.045 GB），**87.4%**，而且比同结构下把同样
    字节纯读一遍还快 0.41 ms——**bf16 下这条线已经没有内核级空间**；
  - 真实解码一步 9.33 ms：权重 5.72 + 注意力 1.58 + 元素级 1.37 + 空闲 0.65；
  - 剩下的杠杆不是内核，是字节：权重走 8 bit 每步省 2.7 ms（约 1.68x）。
- ✅ **端到端结论**：batch=1、8128 token 提示词（生成 64 个 token） **+9.47%**（111.208 vs 101.587
  tok/s），batch 8/16/32 与厂商的差距 ≤1.3%——本路径在并发下不再翻倍。
- ✅ **修掉两个已记录的运行时缺陷**：
  - eager 路径每层每 token 一次 D2H 同步 → 改为读 vLLM 元数据里的 host 侧长度，
    每步同步次数从 72 次降到 0（强制路径）或 1 次（auto 路径）；
  - 强制捕获被路由表拒绝时回退到 1 split（比厂商慢 10 倍）→ 改为回退到厂商。
- ✅ **修正 4.28 的归因（session46 真机验证）**：
  - 同步修完后 eager 臂：52 counts 41.410 → 48.437 tok/s，104 counts 43.471 →
    48.678；价格从 −62.27% 降到 −55.57%、从 −59.91% 降到 −55.13%；graph 臂不动
    （−0.68% / +0.06%），这是对照。
  - 归因更正：两臂差的不只是注意力——harness 里 `enforce_eager=not args.graphs`，
    eager 臂是整个模型逐算子启动。**同步只值 62.3 点里的 6.7 点**，剩下九成是
    vLLM 整模启动开销；「按调用决定 count」值的是 1.6~2.5 个点，不是 60 个点。
  - 出路：kernel 已经从设备内存读长度（`seqlens[bid]`），长度在图内已经跟着调用走；
    count 是启动参数（`dim3 grid(B, Hkv, num_splits)`）被图烤死——把 count 也搬进
    设备内存即可（v20 家族新 so，冻结源码不动）。
- ✅ **字节轴测完了（session47，2026-12-01）**：4.29 里「int8 每步省 2.7 ms」是算出来的，
  现在是测出来的——
  - **半字节不是半时间**：4.022 GB 的读要 4.087 ms（不是 3.3），两个读相减正好解出
    **1613 GB/s = 卡的读峰**；剩下 **1.593 ms 是 145 次启动的固定开销（每次 11.0 µs）**
    ——这张卡上启动不免费。
  - **厂商的 int8 路径比 bf16 还慢**：它拒绝单行、要 >16 行，填充到 17 行后 4.022 GB
    要 7.452 ms（540 GB/s），同形状的 bf16 是 6.685 ms（1203 GB/s）——**一半字节、三分之
    一速率 = 更慢的产品**。字节轴在现有栈上是关着的。
  - 窄类型的 reduction 只有 76 GB/s（bf16 是 1223），所以 W8A16/W4A16 必须自己读、自己
    展开 = 自己写 kernel，不是一个开关。
  - **若自己写**：int8 1.36x、int4 1.67x；4.29 的 2.7 ms 只差 2%。
  - **附带测出元素级那条线**：每步 252 个小 kernel、1.139 ms、12.2%——有效带宽只有几
    GB/s，纯粹是 252 次启动的钱（每次 4.4 µs）；厂商臂一模一样，属于 vLLM 模型层；
    若融合 = 每步省 0.98 ms = **10.5 个点**，是卡上剩下的最大单项。
- ✅ **种子计划的履约要求查实了（2026-12-03，session48）**：那边**确实**要求持续
  迭代与维护，而且写下来了——
  - 公告六条申报条件里，**第 6 条是入选后的硬义务**：项目需**同步镜像至 GitLink**
    （「便于展示、管理和成果沉淀」）；第 3 条「至少 1 名核心维护者，具备持续维护和迭代
    能力」是评审时的入选门槛。资金用途也写明是「研发、迭代与推广」。
  - 承载资金的基金会管理办法把「维护」变成可核查的东西：**重点项目办法第 7 条**把
    「可持续性、开放度」列入评估；**第 8 条**要求运行超 6 个月的项目**至少每三个月公开
    一次实施情况**；第 10 条要结项报告。**专项基金办法第 12/13/14 条更硬**：未按计划
    开展工作 → 督促整改、暂停公开活动或终止；**连续一年无运行且无续捐计划 → 终止**。
  - **我们公开侧现在是什么样（实测，`scripts/audit_public_maintenance.py`，只读）**：
    GitHub 最后推送 **2026-10-24（40 天前）**，83 个提交、1 个 tag（v1.5.0）、
    **一个 Release 都没有**、1 star / 0 fork / 0 issue；GitLink 镜像在、且与同一提交
    1b8b143 同步 → **第 6 条已满足**；PyPI 有 1.4.0 / 1.4.1 / 1.5.0（最后也是 10-24）。
    与此同时本地**领先公开基线 99 个提交、505 个文件、+333 828 行**，v1.6.0 候选已完整。
  - **结论不太舒服**：两条写下来的条件都满足，但**满足在公开侧**，而公开侧正是评审会
    打开的东西。今天打开看到的是「83 个提交里 1 个 release、40 天静默、Releases 页空
    着的仓库」，而能回答评审的证据躺在没推过的分支里。
  - **所以版本阶梯不再是偏好，是条件**：阶梯不变（v1.6.0 → 表刷新 → count 跟着调用走
    → int8 KV），但加两条规矩——**每季度至少一级台阶**、**每级都同步刷新 GitLink 镜像**。
  - 本轮**没有发布任何东西**：manifest 仍是 `publish_allowed=false`，tag / push / 发包
    仍由用户决定。
- ✅ **证据与文档**：主文档 4.1–4.33、CHANGELOG、`docs/results/` 下的证据文件与
  `scripts/` 下的全部测量脚本。逐会话的内部交接记录按《发布布局》留在本地，
  不进公开树。

- 目标从"冲版本级性能突破"调整为"建立可复核的形状级测量与调度流水线"，
  并为后续覆盖扩展保留候选。
- ✅ Phase 0 基线审计完成：冻结 W4 二进制，70 个逻辑 shape / 280 个 split
  配置全测零失败；两次独立实验稳健交集为 17 个配置、**9/70** 个逻辑 shape；
  最好比 vendor 降低 **20.39%** 算子延迟；最大绝对误差 `2.44140625e-4`。
  同期对照：v1.5.0 默认 M1 路径在同一矩阵上达到 5% 门槛的 shape 为 **0/70**，
  最好 0.97%。
- ✅ **技术天花板探测完成（2026-11-27，一台 C500，5 变体 × 70 shape，
  350 case 零失败）**：ORACLE 天花板 **54/140 = 38.6%**（Phase 0 单变体基线
  9/70）；可达区域是 **head_dim=64（37/70，52.9%）**而不是 head_dim=128
  （17/70，24.3%）；边界由 KV 长度主导（KV128 89.3% → KV8192 7.1%）、
  batch 次之（b1 80% → b64 10%），GQ 几乎不影响（GQ4 与 GQ8 都是 27/70）；
  超分割（split > page 数）在 **70/70** 个 shape 上都更慢（1.22x~4.61x）；
  ORACLE ratio 中位数 1.2199，说明过半 shape 即使事后择优仍慢于 vendor。
  报告：`docs/V1_6_CEILING_PROBE_20261126.md`。
- ✅ **发布门槛 6 通过**：实例上重建 W4 与 W3，产物 SHA-256 与冻结值逐字节
  一致（`09434a00…41c47fa` / `6af2d6fb…395b736`），**mxcc 在本软件栈上字节级
  可复现**。此前"构建路径标签 aaf3e16 与源提交 9d5fef6 对不上"的悬案，结论
  是标签写错，不是不可复现。
- ✅ **环境复现性验证**：Phase 0 配置自检返回 best_ratio `0.7990314978141826`，
  与 Phase 0 记录值逐位相同，说明本次结果可与 Phase 0 直接对比。
- ✅ **Phase 1 布局实验完成并否决全部三种方案**：Q 复用 `-0.05%`、去 stride
  padding `-17.28%`、两者组合 `-17.26%`（后两者 16/16 个诊断点都更慢）。
- ✅ **Phase 1 warp 实验完成**：W1 `-36.44%` 停止，W2 `+1.85%` 但长 KV 波动明显
  停止，**W3 `+11.09%`** 是唯一保留候选（10/16 快于 W4，但对 vendor 0/16）。
- ✅ 修复共享内存越界：W4 reduction 需要 33,280 B，旧组合实验只申请
  32,768 B，越界 512 B 触发 illegal memory access；现按
  `max(staging_smem, reduction_smem)` 分配。越界版本显示的"2 active CTA"
  属无效结果，禁止引用。
- ✅ 修复 vLLM dispatch 证据重复记录，并完成真实 vLLM 0.17 请求复测。
- ✅ Profile 与候选 `.so` 的 SHA-256 绑定，二进制不匹配时拒绝套用旧标定。
- ✅ 建立冻结 manifest、可恢复 sweep、独立审计与 profile 生成门槛。
- ✅ Qwen3-4B 算子级 profile 从 1 个 batch 形状扩到 4 个（batch 1/2/4/8，
  KV=128、GQA=4、`kv_heads=8`、head_dim=128、page 16、split=1），500 轮独立
  复测延迟改善 5.57%~9.69%，中位 7.16%，最大绝对误差 `2.44e-4`。
- ✅ 真实 vLLM 0.17.0 worker 验证精确命中与安全回退：108 次 attention 事件
  （36 prefill 走 vendor、36 命中精确 profile、36 未标定 shape 回 vendor）。
- ⏳ `head_dim=64` 区域目前只有**单次 sweep**，尚未独立复测；只有两次实验的
  交集才能进入候选 profile。
- ⏳ 发布门槛 5 本地部分已补齐（CHANGELOG v1.6.0 段落、本文件、
  `docs/EVIDENCE.md` 证据索引、中文阶段成果文档）。
- ⏳ 发布门槛 7 需要用户明确同意后才允许 tag / 推送 / 发布。

### v1.6.0 发布门槛跟踪

| # | 门槛 | 状态 |
| --- | --- | --- |
| 1 | 相比 v1.5.0 有实际意义的覆盖扩展 | **已过**：端到端 +9.47%（batch=1，8128 token 提示词）；路由表按 KV 区间路由；v21 规则让任意 batch 与宽行安全 |
| 2 | 冻结 manifest + 同轮对照 + 数值正确性 + 独立复测 | 已过 |
| 3 | 明确适用范围 + 精确 dispatch 条件 + 安全回退 | 已过（路由表拒绝即回厂商；D2H 同步已从热路径移除） |
| 4 | 目标 vLLM 版本真实请求验证 | 已过（vLLM 0.17.0，真实请求 token 逐个对齐厂商） |
| 5 | 测试 / 中英文文档 / 证据索引 / 变更记录 | **已过**：395 passed / 10 skipped；README（中文 / English）、PROGRESS、证据索引、CHANGELOG、发布复核文档均已更新 |
| 6 | C500 重建 + 字节级 SHA-256 复核 | **已过（2026-11-27 重建哈希与冻结值逐字节一致）** |
| 7 | 用户审阅并同意 | 未做：v1.6.0 仍是候选，没有 tag、没有推送、没有发布包 |

### v1.6.0 当前不作出的承诺

- 不宣称全场景超过或追平 MetaX vendor；并发下与厂商基本持平（≤1.3%），
  超出路由表区间（12288 token）的请求由厂商服务。
- 只宣称 **batch=1 单请求区间的端到端吞吐 +9.47%**；不宣称 TTFT 收益。
- BF16、GQ=7、Prefill、vLLM 0.28 之外的版本仍未验证。
- 权重与 KV 都仍是 bf16；8 bit 路线是下一课题，不是 v1.6.0 的能力。
- W3 未进入 dispatch，未完成 70-shape 扫描，不是已发布成果。
- 不使用 v1.6.0 的开发结果覆盖或改写 v1.5.0 已发布证据。

## v1.5.0 当前状态（2026-10-24）

- v1.5.0 汇总 M1 Split-KV、MMA Split-KV、vLLM 0.17.0 / 0.28.0
  EngineCore 接线、dispatch 证据和精确 profile 守卫。
- M1 已在真实 Qwen3-4B/8B vLLM 生成路径验证；MMA 已在一个
  Qwen3-4B 精确 shape 完成算子标定与真实 worker 派发复核。
- 生产 Prefill 保留 MetaX vendor 路径；chunked prefill 只作为正确性研究
  原型，不构成 Prefill 性能声明。
- backward 使用显式 MetaX provider，不是项目自研反向 kernel。
- FP8、多卡、SGLang、GQ=7 和更多软件栈组合不在 v1.5.0 支持声明内。
- 公开仓库包含脱敏数据、profile、图表和结论；完整租用实例日志、模型权重
  和凭据不进入公开源码。
- 首页结论、限制与公开证据的对应关系见 `docs/EVIDENCE.md`。

## 第一阶段进度

- ✅ 已完成 Prefill correctness-first 原型：`mxflashattn.prefill`
- ✅ 已覆盖 GQA、causal、短 chunk、FP16/BF16 和非法参数测试
- ✅ 原型暂不接入 runtime dispatcher，不改变 v1.3.0 基线行为
- ✅ 已完成长上下文误差摘要、候选调度策略和 vLLM 版本兼容分类
- ✅ 已固定 C500 实验矩阵并生成 manifest
- ✅ 已在约 63.6 GiB 显存的 C500 实例上完成环境部署、扩展编译和回归
- ✅ C500 完整测试通过：`79 passed`
- ✅ 已完成真实 vLLM 0.17.0 生成验证：Qwen3-4B、Qwen3-8B
- ✅ 已完成 M1 的 BF16、8192 上下文、overflow 和不支持 GQA guard 验证
- ✅ 已完成 Qwen3.5-9B `head_dim=256` 的 fallback/guard 验证
- ✅ Prefill prototype 已完成正确性和性能定位
- ⏳ Prefill prototype 未进入默认 dispatch，也未宣称 Prefill 加速
- ✅ official split 的 `invalid argument` 窄化 vendor 回退保护已实现，并加入单元回归测试
- ✅ 真实 15K prompt / max_model_len=16384 已在 C500 完成 vendor prefill + M1 decode 回归

## C500 本轮验证结果

- 计划：`benchmarks/configs/v14_c500_prefill.json`
- 实验说明：`docs/C500_V14_EXPERIMENT_PLAN.md`
- 清单生成：`scripts/prepare_c500_v14.py`
- 新实例环境：MACA `3.5.3.20`、MetaX PyTorch `2.8.0+metax3.5.3.9`、
  `flash-attn 2.6.3+metax3.5.3.9torch2.8`、vLLM `0.17.0`
- Qwen3-4B batch=32、生成 1024 token：M1-UM2 相对 v7 约 `3.66x`
- Qwen3-8B batch=16、生成 256 token：M1-UM2 相对 v7 约 `1.37x`
- Prefill prototype 正确，但比 vendor 慢约 `8.2x`--`32.3x`
- 详细结果：`docs/C500_V14_VALIDATION_20261017.md`
- vLLM 兼容：0.17.0 已验证；0.30.x 仍为 `probe_required`

## v1.3.0 基线结果（历史对照）

- Qwen3-4B batch=32、1024 token：相对 v7 为约 3.59x。
- Qwen3-8B batch=16、256 token：约 1.40x。
- PaddleOCR-VL GQ=8 batch=16、64 token：约 1.19x。
- Qwen3-4B 长上下文复测峰值显存约 59.6 GiB。

## 基线证据入口

- `docs/gate4/Gate4_收官报告.md`：Gate 4 总结。
- `docs/gate4/E2E_大模型与守卫验证.md`：跨模型、守卫和 fallback 证据。
- `02_evidence/model_benchmarks/E2E_SUMMARY.md`：本地整理的 30 条 E2E 记录分类。
- `02_evidence/model_benchmarks/EVIDENCE_INDEX.json`：机器可读索引。

## 尚未完成或暂不承诺

严格 token-level 长尾一致性、backward、FP8、多卡、SGLang、vLLM 0.30.x
兼容性尚未验证；流式 TTFT/P95 采集链路已在 C500 打通，但 AsyncLLMEngine
candidate 尚未复用已验证的同步 M1 adapter，因此不能把该流式 candidate 数字
写成 M1 TTFT/P95 提升；
此前 16K official split wrapper 真实 prefill 触发过 `invalid argument`，当前代码已
加入窄化 vendor 重试保护；新实例 15K prompt 回归未复现该错误，且 M1 decode
真实命中；
短序列低并发可能无收益或略慢。当前 vLLM 离线接口没有提供首 token 和完成时间戳，
此前本轮只归档 wall latency、吞吐、显存和同步 dispatch 结果；流式 baseline
和 candidate 诊断结果已归档到 `02_evidence/.../streaming/`，严格 token-level
长尾一致性仍需更大样本验证。

## 当前收口判断

v1.4.0 当前可作为完成 C500 验证的发布候选版本继续整理申报材料。核心 M1
Split-KV decode 已在真实 Qwen3-4B/8B vLLM 生成链路复现；Prefill prototype
仅作为 correctness-first 研究原型保留，不接入生产 dispatch。PyPI 发布继续等
版本范围、文档和发布策略最终确认后再决定。

## v1.5.0 本地阶段 A（2026-10-18）

- ✅ 建立独立 v1.5.0 版本分支和工作树；开发基线为已同步的 `main` 合并提交。
- ✅ 增加可在 CPU/设备执行的 Prefill benchmark 和固定本地矩阵。
- ✅ 扩展 Prefill 的 head_dim、GQA、causal 组合测试。
- ✅ 统一 latency/TTFT 统计，并增加 baseline/candidate 比较和 M1 dispatch 证据门槛。
- ✅ 增加可版本化的性能 profile；精确 shape 匹配、vendor 对照和标定状态检查。
- ✅ 默认策略仍关闭，实验原型不接入生产 dispatcher。
- ✅ 本地验收：95 passed；10 skipped（本机无 C500/vLLM）。

阶段 A 的细项、运行方法和限制见 `docs/V1.5_LOCAL_STAGE_A.md`。

## v1.5.0 反向传播本地阶段 A（2026-10-23）

- ✅ `flash_attn_func` 与 `flash_attn_varlen_func` 支持显式选择 C500 已验证的
  MetaX vendor autograd 路径：`MXFLASHATTN_AUTOGRAD_BACKEND=metax`。
- ✅ 默认不静默选 backward provider；reference autograd 必须显式允许 fallback。
  forward-only ATen 扩展不会被当成 backward provider。
- ✅ KV-cache 接口在梯度启用时明确拒绝梯度请求；`torch.no_grad()` 推理不受影响。
- ✅ 新增 GQA、causal、varlen 梯度测试；本地全量测试 `145 passed, 10 skipped`。
- ✅ C500 上完成 MetaX vendor dense/varlen FP16/BF16 GQA 的 causal/非 causal
  backward 对照，且通过 MXFlashAttn 公共 API 确认 dispatch；最大梯度误差
  FP16 `1.95e-3`、BF16 `1.56e-2`。
- ⏳ 这不是 MXFlashAttn 自研反向 kernel；暂不提供训练性能或广泛 workload 承诺。

可复现脚本：`scripts/test_c500_backward.py`；C500 原始 JSON 位于忽略目录
`artifacts/c500_vllm017_20261023/mxflashattn_vendor_backward.json`。
详见 `docs/V1.5_BACKWARD_STAGE_A.md`。

## C500 vLLM 0.17 复核（2026-10-23）

- ✅ C500 可见，PyTorch `2.8.0+metax3.5.3.9`、MACA `3.5.3.20`、
  vLLM `0.17.0` 环境可导入，M1 扩展已编译。
- ✅ packed/strided M1 与 contiguous 输入结果一致；FP16/BF16 对 vendor 最大
  绝对误差分别为 `2.44e-4` 和 `1.95e-3`。
- ⚠️ M1 candidate 的 dispatch 日志出现 1 次 `m1_split_decode`，但该生成请求
  没有完成，不能算真实 vLLM 生成验证通过。
- ❌ vendor-only 的真实生成复测没有完成：单 prompt 运行达到 150 秒上限；批量
  prompt 复测约 80 秒后人工停止；完整显式设置 Conda/MACA/OMPI/UCX/MXDriver
  环境的复测达到 60 秒上限。后两次均停在 `Processed prompts: 0/8`，没有首 token。
- 观察到 vLLM 日志报告 `libcudart.so.12` 缺失，导致其 FA2 探测不可用；这只是
  同时出现的环境信号，根因尚未确认。
- 停止所有测试进程后，C500 显存回到约 `846 MiB / 64 GiB`。本轮不生成任何
  vLLM 吞吐、质量或 M1 真实生成结论。

原始日志和 dispatch 文件位于本地忽略目录
`artifacts/c500_vllm017_20261023/`；M1 correctness JSON 与日志也保存在该目录。

## vLLM 0.28 适配与跨进程注册修复（2026-10-23，C500 实测）

### 根因：10-23 的 dispatch=0 是交付机制问题，不是注册逻辑问题

`AsyncLLMEngine` 用 **spawn** 拉起 EngineCore 子进程。spawn 会重新 import
`__main__`，但 `if __name__ == "__main__":` 守卫块在子进程**不执行**；项目此前的
注册调用写在 `run_c500_streaming_ttft.py` 的 `_run()` 函数体内，因此 EngineCore
进程永远拿不到注册，回落到 MetaX vendor backend，`m1_split_decode` 计数为 0，而
harness 仍然报告 `registered=true`。

`sitecustomize.py` 无法兜底：CPython 只在解释器启动的 `site` 阶段按 `PYTHONPATH`
查找 `sitecustomize`，而启动脚本原先只在运行时做 `sys.path.insert`（太晚）。

本地 mock 测试（`tests/test_vllm_backend_selection.py`，14 项，无 GPU / 无 vLLM）
证明**注册包装逻辑本身是正确的**：只要注册在解析进程里执行，选定路径、自动选择
路径、MetaX 重新注册之后，解析到的实现类都是 `MXFlashAttnImpl`；而且
`get_impl_cls` patch 是承重路径——即使 class-path override 被彻底夺走仍能命中。

### 修复

- 新增 `integrations/vllm/plugin.py` 与 `pyproject.toml` 中的
  `vllm.general_plugins` entry point。vLLM 在**每个**自己创建的进程里加载该组
  （`vllm/v1/engine/core.py`、`vllm/v1/worker/worker_base.py` 均调用
  `load_general_plugins()`），与沐曦自己的 platform plugin 同一机制。
- `integrations/vllm/backend.py` 改为分步骤报告，任一步失败即 `registered=false`，
  并在注册完成后自检 `get_impl_cls` 是否真的解析到 `MXFlashAttnImpl`。
- `integrations/vllm/compat.py` 将 vLLM 0.28 列为 supported。
- `scripts/run_c500_streaming_ttft.py` 改用 `AsyncLLM`（0.28 重命名了类名，
  `AsyncLLMEngine` 仅作别名），baseline 分支显式关闭插件注册以保证走 vendor 路径，
  并导出 `PYTHONPATH` 以便未安装的 checkout 也能覆盖 worker。
- `sitecustomize.py` 与插件入口采用同一套开关（`MXFLASHATTN_DISABLE_AUTOREGISTER`、
  `MXFLASHATTN_AUTOREGISTER=0`）。

### C500 0.28 实测（`PYTHONPATH` 清空，只靠 entry point）

环境：MetaX C500 64 GiB，MACA 3.8.2.6，驱动 3.9.35，vLLM 0.28.0，
vllm-metax 0.28.0+g666b8f.d20260929.maca3.8.2.401.torch2.10.0，
torch 2.10.0+metax3.8.2.2，flash-attn 2.6.3。

| 证据 | 结果 |
|---|---|
| entry point 注册日志 | 父进程与 EngineCore **两个进程都注册成功** |
| `impl_constructed` | 28 次，位于 EngineCore 进程 |
| dispatch | 9 × `m1_split_decode`（`paged_decode_split_strided`） |
| harness 自带 gate | `m1_split_dispatch_verified: true` |
| TTFT | median 72.86 ms，p95 72.93 ms，p99 72.94 ms（4 请求，batch 4，16 token） |
| baseline 对照 | `kernel_variant: vendor_baseline`，dispatch 0，插件未注册 |
| 同步 `LLM` 路径 | 28 × `m1_split_decode` + 56 × `vendor_direct` |

### 0.28 上的性能结论（必须如实记录）

同一 workload（`IndexTTS-2/qwen0.6bemo4-merge`，batch 4，16 token，
max_model_len 2048，禁用 async scheduling）：

| 路径 | 吞吐 | TTFT p95 |
|---|---|---|
| baseline（MetaX vendor） | **197.81 tok/s** | **51.80 ms** |
| candidate（M1 split-KV） | 147.25 tok/s | 72.94 ms |

**在这个形状上 M1 落后于 vendor 约 25%。** 这与 10-22 成对内核测试的结论一致
（短上下文窄 crossover，中长上下文与较大 batch 下明显落后 vendor）。0.17 上的
3.59× 是相对**项目自有 v7 内核**，不是相对 vendor，两者不可混用。

⚠️ 0.28 上尚未跑完整的 batch × seqlen 矩阵，以上只是一个形状的点，不能外推。
证据：`02_evidence/c500_v28_20261023/`。

### 0.28 上仍未完成

- 完整 batch × 序列长度矩阵与 0.17 的 vendor 对照
- 固定 batch 的 token-id 等价对照
- 0.17 上用同一修复复跑流式 smoke（当前修复只在 0.28 上验证过）
- vLLM 0.30 兼容

### 0.28 形状矩阵与 NP 扫描（2026-10-23 续）

Qwen3-8B（GQ=4，head_dim=128），`csrc_native/bench_e2e.py` 同步路径，
vLLM 0.28.0，C500 64 GiB。完整数据见 `docs/V1_5_028_MATRIX.md`，原始证据在
`02_evidence/c500_v28_20261023/matrix028/` 与 `.../np_sweep/`。

**先修了两个测量伪影**（否则数字不可用）：
1. `bench_e2e.py` 默认开 vLLM prefix caching，各档用同一批 prompt → 只有第 1 档
   付了完整 prefill，第 2 档起白拿缓存。已在 `bench_e2e.py` 默认关闭
   （`--enable-prefix-cache` 可打开）并写入结果 JSON。
2. M1 档内默认先跑 `m1_um` 再跑 `m1_um2`，生产模式 UM2 总是跑第二、被前一个的
   状态污染。已加 `--um {1,2}` 隔离。
   （`bench_e2e_fixed.py` 本来就写了 `enable_prefix_caching=False`，所以 10-22 的
   crossover 研究不受影响。）

**结果（prefix cache 关闭、UM2、每档独立进程）**

| 区间 | batch=1 | batch=16 | batch=64 | batch=128 |
|---|---|---|---|---|
| 短 KV（prompt≈20, decode 64） | −1.8% | −5.9% | +15.2% | +1.1% |
| 中 KV（prompt≈480, decode 64） | −13.0% | −5.0% | −15.0% | **−19.3%** |
| 长 KV（prompt≈960, decode 512） | −7.8% | −28.5% | −46.4% | **−46.1%** |

- 短 KV 区间差距在重复间方差内（batch=64 三次测得 +11.3% / −4.4% / +15.2%），
  **无法判定优劣**。
- 中 / 长 KV 区间**稳定落后**，batch 越大落后越多。

**NP 扫描（seqlen=1024，repeats=3 中位数）**

| NP | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| batch=16 vs vendor | −12.0% | −11.5% | −5.8% | **−2.2%** | −4.2% | −4.1% | −7.7% |
| batch=128 vs vendor | −18.4% | −17.7% | −17.6% | −19.7% | −19.3% | −24.2% | — |

- 当前启发式（`base = B×HKV` 推导 nparts）在 batch=16 时给出 NP=16，实际最优是
  NP=8 → **标定能多拿约 2 个百分点**。
- **但大 batch 标定也救不了**：batch=128 所有 NP 都在 −17.6% ~ −24.2%，曲线是平的。
  **大 batch 的差距来自内核本身**，与 Gate4 的内核级结论一致。

**两条必须写进材料的事实**
1. **0.28 上 v7 路径不派发**（`v7` 档 dispatch 只有 `vendor_direct`）→ 0.17 的
   "M1 vs v7 = 3.59×" 在 0.28 上无法复现，两组数字不可并列。
2. **在所有已测配置下 M1 都没有超过 MetaX vendor**，最好一档是 −2.2%（基本持平）。

### 0.28 上仍未完成

- 完整 batch × seqlen 矩阵与 0.17 的 vendor 对照
- 固定 batch 的 token-id 等价对照
- 0.17 上用同一修复复跑流式 smoke（当前修复只在 0.28 上验证过）
- NP 启发式按扫描结果标定（数据已在 `np_sweep/`，改动本身未做）
- vLLM 0.30 兼容

### 0.17 头条数字复测（2026-10-23 续）

在同一台 0.17 实例（MACA 3.5.3.20 / vllm-metax 0.17.0 / Qwen3-4B、Qwen3-8B）
上用当前代码重测 2026-10-13/10-17 那组 "M1 vs v7" 数字，每个模型 8 组
（max_tokens 256/1024 × prefix cache 开/关）。完整表见
`docs/V1_5_017_RECHECK.md`，证据在 `02_evidence/c500_017_recheck_20261023/`。

| 场景 | 原始记录 M1/v7 | 本次复测 | 结论 |
|---|---|---|---|
| Qwen3-4B b32×1024 | 3.59× | 3.54×（pc OFF）/ 3.59×（pc ON） | ✅ 复现 |
| Qwen3-4B b16×1024 | 2.76× | 2.67× / 2.75× | ✅ 复现 |
| Qwen3-8B b32×1024 | 3.49× | 3.39× / 3.41× | ✅ 复现 |
| Qwen3-8B b16×1024 | 2.86× | 2.76× / 2.80× | ✅ 复现 |
| Qwen3-4B b128×256 | 3.31× | **1.64×** | ❌ 不成立 |
| Qwen3-4B b64×256 | 2.13× | **1.21×** | ❌ 不成立 |
| Qwen3-8B b128×256 | 2.94× | **1.59×** | ❌ 不成立 |
| Qwen3-8B b64×256 | 2.20× | **1.33×** | ❌ 不成立 |

- **长解码（1024 token）的头条数字站得住**，偏差 < 6%。
- **短解码（256 token）那组已过时**：分母（v7）自己变快了约 1.9 倍
  （Qwen3-4B b128×256：v7 1375.59 → 2608.15），而 M1 基本没变
  （4554.69 → 4271.51）。`dec_kernel.cpp` 在 v1.3.0 之后被优化过，长解码路径上的
  v7 则没有（358.82 vs 原记录 359.82）。
- **prefix caching 在这批形状上几乎没有影响**（开/关差异 < 1.5%）：prompt 短、
  decode 长，prefill 占比很小。此前担心的"头条数字被 prefix cache 污染"不成立。
- **M1 相对 MetaX vendor 在 0.17 上同样是负的**（−9.6% ~ −21.6%），与 0.28 一致。

### exp 路径突破尝试与路线修正（2026-10-23 续）

Gate4 §八 写的下一步打法是"把 M1 的 online-softmax 重缩放换成 `expadd`"。本轮把它
做成了可证伪的实验，**结论是这条路线在端到端几乎不值钱**。

**先解码了 `expadd` 到底是什么**（实测 v7 的 IR）：`llvm.mxc.expadd.f32.i32(X, Y) = 2^X · 2^Y`，
一次硬件 exp 外加整数幂次缩放；编译器用它表达 `exp(a-b)`（把 `2^-b` 折进整数槽）和溢出保护
（先 `2^(x-24)` 再乘回）。v7 能拿到它，是因为它写 `__expf(sc[s] - m)`（自然域、减一个运行期
max）；M1 的 `exp2_fast` 是手写多项式，永远不会被折成 expadd。

**隔离探针**（`csrc_native/exp_probe.cu`，9 个指数实现的依赖链延迟）：

| 实现 | ns/exp | vs 现行 |
|---|---:|---:|
| **`exp2_fast`（M1 现行多项式）** | **2436** | 1.00× |
| `__expf(natural)`（v7 形态） | 1180 | 2.06× |
| **`__builtin_exp2f`（FA2 形态）** | **1084** | **2.24×** |
| `expf(v-m)` 精确版 | 1864 | 1.31× |

**关键**：当年的结论建立在函数名混淆上——"exp2f 是 libdevice 外部调用"对 `exp2f` 成立，
但 `exp2f` 与 `__builtin_exp2f` 是两个不同的函数，后者快 2.24 倍且精度更高。

**端到端 A/B（同实例同模型同进程结构，只换 `MXFA_EXP_MODE`）**：M1 只快 **0.5% ~ 1.5%**。
原因：M1 里各 jj、各迭代的指数相互独立，延迟被 ILP 掩盖，**指数不在关键路径上**。

**保留的改动**：`m1_kernel.cpp` 增加 `MXFA_EXP_MODE` 编译期开关（默认 1 = `__builtin_exp2f`），
热路径 5 处 `exp2_fast` 换成 `m1_exp2`；`build_m1.sh` 接受模式参数并保留两个 `.so` 供 A/B。
理由：更快（0.5~1.5%）、**更准**（1 ulp vs 1.5e-6 截断）、IR 少 993 次 `llvm.floor.f32`，
无代价。模式 0 保留可随时对照。

**路线修正：下一轮该攻跨 lane 归约，不是 exp。** IR 计数（M1）：`llvm.mxc.mov.shfl.i32`
**4231 处**（每个 score 元素约 4 次），v7 是 **0 处**（v7 用两阶段结构，指数阶段完全并行）。
三条候选与估计降幅见 `docs/V1_5_EXP_BREAKTHROUGH.md` §4。

⚠️ **Gate4 §八 的"下一步打法"已被本次实测证伪（端到端只值 1% 上下），需要更新。**

### 内核差距的根因：算法代差（已核实）

本轮把"为什么 M1 比官方慢"追到了根：**M1 用前张量核时代的算法（标量 FMA + 跨 lane
shuffle 归约），官方内核用张量核（MMA）算 QK^T，跨 lane 归约次数为 0。**

| | QK^T 算法 | 跨 lane 归约 |
|---|---|---|
| 官方 `MetaX-MACA/flashattn` xcore1000 split kernel | **MMA（82 处 TiledMma/partition_fragment）** | **0 处** |
| M1 `m1_kernel.cpp` | 标量 FMA（每 lane 8 元素） | **4231 次 `llvm.mxc.mov.shfl.i32`** |

三方交叉证据：源码（`xcore1000/flash_fwd_split_kernel.h`）、IR（同一编译口径下的指令计数）、
端到端（M1 在 0.17 / 0.28 的所有已测形状上落后官方 10% ~ 21%）。

**这条结论否掉了此前两条计划路线：**
1. "把 online-softmax 换成 expadd"（Gate4 §八）——已实测，端到端只值 0.5% ~ 1.5%，
   因为指数不在关键路径上；
2. "省掉跨 lane 归约的 shuffle 优化"——硬件的快速 `mov_shfl` 只有
   广播/上移/下移三个模式族（`0x150+k` / `0x111+k` / `0x101+k`），
   **没有 XOR 置换**，蝶形归约不可表达；用 BSM 版 `__shfl_xor_sync` 反而更慢。

**内核层因此只剩两条路**（详见 `docs/V1_5_KERNEL_GAP_ROOTCAUSE.md` §4）：
* **路线 A：用张量核重写 QK^T**——decode 阶段把同一 KV head 的 GQ 个 query head
  打包进 MMA 的 M 维（FA2 decode 的做法，McFlashInfer 的
  `get_heuristic_num_threads(group_size)` 就是这个思路）。这是唯一能追上/超过官方的路，
  但是数周级工程，不是补丁。
* **路线 B：承认内核不是竞争力来源**——把项目重心移到集成层（worker 进程接管、
  dispatch 证据链、形状守卫契约、公平对照矩阵），让 M1 成为"官方张量核之外
  可审计、可回退的补充路径"，由 dispatch 策略按形状选择。

### GQA 分组扫描与"能否赢"的定论（2026-10-23 续）

内核级对拍（`bench_c500_decode_paired.py`，vendor vs M1 多档 NP，9 轮随机交错，
随机物理页映射，q_heads=16 / head_dim=128 / kv_heads=16/GQ）：

| GQ | batch=1,S=512 | batch=16,S=512 | batch=16,S=2048 |
|---|---|---|---|
| 1 | 0.597× | 0.388× | 0.411× |
| 2 | 0.793× | 0.329× | 0.271× |
| 4 | 0.828× | 0.246× | 0.174× |
| 8 | 0.695× | 0.212× | 0.114× |

（数值是 M1/vendor，<1 表示 M1 更慢。）

**两条结构规律**：
1. **官方耗时随 GQA 分组变大而大幅下降**（batch=16/S=2048：0.201 → 0.048 ms，快 4.2×），
   因为它的 kBlockM=16 tile 把一次 K tile 读取分摊给同一 KV head 下的多个 query head；
2. **M1 耗时基本不随 GQA 变化**（0.490 → 0.422 ms），标量路径的成本与分组大小无关。

**⇒ 差距是 GQA 分组大小的单调函数，M1 在任何形状上都不赢。**
"�� HA / MQA 是 M1 生态位"的假设被证伪（即使在张量核最不擅长的 GQ=1，官方仍快 1.7× ~ 2.6×）。

**但 GQ=1 的扩展是正确可用的**：max_abs_error 6.1e-5 ~ 1.2e-4（fp16 量级）。
`m1_kernel.cpp` 新增 `MXFA_GQ_EXTRA` 编译开关（0 = 保持已发布 contract {2,4,8}；
1 = 额外允许 GQ=1，仅供测量）。**注意守卫在 kernel 与 binding 两处重复，
放宽时必须同时改**（split 入口与 cp 直通入口各有一份）。

**附带发现**：0.17 上 `VLLM_ATTENTION_BACKEND` 选 FLASHINFER / TRITON_ATTN 时，
**我们自己的 M1 split 内核没有被选中**（dispatch 事件是 `native_decode` 而不是
`m1_split_decode`），只有 FLASH_ATTN 档才派发 M1。这是插件 dispatch 策略与 vLLM
backend 选择耦合导致的问题，需单独定位。

### 张量核 KV 分片：缺陷根因已定位并修复（2026-10-23 续）

上一轮留的"per-split 最大值不可复现"已经查清，根因是**一行越界写**：
`mma_decode_kernel.cpp` 发布每分片的 softmax 统计量时用的是
`if (lp != nullptr && lane < 16)`，而 `cq` 取 0..15、`GQ` 只有 {1,2,4,8}，
`cq >= GQ` 的 lane（其 Q 片段被清零，统计量恒为 `m=0, l=256`）
会把 `lp[cq*4]` 写到**下一个 slot** 的开头；slot 之间的并发写构成竞态，
所以**每次运行被破坏的 slot 集合都不同**。最后一个 slot 的越界还会越过
整个 scratch 张量末尾。

修复两处：发布统计量加 `cq < GQ` 守卫；分片范围用 `tile_hi` 而不是 `ntiles`
（后者会让分片重复计算属于下一个分片的 tile）。

修复后：8 个 slot 的 per-split (m, l) 全部精确，合并输出对 fp32 参考的误差
从 **2.99e-2 降到 6.81e-5**（与不分片路径的 6.10e-5 同量级）。

性能（`NWARP=2 + splits=8`）：batch=1/S=512 **1.00x vendor（持平）**；
batch=1/S=2048 仍慢约 1.28x，batch=16/S=2048 仍慢约 3.84x。
原型首次在 C500 上于该短 KV shape 追平官方内核。
接线：`MXFA_MMA_SPLITS` 环境变量（默认关闭），`MXFA_NWARP` 默认 2。
细节见 `docs/V1_5_MMA_KV_SPLIT.md`，证据见上层工作区
`02_evidence/c500_mma_split_20261023/`。

### 张量核 HD=64/128 扩展与高轮数 profile（2026-10-24，算子级）

本节的 HD=64/128 通用 sweep 使用 `kv_heads=4`，用于算子级研究和
profile 工具验证；它不能直接代表实际 `kv_heads=8` 的 Qwen3-4B。

- ✅ HD=64 完成 C500 真实扫参：`GQ={1,2,4,8}`、`batch={1,2,4}`、
  `KV={128,512,2048,4096}`、`splits={1,2,4,8}`，共 48 个 shape，
  100 轮复测；所有输出 finite，最高绝对误差为 `2.4414e-4`。
- ✅ HD=64 高轮数复测保留 28 个达到至少 5% 相对 vendor 收益的 MMA 点。
  最好点为 `GQ=2, batch=1, KV=128, split=4`，相对延迟下降约
  `29.41%`；按 KV 长度统计，`KV=128/512/2048/4096` 分别有
  `12/10/6/0` 个候选点。
- ✅ HD=128 完成同矩阵规模的 C500 100 轮复测：70 个 shape，
  所有输出 finite，最高绝对误差为 `2.4414e-4`；保留 9 个达到至少
  5% 收益的 MMA 点，全部位于 `KV=128/512`，没有把长 KV 的噪声收益
  写进 profile。
- ✅ 生成高轮数精确 profile：HD=64 为 48 个 vendor 点和 28 个 MMA 点，
  HD=128 为 70 个 vendor 点和 9 个 MMA 点；两者合并为
  `155` 个精确 shape/backend 点，其中 `37` 个 MMA 点。
- ✅ `scripts/build_mma_profile.py` 与 `scripts/merge_mma_profiles.py`
  已通过本地测试；合并脚本拒绝环境不一致和重复 shape/backend 点，
  不做邻近 shape 外推。
- ⚠️ 这些 profile 是 C500 算子级实验配置，不是默认发布配置。HD=64
  没有匹配的真实模型 checkpoint，因此不能称为 vLLM 模型级 E2E 加速；
  旧 HD=128 profile 的 `kv_heads=4` 与 Qwen3-4B 不匹配，不能继续作为
  该模型的有效 auto-profile 证据。正确 `kv_heads=8` 的 Qwen3-4B 复核只
  保留在下方的精确 KV=128 点。

复现工具：

```bash
python scripts/build_mma_profile.py \
  --input ../02_evidence/c500_mma_hd64_recheck_20261024.json \
  --output ../02_evidence/c500_mma_profile_hd64_recheck_20261024.json

python scripts/build_mma_profile.py \
  --input ../02_evidence/c500_mma_hd128_recheck_20261024.json \
  --output ../02_evidence/c500_mma_profile_hd128_recheck_20261024.json

python scripts/merge_mma_profiles.py \
  --input ../02_evidence/c500_mma_profile_hd64_recheck_20261024.json \
         ../02_evidence/c500_mma_profile_hd128_recheck_20261024.json \
  --output ../02_evidence/c500_mma_profile_full_recheck_20261024.json

python scripts/build_mma_profile.py \
  --input ../02_evidence/c500_mma_hd128_hkv8_qwen3_recheck_20261024.json \
  --output ../02_evidence/c500_mma_profile_hd128_hkv8_qwen3_recheck_20261024.json
```

研究到实验的映射见 `docs/V1_5_RESEARCH_20261024.md`。split/combine 独立成本、
更深预取、HD=64 专用 dispatch 等工作保留为后续研究，不属于本轮收尾，也
没有进入稳定发布承诺。

### NWARP=3 combine 实验（2026-10-24）

- ✅ 将 `NWARP>2` 的 warp partial 从“只合并相邻两个 warp”改为完整
  compile-time warp reduction；默认 `NWARP=2` 分支保持原有实现。
- ✅ C500 编译出 `mxmmadec_w3.so`，HD=128 的
  `GQ={4,8}`、`batch={1,2,4,16}`、`KV={512,2048}` 共 16 个 shape
  完成 100 轮复测；所有输出 finite，最高绝对误差 `2.4414e-4`。
- ✅ HD=64 的 48 个 shape 完成 100 轮复测，保留 30 个至少快 5% 的
  MMA 点；按 KV 长度为 `128/512/2048/4096 -> 12/10/8/0`。
- ✅ 额外对 HD=128、GQ=1/2 的 8 个 shape 做 100 轮 stress，全部 finite，
  最高绝对误差 `2.4414e-4`。
- ⚠️ `NWARP=3` 在长 KV 上比 `NWARP=2` 的 MMA 自身耗时约低 15%--20%，
  但已测 HD=128 长 KV 仍未超过 MetaX vendor；它是研究变体，不替换默认
  `NWARP=2`，不进入当前 auto profile。

### 双缓冲 W2-W6 对照与 W6 精确 profile（2026-10-24）

- ✅ 在同一进程中交错对比 `NWARP=2/3/4/5/6` 双缓冲变体，HD=64
  初筛覆盖 135 个 shape，所有输出 finite；达到至少 5% 相对 vendor
  收益的 shape 数为 `W2=9、W3=15、W4=19、W5=20、W6=23`。
- ✅ W5/W6 各完成 90 个 shape、每个 shape 100 轮复测；W6 有 20 个
  shape 达到 5% 门槛，最大绝对误差为 `1.2207e-4`。
- ✅ 只把 11 个逐点完成重复性检查的 HD=64 W6 shape 写入开发 profile，
  每个 MMA 点都绑定 `nwarp6` 和 `mxmmadec_w6db.so`，adapter 不匹配时
  回退 vendor。
- ⚠️ HD=128、NWARP=4、双缓冲的静态 shared-memory 需求为
  `78,336 B`，超过 C500 的 `65,536 B` 上限；该配置不能 launch。
- ⚠️ W6 仍是开发候选，不替换默认 kernel，不做邻近 shape 外推，也不进入
  发布版本。详见 `docs/V1_5_WARP_PROFILE_20261024.md`。

### HD=128 真实 vLLM profile 复核（2026-10-24）

- ✅ `integrations/vllm/smoke_generate.py` 新增 `--prompt-tokens`，通过
  tokenizer 生成精确长度的 `prompt_token_ids`；新增
  `mma_profile_dispatch_verified`，将“候选桥接有事件”“MMA 实际派发”
  和“profile 精确命中”分成三个 verdict。
- ✅ harness 输出保存 `MXFA_MMA_DECODE`、profile 路径及 SHA256、实际 `.so`
  路径及 SHA256，避免只凭启动参数推断二进制身份。
- ✅ C500 / PyTorch `2.8.0+metax3.5.3.9` / vLLM `0.17.0` / Qwen3-4B /
  FP16 / 精确 127-token prompt / 生成 6 token 的真实请求成功。当前 profile
  与实际 Qwen3-4B 的 `kv_heads=8`、page size 16、NWARP=2 一致；精确
  `KV=128, GQA=4, head_dim=128, batch=1` 算子点为 vendor `0.046592 ms`、
  MMA `0.043520 ms`、split=4，MMA 延迟低约 6.6%。
- ✅ 该真实请求共记录 396 个 dispatch 事件：72 个
  `vendor_prefill_or_blocked`、36 个精确 profile 命中的 `mma_split_decode`
  （全部 `fallback=false`、`kv_splits=4`），以及 288 个未命中精确 profile
  后回退的 `vendor_direct`。这证明首个对应 decode shape 在真实
  Qwen3-4B/vLLM 0.17 路径执行 MMA；不代表所有生成步都由 MMA 执行，也不
  代表端到端吞吐提升。
- ⚠️ 先前记录的 Qwen3-4B `KV=128/512, split=8` auto-profile 命中，使用了
  `kv_heads=4` 的通用算子 profile，与 Qwen3-4B 实际 `kv_heads=8` 不符。
  这些旧模型级命中结论已被最新严格复核取代；相关原始记录保留为历史调试
  数据，不作为 Qwen3-4B 模型级证据。
- ⚠️ 目前没有经正确 `kv_heads=8` profile 标定的 Qwen3-4B `KV=512` MMA
  点；该长度不得宣称已命中 MMA。候选/基线短请求文本也不替代内核级数值
  对拍。
- ⚠️ 先前 Qwen3-0.6B 的 512-token 请求没有命中 W6，不是接线失败：
  Qwen3-0.6B 是 `head_dim=128、GQA=2`，而 W6 开发 profile 只包含
  `head_dim=64`，该形状不可能精确匹配。该请求的 dispatch 已核实为
  prefill vendor + decode vendor。
- ⚠️ 当前实例可用的 Qwen3-0.6B、4B、8B 以及 PaddleOCR-VL checkpoint
  都是 `head_dim=128`；没有合适的 HD=64 因果语言模型，因此 W6 仍只有
  算子级证据，暂不宣称真实 vLLM 模型级 W6 命中。

v1.5.0 的权威边界与发布复核见
`docs/V1_5_RELEASE_VALIDATION.md` 和 `docs/EVIDENCE.md`。
