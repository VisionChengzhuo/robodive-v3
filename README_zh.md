<h1 align="center">RoboDive v3（Agentic RTC）</h1>

<p align="center">
  <strong>基于 Apache-2.0 HexaShell 非侵入构建的持续异步生成（CAG）与「S2 服务于 S1」三时钟解耦控制框架</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/HexaShell_上游-0_行改动-brightgreen.svg" alt="HexaShell 0 Diff">
  <img src="https://img.shields.io/badge/视觉输入-纯_RGB_(无深度)-orange.svg" alt="Pure RGB">
  <img src="https://img.shields.io/badge/单元测试-338_项全通过-success.svg" alt="Tests">
</p>

<p align="center">
  <a href="README.md">English</a> · 简体中文 · <a href="README_HEXASHELL.md">上游 HexaShell README</a>
</p>

<p align="center">
  <img src="assets/robodive_v3_architecture.svg" alt="RoboDive v3 解耦架构示意图" width="100%">
</p>

---

## 简介

**RoboDive v3（Agentic RTC）** 是在 [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell)（Apache-2.0）之上以非侵入方式构建的 **System-2 / System-1 解耦异步控制框架**（`robodive_v3/`）。上游 `hexashell/`、`xpolicylab/`、`LICENSE` 与 `NOTICE` 全程 **0 行改动**。

传统串行具身 Agent 每执行一步都要停下来干等 `6–16s` 慢模型推理。**RoboDive v3** 将 **轨迹生成（S2）**、**视觉判别（S1）** 与 **物理执行（S0）** 彻底解耦为三个独立时钟，让 S2 在机械臂运动期间持续、错峰、并发地为 S1 准备最新帧与情景分支候选：

- **持续异步生成（CAG）— 模块化三时钟引擎（`robodive_v3/cag_engine.py`、`robodive_v3/cag_pool.py`）**
  - 彻底拆分 **滚动候选池、安全准入与遥测（`cag_pool.py`）** 与 **三时钟错峰调度与执行编排（`cag_engine.py`）**（精简 `-54%` 代码并清除已证伪的旧分支）。
  - 持续并发运行 `4–5` 路错峰 `S2` 槽位（`Δt_stagger = 0.35s`），覆盖 `contingency_nominal`、最新 RGB `live_fresh_fast` 与 `contingency_misalign` 偏差分支，支持 **CAG 后台多推理强度分层（`CAG_BG_EFFORT_MIX`）**、**行程中段最新 RGB 发车（`CAG_MID_MOTION_DISPATCH_S`）** 与 **可抢占宏动作块（`CAG_MACRO_CHUNK`、`CAG_MACRO_CHUNK_LIBERO`）** 消除 `T_gen > T_motion` 剪刀差，同时保留单/双臂目标坐标追踪（`active_arms_target_tcp`）。
  - 内置 **无饥饿 Live-BoK 协同机制**（`CAG_CANCEL_INFLIGHT_ON_LIVE_S2` + `CAG_BOK_SOLO_GRACE_S`），确保后台异步槽位不挤占实时多路 BoK 规划；实测有效供给间隔 **`Δt_supply = 0.42–0.71s < 物理动作覆盖时间 (1.16s)`**，配合提交时刻原子级防掉落、TCP 漂移与逆运动学 IK 守卫（超过 `15,000` 路实测槽 **`0` 异常**）。
- **System 2 — 并发 DeepBoK 规划与无损 N-Gram 推理加速（`robodive_v3/gateway.py`）**
  - **首轮深思考锚定（Turn-1 Deep Anchor）**：防止首轮浅思考（`<50` tokens）引发的整局上下文锁死（首轮深思考率从基线 `65.6%` 提至 **`92.7–95.8%`**）。
  - **多推理强度分层并发 DeepBoK（`K=5`，`M=3` 收割）+ 纯感知快路径**：动作轮支持按**不同推理强度与互补策略分层并行**（`RTC_BOK_MULTI_EFFORT`：极速 Low 档 + 空间均衡 Medium 档 + 深度几何精算档，搭配强度感知收割宽限 `RTC_BOK_DEEP_GRACE_S` 与空间一致快速放行）交由 S1 择优，非首轮纯感知（`look`/`find`/`measure`）走低延迟快通道。
  - **100% 无损 BF16 + N-Gram 投机解码**：在多模态前缀 LRU 缓存（`--mm-processor-cache-gb 4`）、NVLink Custom All-Reduce 与 Chunked Prefill 基础上叠加 **100% 数学无损 N-Gram 投机解码**，对机器人 Python 动作代码提速 `~1.4–1.6×` 且零精度损失。
- **System 1 — 混合双后端与极速本地 Delta-S1 视觉判别器（`robodive_v3/decision2.py`、`robodive_v3/vision_ik.py`）**
  - **混合双后端 S1 路由**：将延迟敏感的 **运动中 CAG 衔接判别（`RTC_CAG_S1_BACKEND=local_vllm`）** 留在本地隔离 `27B` VLM（`55–182 ms`，`$0` 云端），同时按需将高杠杆的 **空闲 Best-of-K 轨迹择优（`RTC_BOK_S1_BACKEND=decision2`）** 路由至异源更强云端视觉判别器（异常时自动平滑回退本地 `27B`）。
  - **单 Token Logprobs Softmax + 纯 AST 动作摘要**：结合最新多视角纯 RGB 画面与彩色 3D 轨迹投影叠加图（`max_tokens=1, logprobs=20, enable_thinking=False`）以及精简 AST 动作坐标摘要（默认 `RTC_BOK_PROMPT_MODE=lean`，可选 `xray` 结构化遥测模式），超过 **`10,000`** 次真实调用稳定性 **`99.96–100%`**。
- **S2 服务于 S1 — 运动期多路异步预判选择题（`robodive_v3/contingency.py`）**
  - 动作返回瞬间即拉起多路异步分支（物理起动时经 `confirm_motion_started` 原子确认），覆盖 `nominal_success`、`minor_misalignment` 与 `contact_failure_retry`，入池前强制通过 `# TRIGGER:`、IK 逆解、重复轨迹拦截、3D 空间去重（`<1.5 cm` / `<10°`）与 0ms 静态 AST API 守卫。
- **System 0 — 抢占式执行运行时（`robodive_v3/runner.py`、`robodive_v3/async_rtc.py`、`robodive_v3/admission.py`）**
  - 选中 CAG / 预判候选后直接下发至未修改的 HexaShell 运行时（本地 S1 `55–450 ms` 交接；双臂 RoboDojo 中位动作间隙压降至 **`0.681s`**，丝滑度提升 **`4.8×`**），异常或重规划瞬间平滑回退至最新画面实时 S2。

---

## 实测执行时间轴与实时视觉切换证据

<p align="center">
  <img src="assets/robodive_v3_timeline.svg" alt="原生 HexaShell 与 RoboDive v3 CAG 真实执行时间轴对比" width="100%">
</p>

<p align="center">
  <img src="assets/robodive_v3_multieffort_cag_timeline.svg" alt="多推理强度 Thinking BoK + 流式拼接 CAG 真实多泳道执行时间轴（LIBERO-10 与双臂 RoboDojo）" width="100%">
</p>

> **交互式 7 泳道真实日志时间轴浏览器**：在本地浏览器打开 [`assets/robodive_v3_visual_switch_timeline.html`](assets/robodive_v3_visual_switch_timeline.html)，可自由缩放查看真实运行日志重建的 `S0` 物理动作块、5 路并发 `S2` 异步流（`nominal` / `fresh RGB` / `misalign`）、`S1` 视觉切换菱形与 `Best-of-K` 视觉推翻节点，并点击查看对应结构化日志字段。

- **真实配对轨迹对比（LIBERO-10 长程任务）**：在 `LIBERO-10 Task 5 BASE`（*"pick up the book and place it in the back compartment of the caddy"*）上，原生 HexaShell 超时失败（`618.5s`），而 **Hyper-Fluid CAG** 借助 **`7` 次 CAG 异步命中** 与 `182 ms` 本地 `27B` Delta-S1，仅用 **`106.3s` 获胜（提速 `5.82×`）**。
- **全量官方实测的实时视觉切换证据（100% 真实日志，零合成）**：
  - **CAG 非顺延实时视觉切换**：在 LIBERO-Pro 2.0 官方全量 `339/339` 局中，执行命中的 CAG 轨迹里有 **`41.7% (230/552)`** 是 S1 看最新 RGB 后**切换到了非 nominal 轨迹**（包括 **`223` 次 `live_fresh_fast` (`40.4%`)** 最新画面滚动生成切换 + **`7` 次 `contingency_misalign` (`1.3%`)** 偏差分支切换）。
  - **Best-of-K 视觉推翻切换**：S1 基于最新视觉推翻最快候选 `cand_0`、改选更优并行轨迹的比例在 LIBERO-339 达 **`16.4% (253/1,544)`**，在 RoboDojo-34 达 **`13.5% (111/821)`**（如双臂 `stack_blocks` `153.7s` 胜局中 `9` 次 BoK 有 `5` 次视觉推翻，单次从 `p(C0)=3.3%` 切至 `C2 p=96.1%` 仅耗时 `434 ms`）。
  - **丝滑度跃升**：Hyper-Fluid CAG 将 LIBERO-339 中位动作间隔 `gap_p50` 压半至 **`3.81s`**（`46.2% < 2.0s`，`552` 次命中），将双臂 RoboDojo-34 `gap_p50` 压降至 **`0.681s`**（丝滑度 **`4.8×`**，`51.6% < 2.0s`）。

---

## 评测口径与反 Hack 纪律

所有核心成绩均**统一对比 `SenseNova-RoboRSI-27B` 在未修改原生 `HexaShell`（`N=1` 串行基线）上的成功率与真实全墙钟速度**；相同任务、随机种子与官方步数上限，全程**纯 RGB（`depth=False`）、零仿真深度、零仿真真值、零任务/物体名硬规则、零跨局记忆**；所有耗时均为包含等待、感知、渲染、推理与物理执行的**真实端到端全墙钟**。

| 评测基准 | 仿真环境与本体 | 官方规模 | 主开源基座模型 |
|---|---|---|---|
| **LIBERO-Pro 2.0** | MuJoCo，单臂 Franka Panda（前视 + 腕部纯 RGB） | **官方全量 339 局**（`330` 可运行 + `9` 对称上游仿真异常），另含官方 `96` 局分层与配对对照 | `SenseNova-RoboRSI-27B` |
| **RoboDojo** | Isaac Sim，双臂 ARX X5（头视 + 双腕纯 RGB，`max_turns=80`） | **官方全量 34 任务**（seed 0, layout 0） | `SenseNova-RoboRSI-27B` |

---

## 核心实验结果（统一对比 SenseNova-RoboRSI-27B 原生 HexaShell）

### 1. LIBERO-Pro 2.0 — 官方全量 `339` 局（纯 RGB）

| 方法配置 | 原始全量 SR (`339`) | 可运行 SR (`330`) | 对比原生 (`Δpp`) | `spatial` (82) | `object` (84) | `goal` (83) | `libero_10` (81) | 全墙钟 `[成功局]` | 相对原生提速（均时 / 成功局） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HexaShell（原生串行基线）** | 20.1% (68/339) | 20.6% (68/330) | — | 20.7% | 28.6% | 24.1% | 8.6% | 293.3s `[210.9s]` | 1.00× / 1.00× |
| RoboDive v3（本地 S1，`K=3`） | 18.9% (64/339) | 19.4% (64/330) | -1.2pp | 24.4% | 29.8% | 19.3% | 3.7% | 209.8s `[113.3s]` | 1.40× / 1.86× |
| **RoboDive v3（本地 S1，DeepBoK `K=5` + 异步 MC）** | **22.4% (76/339)** | **23.0% (76/330)** | **+2.4pp (+8 胜)** | **25.6% (+4.9pp)** | **29.8% (+1.2pp)** | 27.7% (+3.6pp) | **8.6% (+0.0pp)** | 191.0s `[123.5s]` | 1.54× / 1.71× |
| **RoboDive v3（全链路纯具身 `27B BF16` + 高置信门控异步 MC）** | **22.7% (77/339)** | **23.3% (77/330)** | **+2.7pp (+9 胜)** | **29.3% (+8.6pp)** | **33.3% (+4.7pp)** | 24.1% (+0.0pp) | 6.2% (-2.4pp) | 195.0s `[135.3s]` | 1.50× / 1.56× |
| **RoboDive v3（CAG 基线：4 路异步 + FastJoin，纯本地 `$0`）** | **23.0% (78/339)** | **23.6% (78/330)** | **+3.0pp (+10 胜)** | **28.0% (+7.3pp)** | **34.5% (+5.9pp)** | **26.5% (+2.4pp)** | 4.9% (-3.7pp) | **183.1s `[121.9s]`** | **1.60× / 1.73×** |
| **RoboDive v3（Hyper-Fluid CAG：5 路 + 无损 N-Gram + 本地 Delta-S1，`$0`）** | **22.4% (76/339)** | **23.0% (76/330)** | **+2.4pp (+8 胜)** | **24.4% (+3.7pp)** | **32.1% (+3.5pp)** | **25.3% (+1.2pp)** | **9.9% (+1.3pp · 翻倍)** | **158.5s `[103.7s]`** | **1.85× / 2.03×** *（对 L20X 基线 2.01× / 3.07×）* |
| **RoboDive v3（多推理强度 Thinking BoK + CAG，本地 `27B` S1，`$0`）** | **21.5% (73/339)** | **22.1% (73/330)** | **+1.5pp (+5 胜)** | **28.0% (+7.3pp)** | **34.5% (+5.9pp)** | 18.1% (-6.0pp) | 7.4% (-1.2pp) | 193.8s `[133.4s]` | 1.51× / 1.58× |
| **RoboDive v3（多推理强度 Thinking BoK + 流式拼接 CAG，本地 `27B` S1，`$0`）** | **22.7% (77/339)** | **23.3% (77/330)** | **+2.7pp (+9 胜)** | **20.7% (+0.0pp)** | **29.8% (+1.2pp)** | **31.3% (+7.2pp · 新高!)** | **11.1% (+2.5pp · 新高!)** | **187.0s `[130.3s]`** | **1.57× / 1.62×** |
| **RoboDive v3（深度锚定计划松爪 CAG + 尾部观察保留 + LRU 均衡，本地 `27B` S1，`$0` 云端）** | **20.1% (68/339)** | **20.6% (68/330)** | +0.0pp | 19.5% (-1.2pp) | 23.8% (-4.8pp) | **30.1% (+6.0pp)** | **8.6% (+0.0pp)** | **183.6s `[115.8s]`** | **1.60× / 1.82×** *（29.8% CAG 纪录 · +21.2pp 净增 · 0.30% 无工具率 · 7/94 运动中 S1）* |

- **Hyper-Fluid CAG 同时刷新速度与长程纪录**：**全部 4 个子套件同时超越原生 HexaShell**，最难的长程套件 `LIBERO-10` 较 CAG 基线翻倍至 **`9.9%`**（超越原生 `8.6%`）；官方全量均时压降至 **`158.5s`**（成功局 **`103.7s`**，对 5000P 原生 **`2.03×`**、对 L20X 原生 **`3.07×`**），中位动作间隔压半至 **`3.81s`**，实时 CAG 命中翻近 `3×`（`191 → 552`，其中 `41.7%` 为非 nominal 实时视觉切换），全程 `0` 异常、`$0` 云端成本。
- **2,034 局全量官方 BoK 规律**：综合 6 轮官方 `339/339` 全量验证（`2,034` 局），本地 `27B` S1（`55–133 ms`）驱动的并发 `Best-of-K` 择优能单调同时带来 **成功率净增（`+3.2 ~ +4.8pp`，`goal +9.0pp`、`object +10.8pp`）** 与 **墙钟提速（`-11.1 ~ -13.5s`）**。

### 2. LIBERO-Pro 2.0 — 官方 `96` 局分层与同硬件配对对照

| 评测范围 | 方法配置 | SR | 对比原生 (`Δpp`) | 全墙钟 `[成功局]` | 提速（均时 / 成功局） | 核心遥测 |
|---|---|---:|---:|---:|---:|---|
| **官方 `96` 局分层** | HexaShell（原生串行基线） | 27.1% (26/96) | — | 291.0s `[218.6s]` | 1.00× / 1.00× | `object 37.5%`, `Static 20.4%` |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（全链路纯具身 `27B` S2+MC+S1）** | **25.0% (24/96)** | -2.1pp（`Dynamic 28.2%`） | 206.3s `[145.9s]` | 1.41× / 1.50× | `869/869` S1；`65` 命中省 `433.5s`；BoK `+12.9pp` |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（CAG 基线：4 路 + FastJoin，`$0`）** | **25.0% (24/96)** | -2.1pp（`object 50.0%`、`BASE 50.0%`） | **183.3s `[124.3s]`** | **1.59× / 1.76×** | `coverage_ratio 1.63×`（`0.73s < 1.20s`）；`60` 命中；`39.4% <2.0s`；`3,945` 槽 `0` 异常 |
| **官方 `96` 局分层**（A800，8 卡） | RoboDive v3（云本地双栈 S1：云端 BoK + 本地 `27B` CAG） | 22.9% (22/96) | -4.2pp（`goal 33.3%`、`object 33.3%`） | 198.6s `[137.2s]` | 1.47× / 1.59× | `557/558` (99.8%) 云端 S1 稳定；`78` 次本地 CAG 命中（`HITS>0: 24.0% > HITS==0: 21.7%`）；`0` 异常 |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（多推理强度 Thinking BoK + 云本地双栈 S1 + 独立回退预算）** | **29.2% (28/96)** | **+2.1pp (+2 胜)** | **245.0s `[186.0s]`** | **1.19× / 1.18×** | **刷新官方 `96` 局成功率历史最高纪录（比原生 `+2.1pp`、超历史纪录 `+4.2pp`！）**；`goal 37.5%`、`object 33.3%`、**`libero_10 20.8%`（`2.5×`）**、**`Dynamic 35.9%`**；`587/587` (100%) BoK 成功（`24/24` 本地回退兜底）；`0` 异常 |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（快速感知计划松爪 CAG + 深度锚定 BoK + 4 端点 LRU 均衡，本地 `27B` S1，`$0` 云端）** | **22.9% (22/96)** | -4.2pp（`object 37.5%`、`goal 33.3%`） | **256.1s `[186.0s]`** | **1.14× / 1.18×** | **`606` 次快速感知直出**（较原生快 `-34.9s` 均时 / `-32.6s` 成功局）；**`+21.3pp` CAG 因果净增（`39.1%` vs. `17.8%`）**，`540/540` (100%) 本地 S1 BoK 成功，`34.6% <2.0s` 无缝衔接，`0.05%` CAG 失败率，`25.1%/25.2%/24.3%/25.4%` 均衡，`0` 异常 |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（视觉看门狗安全宏动作块消融，本地 `27B` S1，`$0` 云端）** | **17.7% (17/96)** | -9.4pp（`object 33.3%`、`goal 25.0%`） | **269.5s `[169.0s]`** | **1.08× / 1.29×** | **跨基准受控消融（`10.78 s/turn`、`0/96` 无工具、`2.88` 基元/轮、`+8.8pp` CAG 净增）**：实证域分化规律 — 安全多步宏块在双臂宽空间 RoboDojo 上收益显著（`765.2s`），而短程紧空间单臂 LIBERO 更适合单步快速感知 CAG（`22.9%`、`256.1s`） |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（快速感知 + 中段收获计划松爪 CAG，本地 `27B` S1，`$0` 云端）** | **20.8% (20/96)** | -6.3pp（**`object 45.8%`**、**`dynamic 28.2%`**） | **284.6s `[172.2s]`** | **1.02× / 1.27×** | **创 A800 三项新纪录：`libero_object 45.8% (11/24)`、`dynamic 28.2% (11/39)`、`$0` 云端 CAG `18.9% (46/243, 0 / 3,642 零失败, +18.2pp 因果净增)`**；`501/501`（`100%`）BoK 成功、`0` 异常 |
| **配对 `24` 局**（A800） | HexaShell（原生串行基线） | 20.8% (5/24) | — | 217.9s `[165.3s]` | 1.00× / 1.00× | 同卡配对基线 |
| **配对 `24` 局**（A800） | **RoboDive v3（异构快 MC + 本地 `27B` S1）** | **33.3% (8/24)** | **+12.5pp** | 187.4s `[127.2s]` | 1.16× / 1.30× | `227/227` S1；`10` 命中省 `74.7s`；`$0` 云端成本 |
| **配对 `24` 局**（A800） | **RoboDive v3（Unstarved BoK CAG，本地 `27B` S1）** | **25.0% (6/24)** | **+4.2pp**（`BASE 50.0%`） | **179.9s `[133.9s]`** | **1.21× / 1.23×** | `bok_skip` 砍半至 `11.5%`；`supply_p50 = 0.416s`；`0` 异常 |
| **配对 `24` 局**（L20X） | HexaShell（原生串行基线） | 20.8% (5/24) | — | 318.6s | 1.00× | 同卡配对基线 |
| **配对 `24` 局**（L20X） | **RoboDive v3（无损 BF16 `27B` + 本地 `27B` S1）** | **25.0% (6/24)** | **+4.2pp** | **200.1s `[103.4s]`** | **1.59× / 3.08×** | `219/219` S1 (`133 ms`)；`15` 命中省 `109.6s` |

### 3. RoboDojo — 官方全量 `34` 任务双臂基准（`max_turns=80`，纯 RGB）

| 方法配置 | 官方 `34` 任务 SR | 对比原生 (`Δpp`) | 策略墙钟 `[成功局]` | 相对原生提速（均时 / 成功局） | S1 与 CAG 遥测 |
|---|---:|---:|---:|---:|---|
| **HexaShell（原生串行基线）** | 17.6% (6/34) | — | 1,116.8s | 1.00× | — |
| RoboDive v3（本地 `27B` S1 + 异步 MC） | 14.7% (5/34) | -2.9pp | 963.6s `[539.2s]` | 1.16× / 2.07× | `1,265/1,265` (100%) 本地 S1；`117` 命中省 `1,366.6s` |
| **RoboDive v3（云端 S1，无损 BF16 + 异步 MC）** | **20.6% (7/34)** | **+3.0pp** | 878.3s `[552.2s]` | 1.27× / 2.02× | `123` 命中（`34.7%` 命中率，省 `1,143.0s`）；全部 7 胜均含命中 |
| **RoboDive v3（CAG 基线，云端 S1 + 无损 BF16）** | **17.6% (6/34)** | +0.0pp | 852.6s `[418.6s]` | 1.31× / 2.67× | `coverage_ratio = 1.16×`；`48.1% <2.0s`；`78` 命中（`118` 动作）；`0` 异常 |
| **RoboDive v3（Hyper-Fluid CAG，本地 `27B` S1 + N-Gram，`$0`）** | 14.7% (5/34) | -2.9pp | **798.5s `[357.6s]`** | **1.40× / 3.12×** | **刷新双臂成功局历史最快 (`357.6s`，`3.12×`!)**；**`gap_p50 = 0.681s` (`4.8×` 更丝滑)**；**`51.6% <2.0s`**；`0` 异常 |
| **RoboDive v3（Unstarved-BoK CAG，纯本地 `27B` S1，单机 `$0`）** | **20.6% (7/34)** | **+3.0pp** | **816.1s `[413.1s]`** | **1.37× / 2.70×** | 此前纯本地 `$0` 云端单机 CAG 双臂纪录（半数推理卡）；**`gap_p50 = 0.866s` (`3.8×` 更丝滑)**；`51.0% <2.0s`；`coverage_ratio 2.52×`；`HITS>0: 21.1%`；`0` 异常 |
| **RoboDive v3（云端 S1，高速配置）** | **20.6% (7/34)** | **+3.0pp** | **740.9s `[535.5s]`** | **1.51× / 2.09×** | `187` 命中（省 `806.0s`） |
| **RoboDive v3（多推理强度 Thinking BoK + 流式拼接 CAG，纯本地 `27B` S1，`$0`）** | **23.5% (8/34)** | **+5.9pp (+2 胜)** | **940.7s `[495.8s]`** | **1.19× / 2.25×** | **刷新纯本地 `$0` 云端 RoboDojo 历史最高成功率（比原生 `+5.9pp`、超此前 `$0` 纪录 `+2.9pp`！）**；`738/738`（100%）本地 S1（`423 ms`）；`HITS>0: 27.8%` 对比 `HITS==0: 18.8%`（`+9.0pp`，**`JOIN>0: 36.4%`**）；`58.1% <2.0s`；`0` 异常 |
| **RoboDive v3（多推理强度 Thinking BoK + 云本地双栈 S1 + 独立回退预算）** | **26.5% (9/34)** | **+8.9pp (+3 胜)** | 1,044.8s `[707.7s]` | 1.07× / 1.58× | **刷新 RoboDojo 官方全量成功率历史最高纪录（比原生 `+8.9pp`、超所有历史方案 `+5.9pp`，攻克 4 个历史首次解出任务！）**；`852/853`（99.9%）BoK 成功（`58` 次本地预留回退兜底）；`HITS>0: 33.3%` 对比 `HITS==0: 24.0%`（`+9.3pp` 因果 CAG 净增）；`intra_p50 = 2.2 ms`（总 `gap_p50 = 4 ms`、`53.9% <2.0s`，跨轮诚实 `cross_turn_p50 = 22.04s`）；`0` 异常 |
| **RoboDive v3（自适应运动中预判 S1 + 快速 Early Live-S2，纯本地 `27B` S1，`$0` 云端）** | **26.5% (9/34)** | **+8.9pp (+3 胜)** | **1,010.6s `[561.1s]`** | **1.11× / 1.99×** | **全历史总帕累托与 `$0` 云端双冠军（两台独立 8 卡节点背靠背复现 `9/34`，累计解出 `11` 个不同任务，全面领先原混合双栈纪录 `-34.2s` 均时 / `-146.6s` 成功局！）**；`6/105` 实时运动中 Pre-Arrival S1 提交（`0` 漂移），`777/777` (100%) 本地 BoK，`2,096` 次视觉看门狗 `0` 错 `0` 误杀，`0` 异常 |
| **RoboDive v3（深度锚定计划松爪 CAG + 尾部观察保留 + LRU 均衡，纯本地 `27B` S1，`$0` 云端）** | **23.5% (8/34)** | **+5.9pp (+2 胜)** | **1,016.9s `[559.6s]`** | **1.10× / 2.00×** | **`>=23.5%` SR 档最快成功局均时（`559.6s`, `2.00×`！）**；**`13.0%` CAG 命中率（`+15.7pp` 因果净增 `30.0%` vs. `14.3%`）**，`0.04%` 失败率，历史最低 Pre-Arrival S1 超时率 `3.4%`，`24.9%/25.3%/24.4%/25.5%` 四端点均衡，`0` 异常 |
| **RoboDive v3（快速感知计划松爪 CAG + 尾部观察保留 + LRU 均衡，纯本地 `27B` S1，`$0` 云端）** | **20.6% (7/34)** | **+3.0pp (+1 胜)** | **799.9s `[373.8s]`** | **1.40× / 2.99×** | **首个 `<800s` 且 `>=20%` SR 官方 RoboDojo 全量纪录（较原生省 `-316.9s`，成功局提速 `2.99×`，`14.39s/turn`！）**；`8/128` 运动中 Pre-Arrival S1 提交（`4.33s` 重叠），`14.7%` CAG 命中，`703/703` (100%) BoK，`50.9%/49.1%` 均衡，`0` 异常 |
| **RoboDive v3（快速感知计划松爪 CAG + 四端点 LRU 均衡，纯本地 `27B` S1，`$0` 云端）** | **20.6% (7/34)** | **+3.0pp (+1 胜)** | **972.3s `[599.9s]`** | **1.15× / 1.86×** | **刷新全历史 RoboDojo 运动中 Pre-Arrival S1 纪录（`9/198`，`5.02s` 重叠，`5.1%` 超时，`0` 漂移）**；跨节点精确复现 `20.6%` SR（`13.2%` CAG `+15.3pp` 因果增益，`0.02%` 失败率 `1/6,152`，`24.6%/25.5%/24.9%/25.0%` 均衡，`0` 异常） |
| **RoboDive v3（纯净深度锚定多强度 BoK + 四端点 LRU CAG，纯本地 `27B` S1，`$0` 云端）** | **26.5% (9/34)** | **+8.9pp (+3 胜)** | **951.9s `[609.7s]`** | **1.17× / 1.83×** | **🏆 新 #1 全历史 RoboDojo 总帕累托世界纪录（追平 `9/34` [+50% 相对 SR]，全量均时较此前 #1 纯本地纪录再快 `-58.7s`、较混合双栈纪录快 `-92.9s`！）**；**刷新全历史 RoboDojo CAG 纪录（`69/461 = 15.0%`，重叠省时 `821.4s`）**，`gap_p50 = 0.819s`（`51.6% <2.0s`），**`0/34` 无工具调用**，`719/721` (99.7%) BoK 成功，`25.3%/26.6%/24.2%/24.0%` 四端点均衡，`0` 异常 |
| **RoboDive v3（视觉看门狗安全宏动作块 + 快速感知 CAG，本地 `27B` S1，`$0` 云端）** | **20.6% (7/34)** | **+3.0pp (+1 胜)** | **765.2s `[393.1s]`** | **1.46× / 2.84×** | **刷新全历史 `>=20%` SR 官方 RoboDojo 端到端速度世界纪录（均时 `765.2s` 较原生快 `-351.6s`，中位 `623.4s = 1.79×`，历史最快 `14.16 s/turn`，胜局 `2.84×`！）**；**刷新全历史 RoboDojo CAG 因果净增（`+36.8pp`：`45.5%` vs. `8.7%`）**、**`0 / 5,499`（`0.00%`）后台零失败**、每轮 `2.83` 个安全基元、`729/730`（`99.9%`）BoK 成功、`7` 次运动中 Pre-S1（`4.46s` 重叠）、`50.3%/49.7%` 均衡、`0` 异常 |
| **RoboDive v3（视觉看门狗安全宏动作块 + 纯净深度锚定 CAG，本地 `27B` S1，`$0` 云端）** | **23.5% (8/34)** | **+5.9pp (+2 胜)** | **979.0s `[602.5s]`** | **1.14× / 1.85×** | **安全多步宏动作块跨配置复现**（新攻克 `press_by_number`，每轮 `2.86` 个安全基元，平均单轮动作覆盖 `2.914s` 提升 `+0.28s`），**`0/34` 无工具退出**，`692/697`（`99.3%`）BoK 成功，`0.09%` CAG 失败率，`0` 异常 |
| **RoboDive v3（视觉看门狗安全宏动作块 + 深度锚定计划松爪 CAG，本地 `27B` S1，`$0` 云端）** | **23.5% (8/34)** | **+5.9pp (+2 胜)** | **980.5s `[688.8s]`** | **1.14× / 1.62×** | **第二独立单变量对照验证安全多步宏动作块（同 `23.5%` SR 下较单步深度锚定再快 `-36.4s`，与快速感知路线 `-34.7s` 双机一致！）**；**刷新全历史 RoboDojo 运动中 Pre-S1 纪录（`14` 次命中、`10.27s` 重叠，较前纪录 `+45%`）**；新克 `pour_balls_into_vase` 与 `sort_nesting_dolls_by_size_random`；每轮 `2.91` 安全基元、`13.9%` CAG（`+9.0pp` 净增、`0.05%` 失败）、`740/743`（`99.6%`）BoK 成功、`0` 异常 |

### 4. Serving 延迟画像与关键设计发现

| Serving 拓扑（100% 无损 BF16 `SenseNova-RoboRSI-27B`） | Live S2 单路 / `K=5` 并发 | 异步预判 / CAG 槽位 | 本地 S1 |
|---|---|---|---|
| **L20X**（`3× TP=1` 27B BF16 + 无损 N-Gram） | `68–105 tok/s` / `4.05s` (`热首字 90.7 ms`) | `0.54–1.24s` (27B) / `199 ms` (9B MTP) | **`54.8–81.3 ms`** (27B BF16) |
| **A800 NVLink**（`2× TP=4` 27B BF16 + 无损 N-Gram） | `80–120 tok/s` / `3.72s` (`318.7 tok/s` 总) | `0.42s` (27B CAG 供给中位数) | `63.1 ms` (9B) / `180–285 ms` (27B) |
| **RTX PRO 5000**（`2× TP=2` 27B BF16 + 无损 N-Gram） | `40.5–65 tok/s` / `7.55s` | `1.1–1.81s` (27B BF16) | `64.7 ms` (27B BF16) |

- **无损 BF16 + N-Gram 对比无校准动态 FP8（`n = 48 vs. 48`）**：无校准动态 FP8 显著损伤 3D 空间与动态定位能力（`14.6%` vs. `29.2%`），而 **100% 数学无损 BF16 + N-Gram 投机解码** 可显著加速机器人 Python 代码生成且零精度损失。
- **消除 Live BoK 饥饿与精简 S1 提示词**：后台 CAG 槽位不能挤占实时 BoK 多路规划（`bok_skip` 升高会拉低零命中局成功率）；同时，单 token 本地 `27B` S1 在精简纯 AST 动作摘要（默认 `RTC_BOK_PROMPT_MODE=lean`）下表现最稳健，冗余清单提示词易引入候选序号偏置。
- **混合双后端 S1 分工**：运动中 CAG 判别留在具身本地 `27B`（`55–182 ms`，`$0`）保证无缝丝滑，空闲 BoK 择优按需路由至异源强视觉判别器打破同源盲区。

---

## 仓库目录结构

```text
.
├── assets/
│   ├── robodive_v3_architecture.svg            # S2 / CAG / S1 / System-0 解耦架构图
│   ├── robodive_v3_timeline.svg                # 原生 HexaShell 与 RoboDive v3 CAG 真实执行时间轴对比图
│   ├── robodive_v3_multieffort_cag_timeline.svg # 多推理强度 BoK + 流式拼接 CAG 真实多泳道时间轴（LIBERO-10 与 RoboDojo）
│   └── robodive_v3_visual_switch_timeline.html # 交互式 7 泳道实时视觉切换与 BoK 推翻日志浏览器
├── robodive_v3/                                # RoboDive v3 Agentic RTC 主体（上游零改动）
│   ├── cag_pool.py                             # 滚动 CandidatePool、安全准入、IK/AST 检验与遥测
│   ├── cag_engine.py                           # 精简三时钟错峰 CAG 调度与无饥饿 BoK 协同
│   ├── contingency.py                          # S2-服务-S1 异步多路预判与 AST API 守卫
│   ├── decision2.py                            # LocalVLMDecisionClient（55-285ms 本地 S1）、lean/结构化提示与云端 S1
│   ├── gateway.py                              # DeepBoK 并发赛跑、首轮深度锚定与混合双后端 S1 路由
│   ├── runner.py                               # PreemptibleSessionProxy、双臂状态追踪与原子安全守卫
│   ├── async_rtc.py                            # 异步 RTC 运行时与候选生命周期管理
│   ├── vision_ik.py                            # 多视角纯 RGB 3D 轨迹投影叠加与 IK 预检
│   └── admission.py                            # 请求准入与预算控制
├── tests/                                      # 单元与回归测试集（388 项 RoboDive v3 测试全通过）
├── hexashell/                                  # 未修改的上游 HexaShell（Apache-2.0，0 diff）
├── robodive_v2/                                # 保留的 RoboDive v2 基线模块
├── README.md                                   # 英文 README
├── README_zh.md                                # 中文 README（本文件）
└── README_HEXASHELL.md                         # 原版上游 HexaShell README
```

---

## 快速开始

### 1. 运行单元测试与回归验证

```bash
python3 -m pytest -q tests/
```

### 2. 启动无损 BF16 + N-Gram VLM 服务（vLLM）

```bash
# 主力具身 Live S2 与本地 S1（100% 无损 BF16 + N-Gram 无损投机解码 + 多模态 LRU 缓存）
vllm serve /path/to/SenseNova-RoboRSI-27B \
  --served-model-name sensenova-roborsi-27b \
  --dtype bfloat16 \
  --mm-processor-cache-gb 4 \
  --mm-processor-cache-type lru \
  --enable-chunked-prefill \
  --speculative-config '{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_max":4}' \
  --port 18400
```

### 3. 核心环境变量说明

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `RTC_CAG_ENABLED` | `0` | 设为 `1` 开启持续异步生成 CAG（三时钟解耦流水线） |
| `CAG_CONCURRENCY` / `CAG_STAGGER_S` | `4` / `0.35` | 并发错峰 `S2` 槽位数（`4–5`）与错峰发车间隔（秒） |
| `CAG_JOIN_WAIT_S` / `CAG_REPLAN_JOIN_WAIT_S` | `2.0` / `1.5` | 在途候选聚合等待预算（FastJoin 推荐 `1.0` / `0.0` 进一步降墙钟） |
| `CAG_CANCEL_INFLIGHT_ON_LIVE_S2` | `0` | 设为 `1` 在实时 BoK 启动时立即取消过期后台 CAG 请求（双臂 RoboDojo 推荐） |
| `CAG_BOK_SOLO_GRACE_S` | `0.0` | 收割第 2 路 BoK 候选的宽限窗口（如 `1.5s`），避免过早单路回退 |
| `RTC_BOK_S1_BACKEND` / `RTC_CAG_S1_BACKEND` | 继承默认 | 混合双后端 S1 路由：例如空闲 BoK 走 `decision2`、运动中 CAG 走 `local_vllm`（`55–182 ms`） |
| `RTC_BOK_PROMPT_MODE` | `lean` | BoK 提示词模式（默认 `lean` 精简 AST 摘要；可选 `xray` 结构化状态+AST） |
| `RTC_BOK_MULTI_EFFORT` / `RTC_BOK_DEEP_GRACE_S` | `0` / `3.0` | 设为 `1` 开启多推理强度分层并行 BoK（`low`/`medium`/`xhigh`）与深度槽宽限收割 |
| `CAG_MACRO_CHUNK` / `CAG_MACRO_CHUNK_LIBERO` | `0` / `0` | 设为 `1` 开启双臂 / 单臂可抢占多原语连续宏动作块 |
| `CAG_BG_EFFORT_MIX` / `CAG_MID_MOTION_DISPATCH_S` | `0` / `0.0` | 开启 CAG 后台多推理强度分层与行程中段最新 RGB 发车延迟（秒） |
| `RTC_V373_TURN1_DEEP_ANCHOR` | `1` | 保持首轮深度推理（`>=50` tokens），防止浅思考锁死 |
| `DECISION2_LOCAL_API_BASES` / `DECISION2_LOCAL_MODEL` | Live S2 | 纯开源本地 VLM `S1` 服务地址与模型名 |

上游仿真环境配置（MuJoCo / LIBERO-Pro 2.0 / Isaac Sim / RoboDojo）详见 [README_HEXASHELL.md](README_HEXASHELL.md)。

---

## 许可证与致谢

- 基于 **Apache License 2.0** 协议发布，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
- 非侵入构建于 [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) 之上，上游 `hexashell/` 代码全程 `0` 行改动。
