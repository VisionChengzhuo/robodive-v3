<h1 align="center">RoboDive v3（Agentic RTC）</h1>

<p align="center">
  <strong>基于 Apache-2.0 HexaShell 非侵入构建的持续异步生成（CAG）与「S2 服务于 S1」三时钟解耦控制框架</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/HexaShell_上游-0_行改动-brightgreen.svg" alt="HexaShell 0 Diff">
  <img src="https://img.shields.io/badge/视觉输入-纯_RGB_(无深度)-orange.svg" alt="Pure RGB">
  <img src="https://img.shields.io/badge/单元测试-112_项全通过-success.svg" alt="Tests">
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

传统串行具身 Agent 每执行一步都要停下来干等 `6–16s` 慢模型推理。**RoboDive v3** 将 **轨迹生成（S2）** 与 **视觉判别（S1）** 彻底解耦，并让 S2 在机械臂运动期间主动提前为 S1 准备好结构化情景选择题：

- **System 2 — 并发 DeepBoK 规划与快感知（`robodive_v3/gateway.py`）**
  - **首轮深思考锚定（Turn-1 Deep Anchor）**：防止首轮浅思考（`<50` tokens）引发的整局上下文锁死（首轮深思考率从基线 `65.6%` 提至 **`92.7–95.8%`**）。
  - **动作轮并发 DeepBoK（`K=5`，`M=3` 收割）+ 纯感知快路径**：动作轮并发生成多路候选并交由 S1 择优，非首轮纯感知（`look`/`find`/`measure`）走低延迟快通道（`2–3s`）。
  - **100% 无损 BF16 Serving 加速**：启用多模态前缀缓存（`--mm-processor-cache-gb 4`）、NVLink Custom All-Reduce 与 Chunked Prefill，在无损 BF16 下达到 `68–80 tok/s`。
- **S2 服务于 S1 — 运动期多路异步预判选择题（`robodive_v3/contingency.py`）**
  - **提前起飞并发预判**：动作返回瞬间即拉起 `B = 2..3` 路异步分支（物理起动时经 `confirm_motion_started` 原子确认），覆盖 `nominal_success`（顺利到位）、`minor_misalignment`（微偏纠偏）与 `contact_failure_retry`（抓空/碰偏重试；已夹持物体 `post_holding=True` 时自动抑制）。
  - **入池前多道硬检验**：每条选项自带显式视觉触发条件（`# TRIGGER:`），经逆运动学 IK、重复轨迹拦截、3D 空间去重（`<1.5 cm` / `<10°`）与 0ms 静态 AST API 守卫校验后入池。
  - **快慢异构路由与高置信度门控**：支持将异步预判路由至独立 MTP 投机加速快引擎（如带原生无损 `qwen3_5_mtp` 的 `Qwen3.5-9B`，`199–521 ms`），并支持按需配置部分到位保活与非顺利分支置信度门槛。
- **System 1 — 纯开源本地 VLM 视觉判别器（`robodive_v3/decision2.py`、`robodive_v3/vision_ik.py`）**
  - **单 Token Logprobs Softmax**：结合最新多视角纯 RGB 画面与彩色 3D 轨迹投影叠加图（`max_tokens=1, logprobs=20, enable_thinking=False`），在 **`81–285 ms`** 内从 `{Opt A, Opt B, Opt C, 重规划}` 中秒选，超过 **`6,500`** 次真实调用成功率 **`99.96–100%`**，零云端费用、零限流。
- **持续异步生成（CAG）— 三时钟彻底解耦流水线（`robodive_v3/cag_engine.py`）**
  - 彻底解耦 **时钟 1（S2 持续错峰并发生成）**、**时钟 2（S1 视觉判别与采纳）** 与 **时钟 3（S0 机械臂连续物理执行）**：持续并发运行 `4–5` 路错峰 `S2` 槽位（`Δt_stagger = 0.35s`，同时覆盖 `contingency_nominal`、`live_fresh_fast`、`contingency_misalign` 与 `live_fresh_deep`），依据最新纯 RGB 画面与机械臂状态滚动刷新 `CandidatePool`。
  - 实测有效供给间隔 **`Δt_supply = 0.54–0.71s < 物理动作覆盖时间 (1.16s)`**（`coverage_ratio = 1.39×–2.21×`），配合提交时刻原子级防掉落、TCP 漂移与逆运动学 IK 守卫（超过 `4,800` 路实测槽 `0` 异常），实现最高 **连续 `5` 次 CAG 无缝衔接** 且零实时 S2 停等。
- **System 0 — 抢占式执行运行时（`robodive_v3/runner.py`、`robodive_v3/async_rtc.py`、`robodive_v3/admission.py`）**
  - 选中 CAG / 预判候选后直接下发至未修改的 HexaShell 运行时（本地 S1 `0.21–0.84s` 交接；双臂宏动作中位动作间隙仅 **`2 ms`**），异常或重规划瞬间平滑回退至最新画面实时 S2。

---

## 实测执行时间轴对比

<p align="center">
  <img src="assets/robodive_v3_timeline.svg" alt="原生 HexaShell 与 RoboDive v3 真实执行时间轴对比" width="100%">
</p>

- **真实多泳道持续并发流水线**：4 路错峰 `S2` 槽位（`Slot 0..3`）与机器人物理运动深度重叠，有效供给间隔仅 **`0.54–0.71s`**（官方 `96` 局 LIBERO 持续 `coverage_ratio = 1.67×`，双臂 RoboDojo 达 **`1.69×`**）。
- **连续无缝执行实测**：在 `libero_goal_t6`（`79.4s` 胜局）中实现 **连续 `5` 次 CAG 无缝命中**，`13.6s` 内零停等串联 `6` 段物理运动（本地 `27B` S1 仅 `277 ms`、零云端费用）；在双臂 RoboDojo `stack_blocks`（历史最快 **`174.1s`** 胜局，提速 `1.85×`）中，中位动作间隙压降至 **`2 ms`**（`50–60%` 衔接 `<0.5s`）。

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
| **RoboDive v3（异构快 MC + 本地 `27B` S1 + 高置信门控）** | 20.6% (70/339) | 21.2% (70/330) | +0.6pp (+2 胜) | 24.4% (+3.7pp) | 25.0% (-3.6pp) | **28.9% (+4.8pp)** | 6.2% (-2.4pp) | **185.1s `[122.6s]`** | **1.58× / 1.72×** |
| **RoboDive v3（全链路纯具身 `27B BF16` + 高置信门控异步 MC）** | **22.7% (77/339)** | **23.3% (77/330)** | **+2.7pp (+9 胜)** | **29.3% (+8.6pp)** | **33.3% (+4.7pp)** | 24.1% (+0.0pp) | 6.2% (-2.4pp) | 195.0s `[135.3s]` | 1.50× / 1.56× |
| **RoboDive v3（CAG 持续异步生成 + FastJoin，纯具身 `27B BF16`）** | **23.0% (78/339)** | **23.6% (78/330)** | **+3.0pp (+10 胜)** | **28.0% (+7.3pp)** | **34.5% (+5.9pp)** | **26.5% (+2.4pp)** | 4.9% (-3.7pp) | **183.1s `[121.9s]`** | **1.60× / 1.73×** |

- **全四套件零掉点**：`spatial +4.9pp`、`goal +3.6pp`、`object +1.2pp`、`libero_10` 持平；纯开源本地 S1 `2,810/2,811`（`99.96%`，`133 ms`）零云端成本，BoK 翻盘净增益 **`+3.0pp`**（`24.1%` vs. `21.1%`），异步 MC 累计省去 **`1,110.7s`** 实时生成耗时，`turn_limit` 减半、`time_limit` 降 `12×`。
- **刷新官方全量 `339` 局历史最高成功率（`23.3%`，`77/330`）**：全链路纯具身 `27B BF16`（`2,792/2,792` `100%` 本地 S1 零云端成本）将 `libero_spatial` 推至 **`29.3% (+8.6pp)`**、`libero_object` 推至 **`33.3% (+4.7pp)`**，累计 **`165`** 次异步 MC 命中省去 **`1,178.9s`**（仅命中 `nominal_success` 局的成功率高达 **`27.5%`**，较零命中局净增 **`+4.7pp`**）。

### 2. LIBERO-Pro 2.0 — 官方 `96` 局分层与同硬件配对对照

| 评测范围 | 方法配置 | SR | 对比原生 (`Δpp`) | 全墙钟 `[成功局]` | 提速（均时 / 成功局） | 核心遥测 |
|---|---|---:|---:|---:|---:|---|
| **官方 `96` 局分层** | HexaShell（原生串行基线） | 27.1% (26/96) | — | 291.0s `[218.6s]` | 1.00× / 1.00× | `object 37.5%`, `Static 20.4%` |
| **官方 `96` 局分层**（A800） | RoboDive v3（本地 `27B` S1，`K=5`） | 24.0% (23/96) | -3.1pp（`Static +8.2pp`） | 230.6s `[140.5s]` | 1.26× / 1.56× | `778/778` S1；MC 省 `313.7s` |
| **官方 `96` 局分层**（A800） | RoboDive v3（异构快 MC + 本地 `27B` S1） | 24.0% (23/96) | -3.1pp（`BASE 50.0%`） | **201.7s `[134.8s]`** | **1.44× / 1.62×** | `918/918` S1；**`51.6%` MC 就绪 (`1.55s`)**；`49` 命中省 `342.0s`；BoK `+2.4pp` |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（全链路纯具身 `27B` S2+MC+S1）** | **25.0% (24/96)** | **-2.1pp**（**`Dynamic 28.2%`**） | **206.3s `[145.9s]`** | **1.41× / 1.50×** | `869/869` S1；**`65` 命中省 `433.5s`**；**`nom_only 39.1% (+14.1pp)`**；**BoK `+12.9pp`** |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（CAG 持续异步生成，纯具身 `27B BF16`）** | **24.0% (23/96)** | -3.1pp（**`Static +8.2pp`**） | **200.5s `[131.6s]`** | **1.45× / 1.66×** | **`coverage_ratio 1.67×`**；**`79` 次 CAG 命中省 `437.2s`**；零精度拖累（`24.0%` vs `23.9%`）；`843/843` S1 |
| **官方 `96` 局分层**（A800，8 卡） | **RoboDive v3（CAG 持续异步生成 + FastJoin，纯具身 `27B BF16`）** | **25.0% (24/96)** | **-2.1pp**（**`object 50.0%`**、**`BASE 50.0%`**） | **183.3s `[124.3s]`** | **1.59× / 1.76×** | **A800 全量帕累托冠军**；**`coverage_ratio 1.63×`**（`0.73s < 1.20s`）；`60` 次命中（`30.2%` 命中率）；`39.4% <2.0s` 连续运动；`3,945` 槽 `0` 异常；`$0` 云端成本 |
| **配对 `24` 局**（A800） | HexaShell（原生串行基线） | 20.8% (5/24) | — | 217.9s | 1.00× | 同卡配对基线 |
| **配对 `24` 局**（A800） | **RoboDive v3（异构快 MC + 本地 `27B` S1）** | **33.3% (8/24)** | **+12.5pp** | **187.4s `[127.2s]`** | **1.16×** | `227/227` S1；`10` 命中省 `74.7s`；`$0` 云端成本 |
| **配对 `24` 局**（A800） | **RoboDive v3（CAG 持续异步生成，纯具身 `27B BF16`）** | **29.2% (7/24)** | **+8.4pp** | **202.0s `[157.5s]`** | **1.08×** | 全四套件获胜；**`HITS>0: 40.0% (+18.6pp)`**；`178/178` S1；`0` 异常 |
| **配对 `24` 局**（L20X） | HexaShell（原生串行基线） | 20.8% (5/24) | — | 318.6s | 1.00× | 同卡配对基线 |
| **配对 `24` 局**（L20X） | **RoboDive v3（无损 BF16 `27B` + 本地 `27B` S1）** | **25.0% (6/24)** | **+4.2pp** | **200.1s `[103.4s]`** | **1.59× / 3.08×** | `219/219` S1 (`133ms`)；`15` 命中省 `109.6s` |

### 3. RoboDojo — 官方全量 `34` 任务双臂基准（`max_turns=80`，纯 RGB）

| 方法配置 | 官方 `34` 任务 SR | 对比原生 (`Δpp`) | 策略墙钟 `[成功局]` | 相对原生提速（均时 / 成功局） | S1 与异步 MC 遥测 |
|---|---:|---:|---:|---:|---|
| **HexaShell（原生串行基线）** | 17.6% (6/34) | — | 1,116.8s | 1.00× | — |
| RoboDive v3（本地 `27B` S1 + 异步 MC） | 14.7% (5/34) | -2.9pp | 963.6s `[539.2s]` | 1.16× / 2.07× | `1,265/1,265` (100%) 本地 S1；`117` 命中省 `1,366.6s` |
| **RoboDive v3（云端 S1，无损 BF16 + 异步 MC）** | **20.6% (7/34)** | **+3.0pp** | **878.3s `[552.2s]`** | **1.27× / 2.02×** | `123` 命中（`34.7%` 命中率，**省 `1,143.0s`**）；**全部 7 胜均含 MC 命中** |
| **RoboDive v3（云端 S1，无损 BF16 + 2 步连击 + 高置信门控）** | **20.6% (7/34)** | **+3.0pp** | **861.8s `[492.3s]`** | **1.30× / 2.27×** | `106` 命中（省 `929.3s`） |
| **RoboDive v3（CAG 持续异步生成，云端 S1 + 无损 BF16）** | **17.6% (6/34)** | **+0.0pp** | **852.6s `[418.6s]`** | **1.31× / 2.67×** | **刷新双臂成功局历史最快 (`418.6s`，`2.67×`)**；`coverage_ratio = 1.16×`；`48.1% <2.0s` 连续运动；`78` 次命中（`118` 段 S0 运动）；`HITS>0: 19.2% (+6.7pp)`；`6,517` 槽 `0` 异常 |
| **RoboDive v3（云端 S1，高速配置）** | **20.6% (7/34)** | **+3.0pp** | **740.9s `[535.5s]`** | **1.51× / 2.09×** | `187` 命中（省 `806.0s`） |

### 4. Serving 延迟画像与关键设计发现

| Serving 拓扑（100% 无损 BF16 `SenseNova-RoboRSI-27B`） | Live S2 单路 / `K=5` 并发 | 异步 MC (`B=3`) | 本地 S1 |
|---|---|---|---|
| **L20X**（`3× TP=1` 27B BF16 + `1× TP=1` 9B MTP） | `67.9 tok/s` / `4.05s` (`热首字 90.7ms`) | `199 ms` (9B MTP) / `1.24s` (27B) | `81.3 ms` (27B BF16) |
| **A800 NVLink**（`2× TP=4` 27B BF16 + `2× TP=1` 9B MTP） | `80.2 tok/s` / `3.72s` (`318.7 tok/s` 总) | `416 ms` (`201.4 tok/s`) | `63.1 ms` (9B) / `285 ms` (27B) |
| **RTX PRO 5000**（`2× TP=2` 27B BF16） | `40.5 tok/s` / `7.55s` | `1.81s` (27B BF16) / `457 ms` (9B) | `64.7 ms` (27B BF16) |

- **无损 BF16 对比无校准动态 FP8（`n = 48 vs. 48`）**：动态 FP8 显著损伤 `SenseNova-RoboRSI-27B` 的 3D 空间与动态定位能力（`14.6%` vs. `29.2%`，Dynamic `0.0%` vs. `31.2%`），因此 Live `S2` 统一采用 **100% 无损 BF16**。
- **具身本地 `S1` 对比通用小模型 `S1`**：将 `S1` 路由至具身 `27B BF16`（`81–285 ms`，`$0` 成本）可消除通用 `9B` S1 高达 `74–84%` 的拒选偏置，在短视野 LIBERO-Pro 2.0 上优于云端 S1；而在双臂长视野 RoboDojo 上云端 S1 仍具备最高的 MC 命中率（`34.7%`）。
- **顺利续接 vs. 碰撞恢复分支（`n = 96`）**：非具身快模型生成 `nominal_success` 顺利续接分支几乎无损（`26.3%` vs. `28.3%` 且每次省 `~7s`），但 3D 碰撞/微偏恢复需要具身重看画面；通过提高非顺利分支放行门槛（`RTC_MC_NON_NOMINAL_MIN_PROB=0.92`、`RTC_MC_NON_NOMINAL_MIN_MARGIN=0.75`），即可保留极速顺利衔接，同时将异常恢复稳妥交回最新画面的实时 `27B` S2。

---

## 仓库目录结构

```text
.
├── assets/
│   ├── robodive_v3_architecture.svg  # S2 / 异步 MC / 本地 S1 / System-0 解耦架构图
│   └── robodive_v3_timeline.svg      # 原生 HexaShell 与 RoboDive v3 真实执行时间轴对比图
├── robodive_v3/                      # RoboDive v3 Agentic RTC 主体（上游零改动）
│   ├── cag_engine.py                 # 持续异步生成 CAG（三时钟调度、滚动候选池、原子安全守卫）
│   ├── contingency.py                # S2-服务-S1 异步多路预判、PartialKeep 与 AST API 守卫
│   ├── decision2.py                  # LocalVLMDecisionClient（纯开源 81-285ms 本地 S1）与云端客户端
│   ├── gateway.py                    # DeepBoK 并发赛跑、首轮深度锚定、快感知与提前起飞 MC
│   ├── runner.py                     # PreemptibleSessionProxy、原子 MC 确认与部分到位守卫
│   ├── async_rtc.py                  # 异步 RTC 运行时与候选生命周期管理
│   ├── vision_ik.py                  # 多视角纯 RGB 3D 轨迹投影叠加与 IK 预检
│   └── admission.py                  # 请求准入与预算控制
├── tests/                            # 单元与回归测试集（112 项 RoboDive v3 测试全通过（含 CAG 并发与安全回归套件））
├── hexashell/                        # 未修改的上游 HexaShell（Apache-2.0，0 diff）
├── robodive_v2/                      # 保留的 RoboDive v2 基线模块
├── README.md                         # 英文 README
├── README_zh.md                      # 中文 README（本文件）
└── README_HEXASHELL.md               # 原版上游 HexaShell README
```

---

## 快速开始

### 1. 运行单元测试与回归验证

```bash
python3 -m pytest -q tests/
```

### 2. 启动无损 BF16 VLM 服务（vLLM）

```bash
# 主力具身 Live S2 与本地 S1（100% 无损 BF16 + 多模态 LRU 缓存）
vllm serve /path/to/SenseNova-RoboRSI-27B \
  --served-model-name sensenova-roborsi-27b \
  --dtype bfloat16 \
  --mm-processor-cache-gb 4 \
  --mm-processor-cache-type lru \
  --enable-chunked-prefill \
  --port 18400

# 可选：独立极速异步 MC 引擎（Qwen3.5-9B + 原生无损 MTP 投机解码）
vllm serve /path/to/Qwen3.5-9B \
  --served-model-name qwen3.5-9b \
  --dtype bfloat16 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --port 18403
```

### 3. 核心环境变量说明

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `RTC_CAG_ENABLED` | `0` | 设为 `1` 开启持续异步生成 CAG（三时钟解耦流水线） |
| `CAG_CONCURRENCY` / `CAG_STAGGER_S` | `4` / `0.35` | 并发错峰 `S2` 槽位数与错峰发车间隔（秒） |
| `CAG_JOIN_WAIT_S` / `CAG_REPLAN_JOIN_WAIT_S` | `2.0` / `1.5` | 在途候选聚合等待预算（FastJoin 推荐 `1.0` / `0.0` 进一步降墙钟） |
| `CAG_MACRO_CHUNK` | `0` | 设为 `1` 允许在双臂长视野任务中输出连续多原语宏动作块 |
| `RTC_MC_MODE` | `off` | 设为 `adaptive` 开启 S2-服务-S1 异步多路预判 |
| `RTC_MC_EARLY_LAUNCH` | `0` | 设为 `1` 在动作返回瞬间提前起飞异步 MC |
| `RTC_V38_FAST_PERC` | `0` | 设为 `1` 对非首轮纯感知走低延迟快通道 |
| `RTC_V373_TURN1_DEEP_ANCHOR` | `1` | 保持首轮深度推理（`>=50` tokens），防止浅思考锁死 |
| `RTC_MC_NON_NOMINAL_MIN_PROB` | `0.65` | 非顺利纠偏分支 S1 概率门槛（搭配快 MC 建议 `0.92`） |
| `RTC_MC_NON_NOMINAL_MIN_MARGIN` | `0.28` | 非顺利纠偏分支 S1 置信度差值门槛（搭配快 MC 建议 `0.75`） |
| `RTC_MC_KEEP_ON_PARTIAL_MOVE` | `0` | 设为 `1` 在非异常部分到位后保留当前 MC 波次 |
| `V3_MC_API_BASES` / `V3_MC_MODEL` | Live S2 | 可选的独立异步 MC 服务地址与模型名 |
| `DECISION2_LOCAL_API_BASES` / `DECISION2_LOCAL_MODEL` | Live S2 | 纯开源本地 VLM `S1` 服务地址与模型名 |

上游仿真环境配置（MuJoCo / LIBERO-Pro 2.0 / Isaac Sim / RoboDojo）详见 [README_HEXASHELL.md](README_HEXASHELL.md)。

---

## 许可证与致谢

- 基于 **Apache License 2.0** 协议发布，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
- 非侵入构建于 [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) 之上，上游 `hexashell/` 代码全程 `0` 行改动。
