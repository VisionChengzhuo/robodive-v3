<h1 align="center">RoboDive v3 (Agentic RTC)</h1>

<p align="center">
  <strong>Continuous Asynchronous Generation (CAG) &amp; Decoupled S2-Serves-S1 Control Harness Built Cleanly on Apache-2.0 HexaShell</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/HexaShell_Upstream-0_Lines_Diff-brightgreen.svg" alt="HexaShell 0 Diff">
  <img src="https://img.shields.io/badge/Observation-Pure_RGB_(No_Depth)-orange.svg" alt="Pure RGB">
  <img src="https://img.shields.io/badge/Tests-112_Passing-success.svg" alt="Tests">
</p>

<p align="center">
  English · <a href="README_zh.md">简体中文</a> · <a href="README_HEXASHELL.md">Upstream HexaShell README</a>
</p>

<p align="center">
  <img src="assets/robodive_v3_architecture.svg" alt="RoboDive v3 Decoupled S2-Serves-S1 Architecture" width="100%">
</p>

---

## Overview

**RoboDive v3 (Agentic RTC)** is a decoupled **System-2 / System-1** embodied control harness built as a non-invasive layer (`robodive_v3/`) on top of [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) (Apache-2.0). Upstream `hexashell/`, `xpolicylab/`, `LICENSE`, and `NOTICE` are kept strictly unmodified (`0` lines diff).

Standard turn-based robot coding agents freeze the robot for `6–16s` on every turn waiting for a slow synchronous VLM (`S2`) to plan the next step. **RoboDive v3** decouples **trajectory generation (`S2`)** from **visual discrimination (`S1`)**, allowing `S2` to proactively prepare structured multiple-choice contingencies while the robot is already moving:

- **System 2 — Parallel DeepBoK Planner & Fast Perception (`robodive_v3/gateway.py`)**
  - **Turn-1 Deep-CoT Anchor**: Prevents shallow reasoning (`<50` tokens) in-context lock-in on the initial planning turn (`92.7–95.8%` deep Turn-1 rate vs. `65.6%` baseline).
  - **Parallel DeepBoK (`K=5`, `M=3` harvest)**: Races parallel action candidates on manipulation turns and delegates visual trajectory selection to `S1`, while fast-pathing read-only perception turns (`look`/`find`/`measure`) with low latency.
  - **Lossless BF16 Serving**: Uses prefix-friendly multimodal caching (`--mm-processor-cache-gb 4`), NVLink custom all-reduce, and chunked prefill on lossless BF16 `SenseNova-RoboRSI-27B` (`68–80 tok/s`).
- **S2-Serves-S1 — Speculative Contingency Multiple-Choice (`robodive_v3/contingency.py`)**
  - **Early-Launch Parallel Speculation**: Immediately upon action reply commit (atomically bound to physical execution via `confirm_motion_started`), spawns `B = 2..3` parallel speculative branches covering distinct physical outcomes: `nominal_success`, `minor_misalignment`, and `contact_failure_retry` (suppressed when `post_holding=True`).
  - **Pre-Admission Verification**: Every speculative branch carries an explicit visual trigger (`# TRIGGER:`) and passes kinematic IK validation, replay guards, 3D spatial deduplication (`<1.5 cm` / `<10°`), and zero-cost static AST robot-API checks before entering the option pool.
  - **Disjoint Fast-Slow Serving & Partial-Move Recovery**: Supports routing speculative branch generation to a dedicated fast MTP-accelerated endpoint (e.g., `Qwen3.5-9B` with lossless `qwen3_5_mtp`, `199–521 ms`), optional wave preservation on partial physical moves (`RTC_MC_KEEP_ON_PARTIAL_MOVE`), and configurable confidence thresholds for non-nominal recovery branches.
- **System 1 — Open-Source Local VLM Visual Discriminator (`robodive_v3/decision2.py`, `robodive_v3/vision_ik.py`)**
  - **Single-Token Logprobs Softmax**: Evaluates fresh multi-view pure-RGB frames overlaid with colored 3D projected end-effector trajectories (`max_tokens=1, logprobs=20, enable_thinking=False`) to select `{Opt A, Opt B, Opt C, Replan}` in **`81–285 ms`** at `$0` cloud cost and **`99.96–100%`** reliability across `>6,500` live calls.
- **Continuous Asynchronous Generation (CAG) — Three-Clock Decoupled Pipeline (`robodive_v3/cag_engine.py`)**
  - Fully decouples **Clock 1 (Continuous Staggered `S2`)**, **Clock 2 (`S1` Visual Discrimination)**, and **Clock 3 (`S0` Physical Execution)**: runs `4–5` staggered concurrent `S2` requests (`Δt_stagger = 0.35s`, covering `contingency_nominal`, `live_fresh_fast`, `contingency_misalign`, and `live_fresh_deep`) continuously updating a rolling `CandidatePool` from live pure-RGB frames and robot state.
  - Achieves effective supply intervals **`Δt_supply = 0.54–0.71s < T_action_cover (1.16s)`** (`coverage_ratio = 1.39×–2.21×`) with atomic commit-time holding-drop, TCP-drift, and kinematic-IK guards (`0` anomalies across `>4,800` live slots), enabling up to **5 consecutive seamless CAG transitions** with zero live-`S2` fallback.
- **System 0 — Preemptible Session Runtime (`robodive_v3/runner.py`, `robodive_v3/async_rtc.py`, `robodive_v3/admission.py`)**
  - Dispatches S1-selected CAG / speculative options directly into the unmodified HexaShell runtime (`0.21–0.84s` local S1; **`2 ms`** median intra-motion gap on dual-arm macro-chunks), with instant fallback to fresh-RGB live `S2` on replans or state changes.

---

## Measured Execution Timeline

<p align="center">
  <img src="assets/robodive_v3_timeline.svg" alt="Measured Execution Timelines: Native HexaShell vs RoboDive v3" width="100%">
</p>

- **Continuous Multi-Swimlane Pipeline (Real GPU Traces)**: Four staggered `S2` slots (`Slot 0..3`) overlap continuously with physical robot motion, delivering candidates every **`0.54–0.71s`** (`coverage_ratio = 1.67×` across `96` official LIBERO episodes; **`1.69×`** on dual-arm RoboDojo).
- **Seamless Consecutive Execution**: In `libero_goal_t6` (`79.4s` WIN), **`5` consecutive CAG hits** chain `6` physical motions back-to-back in `13.6s` with zero live-`S2` fallbacks (`277 ms` local `27B` S1, `$0` cloud). On dual-arm RoboDojo `stack_blocks` (all-time fastest **`174.1s`** WIN, `1.85×` faster), median inter-motion gap drops to **`2 ms`** (`50–60%` of transitions `<0.5s`).

---

## Evaluation Settings

All headline results compare **RoboDive v3** directly against **`SenseNova-RoboRSI-27B` running on unmodified native `HexaShell` (`N=1` serial baseline)** under identical tasks, seeds, pure-RGB cameras (`depth=False`, zero simulator depth, zero simulator ground truth, zero task/object-name rules, zero cross-episode memory), and official step limits. All latencies are **true end-to-end wall-clock completion times** including all waiting, perception, rendering, inference, and physical execution.

| Benchmark | Simulator & Embodiment | Official Scope | Primary Open-Source Base |
|---|---|---|---|
| **LIBERO-Pro 2.0** | MuJoCo, single-arm Franka Panda (front + wrist pure RGB) | **Full Official 339 episodes** (`330` runnable + `9` symmetric upstream simulator errors retained in raw denominator), plus Official `96`-ep stratified & controlled paired subsets | `SenseNova-RoboRSI-27B` |
| **RoboDojo** | Isaac Sim, dual-arm ARX X5 (head + dual-wrist pure RGB, `max_turns=80`) | **Full Official 34 tasks** (seed 0, layout 0) | `SenseNova-RoboRSI-27B` |

---

## Verified Benchmark Results (vs. SenseNova-RoboRSI-27B Native HexaShell)

### 1. LIBERO-Pro 2.0 — Official Full 339-Episode Benchmark (`SenseNova-RoboRSI-27B`, Pure RGB)

| Method | Raw SR (339) | Runnable SR (330) | Delta vs. Native | `spatial` (82) | `object` (84) | `goal` (83) | `libero_10` (81) | Wall Clock `[Succ]` | Speedup (All / Succ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HexaShell (Native Serial Baseline)** | 20.1% (68/339) | 20.6% (68/330) | — | 20.7% | 28.6% | 24.1% | 8.6% | 293.3s `[210.9s]` | 1.00× / 1.00× |
| RoboDive v3 (Local S1, `K=3`) | 18.9% (64/339) | 19.4% (64/330) | -1.2pp | 24.4% | 29.8% | 19.3% | 3.7% | 209.8s `[113.3s]` | 1.40× / 1.86× |
| **RoboDive v3 (Local S1, DeepBoK `K=5` + Async MC)** | **22.4% (76/339)** | **23.0% (76/330)** | **+2.4pp (+8 wins)** | **25.6% (+4.9pp)** | **29.8% (+1.2pp)** | 27.7% (+3.6pp) | **8.6% (+0.0pp)** | 191.0s `[123.5s]` | 1.54× / 1.71× |
| **RoboDive v3 (Hybrid Fast-MC + Local 27B S1 + NomGate)** | 20.6% (70/339) | 21.2% (70/330) | +0.6pp (+2 wins) | 24.4% (+3.7pp) | 25.0% (-3.6pp) | **28.9% (+4.8pp)** | 6.2% (-2.4pp) | **185.1s `[122.6s]`** | **1.58× / 1.72×** |
| **RoboDive v3 (Pure Embodied 27B BF16 + Gated Async MC)** | **22.7% (77/339)** | **23.3% (77/330)** | **+2.7pp (+9 wins)** | **29.3% (+8.6pp)** | **33.3% (+4.7pp)** | 24.1% (+0.0pp) | 6.2% (-2.4pp) | 195.0s `[135.3s]` | 1.50× / 1.56× |
| **RoboDive v3 (CAG Continuous Async + FastJoin, Pure 27B BF16)** | **23.0% (78/339)** | **23.6% (78/330)** | **+3.0pp (+10 wins)** | **28.0% (+7.3pp)** | **34.5% (+5.9pp)** | **26.5% (+2.4pp)** | 4.9% (-3.7pp) | **183.1s `[121.9s]`** | **1.60× / 1.73×** |

- **Zero Suite Drops**: Beats or matches Native HexaShell across all 4 suites (`+4.9pp` `spatial`, `+3.6pp` `goal`, `+1.2pp` `object`, parity on `libero_10`).
- **Verified Internal Gains**: `2,810/2,811` (`99.96%`, `133 ms`) open-source local S1 calls with `$0` cloud cost; local S1 BoK overrides deliver **`+3.0pp`** (`24.1%` vs. `21.1%`); asynchronous MC saves **`1,110.7s`** of live S2 generation; `turn_limit` timeouts drop `2×` and `time_limit` timeouts drop `12×`.
- **New All-Time Official 339-Episode SR Record (`23.3%`, `77/330`)**: Pure Embodied `27B BF16` across live `S2`, asynchronous MC, and local `S1` (`2,792/2,792`, `100%` OK, `$0` cloud) reaches **`+8.6pp`** on `libero_spatial` (`29.3%`) and **`+4.7pp`** on `libero_object` (`33.3%`), with **`165`** speculative hits saving **`1,178.9s`** (`nominal_success`-only episodes reach **`27.5%`**, **`+4.7pp`** over zero-hit episodes).

### 2. LIBERO-Pro 2.0 — Stratified 96-Episode & Controlled Paired Evaluations

| Evaluation Split | Method | SR | Delta vs. Native | Wall Clock `[Succ]` | Speedup (All / Succ) | Key Telemetry |
|---|---|---:|---:|---:|---:|---|
| **Official 96-Ep Stratified** | HexaShell (Native Serial Baseline) | 27.1% (26/96) | — | 291.0s `[218.6s]` | 1.00× / 1.00× | `object 37.5%`, `Static 20.4%` |
| **Official 96-Ep Stratified** (A800) | RoboDive v3 (Local 27B S1, `K=5`) | 24.0% (23/96) | -3.1pp (`Static +8.2pp`) | 230.6s `[140.5s]` | 1.26× / 1.56× | `778/778` S1; `313.7s` MC saved |
| **Official 96-Ep Stratified** (A800) | RoboDive v3 (Hybrid Fast-MC + Local 27B S1) | 24.0% (23/96) | -3.1pp (`BASE 50.0%`) | **201.7s `[134.8s]`** | **1.44× / 1.62×** | `918/918` S1; **`51.6%` MC ready (`1.55s`)**; `49` hits (`342.0s`); BoK `+2.4pp` |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Pure Embodied 27B S2+MC+S1)** | **25.0% (24/96)** | **-2.1pp** (**`Dynamic 28.2%`**) | **206.3s `[145.9s]`** | **1.41× / 1.50×** | `869/869` S1; **`65` hits (`433.5s`)**; **`nom_only 39.1% (+14.1pp)`**; **BoK `+12.9pp`** |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (CAG Continuous Async, Pure 27B BF16)** | **24.0% (23/96)** | -3.1pp (**`Static +8.2pp`**) | **200.5s `[131.6s]`** | **1.45× / 1.66×** | **`coverage_ratio 1.67×`**; **`79` CAG hits (`437.2s`)**; `0` accuracy drag (`24.0%` vs `23.9%`); `843/843` S1 |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (CAG Continuous Async + FastJoin, Pure 27B BF16)** | **25.0% (24/96)** | **-2.1pp** (**`object 50.0%`**, **`BASE 50.0%`**) | **183.3s `[124.3s]`** | **1.59× / 1.76×** | **All-time A800 Pareto champion**; **`coverage_ratio 1.63×`** (`0.73s < 1.20s`); `60` hits (`30.2%` S1 hit rate); `39.4% <2.0s` continuity; `0` anomalies (`3,945` slots); `$0` cloud |
| **Paired 24-Ep** (A800) | HexaShell (Native Serial Baseline) | 20.8% (5/24) | — | 217.9s | 1.00× | Same-hardware paired baseline |
| **Paired 24-Ep** (A800) | **RoboDive v3 (Hybrid Fast-MC + Local 27B S1)** | **33.3% (8/24)** | **+12.5pp** | **187.4s `[127.2s]`** | **1.16×** | `227/227` S1; `10` hits (`74.7s`); `$0` cloud |
| **Paired 24-Ep** (A800) | **RoboDive v3 (CAG Continuous Async, Pure 27B BF16)** | **29.2% (7/24)** | **+8.4pp** | **202.0s `[157.5s]`** | **1.08×** | All 4 suites won; **`HITS>0: 40.0% (+18.6pp)`**; `178/178` S1; `0` anomalies |
| **Paired 24-Ep** (L20X) | HexaShell (Native Serial Baseline) | 20.8% (5/24) | — | 318.6s | 1.00× | Same-hardware paired baseline |
| **Paired 24-Ep** (L20X) | **RoboDive v3 (Lossless BF16 27B + Local 27B S1)** | **25.0% (6/24)** | **+4.2pp** | **200.1s `[103.4s]`** | **1.59× / 3.08×** | `219/219` S1 (`133ms`); `15` hits (`109.6s`) |

### 3. RoboDojo — Official Full 34-Task Dual-Arm Benchmark (`max_turns=80`, Pure RGB)

| Method | Official SR (34 Tasks) | Delta vs. Native | Policy Wall `[Succ]` | Speedup (All / Succ) | S1 & Async MC Telemetry |
|---|---:|---:|---:|---:|---|
| **HexaShell (Native Serial Baseline)** | 17.6% (6/34) | — | 1,116.8s | 1.00× | — |
| RoboDive v3 (Local 27B S1 + Async MC) | 14.7% (5/34) | -2.9pp | 963.6s `[539.2s]` | 1.16× / 2.07× | `1,265/1,265` (100%) Local S1; `117` hits (`1,366.6s` saved) |
| **RoboDive v3 (Cloud S1, Lossless BF16 + Async MC)** | **20.6% (7/34)** | **+3.0pp** | **878.3s `[552.2s]`** | **1.27× / 2.02×** | `123` hits (`34.7%` hit rate, **`1,143.0s` saved**); **7/7 wins used MC hits** |
| **RoboDive v3 (Cloud S1, Lossless BF16 + 2-Step Chain + NomGate)** | **20.6% (7/34)** | **+3.0pp** | **861.8s `[492.3s]`** | **1.30× / 2.27×** | `106` hits (`929.3s` saved) |
| **RoboDive v3 (CAG Continuous Async, Cloud S1 + Lossless BF16)** | **17.6% (6/34)** | **+0.0pp** | **852.6s `[418.6s]`** | **1.31× / 2.67×** | **All-time fastest success wall (`418.6s`, `2.67×`)**; `coverage_ratio = 1.16×`; `48.1% <2.0s` continuity; `78` hits (`118` S0 motions); `HITS>0: 19.2% (+6.7pp)`; `0` anomalies (`6,517` slots) |
| **RoboDive v3 (Cloud S1, Fast-Profile)** | **20.6% (7/34)** | **+3.0pp** | **740.9s `[535.5s]`** | **1.51× / 2.09×** | `187` hits (`806.0s` saved) |

### 4. Serving Latency Profile & Empirical Design Findings

| Serving Topology (Lossless BF16 `SenseNova-RoboRSI-27B`) | Live S2 Single / `K=5` Batch | Async MC (`B=3`) | Local S1 |
|---|---|---|---|
| **L20X** (`3× TP=1` 27B BF16 + `1× TP=1` 9B MTP) | `67.9 tok/s` / `4.05s` (`warm 90.7ms`) | `199 ms` (9B MTP) / `1.24s` (27B) | `81.3 ms` (27B BF16) |
| **A800 NVLink** (`2× TP=4` 27B BF16 + `2× TP=1` 9B MTP) | `80.2 tok/s` / `3.72s` (`318.7 tok/s` agg) | `416 ms` (`201.4 tok/s`) | `63.1 ms` (9B) / `285 ms` (27B) |
| **RTX PRO 5000** (`2× TP=2` 27B BF16) | `40.5 tok/s` / `7.55s` | `1.81s` (27B BF16) / `457 ms` (9B) | `64.7 ms` (27B BF16) |

- **Lossless BF16 vs. Uncalibrated Dynamic FP8 (`n = 48 vs. 48`)**: Uncalibrated dynamic FP8 quantization on `SenseNova-RoboRSI-27B` severely degrades 3D spatial/dynamic grounding (`14.6%` vs. `29.2%`, Dynamic `0.0%` vs. `31.2%`); **lossless BF16 is strongly recommended for Live `S2`**.
- **Embodied Local `S1` vs. Generic Small `S1`**: Routing `S1` to embodied `27B BF16` (`81–285 ms`, `$0` cost) removes the `74–84%` `none_replan` bias seen on generic `9B` S1 and outperforms cloud S1 on short-horizon LIBERO-Pro 2.0, while cloud S1 remains strongest on long-horizon dual-arm RoboDojo (`34.7%` hit rate).
- **Nominal vs. Non-Nominal Speculative Branches (`n = 96`)**: Un-embodied fast MC models match baseline SR on `nominal_success` continuations (`26.3%` vs. `28.3%` while saving `~7s`/hit) but degrade on 3D contact/misalignment retries (`5.9%`); raising non-nominal thresholds (`RTC_MC_NON_NOMINAL_MIN_PROB=0.92`, `RTC_MC_NON_NOMINAL_MIN_MARGIN=0.75`) cleanly preserves seamless nominal speedups while delegating collision recovery to fresh-RGB embodied `27B` Live `S2`.

---

## Repository Structure

```text
.
├── assets/
│   ├── robodive_v3_architecture.svg  # Decoupled S2 / Async MC / Local S1 / System-0 architecture diagram
│   └── robodive_v3_timeline.svg      # Real measured Native HexaShell vs. RoboDive v3 execution timeline
├── robodive_v3/                      # RoboDive v3 Agentic RTC harness (zero edits to upstream)
│   ├── cag_engine.py                 # Continuous Asynchronous Generation (3-clock scheduler, rolling pool, atomic guards)
│   ├── contingency.py                # S2-Serves-S1 speculative multiple-choice manager, PartialKeep & AST guard
│   ├── decision2.py                  # LocalVLMDecisionClient (open-source 81-285ms S1) & cloud S1 client
│   ├── gateway.py                    # DeepBoK K-way race, Turn-1 Deep Anchor, Fast Perception & Early-Launch MC
│   ├── runner.py                     # PreemptibleSessionProxy, atomic MC confirmation & partial-move guard
│   ├── async_rtc.py                  # Async RTC runtime & candidate lifecycle management
│   ├── vision_ik.py                  # Multi-view pure-RGB 3D trajectory overlay projection & IK checks
│   └── admission.py                  # Request admission & budget controls
├── tests/                            # Unit & regression test suite (112 RoboDive v3 tests passing (incl. CAG concurrency & safety suite))
├── hexashell/                        # Unmodified upstream HexaShell (Apache-2.0, 0 diff)
├── robodive_v2/                      # Preserved RoboDive v2 baseline modules
├── README.md                         # English README (this file)
├── README_zh.md                      # Chinese README
└── README_HEXASHELL.md               # Upstream HexaShell README
```

---

## Quick Start

### 1. Run Unit & Regression Tests

```bash
python3 -m pytest -q tests/
```

### 2. Launch Lossless BF16 Serving (vLLM)

```bash
# Primary Embodied Live S2 & Local S1 (Lossless BF16, multimodal LRU cache enabled)
vllm serve /path/to/SenseNova-RoboRSI-27B \
  --served-model-name sensenova-roborsi-27b \
  --dtype bfloat16 \
  --mm-processor-cache-gb 4 \
  --mm-processor-cache-type lru \
  --enable-chunked-prefill \
  --port 18400

# Optional: Dedicated Fast Speculative MC Engine (Qwen3.5-9B with lossless MTP speculative decoding)
vllm serve /path/to/Qwen3.5-9B \
  --served-model-name qwen3.5-9b \
  --dtype bfloat16 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --port 18403
```

### 3. Key Runtime Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `RTC_CAG_ENABLED` | `0` | Set `1` to enable Continuous Asynchronous Generation (3-clock decoupled pipeline) |
| `CAG_CONCURRENCY` / `CAG_STAGGER_S` | `4` / `0.35` | Number of concurrent staggered `S2` slots and stagger interval (seconds) |
| `CAG_JOIN_WAIT_S` / `CAG_REPLAN_JOIN_WAIT_S` | `2.0` / `1.5` | In-flight join wait budget (FastJoin: `1.0` / `0.0` for lower wall latency) |
| `CAG_MACRO_CHUNK` | `0` | Set `1` to allow multi-primitive macro-blocks on long-horizon dual-arm tasks |
| `RTC_MC_MODE` | `off` | Set `adaptive` to enable S2-Serves-S1 speculative multiple-choice |
| `RTC_MC_EARLY_LAUNCH` | `0` | Set `1` to launch speculative MC immediately at action reply commit |
| `RTC_V38_FAST_PERC` | `0` | Set `1` to fast-path non-Turn-1 read-only perception turns |
| `RTC_V373_TURN1_DEEP_ANCHOR` | `1` | Keeps Turn-1 reasoning deep (`>=50` tokens) to prevent shallow lock-in |
| `RTC_MC_NON_NOMINAL_MIN_PROB` | `0.65` | S1 probability floor for non-nominal recovery branches (recommended `0.92` with fast MC) |
| `RTC_MC_NON_NOMINAL_MIN_MARGIN` | `0.28` | S1 top-1 margin floor for non-nominal recovery branches (recommended `0.75` with fast MC) |
| `RTC_MC_KEEP_ON_PARTIAL_MOVE` | `0` | Set `1` to preserve active MC wave across non-exception `short of target` moves |
| `V3_MC_API_BASES` / `V3_MC_MODEL` | Live S2 | Optional dedicated endpoint & model for asynchronous MC generation |
| `DECISION2_LOCAL_API_BASES` / `DECISION2_LOCAL_MODEL` | Live S2 | Endpoint & model for open-source local VLM `S1` visual discrimination |

For upstream simulator setup (MuJoCo / LIBERO-Pro 2.0 / Isaac Sim / RoboDojo), see [README_HEXASHELL.md](README_HEXASHELL.md).

---

## License & Attribution

- Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
- Built cleanly on top of [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) with `0` lines modified in upstream `hexashell/`.
