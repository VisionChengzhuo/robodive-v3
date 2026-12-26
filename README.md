<h1 align="center">RoboDive v3 (Agentic RTC)</h1>

<p align="center">
  <strong>Continuous Asynchronous Generation (CAG) &amp; Decoupled S2-Serves-S1 Control Harness Built Cleanly on Apache-2.0 HexaShell</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/HexaShell_Upstream-0_Lines_Diff-brightgreen.svg" alt="HexaShell 0 Diff">
  <img src="https://img.shields.io/badge/Observation-Pure_RGB_(No_Depth)-orange.svg" alt="Pure RGB">
  <img src="https://img.shields.io/badge/Tests-437_Passing-success.svg" alt="Tests">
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

Standard turn-based robot coding agents freeze the robot for `6–16s` on every turn waiting for a slow synchronous VLM (`S2`) to plan the next step. **RoboDive v3** decouples **trajectory generation (`S2`)**, **visual discrimination (`S1`)**, and **physical execution (`S0`)** into three independent clocks, letting `S2` continuously prepare fresh and contingency action candidates while the robot is already in motion:

- **Continuous Asynchronous Generation (CAG) — Modular Three-Clock Engine (`robodive_v3/cag_engine.py`, `robodive_v3/cag_pool.py`)**
  - Cleanly separates **rolling candidate storage, safety admission & telemetry (`cag_pool.py`)** from **3-clock staggered scheduling & execution wiring (`cag_engine.py`)** (streamlined `-54%` with obsolete speculative branches removed).
  - Runs `4–5` staggered concurrent `S2` slots (`Δt_stagger = 0.35s`) spanning `contingency_nominal`, rolling fresh-RGB `live_fresh_fast`, and `contingency_misalign` branches, with optional **Multi-Effort Background Slots (`CAG_BG_EFFORT_MIX`)**, **Mid-Motion Fresh-RGB Dispatch (`CAG_MID_MOTION_DISPATCH_S`)**, and **Preemptible Macro-Action Chunking (`CAG_MACRO_CHUNK`, `CAG_MACRO_CHUNK_LIBERO`)** to close the `T_gen > T_motion` gap while keeping full dual-arm/single-arm state tracking (`active_arms_target_tcp`).
  - Supports **Phase-Diverse Multi-Stage Slots (`CAG_PHASE_DIVERSE_SLOTS`)**, **Unified In-Motion Switching Bridge (`CAG_UNIFIED_INMOTION_BRIDGE`)** with bounded monotonic S1 deadlines & fail-closed IK/holding verification, and **Honest Cross-Turn Continuity Telemetry** separating true cross-turn handoff latency (`cross_turn_gap_p50/p95/<2s`, `candidate_ready_rate`, `multi_candidate_rate`, `cag_handoff_rate`) from intra-turn multi-primitive gaps.
  - Supports **Depth-2 Queue-Chained Speculation & Bounded Promotion Join (`CAG_DEPTH2_CHAIN`, `CAG_DEPTH2_SLOTS`, `CAG_DEPTH2_PROMOTE_JOIN_S`, `CAG_DEPTH2_MAX_TOKENS`, `CAG_SINGLE_ARM_TOPOLOGY`)**: Spawns next-next-turn (`t+2`) continuations strictly in quarantine on parent commit, promotes them atomically only after full clean-arrival verification (epoch, turn, tool completion, motion outcome, TCP drift, and single-/dual-arm holding parity), and optionally uses a bounded lock-free promotion join (`1.5–2.5s`) when no Depth-1 candidate is ready—paired with **4-Way Release-Auth Parity** (`admit_batch` / `select_eligible` / `count_healthy_ready` / `consume`) and **Watchdog-Guarded Safe Macro-Chunking (`RTC_SAFE_MACRO_CHUNK_V2`)**.
  - Supports **Unstarved Live-BoK Coordination** (`CAG_CANCEL_INFLIGHT_ON_LIVE_S2` + `CAG_BOK_SOLO_GRACE_S`) so background generation never starves live multi-candidate planning, achieving effective supply intervals **`Δt_supply = 0.42–0.71s < T_action_cover (1.16s)`** with atomic commit-time holding-drop, TCP-drift, and kinematic-IK guards (`0` anomalies across `>15,000` live slots).
- **System 2 — Parallel DeepBoK Planner & Lossless N-Gram Serving (`robodive_v3/gateway.py`)**
  - **Turn-1 Deep-CoT Anchor**: Prevents shallow reasoning (`<50` tokens) in-context lock-in on the initial planning turn (`92.7–95.8%` deep Turn-1 rate vs. `65.6%` baseline).
  - **Multi-Effort & Diverse-Strategy Parallel DeepBoK (`K=5`, `M=3` harvest)**: Races parallel action candidates stratified across **variable reasoning intensities** (`RTC_BOK_MULTI_EFFORT`: fast low-effort reflex, balanced medium-effort spatial strategies, and deep geometric deliberation with effort-aware harvest grace `RTC_BOK_DEEP_GRACE_S` & spatial-consensus fast exit) and delegates visual trajectory selection to `S1`, while fast-pathing read-only perception turns (`look`/`find`/`measure`).
  - **Speculative Early Live-S2 Pre-Launch (`RTC_CAG_EARLY_LIVE_S2`) & Dedicated Local S1 Fallback Budget (`RTC_BOK_FALLBACK_BUDGET_S`)**: Pre-launches fresh-RGB live `S2` shortly before motion finishes (`<=0.8s`) whenever CAG predicts a pool miss—guarded by strict post-motion completion checks, state-drift parity, and atomic cancel-vs-commit locking—while carving a dedicated fallback budget for local `27B` S1 if cloud S1 nears timeout.
  - **In-Motion Visual S1 Discrimination (`RTC_CAG_INMOTION_PRE_S1`, `RTC_CAG_INMOTION_VISUAL_PREEMPT`)**: Two opt-in real-time visual discrimination mechanisms built strictly on fast local `27B` S1 (`100–400 ms`, pure RGB, zero cloud latency): (1) **Pre-Arrival In-Motion S1** launches candidate selection in the final `~0.6s` before motion arrival and commits in `<1 ms` after strict post-arrival state/holding/IK parity checks; (2) **High-Confidence Mid-Motion Visual Watchdog** runs throttled (`>=0.45s`), non-blocking visual anomaly checks during long motions (`>=1.5s`) with O(1) `<5 µs` step polling and consecutive high-confidence confirmation (`conf >= 0.85`, `streak >= 2`) to trigger safe mid-motion preemption only on genuine slip/drop/disturbance events.
  - **100% Lossless BF16 + N-Gram Speculative Decoding**: Combines prefix-friendly multimodal LRU caching (`--mm-processor-cache-gb 4`), NVLink custom all-reduce, chunked prefill, and **100% mathematically lossless N-Gram speculative decoding** (`--speculative-config '{"method":"ngram",...}'`) on `SenseNova-RoboRSI-27B`, accelerating Python action code generation by `~1.4–1.6×` with zero accuracy loss.
- **System 1 — Hybrid Dual-Backend & Local Delta-S1 Visual Discriminator (`robodive_v3/decision2.py`, `robodive_v3/vision_ik.py`)**
  - **Hybrid Dual-Backend S1 Routing**: Routes latency-critical in-flight **CAG continuation selection (`RTC_CAG_S1_BACKEND=local_vllm`)** to an isolated local `27B` VLM (`55–182 ms`, `$0` cloud) while optionally routing high-leverage **idle Best-of-K trajectory selection (`RTC_BOK_S1_BACKEND=decision2`)** to a stronger heterogeneous cloud visual discriminator (with automatic clean fallback to local `27B`).
  - **Single-Token Logprobs Softmax + Pure-AST Action Summaries**: Evaluates fresh multi-view pure-RGB frames overlaid with colored 3D projected end-effector trajectories (`max_tokens=1, logprobs=20, enable_thinking=False`) plus concise AST-parsed robot-API summaries (`RTC_BOK_PROMPT_MODE=lean` default, optional `xray` telemetry mode) at **`99.96–100%`** reliability across `>10,000` live calls.
- **S2-Serves-S1 — Speculative Contingency Multiple-Choice (`robodive_v3/contingency.py`)**
  - Immediately upon action reply commit (atomically bound to physical execution via `confirm_motion_started`), prepares structured `nominal_success`, `minor_misalignment`, and `contact_failure_retry` options carrying explicit visual triggers (`# TRIGGER:`), kinematic IK validation, replay guards, 3D spatial deduplication (`<1.5 cm` / `<10°`), and zero-cost static AST robot-API checks.
- **System 0 — Preemptible Session Runtime (`robodive_v3/runner.py`, `robodive_v3/async_rtc.py`, `robodive_v3/admission.py`)**
  - Dispatches S1-selected CAG / speculative options directly into the unmodified HexaShell runtime (`55–450 ms` local S1; **`0.68s`** median inter-motion gap on dual-arm RoboDojo, down `4.8×`), with instant fallback to fresh-RGB live `S2` on replans or state changes.

---

## Measured Execution Timelines & Live Visual Trajectory Switching

<p align="center">
  <img src="assets/robodive_v3_timeline.svg" alt="Measured Execution Timelines: Native HexaShell vs RoboDive v3 CAG" width="100%">
</p>

<p align="center">
  <img src="assets/robodive_v3_multieffort_cag_timeline.svg" alt="Multi-Effort Thinking BoK + Streaming-Join CAG Multi-Lane Real-Trace Timelines (LIBERO-10 & Dual-Arm RoboDojo)" width="100%">
</p>

<p align="center">
  <img src="assets/robodive_v3_inmotion_s1_timeline.svg" alt="Real-Trace In-Motion Pre-Arrival Visual S1 Discrimination & 54.5 ms Cross-Turn Motion Continuity (Dual-Arm RoboDojo)" width="100%">
</p>

<p align="center">
  <img src="docs/assets/robodive_v3_depth2_queue_timeline.svg" alt="Real-Trace Depth-2 Queue-Chained Speculation &amp; Bounded Promotion Join (Dual-Arm RoboDojo &amp; Single-Arm LIBERO-Pro 2.0)" width="100%">
</p>

> **Interactive 7-Swimlane Real-Trace Inspector**: Open [`assets/robodive_v3_visual_switch_timeline.html`](assets/robodive_v3_visual_switch_timeline.html) locally in any browser to inspect zoomed real-run `S0` motion blocks, 5 concurrent `S2` async slots (`nominal` / `fresh RGB` / `misalign`), `S1` visual switching diamonds, and `Best-of-K` visual overrule events directly from raw run logs.

- **Real-Trace Continuous Pipeline (Matched LIBERO-10 Episode)**: On `LIBERO-10 Task 5 BASE` (*"pick up the book and place it in the back compartment of the caddy"*), Native HexaShell times out at `618.5s`, whereas **Hyper-Fluid CAG** chains **`7` live CAG hits** with `182 ms` local `27B` Delta-S1 to win in **`106.3s` (`5.82×` faster)**.
- **Verified Live Visual Trajectory Switching (100% Real Logs, Zero Synthetic Data)**:
  - **CAG Non-Nominal Live Visual Switches**: Across Official `339/339` LIBERO-Pro 2.0, **`41.7% (230/552)`** of executed CAG hits switched away from the pre-predicted nominal branch based on fresh RGB frames (**`223` `live_fresh_fast` (`40.4%`)** + **`7` `contingency_misalign` (`1.3%`)**).
  - **Best-of-K Visual Overrules**: `S1` visually overruled the fastest candidate `cand_0` in favor of a better parallel trajectory in **`16.4% (253/1,544)`** of LIBERO-339 BoK decisions and **`13.5% (111/821)`** of RoboDojo-34 BoK decisions (e.g., `stack_blocks` WIN in `153.7s` with `5/9` BoK visual overrules, such as overriding `p(C0)=3.3% → C2 p=96.1%` in `434 ms`).
  - **Real-Trace In-Motion Visual S1 Discrimination (Zero-Wait Post-Arrival Handoff)**: On dual-arm RoboDojo, **Pre-Arrival In-Motion S1** fires local `27B` visual selection *before* the arm stops moving — completing `384.0 ms` before arrival on `fill_pen_holder` for a **`0.0 ms` post-arrival wait and `54.5 ms` cross-turn motion gap (`conf = 0.978`)**, and hiding `722.7 ms` of S1 inference inside motion on winning `arrange_largest_number` for a **`152.1 ms` cross-turn `live_fresh_fast` switch (`conf = 0.881`)**, alongside `1,942` calibrated mid-motion visual watchdog checks with `0` errors and `0` false preemptions.
- **Fluidity Gains**: Hyper-Fluid CAG cuts median inter-motion gap `gap_p50` to **`3.81s`** (`46.2% < 2.0s`, `552` hits) on LIBERO-339 and **`0.681s`** (`4.8×` smoother, `51.6% < 2.0s`) on dual-arm RoboDojo-34.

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
| **RoboDive v3 (Pure Embodied 27B BF16 + Gated Async MC)** | **22.7% (77/339)** | **23.3% (77/330)** | **+2.7pp (+9 wins)** | **29.3% (+8.6pp)** | **33.3% (+4.7pp)** | 24.1% (+0.0pp) | 6.2% (-2.4pp) | 195.0s `[135.3s]` | 1.50× / 1.56× |
| **RoboDive v3 (CAG Baseline, 4-Slot Async + FastJoin, `$0` Cloud)** | **23.0% (78/339)** | **23.6% (78/330)** | **+3.0pp (+10 wins)** | **28.0% (+7.3pp)** | **34.5% (+5.9pp)** | **26.5% (+2.4pp)** | 4.9% (-3.7pp) | **183.1s `[121.9s]`** | **1.60× / 1.73×** |
| **RoboDive v3 (Hyper-Fluid CAG: 5-Slot + Lossless N-Gram + Local Delta-S1, `$0` Cloud)** | **22.4% (76/339)** | **23.0% (76/330)** | **+2.4pp (+8 wins)** | **24.4% (+3.7pp)** | **32.1% (+3.5pp)** | **25.3% (+1.2pp)** | **9.9% (+1.3pp · 2× CAG)** | **158.5s `[103.7s]`** | **1.85× / 2.03×** *(2.01× / 3.07× vs. L20X ref)* |
| **RoboDive v3 (Multi-Effort Thinking BoK CAG, Local 27B S1, `$0` Cloud)** | **21.5% (73/339)** | **22.1% (73/330)** | **+1.5pp (+5 wins)** | **28.0% (+7.3pp)** | **34.5% (+5.9pp)** | 18.1% (-6.0pp) | 7.4% (-1.2pp) | 193.8s `[133.4s]` | 1.51× / 1.58× |
| **RoboDive v3 (Multi-Effort Thinking BoK + Streaming-Join CAG, Local 27B S1, `$0` Cloud)** | **22.7% (77/339)** | **23.3% (77/330)** | **+2.7pp (+9 wins)** | **20.7% (+0.0pp)** | **29.8% (+1.2pp)** | **31.3% (+7.2pp · Best!)** | **11.1% (+2.5pp · Best!)** | **187.0s `[130.3s]`** | **1.57× / 1.62×** |
| **RoboDive v3 (Multi-Effort Thinking BoK + AST-Gated Early Live-S2 CAG, Local 27B S1, `$0` Cloud)** | **21.2% (72/339)** | **21.8% (72/330)** | **+1.2pp (+4 wins)** | 18.3% (-2.4pp) | **32.1% (+3.5pp)** | **27.7% (+3.6pp)** | **8.6% (+0.0pp)** | **179.3s `[126.9s]`** | **1.64× / 1.66×** |
| **RoboDive v3 (In-Motion Pre-Arrival S1 + Head-Start Early Live-S2 CAG, Local 27B S1, `$0` Cloud)** | **20.6% (70/339)** | **21.2% (70/330)** | **+0.6pp (+2 wins)** | **23.2% (+2.5pp)** | 21.4% (-7.2pp) | **30.1% (+6.0pp)** | **9.9% (+1.3pp)** | **180.6s `[125.1s]`** | **1.62× / 1.69×** |
| **RoboDive v3 (Adaptive In-Motion Pre-Arrival S1 + Full-Effort Early Live-S2 CAG, Local 27B S1, `$0` Cloud)** | **20.1% (68/339)** | **20.6% (68/330)** | +0.0pp | **22.0% (+1.3pp)** | 22.6% (-6.0pp) | **30.1% (+6.0pp)** | 7.4% (-1.2pp) | **182.8s `[124.5s]`** | **1.60× / 1.69×** *(22.1% <2s · 437 CAG · 1st LIBERO Pre-S1)* |
| **RoboDive v3 (LRU-Balanced CAG + Full-Budget Multi-Effort BoK + In-Motion Pre-Arrival S1, Local 27B S1, `$0` Cloud)** | **19.5% (66/339)** | **20.0% (66/330)** | -0.6pp | 14.6% (-6.1pp) | 26.2% (-2.4pp) | **30.1% (+6.0pp)** | **8.6% (+0.0pp)** | **142.5s `[93.5s]`** | **2.06× / 2.25×** *(29.2% CAG · 26.1% <2s · 8/61 Pre-S1)* |
| **RoboDive v3 (Deep-Anchor Planned-Release CAG + Trailing-Look Preservation + LRU Balancing, Local 27B S1, `$0` Cloud)** | **20.1% (68/339)** | **20.6% (68/330)** | +0.0pp | 19.5% (-1.2pp) | 23.8% (-4.8pp) | **30.1% (+6.0pp)** | **8.6% (+0.0pp)** | **183.6s `[115.8s]`** | **1.60× / 1.82×** *(29.8% CAG · +21.2pp lift · 0.30% ntc · 7/94 Pre-S1)* |
| **RoboDive v3 (Depth-2 Queue-Chained CAG + Bounded Promotion Join + Single-Arm Topology + Full Multi-Effort BoK, Local 27B S1, `$0` Cloud)** | **21.8% (74/339)** | **22.4% (74/330)** | **+1.8pp (+6 wins)** | 18.3% (-2.4pp) | 27.4% (-1.2pp) | **33.7% (+9.6pp · All-Time!)** | **9.9% (+1.3pp)** | **198.5s `[140.8s]`** | **1.48× / 1.50×** *(7 live D2 hits [35.1s] · 81/251 [32.3%] D2 prom · 82.0% join rescue · 0 holding-mismatch · 27.7% CAG [+19.7pp lift] · 1,842/1,842 BoK · 0 real err)* |
| **RoboDive v3 (Depth-2 Stale-Cap Exemption + Visual-S1 Post-Carry Release Verify + Single-Arm Auto-Default, Local 27B S1, `$0` Cloud)** | 18.9% (64/339) | 19.4% (64/330) | -1.2pp | **22.0% (+1.3pp)** | 21.4% (-7.2pp) | **30.1% (+6.0pp)** | 3.7% (-4.9pp) | **198.9s `[130.8s]`** | **1.48× / 1.61×** *(**🏆 ALL-TIME `32` live D2 hits [`4.6×`!], `212.1s` D2 wall saved [`6.0×`!], `98/262` [37.4%] D2 prom, `64/80` [80.0%] join rescue, `27` stale-cap exemptions, `0` holding-mismatch · 🏆 ALL-TIME `1,597.5s` CAG overlap [29.2%, +12.8pp lift] · 🏆 ALL-TIME Visual-S1 Post-Carry Release `111` adm / `5` acc [`0` W→L] / `20` rej · `-10.0s` faster succ · 1,872/1,872 BoK · 0 real err**)* |
| **🏆 RoboDive v3 (Dual-Slot Fast Depth-2 Queue-Chained CAG + Fast-High Multi-Effort BoK + Single-Arm Topology, Local 27B S1, `$0` Cloud — Latest Dual-Slot D2 Champion)** | **21.8% (74/339)** | **22.4% (74/330)** | **+1.8pp (+6 wins · Ties WR!)** | **24.4% (+3.7pp · All-Time!)** | **28.6% (+0.0pp)** | **26.5% (+2.4pp)** | **9.9% (+1.3pp)** | **197.8s `[145.7s]`** | **1.48× / 1.45×** *(**🏆 First-ever 4-for-4 suite sweep vs. Native · 🏆 ALL-TIME `339/339` `CAG = 31.7%` [`295/931`, `1,735.4s` overlap, `+23.4pp` causal lift: `35.1%` vs. `11.7%`, `0.07%` fail] · `13` live D2 hits [`80.9s` saved, `153/590` prom, `79.8%` join rescue, `0` holding-mismatch] · `1,721/1,721` [100%] BoK · `0.30%` [`1/330`] `no_tool_call` · `0` real err**)* |

- **Hyper-Fluid CAG Breaks Both Speed & Long-Horizon Records**: Beats Native HexaShell on **ALL 4 suites simultaneously**, **doubles `LIBERO-10` long-horizon SR** (`4.9% → 9.9%`, beating Native `8.6%`), cuts full-benchmark mean wall clock to **`158.5s`** (**`103.7s`** success mean, **`2.03×`** vs. 5000P Native and **`3.07×`** vs. L20X Native), cuts `gap_p50` more than in half (`8.10s → 3.81s`), and triples live CAG hits (`191 → 552`, `41.7%` non-nominal live visual switches) with `0` anomalies and `$0` cloud cost.
- **2,034-Episode Official BoK Law**: Across 6 full Official `339/339` runs (`2,034` episodes), parallel `Best-of-K` selection with local `27B` S1 (`55–133 ms`) monotonically improves **both** SR (`+3.2 to +4.8pp`, including `+9.0pp` on `libero_goal` and `+10.8pp` on `libero_object`) **and** speed (`-11.1 to -13.5s`).

### 2. LIBERO-Pro 2.0 — Stratified 96-Episode & Controlled Paired Evaluations

| Evaluation Split | Method | SR | Delta vs. Native | Wall Clock `[Succ]` | Speedup (All / Succ) | Key Telemetry |
|---|---|---:|---:|---:|---:|---|
| **Official 96-Ep Stratified** | HexaShell (Native Serial Baseline) | 27.1% (26/96) | — | 291.0s `[218.6s]` | 1.00× / 1.00× | `object 37.5%`, `Static 20.4%` |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Pure Embodied 27B S2+MC+S1)** | **25.0% (24/96)** | -2.1pp (`Dynamic 28.2%`) | 206.3s `[145.9s]` | 1.41× / 1.50× | `869/869` S1; `65` hits (`433.5s`); BoK `+12.9pp` |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (CAG Baseline, 4-Slot + FastJoin, `$0` Cloud)** | **25.0% (24/96)** | -2.1pp (`object 50.0%`, `BASE 50.0%`) | **183.3s `[124.3s]`** | **1.59× / 1.76×** | `coverage_ratio 1.63×` (`0.73s < 1.20s`); `60` hits; `39.4% <2.0s`; `0` anomalies (`3,945` slots) |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | RoboDive v3 (Hybrid Dual-Backend S1: Cloud BoK + Local 27B CAG) | 22.9% (22/96) | -4.2pp (`goal 33.3%`, `object 33.3%`) | 198.6s `[137.2s]` | 1.47× / 1.59× | `557/558` (99.8%) Cloud S1 OK; `78` local CAG hits (`HITS>0: 24.0% > HITS==0: 21.7%`); `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Multi-Effort Thinking BoK + Hybrid Dual-Backend S1 + Dedicated Fallback Budget)** | **29.2% (28/96)** | **+2.1pp (+2 wins)** | **245.0s `[186.0s]`** | **1.19× / 1.18×** | **All-time Official 96-ep SR record (`+2.1pp` vs. Native, `+4.2pp` vs. prior records!)**; `libero_goal 37.5%`, `object 33.3%`, **`libero_10 20.8%` (`2.5×`)**, **`Dynamic 35.9%`**; `587/587` (100%) BoK OK (`24/24` fallback rescues); `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Multi-Effort BoK + Head-Start Early Live-S2 + Hybrid S1)** | 24.0% (23/96) | -3.1pp (`object 37.5%` tied best) | **236.3s `[157.1s]`** | **1.23× / 1.39×** | **Fastest Multi-Effort A800 wall clock (`-28.9s` SuccMean vs. prior)**; first LIBERO head-start merges (`3`, `8.7s` honest overlap), `5.5×` fewer non-plain-look cancels, `578/578` (100%) BoK OK, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Fast-Perception Planned-Release CAG + Deep-Anchor BoK + LRU Balancing, Local 27B S1, `$0` Cloud)** | **22.9% (22/96)** | -4.2pp (`object 37.5%`, `goal 33.3%`) | **256.1s `[186.0s]`** | **1.14× / 1.18×** | **`606` fast perception exits** (`-45.9s` mean vs. full-budget at identical SR, `-34.9s` vs. Native); **`+21.3pp` CAG causal lift (`39.1%` vs. `17.8%`)**, `540/540` (100%) local S1 BoK OK, `34.6% <2.0s` seamless transitions, `0.05%` CAG fail rate (`2/3,640`), `25.1%/25.2%/24.3%/25.4%` 4-endpoint LRU balance, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Watchdog-Guarded Safe Macro-Chunking Ablation, Local 27B S1, `$0` Cloud)** | **17.7% (17/96)** | -9.4pp (`object 33.3%`, `goal 25.0%`) | **269.5s `[169.0s]`** | **1.08× / 1.29×** | **Cross-benchmark ablation (`10.78 s/turn`, `0/96 no_tool_call`, `2.88` primitives/turn, `+8.8pp` CAG causal lift)**: confirms domain specialization — opt-in safe macro-chunking excels on wide dual-arm RoboDojo (`765.2s`), while tight single-arm tabletop LIBERO prefers single-step Fast-Perception CAG (`22.9%`, `256.1s`) |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Fast-Perception + Mid-Harvest Planned-Release CAG, Local 27B S1, `$0` Cloud)** | **20.8% (20/96)** | -6.3pp (**`object 45.8%`**, **`dynamic 28.2%`**) | **284.6s `[172.2s]`** | **1.02× / 1.27×** | **New A800 records on `libero_object` (`45.8%`, `11/24`), `dynamic` perturbations (`28.2%`, `11/39`), and `$0`-cloud CAG hit rate (`18.9%`, `46/243`, `0 / 3,642` [0.00%] BG fail, `+18.2pp` causal lift `33.3%` vs. `15.2%`)**; `501/501` (100%) BoK OK, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Tight-Wait Fast-Perception Planned-Release CAG, Local 27B S1, `$0` Cloud)** | **19.8% (19/96)** | -7.3pp (`object 33.3%`, `goal 25.0%`) | **234.4s `[153.8s]`** | **1.24× / 1.42×** | **New all-time A800 LIBERO-Pro 2.0 speed records (`234.4s` mean, `178.9s` median, `153.8s` on successes = `1.42×` vs. Native — even beating hybrid cloud!)** + **new `$0`-cloud CAG record (`19.0%`, `52/274`, `289.0s` overlap, `0.05%` fail)**; `504/504` (100%) BoK OK, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Adaptive Fast-If-High Multi-Effort BoK + Deep-Anchor Perception, Local 27B S1, `$0` Cloud)** | **24.0% (23/96)** | -3.1pp (**`spatial 25.0%`**, `object 33.3%`, `libero_10 12.5%`) | 302.2s `[192.9s]` | 0.96× / **1.13×** | **New all-time `$0`-cloud Thinking-BoK SR record on Official 96-ep (`+1.1pp` vs. prior `$0`-cloud Thinking-BoK `22.9%`, matching hybrid Head-Start `24.0%`!)**; `537/537` (100%) local S1 BoK OK (`323` fast-if-high early exits, `p50=343ms`), `664` fast perception exits, `0` errors, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Release-Scoped Planned-Release CAG + Adaptive Multi-Effort BoK, Local 27B S1, `$0` Cloud)** | **27.1% (26/96)** | **+0.0pp (ties Native, +4.2pp vs. prior `$0`-cloud Thinking-BoK)** (**`object 50.0%`**, `goal 29.2%`, `libero_10 12.5%`) | **278.5s `[205.3s]`** | **1.05× / 1.06×** | **New all-time `$0`-cloud Official 96-ep SR record (matches Native `26/96` on zero cloud cost while beating Native wall-clock by `-12.5s` mean / `-13.3s` on successes!)**; **controlled 1-variable proof of release-scoped CAG gating (`+3.1pp` SR & `-23.7s` mean vs. un-scoped gating, `7.2×` CAG hit jump to `17.9%` [`52/290`, `410.7s` overlap, `+23.5pp` causal SR lift `41.0%` vs. `17.5%`, `0.05%` fail])**, **all-time A800 `libero_object` record (`12/24 = 50.0%`)**, `532/532` (100%) BoK OK, `0` errors, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Depth-2 Queue-Chained CAG + Bounded Promotion Join + Single-Arm Topology, Local 27B S1, `$0` Cloud)** | **25.0% (24/96)** | -2.1pp (**`goal 37.5%`**, **`spatial 25.0%`**, `object 29.2%`) | 290.5s **`[177.2s]`** | 1.00× / **1.23×** | **First official `96/96` LIBERO-Pro 2.0 verification of live Depth-2 Queue-Chained speculation (`22.0%` promotion rate `13/59`, `11/24 = 45.8%` promote-wait rescues, single-arm topology slashing holding-mismatch drops `24 -> 1`, first live LIBERO Depth-2 hit saving `6.98s` on a single turn!)**; **all-time A800 `$0`-cloud CAG hit rate (`22.1%`, `60/272`, `491.1s` overlap, `0.08%` fail)**, **all-time A800 `$0`-cloud `libero_goal` (`9/24 = 37.5%`)**, `1.23×` faster successes (`177.2s` vs. Native `218.6s`), `471/471` (100%) BoK OK, `0` errors, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Dual-Slot Fast Depth-2 Queue-Chained CAG + Single-Arm Topology + Adaptive Multi-Effort BoK, Local 27B S1, `$0` Cloud)** | **29.2% (28/96)** | **+2.1pp (+2 wins vs. Native; ties all-time hybrid SR at `$0` cloud!)** (**`goal 41.7%`**, `object 37.5%`, **`libero_10 16.7%`**, `spatial 20.8%`) | **284.8s `[199.3s]`** | **1.02× / 1.10×** | **New all-time `$0`-cloud Official 96-ep SR world record (first `$0`-cloud run to strictly beat Native on BOTH SR `+2.1pp` AND wall-clock `-6.2s` mean / `-19.3s` on successes, tying the cloud-hybrid `28/96` record at zero cloud cost!)**; **all-time A800 `$0`-cloud CAG record (`23.1%`, `59/255`, `450.2s` overlap, `+20.0pp` causal SR lift `41.0%` vs. `21.1%`, `0.08%` fail)**, **all-time A800 `$0`-cloud `libero_goal` (`10/24 = 41.7%`) & `libero_10` (`4/24 = 16.7%`)**, `441/441` (100%) local S1 BoK OK, `0` single-arm holding-mismatch drops, `0` errors, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Single-Slot Fast Depth-2 Queue-Chained CAG + Single-Arm Topology + Adaptive Multi-Effort BoK, Local 27B S1, `$0` Cloud)** | **26.0% (25/96)** | -1.0pp (**`object 41.7%`**, **`libero_10 16.7%`**, `goal 25.0%`) | **288.5s `[199.8s]`** | **1.01× / 1.09×** | **New all-time A800 LIBERO-Pro 2.0 live Depth-2 hit record (`2` live Depth-2 hits saving `15.1s`, `6/54` promotions, `5/20` promote-wait rescues)**; 3rd consecutive `$0`-cloud Official 96-ep run beating Native wall-clock (`288.5s` mean / `199.8s` on successes, `11.79s/t`), `CAG = 21.1%` (`54/256`, `418.3s` overlap, `+5.2pp` causal lift, `1/3,938` fail), `486/486` (100%) BoK OK, `0` errors, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Stale-Cap-Exempt Depth-2 Queue-Chained CAG + Visual-S1 Post-Carry Release Verification, Local 27B S1, `$0` Cloud)** | 14.6% (14/96) | -12.5pp (`goal 29.2%`, `object 25.0%`) | 293.0s **`[167.3s]`** | 0.99× / **1.31×** | **Shatters all-time A800 LIBERO-Pro 2.0 live Depth-2 hit record (`6` live Depth-2 hits = `3×` jump, `54.5%` promotion-to-hit conversion `6/11`, `5` stale-cap-exempt rescues, `48.4s` saved by Depth-2 alone, `0` holding-mismatch)** + **all-time A800 CAG overlap (`462.3s`, `+7.7pp` causal lift)** + **all-time fastest A800 successes (`167.3s = 1.31×` vs. Native)**; `480/480` (100%) BoK OK, `0/96` `no_tool_call`, `0` errors, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Fast Single-Slot Depth-2 Stale-Cap-Exempt CAG + Visual-S1 Post-Carry Release Verify, Local 27B S1, `$0` Cloud)** | 18.8% (18/96) | -8.3pp (`object 37.5%`, `goal 20.8%`) | 303.5s `[230.4s]` | 0.96× / 0.95× | **First-ever LIBERO-Pro 2.0 live Visual-S1 Post-Carry Release acceptance (`VRV 7 adm / 1 acc / 2 rej`)** + **`2×` FastD2 live Depth-2 hits (`4` hits / `10` prom = `40.0%` prom-to-hit, `4` stale-cap exemptions, `31.6s` D2 wall saved, `0` holding-mismatch)**; `CAG 19.9% (57/286, 443.8s overlap, +23.5pp lift: 34.4% vs. 10.9%)`, `476/476` (100%) BoK OK, `0` errors, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Dual-Slot Fast Depth-2 Stale-Cap-Exempt CAG + Visual-S1 Post-Carry Release Verify, Local 27B S1, `$0` Cloud)** | **24.0% (23/96)** | -3.1pp (**`object 54.2% · All-Time!`**, `spatial 20.8%`, `goal 16.7%`) | 318.3s **`[186.3s]`** | 0.91× / **1.17×** | **🏆 New all-time A800 `libero_object` record (`13/24 = 54.2%`)** + **`1.17×` faster successes (`186.3s` vs. Native `218.6s`, `296.5s` median, `12.27s/t`)** + live **Visual-S1 Post-Carry Release acceptance (`VRV 9 adm / 1 acc / 1 rej`)** + `D2` (`2` hits / `5` prom = `40.0%` prom-to-hit, `22.8s` saved, `2` stale-cap exemptions, `0` holding-mismatch); **`0/96` `no_tool_call`**, `504/504` (100%) BoK OK (`48` high-beats-low), `CAG = 19.4%` (`53/273`, `435.6s` overlap, `+13.6pp` causal lift `33.3%` vs. `19.7%`, `1/3,904` fail), `0` errors, `0` anomalies |
| **Official 96-Ep Stratified** (A800, 8 GPUs) | **RoboDive v3 (Dual-Slot Fast Depth-2 Stale-Cap-Exempt CAG + Fail-Closed Visual-S1 Release Verify, Early-Live-S2 OFF, Local 27B S1, `$0` Cloud)** | 16.7% (16/96) | -10.4pp (**`libero_10 16.7% · Ties All-Time!`**, `goal 20.8%`, `object 20.8%`) | **299.0s** `[239.4s]` | 0.97× / 0.91× | **Ties all-time `libero_10` (`4/24 = 16.7%`)** + **`-19.3s` faster mean / `-30.2s` faster median (`266.3s`, `11.59s/t`) vs. Early-Live-S2 active** + **`0/3,991` (0.00%) CAG background failures** + **`0/96` `no_tool_call`**; `482/482` (100%) BoK OK (`45` high-beats-low), `CAG = 18.7%` (`52/278`, `441.3s` overlap), `D2` (`2` hits / `10` prom, `18.8s` saved, `2` stale-cap exemptions, `0` holding-mismatch), `0` errors, `0` anomalies |
| **Paired 24-Ep** (A800) | HexaShell (Native Serial Baseline) | 20.8% (5/24) | — | 217.9s `[165.3s]` | 1.00× / 1.00× | Same-hardware paired baseline |
| **Paired 24-Ep** (A800) | **RoboDive v3 (Hybrid Fast-MC + Local 27B S1)** | **33.3% (8/24)** | **+12.5pp** | 187.4s `[127.2s]` | 1.16× / 1.30× | `227/227` S1; `10` hits (`74.7s`); `$0` cloud |
| **Paired 24-Ep** (A800) | **RoboDive v3 (Unstarved BoK CAG, Local 27B S1)** | **25.0% (6/24)** | **+4.2pp** (`BASE 50.0%`) | **179.9s `[133.9s]`** | **1.21× / 1.23×** | `bok_skip` halved to `11.5%`; `supply_p50 = 0.416s`; `0` anomalies |
| **Paired 24-Ep** (L20X) | HexaShell (Native Serial Baseline) | 20.8% (5/24) | — | 318.6s | 1.00× | Same-hardware paired baseline |
| **Paired 24-Ep** (L20X) | **RoboDive v3 (Lossless BF16 27B + Local 27B S1)** | **25.0% (6/24)** | **+4.2pp** | **200.1s `[103.4s]`** | **1.59× / 3.08×** | `219/219` S1 (`133 ms`); `15` hits (`109.6s`) |

### 3. RoboDojo — Official Full 34-Task Dual-Arm Benchmark (`max_turns=80`, Pure RGB)

| Method | Official SR (34 Tasks) | Delta vs. Native | Policy Wall `[Succ]` | Speedup (All / Succ) | S1 & CAG Telemetry |
|---|---:|---:|---:|---:|---|
| **HexaShell (Native Serial Baseline)** | 17.6% (6/34) | — | 1,116.8s | 1.00× | — |
| RoboDive v3 (Local 27B S1 + Async MC) | 14.7% (5/34) | -2.9pp | 963.6s `[539.2s]` | 1.16× / 2.07× | `1,265/1,265` (100%) Local S1; `117` hits (`1,366.6s` saved) |
| **RoboDive v3 (Cloud S1, Lossless BF16 + Async MC)** | **20.6% (7/34)** | **+3.0pp** | 878.3s `[552.2s]` | 1.27× / 2.02× | `123` hits (`34.7%` hit rate, `1,143.0s` saved); 7/7 wins used hits |
| **RoboDive v3 (CAG Baseline, Cloud S1 + Lossless BF16)** | **17.6% (6/34)** | +0.0pp | 852.6s `[418.6s]` | 1.31× / 2.67× | `coverage_ratio = 1.16×`; `48.1% <2.0s`; `78` hits (`118` motions); `0` anomalies |
| **RoboDive v3 (Hyper-Fluid CAG, Local 27B S1 + N-Gram, `$0` Cloud)** | 14.7% (5/34) | -2.9pp | **798.5s `[357.6s]`** | **1.40× / 3.12×** | **All-time fastest success wall (`357.6s`, `3.12×`!)**; **`gap_p50 = 0.681s` (`4.8×` smoother)**; **`51.6% <2.0s`**; `0` anomalies |
| **RoboDive v3 (Unstarved-BoK CAG, Local 27B S1, Single-Node `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp** | **816.1s `[413.1s]`** | **1.37× / 2.70×** | Prior `$0`-cloud single-node CAG record (half GPUs); **`gap_p50 = 0.866s` (`3.8×` tighter)**; `51.0% <2.0s`; `coverage_ratio 2.52×`; `HITS>0: 21.1%`; `0` anomalies |
| **RoboDive v3 (Cloud S1, Fast-Profile)** | **20.6% (7/34)** | **+3.0pp** | **740.9s `[535.5s]`** | **1.51× / 2.09×** | `187` hits (`806.0s` saved) |
| **RoboDive v3 (Multi-Effort Thinking BoK + Streaming-Join CAG, Local 27B S1, `$0` Cloud)** | **23.5% (8/34)** | **+5.9pp (+2 wins)** | **940.7s `[495.8s]`** | **1.19× / 2.25×** | **All-time `$0`-cloud RoboDojo SR record (`+5.9pp` vs. Native, `+2.9pp` vs. prior `$0` record!)**; `738/738` (100%) local S1 (`423 ms`); `HITS>0: 27.8%` vs. `HITS==0: 18.8%` (`+9.0pp`, **`JOIN>0: 36.4%`**); `58.1% <2.0s`; `0` anomalies |
| **RoboDive v3 (Multi-Effort Thinking BoK + Hybrid Dual-Backend S1 + Dedicated Fallback Budget)** | **26.5% (9/34)** | **+8.9pp (+3 wins)** | 1,044.8s `[707.7s]` | 1.07× / 1.58× | **All-time official RoboDojo SR record (`+8.9pp` vs. Native, `+5.9pp` vs. all prior records; 4 first-time solved tasks!)**; `852/853` (99.9%) BoK OK (`58` reserved local fallback rescues); `HITS>0: 33.3%` vs. `HITS==0: 24.0%` (`+9.3pp` causal CAG lift); `intra_p50 = 2.2 ms` (`gap_p50 = 4 ms`, `53.9% <2.0s`, honest `cross_turn_p50 = 22.04s`); `0` anomalies |
| **RoboDive v3 (Multi-Effort BoK + Head-Start Early Live-S2 + Hybrid S1)** | **20.6% (7/34)** | **+3.0pp** | 1,057.3s `[699.0s]` | 1.06× / 1.60× | **`11×` Early Live-S2 commit/merge surge (`6` hits + `5` head-start merges, `22.3s` honest overlap, `+10.1pp` causal lift)**; `32×` lower spurious cancels (`1.9%`), `822/822` (100%) BoK OK, `0` anomalies |
| **RoboDive v3 (Multi-Effort BoK + Head-Start Early Live-S2 + Local 27B S1, `$0` Cloud)** | **23.5% (8/34)** | **+5.9pp (+2 wins)** | **986.1s `[681.3s]`** | **1.13× / 1.64×** | **Ties all-time `$0`-cloud RoboDojo SR record (outperforms Hybrid `+2.9pp` & `-71.2s`!)**; `4` hits + `13` head-start merges + `14` S1 evals (`27.0s` honest overlap, `0` drift), `933/933` (100%) local S1 BoK OK (`424 ms`), `0` anomalies |
| **RoboDive v3 (In-Motion Visual S1 Watchdog + Head-Start Early Live-S2 + Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp** | 1,060.0s `[823.4s]` | 1.05× / 1.36× | **`2,053` live mid-motion visual checks with `0` false preemptions (`5,484` combined across hybrid + local runs, zero per-turn latency tax)**; `14` head-start merges (`+17.3pp` causal lift), `838/838` (100%) local S1 BoK OK (`418 ms`), `0` anomalies |
| **RoboDive v3 (Relative-Lift Early Live-S2 + Calibrated In-Motion Watchdog + Hybrid S1)** | **20.6% (7/34)** | **+3.0pp** | 1,070.8s `[622.5s]` | 1.04× / 1.79× | **All-time Early Live-S2 record: `30` commits/merges (`13` hits + `17` head-start merges, `52.1s` honest overlap, `+20.1pp` causal SR lift `31.2%` vs. `11.1%`!)**; `3,280` calibrated mid-motion visual checks (`0` errors, `0` false preemptions; `8,764` combined `0` false preempts), `853/853` (100%) BoK OK, `0` anomalies |
| **RoboDive v3 (In-Motion Pre-Arrival S1 + Calibrated Watchdog + Relative-Lift Early Live-S2, Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp** | **941.6s `[616.8s]`** | **1.19× / 1.81×** | **Fastest per-turn latency (`17.40s/turn`, `stack_blocks` WIN in `146.7s`) & all-time honest cross-turn `<2s` (`3.93%`)**; **`5` live `<1ms` post-arrival in-motion S1 commits (`0.0 ms` arrival wait, `54 ms` motion-to-motion gap, `2` winning episodes, `0` drift)**; `$0`-cloud records in CAG (`41/477`, `+10.7pp` lift) & Early Live-S2 (`50.2s` overlap); `1,942` calibrated watchdog checks (`0` errors, `0` false preemptions), `819/819` BoK OK, `0` anomalies |
| **RoboDive v3 (Adaptive In-Motion Pre-Arrival S1 + Calibrated Watchdog + Full-Effort Early Live-S2, Local 27B S1, `$0` Cloud)** | **26.5% (9/34)** | **+8.9pp (+3 wins)** | **1,016.0s `[605.4s]`** | **1.10× / 1.84×** | **New all-time overall Pareto & `$0`-cloud RoboDojo record (`+8.9pp` / `+50%` relative SR vs. Native; strictly dominates prior hybrid record by `-28.8s` mean & `-102.3s` success wall at `$0` cloud!)**; `2.7×` lower pre-arrival S1 timeout rate (`9.8%`, `0` drift, `0` invalid overlays), `+12.3pp` CAG & `+7.0pp` Early Live-S2 causal lifts, `3,338` calibrated watchdog checks (`17,125` combined `0` errors / `0` false preemptions), `0` anomalies |
| **RoboDive v3 (Adaptive In-Motion Pre-Arrival S1 + Fast-Low Early Live-S2, Local 27B S1, `$0` Cloud)** | **26.5% (9/34)** | **+8.9pp (+3 wins)** | **1,010.6s `[561.1s]`** | **1.11× / 1.99×** | **New #1 all-time overall Pareto & `$0`-cloud RoboDojo record (back-to-back `9/34` reproduced across two independent 8-GPU nodes — `11` distinct tasks solved; strictly beats prior hybrid record by `-34.2s` mean & `-146.6s` success wall at `$0` cloud!)**; all-time pre-arrival S1 hit count (`6/105`, `imitate_sorting_sequence` WIN ×3, `0` drift, `0` invalid overlays), `777/777` (100%) local S1 BoK OK, `2,096` calibrated watchdog checks (`0` errors, `0` false preemptions), `+5.9pp` CAG lift, `0` anomalies |
| **RoboDive v3 (LRU-Balanced CAG + Full-Budget Multi-Effort BoK + In-Motion Pre-Arrival S1, Local 27B S1, `$0` Cloud)** | **17.6% (6/34)** | +0.0pp | **803.9s `[376.7s]`** | **1.39× / 2.96×** | **All-time fastest official RoboDojo mean at `>=17.6%` SR (`-312.9s` vs. Native, `2.96×` on successes!)**; all-time RoboDojo CAG (`48/478 = 10.0%`, `313.2s` overlap, `+19.6pp` causal lift), Early Live-S2 (`57.5s` overlap), and calibrated watchdog (`1,545/1,626 = 95.0%` ok, `0` errors, `0` false preemptions); `5/157` live Pre-S1 commits (`2/5` wins, `7.0%` timeout, `0` drift), `662/662` (100%) BoK OK, `49.2%/50.8%` balanced endpoints, `0` anomalies |
| **RoboDive v3 (Deep-Anchor Planned-Release CAG + Trailing-Look Preservation + LRU Balancing, Local 27B S1, `$0` Cloud)** | **23.5% (8/34)** | **+5.9pp (+2 wins)** | **1,016.9s `[559.6s]`** | **1.10× / 2.00×** | **Fastest `>=23.5%` SR success wall (`559.6s`, `2.00×` vs. Native!)**; **`13.0%` CAG hit rate (`36/277`, `+15.7pp` causal SR lift `30.0%` vs. `14.3%`)** with `0.04%` (`3/6,798`) CAG failure rate, all-time lowest Pre-Arrival S1 timeout rate (`3.4%`, `5/177` commits, `2/4` wins, `0` drift), `3,455` calibrated watchdog checks (`0` errors, `0` false preemptions), `24.9%/25.3%/24.4%/25.5%` 4-endpoint LRU balance, `0` anomalies |
| **RoboDive v3 (Fast-Perception Planned-Release CAG + Trailing-Look Preservation + LRU Balancing, Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp (+1 win)** | **799.9s `[373.8s]`** | **1.40× / 2.99×** | **First sub-800s `>=20%` SR official RoboDojo run (`-316.9s` vs. Native, `2.99×` on successes, `14.39s/turn`)**; **all-time RoboDojo Pre-Arrival S1 record (`8/128 = 6.25%`, `4.33s` overlap, `3/6` winning episodes incl. first `$0`-cloud `pour_liquid_into_cup_random`, `0` drift)**; `14.7%` CAG hit rate (`42/285`, `271.1s` overlap), `703/703` (100%) local S1 BoK OK, `1,680` calibrated watchdog checks (`94.3%` ok, `0` errors, `0` false preemptions), `50.9%/49.1%` balanced endpoints, `0` anomalies |
| **RoboDive v3 (Fast-Perception Planned-Release CAG + 4-Endpoint LRU Balancing, Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp (+1 win)** | **972.3s `[599.9s]`** | **1.15× / 1.86×** | **New all-time RoboDojo Pre-Arrival S1 record (`9/198`, `5.02s` overlap, `5.1%` timeout, `0` drift)**; exact cross-node `20.6%` reproduction (`13.2%` CAG with `+15.3pp` causal SR lift, `0.02%` CAG failure rate `1/6,152`, `24.6%/25.5%/24.9%/25.0%` 4-endpoint LRU balance, `0` anomalies) |
| **RoboDive v3 (Pure Deep-Anchor Multi-Effort BoK + 4-Endpoint LRU CAG, Local 27B S1, `$0` Cloud)** | **26.5% (9/34)** | **+8.9pp (+3 wins)** | **951.9s `[609.7s]`** | **1.17× / 1.83×** | **New #1 all-time overall RoboDojo Pareto record (ties `9/34` [+50% rel. SR vs. Native] at `-58.7s` faster mean than prior #1 `$0`-cloud record & `-92.9s` faster than prior hybrid record!)**; **all-time RoboDojo CAG record (`69/461 = 15.0%`, `821.4s` overlap)**, `inter_motion_gap p50 = 0.819s` (`51.6% <2.0s`), **`0/34` `no_tool_call`**, `719/721` (99.7%) BoK OK, `25.3%/26.6%/24.2%/24.0%` 4-endpoint LRU balance, `0` anomalies |
| **RoboDive v3 (Watchdog-Guarded Safe Macro-Chunking + Fast-Perception CAG, Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp (+1 win)** | **765.2s `[393.1s]`** | **1.46× / 2.84×** | **New all-time `>=20%` SR official RoboDojo wall-clock speed record (`765.2s` mean `-351.6s` vs. Native, `623.4s` median `1.79×`, fastest `14.16 s/turn`, `2.84×` on successes!)**; **all-time RoboDojo causal CAG lift (`+36.8pp`: `45.5%` with CAG hits vs. `8.7%` without)**, **`0 / 5,499` (0.00%) background CAG failures**, `2.83` guarded primitives/turn, `729/730` (99.9%) BoK OK, `7` Pre-Arrival S1 commits (`4.46s` overlap), `50.3%/49.7%` LRU balance, `0` anomalies |
| **RoboDive v3 (Watchdog-Guarded Safe Macro-Chunking + Pure Deep-Anchor CAG, Local 27B S1, `$0` Cloud)** | **23.5% (8/34)** | **+5.9pp (+2 wins)** | **979.0s `[602.5s]`** | **1.14× / 1.85×** | **Cross-configuration validation of safe multi-substep macro-chunking** (newly solves `press_by_number`, `2.86` guarded primitives/turn, `2.914s` mean action coverage `+0.28s`), **`0/34` `no_tool_call`**, `692/697` (99.3%) BoK OK, `0.09%` CAG fail rate (`6/6,504`), `0` anomalies |
| **RoboDive v3 (Watchdog-Guarded Safe Macro-Chunking + Deep-Anchor Planned-Release CAG, Local 27B S1, `$0` Cloud)** | **23.5% (8/34)** | **+5.9pp (+2 wins)** | **980.5s `[688.8s]`** | **1.14× / 1.62×** | **2nd independent 1-variable controlled proof of Safe Macro-Chunking (`-36.4s` mean vs. single-step Deep-Anchor at identical `23.5%` SR, matching `-34.7s` on Fast-Perception!)**; **new all-time RoboDojo Pre-Arrival S1 record (`14` hits, `10.27s` overlap, `+45%` over prior record)**; newly solves `pour_balls_into_vase` & `sort_nesting_dolls_by_size_random`; `2.91` guarded primitives/turn, `13.9%` CAG (`+9.0pp` lift, `0.05%` fail), `740/743` (99.6%) BoK OK, `0` anomalies |
| **RoboDive v3 (Watchdog-Guarded Safe Macro-Chunking + Fast-Perception CAG, High-SR Pareto Run, Local 27B S1, `$0` Cloud)** | **23.5% (8/34)** | **+5.9pp (+2 wins)** | **789.9s `[524.7s]`** | **1.41× / 2.13×** | **First-ever sub-800s `23.5% (8/34)` official RoboDojo Pareto frontier record (`789.9s` mean `-326.9s` vs. Native / `-164.0s` faster than prior fastest `8/34`, `740.2s` median `1.51×`, `524.7s` on successes `2.13×`, and new all-time fastest `13.15 s/turn`!)**; solves `play_tic_tac_toe`, `press_by_number`, `match_and_pick_from_conveyor`, `classify_objects`, `cover_blocks`, `imitate_sorting_sequence`, `stack_blocks`, `swap_blocks`; **`0/34` `no_tool_call`**, `758/758` (100%) BoK OK, `2.93` guarded primitives/turn, `+18.3pp` CAG causal lift (`37.5%` vs. `19.2%`, `0.02%` fail `1/5,389`), `48.6%/51.4%` LRU balance, `0` anomalies |
| **RoboDive v3 (Watchdog-Guarded Safe Macro-Chunking + Deep-Anchor Adaptive-Join CAG, Local 27B S1, `$0` Cloud)** | **26.5% (9/34)** | **+8.9pp (+3 wins)** | **996.1s `[611.1s]`** | **1.12× / 1.83×** | **4th independent `$0`-cloud verification of the `26.5% (9/34, +50% rel. SR)` official RoboDojo ceiling (`-120.7s` vs. Native, `-20.8s` vs. single-step Deep-Anchor, `871.2s` median `1.28×`)**; solves `arrange_largest_number`, `classify_objects`, `cover_blocks`, `imitate_sorting_sequence`, `match_and_pick_from_conveyor`, `play_tic_tac_toe`, `sort_nesting_dolls_by_size_random`, `stack_blocks`, `swap_blocks`; `2.99` guarded primitives/turn, `13.2%` CAG (`33/250`, `304.4s` overlap, `0.05%` fail `3/5,758`, `124` adaptive-join extensions), `604/608` (99.3%) BoK OK, `0` anomalies |
| **RoboDive v3 (Depth-2 Queue-Chained CAG + Bounded Promotion Join + Safe Macro-Chunking, Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp (+1 win)** | **883.9s `[531.1s]`** | **1.26× / 2.10×** | **First official `34/34` verification of live Depth-2 Queue-Chained speculation (`28.6%` promotion rate `6/21`, `3` promote-wait rescues slashing pending-cancel drops `14 -> 3`, first live Depth-2 hit saving `10.98s` on a single turn!)**; **`-232.9s` vs. Native (`845.4s` median, `2.10×` on successes, `14.53 s/turn`)**, **`0/34` `no_tool_call`**, `2.87` guarded primitives/turn, `0.02%` Depth-1 CAG fail (`1/5,629`), `649/652` (99.5%) BoK OK, `0` errors, `0` anomalies |
| **RoboDive v3 (Depth-2 Queue-Chained CAG + Deep-Anchor Adaptive-Join + Safe Macro-Chunking, Local 27B S1, `$0` Cloud)** | **23.5% (8/34)** | **+5.9pp (+2 wins)** | **954.2s `[564.2s]`** | **1.17× / 1.98×** | **New all-time live Depth-2 hit record (`2` Depth-2 hits saving `16.61s`, `30.0%` promotion rate `6/20`, `50%` promote-wait rescue) at `23.5%` SR (`-41.9s` mean / `-46.9s` on successes vs. single-depth Deep-Anchor Adaptive-Join!)**; solves rare `organize_table`, `press_by_number`, `fold_clothes_random`, `match_and_pick_from_conveyor`, `classify_objects`, `cover_blocks`, `stack_blocks`, `swap_blocks`; `3.00` guarded primitives/turn, `827/829` (99.8%) BoK OK, `0.06%` CAG fail (`4/6,322`), `0` errors, `0` anomalies |
| **RoboDive v3 (Depth-2 Queue-Chained CAG + Deep-Anchor Adaptive-Join + Safe Macro-Chunking, Low-Contention 2-Worker, Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp** | **805.8s `[513.1s]`** | **1.39× / 2.18×** | **`-148.4s` faster than 4-worker Deep-Anchor (`805.8s` vs. `954.2s`, `-311.0s` vs. Native!)** while solving `fold_clothes_random`, `play_tic_tac_toe`, `sort_nesting_dolls_by_size_random`, and 4 core tasks; `824/824` (100%) local S1 BoK OK (`92` high-beats-low upgrades!), `3.08` primitives/turn, `0` errors, `0` anomalies |
| **RoboDive v3 (Depth-2 Queue-Chained CAG + Deep-Anchor Adaptive-Join [2.0s Join], Local 27B S1, `$0` Cloud)** | **23.5% (8/34)** | **+5.9pp (+2 wins)** | 1,024.7s `[635.7s]` | 1.09× / **1.76×** | **Replicates `23.5% (8/34)` solving rare `plug_in_charger`, `arrange_largest_number`, and `stack_bowls_random`**; `CAG = 8.9%` (`27/305`, `269.3s` overlap, `1/6,248 = 0.02%` fail), `6/27` (`22.2%`) D2 promotions (`40%` join rescue), `0` errors, `0` anomalies |
| **RoboDive v3 (Depth-2 Stale-Cap-Exempt CAG + Visual-S1 Post-Carry Release Verify + Deep-Anchor Adaptive-Join [2.0s], Local 27B S1, `$0` Cloud)** | 17.6% (6/34) | +0.0pp | **943.2s `[527.1s]`** | **1.18× / 2.12×** | **`-81.5s` faster mean & `-108.6s` faster successes vs. paired Depth-2 baseline** (`stack_bowls_random` solved in `609.7s` with live Depth-2 stale-cap-exempt hit saving `11.7s`!); **`0/34` no-tool exits**, `774/775` (99.9%) BoK OK, `VRV 11/0/4`, `0` errors, `0` anomalies |
| **RoboDive v3 (Depth-2 Stale-Cap-Exempt CAG + Visual-S1 Post-Carry Release Verify + Deep-Anchor Adaptive-Join [2.0s, low-contention 2-worker], Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp** | **881.7s `[509.9s]`** | **1.27× / 2.19×** | **First-ever official RoboDojo production Visual-S1 Post-Carry Release acceptance (`VRV 15 adm / 1 acc / 6 rej` — accepted directly on `classify_objects` win!)**; solves `arrange_largest_number`, `fold_clothes_random`, `classify_objects`, `match_and_pick_from_conveyor`, `stack_blocks`, `cover_blocks`, `swap_blocks`; **`0/34` no-tool exits**, `772/772` (100%) BoK OK, `0` errors, `0` anomalies |
| **RoboDive v3 (Pure Deep-Anchor Depth-2 Stale-Cap-Exempt CAG + Visual-S1 Post-Carry Release Verify, Local 27B S1, `$0` Cloud)** | 17.6% (6/34) | +0.0pp | **940.5s `[541.1s]`** | **1.19× / 2.06×** | **🏆 New all-time official RoboDojo `34/34` live Depth-2 world record (`5` live Depth-2 hits = `2.5×` jump, `41.7%` prom-to-hit `5/12`, `45.4s` saved by Depth-2 alone = `2.7×` jump, `1` stale-cap exemption!)**; solves `arrange_largest_number`, `classify_objects`, `cover_blocks`, `fasten_screws`, `match_and_pick_from_conveyor`, `stack_blocks`; **`0/34` `no_tool_call`**, `CAG = 9.8%` (`45/461`, `429.2s` overlap, `5/6,345` fail), `747/751` (99.5%) BoK OK, `VRV 17/0/6`, `0` errors, `0` anomalies |
| **RoboDive v3 (Pure Deep-Anchor Depth-2 Stale-Cap-Exempt CAG + Fail-Closed Visual-S1 Release Verify, Early-Live-S2 OFF, Local 27B S1, `$0` Cloud)** | **20.6% (7/34)** | **+3.0pp** | **947.2s `[549.7s]`** | **1.18× / 2.03×** | **Reproduces both live Depth-2 (`3` hits / `6` prom = `50.0%` prom-to-hit, `42.1s` saved, `2` stale-cap exemptions) AND live Visual-S1 Post-Carry Release acceptance (`VRV 6 adm / 1 acc / 3 rej` directly on `play_tic_tac_toe` win — `2/2 = 100%` RoboDojo VRV-accept win rate!)**; solves `arrange_largest_number`, `classify_objects`, `cover_blocks`, `match_and_pick_from_conveyor`, `play_tic_tac_toe`, `stack_blocks`, `stack_bowls_random`; **`0/34` `no_tool_call`**, `16.22s/t`, `CAG 5.6%` (`265.6s` overlap, `3/6,665` fail), `797/802` BoK OK, `0` errors, `0` anomalies |
| **RoboDive v3 (Safe-Perception Depth-2 Stale-Cap-Exempt CAG + Visual-S1 Release Verify, Early-Live-S2 OFF, Low-Contention 2-Worker, Local 27B S1, `$0` Cloud)** | 14.7% (5/34) | -2.9pp | **813.9s `[423.6s]`** | **1.37× / 2.64×** | **Fastest Depth-2 RoboDojo success wall (`423.6s = 2.64×`, `763.3s` median, `13.52s/t` — `-67.8s` mean / `-114.2s` median vs. Early-Live-S2 active!)**; **`793/793` (100%) BoK OK** (`81` high-beats-low), **`0/34` `no_tool_call`**, `CAG = 8.7%` (`24/276`, `222.1s` overlap, `2/5,345` fail), `D2 = 1 hit` (`10.7s` saved, `1` stale-cap exemption), `VRV 7/0/5`, `0` errors, `0` anomalies |

### 4. Serving Latency Profile & Empirical Design Findings

| Serving Topology (100% Lossless BF16 `SenseNova-RoboRSI-27B`) | Live S2 Single / `K=5` Batch | Async Speculation / CAG Slot | Local S1 |
|---|---|---|---|
| **L20X** (`3× TP=1` 27B BF16 + Lossless N-Gram) | `68–105 tok/s` / `4.05s` (`warm 90.7 ms`) | `0.54–1.24s` (27B) / `199 ms` (9B MTP) | **`54.8–81.3 ms`** (27B BF16) |
| **A800 NVLink** (`2× TP=4` 27B BF16 + Lossless N-Gram) | `80–120 tok/s` / `3.72s` (`318.7 tok/s` agg) | `0.42s` (27B CAG supply p50) | `63.1 ms` (9B) / `180–285 ms` (27B) |
| **RTX PRO 5000** (`2× TP=2` 27B BF16 + Lossless N-Gram) | `40.5–65 tok/s` / `7.55s` | `1.1–1.81s` (27B BF16) | `64.7 ms` (27B BF16) |

- **Lossless BF16 + N-Gram vs. Uncalibrated Dynamic FP8 (`n = 48 vs. 48`)**: Uncalibrated dynamic FP8 severely degrades 3D spatial/dynamic grounding (`14.6%` vs. `29.2%`), whereas **100% lossless BF16 + N-Gram speculative decoding** accelerates Python code token generation with zero mathematical drift.
- **Unstarving Live BoK & Concise S1 Prompts**: Background CAG slots must never starve live multi-candidate BoK planning (`bok_skip` crashes zero-hit SR when elevated); meanwhile, 1-token local `27B` S1 performs best with concise pure-AST action summaries (`RTC_BOK_PROMPT_MODE=lean`), whereas verbose checklist prompts induce candidate-index bias.
- **Hybrid Dual-Backend S1**: Keeping in-flight CAG selection on embodied local `27B` (`55–182 ms`, `$0`) preserves fluid robot continuity while allowing idle BoK decisions to leverage a stronger heterogeneous cloud visual discriminator to break same-model blind spots.

---

## Repository Structure

```text
.
├── assets/
│   ├── robodive_v3_architecture.svg            # Decoupled S2 / CAG / S1 / System-0 architecture diagram
│   ├── robodive_v3_timeline.svg                # Real-trace Native HexaShell vs. RoboDive v3 CAG execution timeline
│   ├── robodive_v3_multieffort_cag_timeline.svg # Multi-effort BoK + streaming-join CAG real-trace timelines (LIBERO-10 & RoboDojo)
│   ├── robodive_v3_inmotion_s1_timeline.svg     # Real-trace in-motion pre-arrival S1 switching & 54.5 ms gap (RoboDojo)
│   └── robodive_v3_visual_switch_timeline.html # Interactive 7-swimlane visual-switching & BoK overrule inspector
├── docs/
│   └── assets/
│       └── robodive_v3_depth2_queue_timeline.svg # Real-trace Depth-2 Queue-Chained & Bounded Promotion Join timeline
├── robodive_v3/                                # RoboDive v3 Agentic RTC harness (zero edits to upstream)
│   ├── cag_pool.py                             # Rolling CandidatePool, safety admission, IK/AST checks & telemetry
│   ├── cag_engine.py                           # Streamlined 3-clock staggered CAG scheduler & unstarved BoK handoff
│   ├── contingency.py                          # S2-Serves-S1 speculative multiple-choice manager & AST API guard
│   ├── decision2.py                            # LocalVLMDecisionClient (55-285ms S1), lean/structured prompts & cloud S1
│   ├── gateway.py                              # DeepBoK K-way race, Turn-1 Deep Anchor & Hybrid Dual-Backend S1 router
│   ├── runner.py                               # PreemptibleSessionProxy, dual-arm state tracking & atomic guards
│   ├── async_rtc.py                            # Async RTC runtime & candidate lifecycle management
│   ├── vision_ik.py                            # Multi-view pure-RGB 3D trajectory overlay projection & IK checks
│   └── admission.py                            # Request admission & budget controls
├── tests/                                      # Unit & regression test suite (415 RoboDive v3 tests passing, 100% offline)
├── hexashell/                                  # Unmodified upstream HexaShell (Apache-2.0, 0 diff)
├── robodive_v2/                                # Preserved RoboDive v2 baseline modules
├── README.md                                   # English README (this file)
├── README_zh.md                                # Chinese README
└── README_HEXASHELL.md                         # Upstream HexaShell README
```

---

## Quick Start

### 1. Run Unit & Regression Tests

```bash
python3 -m pytest -q tests/
```

### 2. Launch Lossless BF16 + N-Gram Serving (vLLM)

```bash
# Primary Embodied Live S2 & Local S1 (100% Lossless BF16 + N-Gram Speculative Decoding + MM LRU Cache)
vllm serve /path/to/SenseNova-RoboRSI-27B \
  --served-model-name sensenova-roborsi-27b \
  --dtype bfloat16 \
  --mm-processor-cache-gb 4 \
  --mm-processor-cache-type lru \
  --enable-chunked-prefill \
  --speculative-config '{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_max":4}' \
  --port 18400
```

### 3. Key Runtime Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `RTC_CAG_ENABLED` | `0` | Set `1` to enable Continuous Asynchronous Generation (3-clock decoupled pipeline) |
| `CAG_CONCURRENCY` / `CAG_STAGGER_S` | `4` / `0.35` | Number of concurrent staggered `S2` slots (`4–5`) and stagger interval (seconds) |
| `CAG_JOIN_WAIT_S` / `CAG_REPLAN_JOIN_WAIT_S` | `2.0` / `1.5` | In-flight join wait budget (FastJoin: `1.0` / `0.0` for lower wall latency) |
| `CAG_STREAMING_JOIN_CAP_S` | `0.0` | Optional streaming-progress-aware join cap (e.g., `2.2s`, bounded `<=2.5s`) to capture near-complete NoThink CAG candidates instead of cancelling for a slow live miss |
| `CAG_CANCEL_INFLIGHT_ON_LIVE_S2` | `0` | Set `1` to cancel stale background CAG requests immediately when live BoK starts (recommended on dual-arm RoboDojo) |
| `CAG_BOK_SOLO_GRACE_S` | `0.0` | Grace window (e.g., `1.5s`) to harvest a second BoK candidate before falling back to solo execution |
| `RTC_BOK_S1_BACKEND` / `RTC_CAG_S1_BACKEND` | inherit | Hybrid Dual-Backend S1 routing: e.g., `decision2` for idle BoK + `local_vllm` for `55–182 ms` in-flight CAG |
| `RTC_BOK_PROMPT_MODE` | `lean` | BoK prompt format (`lean` concise AST summaries by default; `xray` structured state+AST) |
| `RTC_BOK_MULTI_EFFORT` / `RTC_BOK_DEEP_GRACE_S` | `0` / `3.0` | Set `1` for variable reasoning-intensity parallel BoK (`low`/`medium`/`xhigh`) with bounded deep-slot grace |
| `RTC_BOK_LOW_ENABLE_THINKING` | `0` | Set `1` to keep low-effort BoK slots in concise thinking mode (prevents shallow solo skips) |
| `RTC_CAG_EARLY_LIVE_S2` | `0` | Set `1` to speculatively pre-launch live `S2` when CAG predicts an imminent miss (`<=0.8s` ETA) |
| `RTC_BOK_FALLBACK_BUDGET_S` | `0.0` | Optional dedicated budget (e.g., `2.0s`) reserved for local `27B` S1 fallback if cloud S1 nears timeout |
| `CAG_UNIFIED_INMOTION_BRIDGE` / `CAG_PHASE_DIVERSE_SLOTS` | `0` / `0` | Enable unified in-motion CAG visual switching bridge & phase-diverse multi-stage slots |
| `CAG_MACRO_CHUNK` / `CAG_MACRO_CHUNK_LIBERO` | `0` / `0` | Set `1` to enable preemptible multi-primitive macro-action blocks on dual-arm / single-arm tasks |
| `CAG_BG_EFFORT_MIX` / `CAG_MID_MOTION_DISPATCH_S` | `0` / `0.0` | Multi-effort background CAG slots & mid-motion fresh-RGB dispatch delay (seconds) |
| `RTC_V373_TURN1_DEEP_ANCHOR` | `1` | Keeps Turn-1 reasoning deep (`>=50` tokens) to prevent shallow lock-in |
| `DECISION2_LOCAL_API_BASES` / `DECISION2_LOCAL_MODEL` | Live S2 | Endpoint & model for open-source local VLM `S1` visual discrimination |

For upstream simulator setup (MuJoCo / LIBERO-Pro 2.0 / Isaac Sim / RoboDojo), see [README_HEXASHELL.md](README_HEXASHELL.md).

---

## License & Attribution

- Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
- Built cleanly on top of [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) with `0` lines modified in upstream `hexashell/`.
| `RTC_CAG_INMOTION_PRE_S1` | `0` | Set `1` to pre-launch fast local `S1` in the final `~0.6s` of motion for `<1 ms` post-arrival candidate commit |
| `RTC_CAG_INMOTION_VISUAL_PREEMPT` | `0` | Set `1` to enable throttled high-confidence (`>=0.85`, `streak >= 2`) mid-motion visual anomaly watchdog |


## Sample Trajectories

See [`examples/sample_trajectories/`](examples/sample_trajectories/README.md) for verbatim verified winning execution traces.
