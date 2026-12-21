<h1 align="center">RoboDive v3 (Agentic RTC)</h1>

<p align="center">
  <strong>Real-Time Chunking & S2-Serves-S1 Speculative Contingency Harness Built Cleanly on Apache-2.0 HexaShell</strong>
</p>

<p align="center">
  English · <a href="README_zh.md">简体中文</a> · <a href="README_HEXASHELL.md">Upstream HexaShell README</a>
</p>

---

## Overview

**RoboDive v3 (Agentic RTC)** is a decoupled **System-2 / System-1** embodied control harness built as a non-invasive layer () on top of [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) (Apache-2.0). Upstream , , , and  are kept strictly unmodified ( lines diff).

Instead of forcing a single slow synchronous planner () to freeze the robot for  on every turn, **RoboDive v3** decouples **generation ()** from **visual discrimination ()** and lets  proactively prepare structured multiple-choice contingencies for :

- **S2-Serves-S1 Speculative Contingency Multiple-Choice ()**
  - Upon action reply commit (, confirmed atomically when physical motion starts via ),  spawns  parallel speculative branches covering distinct physical outcomes — , , and  (automatically suppressed when ).
  - Each branch emits an observable visual trigger contract () and passes kinematic IK, replay, spatial deduplication ( / ), and zero-cost static AST robot-API checks before entering the option pool.
  - ** Partial-Move Recovery ()**: Preserves the active speculative wave on non-exception partial physical moves ( / ) so  can immediately dispatch  or  instead of discarding the wave and stalling for a full live replan.
  - When the motion settles,  inspects fresh multi-view pure-RGB frames plus 3D projected trajectory overlays and selects  in  — bypassing an entire  live  turn on hits and safely falling back to live  on mismatches.
- **Open-Source Local VLM  Visual Discriminator ()**
  -  runs single-token () visual softmax scoring over multi-view pure-RGB frames and colored 3D trajectory overlays ().
  - Achieves **** (L20X) / **** (A800) with **** reliability across  live calls,  cloud API calls, and  rate-limit failures, with calibrated 4-choice BoK override thresholds ().
- **Deep-CoT Anti-Lock-In & Lossless BF16 Serving (, , )**
  - **Turn-1 Deep-CoT Anchor ()**: Prevents shallow-CoT ( reasoning tokens) in-context lock-in on Turn 1 ( deep Turn 1 vs  baseline).
  - **Zero-Step-Tax & Fast Perception ()**: Preserves full  DeepBoK (,  harvest) on action turns while slashing non-Turn-1 read-only perception dead-air.
  - **Lossless BF16 Serving & Disjoint Fast-Slow Routing ()**: Uses , NVLink custom all-reduce, and  on 100% lossless BF16 , with optional disjoint  /  routing (e.g.,  with native lossless  speculative decoding).

---

## Execution Timeline Schematic (Measured  vs  Traces)

Measured directly from real  +  timestamps (, pure RGB):



### Verified Serving Infrastructure Acceleration (, Lossless BF16)

| Hardware & Serving Topology | Live S2 Single /  Batch | Async MC () | Local S1 | Speedup vs  |
|---|---|---|---|---|
| **L20X ( BF16 27B +  9B MTP)** | **** / **** () | **** (9B MTP) / **** (27B) | **** (27B BF16) | MC ****, S1 ****, live succ **** |
| **A800 NVLink ( BF16 27B +  9B MTP)** | **** / **** ( agg) | **** () | **** (9B) / **** (27B) | MC ****, Live S2  **** |
| **RTX PRO 5000 Blackwell ( BF16 27B)** | **** (beats SM120 FP8!) / **** | **** (27B BF16) / **** (9B) | **** (27B BF16) | MC ****, S1 **** |

---

## Evaluation Settings

All headline results compare **RoboDive v3** directly against the unmodified synchronous  serial baseline (, ) under identical tasks, seeds, pure-RGB cameras (, zero depth, zero simulator ground truth, zero task/object-name rules, zero cross-episode memory), and official step limits. All latencies are **true end-to-end wall-clock times** (including all waiting, perception, rendering, / inference, and physics execution).

| Benchmark | Simulator & Embodiment | Official Scope | Primary Open-Source Base |
|---|---|---|---|
| **LIBERO-Pro 2.0** | MuJoCo, single-arm Franka Panda (front + wrist pure RGB) | **Full Official 339 episodes** ( runnable +  symmetric upstream simulator errors ), plus Official -ep 4-suite stratified & -ep paired splits |  (plus  cross-base check) |
| **RoboDojo** | Isaac Sim, dual-arm ARX X5 (head + dual-wrist pure RGB, ) | **Full Official 34 tasks** (seed 0, layout 0) |  |
| **RoboClock** |  benchmark (pure RGB) | **8-task paired** ( episodes) |  |

---

## Verified Benchmark Results

### 1. LIBERO-Pro 2.0 — Official Full 339-Episode Benchmark (, Pure RGB)

| Variant | Official SR (339 Raw) | Runnable SR (330 Matched) |  (82) |  (84) |  (83) |  (81) | Wall Clock Mean  | Speedup (Mean / Succ) | Local S1 OK% & MC Wall Saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ** Serial Baseline ()** | 20.1% (68/339) | 20.6% (68/330) | 20.7% | 28.6% | 24.1% | 8.6% | 293.3s  | 1.00× / 1.00× | — |
|  (, Local S1) | 18.9% (64/339) | 19.4% (64/330) | 24.4% | 29.8% | 19.3% | 3.7% | 209.8s  | 1.40× / 1.86× |  (99.96%),  saved |
| ** (, Local S1, Current 339 Champion)** | **22.4% (76/339)** | **23.0% (76/330, +2.4pp)** | **25.6% (+4.9pp)** | **29.8% (+1.2pp)** | **27.7% (+3.6pp)** | **8.6% (+0.0pp)** | **191.0s ** | **1.54× / 1.71×** | ** (99.96%, ),  ()** |

- **Zero Suite Drops Across All 4 Suites**:  on ,  on  (),  on , exact parity on  ( over ).
- **Verified Internal Lift ()**: Turn-1 Deep Anchor held  at ****; Local S1 BoK overrides achieved ** () vs  () ()**;  failures cut  and  cut .

### 2. LIBERO-Pro 2.0 — Official 96-Episode Stratified & 24-Episode Paired Benchmarks

| Scope & Hardware | Variant | SR | Delta vs Paired Base | Wall Clock Mean  | Speedup | Notes |
|---|---|---:|---:|---:|---:|---|
| **Official  Stratified** (Baseline ref) | Serial Baseline () | 27.1% (26/96) | 0.0pp | 291.0s  | 1.00× |  |
| **Official  Stratified** (16× A800) |  (, Local S1) | 24.0% (23/96) | -3.1pp | 223.0s  | 1.30× / 1.32× |  S1;  MC saved |
| **Official  Stratified** (16× A800) |  (, Local S1) | 24.0% (23/96) | -3.1pp () | 230.6s  | 1.26× / 1.56× |  S1;  MC saved |
| **Official  Stratified** (16× A800) | **** (Hybrid  S2+S1 +  MC) | **24.0% (23/96)** | -3.1pp (, ) | **201.7s ** (Fastest A800!) | **1.44× / 1.62×** | **  S1;  MC ready ();  hits (); BoK ** |
| **24-Ep Paired** (16× A800, ) | Serial Baseline () | 20.8% (5/24) | 0.0pp | 217.9s | 1.00× | Paired reference |
| **24-Ep Paired** (16× A800, ) | **** ( S2+S1 +  MC + ) | **33.3% (8/24)** | **+12.5pp** () | **187.4s ** (All-time fastest !) | **1.16×** | **  S1;  hits (); ;  cloud** |
| **24-Ep Paired** (4× L20X, ) | ** Arm E** (Lossless  BF16 ) | **25.0% (6/24)** |  | 200.1s **** | ** succ!** | **  S1 ();  hits (, )** |
| **24-Ep Paired** (4× L20X, ) | Serial Baseline /  +  Local S1 | 58.3% → 54.2% | -4.1pp (1 ep) | 153.0s → 224.7s  | 0.68× (single ) |  S1 ();  succ vs Cloud D2  () |

### 3. RoboDojo — Official Full 34-Task Benchmark (, Dual RTX PRO 5000, Pure RGB)

| Variant | Official SR (34 Tasks) | Delta vs Baseline | Policy Wall  | Speedup (Mean / Succ) | S1 & MC Telemetry |
|---|---:|---:|---:|---:|---|
| ** Serial Baseline ()** | 17.6% (6/34) | 0.0pp | 1,116.8s | 1.00× | — |
|  (, Cloud D2) | **20.6% (7/34)** | **+3.0pp** | 823.5s  | 1.36× | BoK only |
| ** (S2-Serves-S1, Cloud D2, Current Champion)** | **20.6% (7/34)** | **+3.0pp** | **740.9s ** | **1.51× / 2.09×** |  MC hits ( saved) |
|  (Local S1 ) | 14.7% (5/34) | -2.9pp | 914.7s  | 1.22× |  (100%) Local S1;  saved |
|  (Hardened + Anchor + BoK, Local S1) | 14.7% (5/34) | -2.9pp | 963.6s  | 1.16× / 2.07× |  (100%) Local S1;  hits (,  ) |
| ** (Lossless BF16  + Cloud D2 + , Live)** | **In progress : ** | Already matched 34-task base () with 12 left! | **855.8s ** | **1.30× / 1.99×** | ** D2 OK;  MC hits ( saved,  S1 hit rate!)** |

- **RoboClock  8-Task Paired ()**:  speedup on all 4 multi-query tasks (),  lower concurrent sim wall-clock ( zero-shot SR both arms).

---

## Key Empirical Findings ( / ) & Active Full-Benchmark Sprint

1. **Lossless BF16 vs. Uncalibrated Dynamic FP8 ()**: Uncalibrated dynamic  on  degraded 3D spatial/dynamic grounding ( vs , Dynamic  vs ). **All production serving runs now use 100% lossless BF16 for Live .**
2. **Embodied  S1 vs.  S1 vs. Cloud **: Un-embodied  exhibits a   bias as MC . Routing  to embodied  (,  cost) cuts  to  and outperforms Cloud  on short-horizon LIBERO-Pro 2.0 ( vs ), while Cloud  excels on long-horizon dual-arm RoboDojo ( MC hit rate).
3. **Smoking-Gun  Forensic on  MC vs. Embodied  MC**: In  Official-96 (),  -only MC hits held  SR (on par with   while saving /hit), whereas  **non-nominal 3D recovery hits** ( / ) collapsed to ****. We are therefore running **Pure Embodied  ** on A800 Official-96 and comparing  vs  on L20X before launching the **16-GPU Full Official  ** run.

---

## Repository Structure



---

## License

Built cleanly on top of [HexaShell](https://github.com/HexaFuture/HexaShell) under the **Apache License 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
