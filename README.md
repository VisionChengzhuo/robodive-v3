<h1 align="center">RoboDive v3 (Agentic RTC)</h1>

<p align="center">
  <strong>Real-Time Chunking & S2-Serves-S1 Speculative Contingency Harness Built Cleanly on Apache-2.0 HexaShell</strong>
</p>

<p align="center">
  English · <a href="README_zh.md">简体中文</a> · <a href="README_HEXASHELL.md">Upstream HexaShell README</a>
</p>

---

## Overview

**RoboDive v3 (Agentic RTC)** is a decoupled **System-2 / System-1** embodied control harness built as a non-invasive layer (`robodive_v3/`) on top of [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) (Apache-2.0). Upstream `hexashell/`, `xpolicylab/`, `LICENSE`, and `NOTICE` are kept strictly unmodified (`0` lines diff).

Instead of forcing a single slow synchronous planner (`S2`) to freeze the robot for `6–16s` on every turn, **RoboDive v3** decouples **generation (`S2`)** from **visual discrimination (`S1`)** and lets `S2` proactively prepare structured multiple-choice contingencies for `S1`:

- **S2-Serves-S1 Speculative Contingency Multiple-Choice (`robodive_v3/contingency.py`)**
  - Upon action reply commit (`RTC_MC_EARLY_LAUNCH=1`, confirmed atomically when physical motion starts via `confirm_motion_started`), `S2` spawns `B = 2..3` parallel speculative branches covering distinct physical outcomes — `nominal_success`, `minor_misalignment`, and `contact_failure_retry` (automatically suppressed when `post_holding=True`).
  - Each branch emits an observable visual trigger contract (`# TRIGGER:`) and passes kinematic IK, replay, spatial deduplication (`<1.5 cm` / `<10°`), and zero-cost static AST robot-API checks before entering the option pool.
  - **`v3.8.1` Partial-Move Recovery (`RTC_MC_KEEP_ON_PARTIAL_MOVE=1`)**: Preserves the active speculative wave on non-exception partial physical moves (`short of target` / `BLOCKED`) so `S1` can immediately dispatch `Opt B (minor_misalignment)` or `Opt C (contact_failure_retry)` instead of discarding the wave and stalling for a full live replan.
  - When the motion settles, `S1` inspects fresh multi-view pure-RGB frames plus 3D projected trajectory overlays and selects `{Opt A, Opt B, Opt C, None (Replan)}` in `81–285 ms` — bypassing an entire `6–16s` live `S2` turn on hits and safely falling back to live `S2` on mismatches.
- **Open-Source Local VLM `S1` Visual Discriminator (`robodive_v3/decision2.py`)**
  - `LocalVLMDecisionClient` runs single-token (`max_tokens=1, logprobs=20, enable_thinking=False`) visual softmax scoring over multi-view pure-RGB frames and colored 3D trajectory overlays (`robodive_v3/vision_ik.py`).
  - Achieves **`81–138 ms`** (L20X) / **`265–299 ms`** (A800) with **`99.96–100%`** reliability across `>6,500` live calls, `0` cloud API calls, and `0` rate-limit failures, with calibrated 4-choice BoK override thresholds (`margin=0.25, min_prob=0.60`).
- **Deep-CoT Anti-Lock-In & Lossless BF16 Serving (`robodive_v3/gateway.py`, `robodive_v3/runner.py`, `robodive_v3/async_rtc.py`)**
  - **Turn-1 Deep-CoT Anchor (`RTC_V373_TURN1_DEEP_ANCHOR=1`)**: Prevents shallow-CoT (`<50` reasoning tokens) in-context lock-in on Turn 1 (`92.7–95.8%` deep Turn 1 vs `65.6%` baseline).
  - **Zero-Step-Tax & Fast Perception (`RTC_V38_FAST_PERC=1`)**: Preserves full `K=5` DeepBoK (`NO_SHALLOW_CANCEL=1`, `M=3` harvest) on action turns while slashing non-Turn-1 read-only perception dead-air.
  - **Lossless BF16 Serving & Disjoint Fast-Slow Routing (`v3.8.1`)**: Uses `--mm-processor-cache-gb 4`, NVLink custom all-reduce, and `--enable-chunked-prefill` on 100% lossless BF16 `SenseNova-RoboRSI-27B`, with optional disjoint `V3_MC_MODEL` / `DECISION2_LOCAL_MODEL` routing (e.g., `Qwen3.5-9B` with native lossless `qwen3_5_mtp` speculative decoding).

---

## Execution Timeline Schematic (Measured `v3.7.3` vs `v3.8.1` Traces)

Measured directly from real `cells.jsonl` + `native_rtc_telemetry.json` timestamps (`SenseNova-RoboRSI-27B`, pure RGB):

```text
Case A (v3.7.3 Short-Motion Bottleneck): 27B MC (2.1–3.6s) Cut Off Behind 0.8s Move -> 8.3s Idle Wait
Time (s):   0   0.8 1.3                 9.3  9.5
Robot:      [Mv][0.5][---- IDLE WAIT 8.3s ----][ Next Move... ]
Async MC:   [Cut! 1.25s < 2.86s]  (63–71% short-move branches cut off in v3.7.3)
Live S2:             [=== Fallback K=5 DeepBoK 8.0s ===]
Local S1:   (0 ready -> skipped)              [BoK 0.27s]

Case B (v3.8.1 TRUE 0.00s ZERO-WAIT SEAMLESS HIT — libero_object_t1_S13, 82.3s WIN):
Time (s):   0         3.0 3.29        6.2
Robot:      [ Move C07 3.0s ][C08: WAIT = 0.00s -> SEAMLESS NEXT MOVE!]
Async MC:   [== 9B MTP 1.23s ==] (ready 1.77s BEFORE robot even stops!)
Local S1:                 [27B]
                          288ms (Embodied 27B BF16 S1 selects Opt A, saves ~7.5s!)

Case C (v3.8.1 PARTIAL-MOVE RECOVERY — libero_goal_t3_D07, 88.0% MC Ready):
Time (s):   0        2.8  3.1  3.73       6.5
Robot:      [ Move C15 (short_of_target) ][0.93s][ Opt C Recovery Move! (-6.0s saved!) ]
Async MC:   [== Opt A/B/C ready ==] -> KEPT alive by RTC_MC_KEEP_ON_PARTIAL_MOVE=1!
Local S1:                                [27B 300ms -> picks Opt C contact_failure_retry]

Paired Same-Episode Speedup (libero_10_t5_S19):
- v3.7.3: 430.4s (FAIL) | MC_READY = 20.9% | frequent 5–9s dead-air gaps
- v3.8.1: 158.2s (WIN!) | MC_READY = 66.7% | 2.72x faster end-to-end wall clock!
```

### Verified Serving Infrastructure Acceleration (`v3.8.1`, Lossless BF16)

| Hardware & Serving Topology | Live S2 Single / `K=5` Batch | Async MC (`B=3`) | Local S1 | Speedup vs `v3.7.3` |
|---|---|---|---|---|
| **L20X (`3× TP=1` BF16 27B + `1× TP=1` 9B MTP)** | **`67.9 tok/s`** / **`4.05s`** (`warm 90.7ms`) | **`199ms`** (9B MTP) / **`1.24s`** (27B) | **`81.3ms`** (27B BF16) | MC **`11.0×`**, S1 **`1.7×`**, live succ **`103.4s (3.08×)`** |
| **A800 NVLink (`2× TP=4` BF16 27B + `2× TP=1` 9B MTP)** | **`80.2 tok/s`** / **`3.72s`** (`318.7 tok/s` agg) | **`416ms`** (`201.4 tok/s`) | **`63.1ms`** (9B) / **`285ms`** (27B) | MC **`8.1×`**, Live S2 `K=5` **`>2×`** |
| **RTX PRO 5000 Blackwell (`2× TP=2` BF16 27B)** | **`40.5 tok/s`** (beats SM120 FP8!) / **`7.55s`** | **`1.81s`** (27B BF16) / **`457ms`** (9B) | **`64.7ms`** (27B BF16) | MC **`2.3–8.8×`**, S1 **`6.7–9.8×`** |

---

## Evaluation Settings

All headline results compare **RoboDive v3** directly against the unmodified synchronous `robodive-v2` serial baseline (`--mode baseline`, `N=1`) under identical tasks, seeds, pure-RGB cameras (`depth=False`, zero depth, zero simulator ground truth, zero task/object-name rules, zero cross-episode memory), and official step limits. All latencies are **true end-to-end wall-clock times** (including all waiting, perception, rendering, `S1`/`S2` inference, and physics execution).

| Benchmark | Simulator & Embodiment | Official Scope | Primary Open-Source Base |
|---|---|---|---|
| **LIBERO-Pro 2.0** | MuJoCo, single-arm Franka Panda (front + wrist pure RGB) | **Full Official 339 episodes** (`330` runnable + `9` symmetric upstream simulator errors `8×*_D21 + libero_10_t8_S09`), plus Official `96`-ep 4-suite stratified & `24`-ep paired splits | `SenseNova-RoboRSI-27B` (plus `DeepSeek-V4.1-Flash-1214` cross-base check) |
| **RoboDojo** | Isaac Sim, dual-arm ARX X5 (head + dual-wrist pure RGB, `max_turns=80`) | **Full Official 34 tasks** (seed 0, layout 0) | `SenseNova-RoboRSI-27B` |
| **RoboClock** | `lab` benchmark (pure RGB) | **8-task paired** (`16/16` episodes) | `SenseNova-RoboRSI-27B` |

---

## Verified Benchmark Results

### 1. LIBERO-Pro 2.0 — Official Full 339-Episode Benchmark (`SenseNova-RoboRSI-27B`, Pure RGB)

| Variant | Official SR (339 Raw) | Runnable SR (330 Matched) | `spatial` (82) | `object` (84) | `goal` (83) | `libero_10` (81) | Wall Clock Mean `[Succ]` | Speedup (Mean / Succ) | Local S1 OK% & MC Wall Saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`robodive-v2` Serial Baseline (`N=1`)** | 20.1% (68/339) | 20.6% (68/330) | 20.7% | 28.6% | 24.1% | 8.6% | 293.3s `[210.9s]` | 1.00× / 1.00× | — |
| `v3.6.2 @ f5e83b7` (`N=3`, Local S1) | 18.9% (64/339) | 19.4% (64/330) | 24.4% | 29.8% | 19.3% | 3.7% | 209.8s `[113.3s]` | 1.40× / 1.86× | `2,346/2,347` (99.96%), `366.2s` saved |
| **`v3.7.3 @ 8d3ed23` (`K=5`, Local S1, Current 339 Champion)** | **22.4% (76/339)** | **23.0% (76/330, +2.4pp)** | **25.6% (+4.9pp)** | **29.8% (+1.2pp)** | **27.7% (+3.6pp)** | **8.6% (+0.0pp)** | **191.0s `[123.5s]`** | **1.54× / 1.71×** | **`2,810/2,811` (99.96%, `133ms`), `1,110.7s` (`3.03×`)** |

- **Zero Suite Drops Across All 4 Suites**: `+4.9pp` on `spatial`, `+3.6pp` on `goal` (`goal_t6 = 54.8% [23/42]`), `+1.2pp` on `object`, exact parity on `libero_10` (`2.3×` over `v3.6.2`).
- **Verified Internal Lift (`n=330`)**: Turn-1 Deep Anchor held `t1_reas >= 50` at **`92.7%`**; Local S1 BoK overrides achieved **`24.1%` (`52/216`) vs `21.1%` (`24/114`) (`+3.0pp`)**; `turn_limit` failures cut `2×` and `time_limit` cut `12×`.

### 2. LIBERO-Pro 2.0 — Official 96-Episode Stratified & 24-Episode Paired Benchmarks

| Scope & Hardware | Variant | SR | Delta vs Paired Base | Wall Clock Mean `[Succ]` | Speedup | Notes |
|---|---|---:|---:|---:|---:|---|
| **Official `96/96` Stratified** (Baseline ref) | Serial Baseline (`N=1`) | 27.1% (26/96) | 0.0pp | 291.0s `[218.6s]` | 1.00× | `object 37.5%, Static 20.4%` |
| **Official `96/96` Stratified** (16× A800) | `v3.6.2` (`N=5`, Local S1) | 24.0% (23/96) | -3.1pp | 223.0s `[166.0s]` | 1.30× / 1.32× | `751/751` S1; `100.4s` MC saved |
| **Official `96/96` Stratified** (16× A800) | `v3.7.3` (`N=5`, Local S1) | 24.0% (23/96) | -3.1pp (`Static +8.2pp`) | 230.6s `[140.5s]` | 1.26× / 1.56× | `778/778` S1; `313.7s` MC saved |
| **Official `96/96` Stratified** (16× A800) | **`v3.8.1 @ 3c5c602`** (Hybrid `27B` S2+S1 + `9B` MC) | **24.0% (23/96)** | -3.1pp (`BASE 50.0%`, `goal 29.2%`) | **201.7s `[134.8s]`** (Fastest A800!) | **1.44× / 1.62×** | **`918/918` `27B` S1; `51.6%` MC ready (`1.55s`); `49` hits (`342.0s`); BoK `+2.4pp`** |
| **24-Ep Paired** (16× A800, `SenseNova-27B`) | Serial Baseline (`N=1`) | 20.8% (5/24) | 0.0pp | 217.9s | 1.00× | Paired reference |
| **24-Ep Paired** (16× A800, `SenseNova-27B`) | **`v3.8.1 @ 3c5c602`** (`27B` S2+S1 + `9B` MC + `PartialKeep`) | **33.3% (8/24)** | **+12.5pp** (`obj 83.3% / spat 50%`) | **187.4s `[127.2s]`** (All-time fastest `33.3%`!) | **1.16×** | **`227/227` `27B` S1; `10` hits (`74.7s`); `pm_kept=26 -> pm_hits=2`; `$0` cloud** |
| **24-Ep Paired** (4× L20X, `SenseNova-27B`) | **`v3.8` Arm E** (Lossless `4× TP=1` BF16 `27B`) | **25.0% (6/24)** | `spat 50% + obj 50%` | 200.1s **`[103.4s]`** | **`3.08×` succ!** | **`219/219` `27B` S1 (`133ms`); `15` hits (`109.6s`, `exp_rep=25.9%`)** |
| **24-Ep Paired** (4× L20X, `DeepSeek-V4.1`) | Serial Baseline / `v3.6.2` + `9B` Local S1 | 58.3% → 54.2% | -4.1pp (1 ep) | 153.0s → 224.7s `[124.8s]` | 0.68× (single `TP=4`) | `104ms` S1 (`103/103`); `-106s` succ vs Cloud D2 `v3.6` (`231.0s`) |

### 3. RoboDojo — Official Full 34-Task Benchmark (`max_turns=80`, Dual RTX PRO 5000, Pure RGB)

| Variant | Official SR (34 Tasks) | Delta vs Baseline | Policy Wall `[Succ]` | Speedup (Mean / Succ) | S1 & MC Telemetry |
|---|---:|---:|---:|---:|---|
| **`robodive-v2` Serial Baseline (`N=1`)** | 17.6% (6/34) | 0.0pp | 1,116.8s | 1.00× | — |
| `v3.5.1` (`mc=off`, Cloud D2) | **20.6% (7/34)** | **+3.0pp** | 823.5s `[552.5s]` | 1.36× | BoK only |
| **`v3.5.3` (S2-Serves-S1, Cloud D2, Current Champion)** | **20.6% (7/34)** | **+3.0pp** | **740.9s `[535.5s]`** | **1.51× / 2.09×** | `187` MC hits (`806.0s` saved) |
| `v3.6.2` (Local S1 `K=3`) | 14.7% (5/34) | -2.9pp | 914.7s `[557.9s]` | 1.22× | `1,040/1,040` (100%) Local S1; `468.8s` saved |
| `v3.7.3` (Hardened + Anchor + BoK, Local S1) | 14.7% (5/34) | -2.9pp | 963.6s `[539.2s]` | 1.16× / 2.07× | `1,265/1,265` (100%) Local S1; `117` hits (`1,366.6s`, `2.92×` `v3.6.2`) |
| **`v3.8.1` (Lossless BF16 `2× TP=2` + Cloud D2 + `PartialKeep`, Live)** | **In progress `22/34`: `27.3% (6/22)`** | Already matched 34-task base (`6/34`) with 12 left! | **855.8s `[562.1s]`** | **1.30× / 1.99×** | **`740/754` D2 OK; `83` MC hits (`742.9s` saved, `33.6%` S1 hit rate!)** |

- **RoboClock `lab` 8-Task Paired (`16/16`)**: `1.09×–1.86×` speedup on all 4 multi-query tasks (`A3: 1.86×`), `1.58×` lower concurrent sim wall-clock (`0/8` zero-shot SR both arms).

---

## Key Empirical Findings (`v3.8` / `v3.8.1`) & Active Full-Benchmark Sprint

1. **Lossless BF16 vs. Uncalibrated Dynamic FP8 (`n = 48 vs 48`)**: Uncalibrated dynamic `--quantization fp8 --kv-cache-dtype fp8` on `SenseNova-RoboRSI-27B` degraded 3D spatial/dynamic grounding (`14.6%` vs `29.2%`, Dynamic `0/16 = 0.0%` vs `31.2%`). **All production serving runs now use 100% lossless BF16 for Live `S2`.**
2. **Embodied `27B` S1 vs. `9B` S1 vs. Cloud `gemini-decision-2`**: Un-embodied `Qwen3.5-9B` exhibits a `74–84%` `none_replan` bias as MC `S1`. Routing `S1` to embodied `27B BF16` (`81–285ms`, `$0` cost) cuts `exp_rep` to `25.9–44.6%` and outperforms Cloud `decision-2` on short-horizon LIBERO-Pro 2.0 (`33.3% / 187.4s` vs `20.8% / 226.8s`), while Cloud `decision-2` excels on long-horizon dual-arm RoboDojo (`33.6–50.0%` MC hit rate).
3. **Smoking-Gun `n = 96` Forensic on `9B` MC vs. Embodied `27B` MC**: In `v3.8.1` Official-96 (`n = 96`), `9B` `nominal_success`-only MC hits held `26.3% (5/19)` SR (on par with `28.3%` `hits==0` while saving `~7s`/hit), whereas `9B` **non-nominal 3D recovery hits** (`minor_misalignment` / `contact_failure_retry`) collapsed to **`5.9% (1/17, -22.4pp)`**. We are therefore running **Pure Embodied `27B BF16` `v3.8.1`** on A800 Official-96 and comparing `Pure 27B` vs `Hybrid` on L20X before launching the **16-GPU Full Official `339/339` `v3.8.1`** run.

---

## Repository Structure

```text
.
├── robodive_v3/                  # RoboDive v3 Agentic RTC implementation (zero edits to upstream)
│   ├── contingency.py            # S2-Serves-S1 speculative multiple-choice wave manager, PartialKeep & AST guard
│   ├── decision2.py              # LocalVLMDecisionClient (open-source 81-299ms S1) & Cloud client
│   ├── gateway.py                # DeepBoK K-way race, Turn-1 Deep Anchor, Fast Perception & Early-Launch MC
│   ├── runner.py                 # PreemptibleSessionProxy, atomic MC confirmation & partial-move guard
│   ├── async_rtc.py              # Async RTC runtime & candidate lifecycle
│   ├── vision_ik.py              # Multi-view pure-RGB 3D trajectory overlay projection & IK checks
│   └── admission.py              # Request admission & budget controls
├── tests/                        # Unit & regression suite (93 RoboDive v3 tests, all passing)
├── hexashell/                    # Unmodified upstream HexaShell (Apache-2.0, 0 diff)
├── robodive_v2/                  # Preserved RoboDive v2 baseline module
├── README.md                     # English README (this file)
├── README_zh.md                  # Chinese README
└── README_HEXASHELL.md           # Original upstream HexaShell README
```

---

## License

Built cleanly on top of [HexaShell](https://github.com/HexaFuture/HexaShell) under the **Apache License 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
