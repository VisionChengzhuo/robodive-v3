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
  - The instant the robot starts executing a physical action (and in `v3.8`, immediately upon action reply commit via `RTC_MC_EARLY_LAUNCH=1`), `S2` spawns `B = 2..3` parallel speculative branches covering distinct physical outcomes — `nominal_success`, `minor_misalignment`, and `contact_failure_retry` (automatically suppressed when `post_holding=True`).
  - Each branch emits an observable visual trigger contract (`# TRIGGER:`) and passes kinematic IK, replay, spatial deduplication (`<1.5 cm` / `<10°`), and zero-cost static AST robot-API checks before entering the option pool.
  - When the motion finishes, `S1` inspects the fresh multi-view RGB frames plus 3D projected trajectory overlays and selects `{Opt A, Opt B, Opt C, None (Replan)}` in `104–280 ms` — bypassing an entire `6–16s` live `S2` turn on hits and safely falling back to live `S2` on mismatches.
- **Open-Source Local VLM `S1` Visual Discriminator (`robodive_v3/decision2.py`)**
  - `LocalVLMDecisionClient` runs single-token (`max_tokens=1, logprobs=20, enable_thinking=False`) visual softmax scoring over multi-view pure-RGB frames and colored 3D trajectory overlays (`robodive_v3/vision_ik.py`).
  - Achieves **`104–138 ms`** (L20X) / **`265–280 ms`** (A800) with **`99.96–100%`** reliability across `>4,800` live calls, `0` cloud API calls, and `0` rate-limit failures, with calibrated 4-choice BoK override thresholds (`margin=0.25, min_prob=0.60`).
- **Deep-CoT Anti-Lock-In & Fast Perception (`robodive_v3/gateway.py`, `robodive_v3/runner.py`, `robodive_v3/async_rtc.py`)**
  - **Turn-1 Deep-CoT Anchor (`RTC_V373_TURN1_DEEP_ANCHOR=1`)**: Prevents shallow-CoT (`<50` reasoning tokens) in-context lock-in on Turn 1 (`92.7–95.8%` deep Turn 1 vs `65.6%` baseline).
  - **Zero-Step-Tax Execution**: `CHUNK_M=0.0` eliminates mid-motion step taxes while preserving full `K=5` DeepBoK (`NO_SHALLOW_CANCEL=1`, `M=3` harvest) on action turns and `RTC_V38_FAST_PERC=1` low-latency perception on non-Turn-1 read-only turns.
  - **Hybrid Fast-Slow Serving (`v3.8`)**: Supports disjoint `V3_MC_MODEL` / `DECISION2_LOCAL_MODEL` routing (e.g., `SenseNova-RoboRSI-27B` live `S2` + dedicated `Qwen3.5-9B` with native lossless `qwen3_5_mtp` speculative decoding for `<0.8s` MC and `~105ms` `S1`), plus `--mm-processor-cache-gb 4`, NVLink custom all-reduce, and SM89/SM120 hardware FP8 quantization.

---

## Execution Timeline Schematic (Generation vs. Discrimination vs. Execution)

Measured directly from real `v3.7.3` `cells.jsonl` + `native_rtc_telemetry.json` traces (`SenseNova-RoboRSI-27B` live `S2`, open-source local VLM `S1`):

```text
Case A: Long Motion (2.4–7.4s) -> Async MC Finishes In Time, S1 Selects in 0.13–0.28s (Silky Hit!)
Time (s):   0              8.0  8.3        10.7 11.2 11.4        13.9
Robot:      [---- IDLE WAIT 8.3s ----][ Move T4 2.4s ][0.5][ Move T5 (SEAMLESS, -8s!) ]
Live S2:    [== K=5 DeepBoK (M=3) ==]
Async MC:                             [= Opt A 2.35s =]
                                      [== Opt B 2.78s ==] (0.5s grace)
                                      [== Opt C >2.9s cut ]
Local S1:                       [BoK]               [MC]
                                0.27s               0.27s (Yinhe L20X: 0.13s)

Case B: Short Motion (0.75–1.4s) -> 27B MC (2.1–3.6s) Cut Off at Move+0.5s Grace (Current Bottleneck)
Time (s):   0   0.8 1.3                 9.3  9.5
Robot:      [Mv][0.5][---- IDLE WAIT 8.3s ----][ Next Move... ]
Async MC:   [Cut! 1.25s < 2.86s]  (63–71% short-move branches cut off on 27B)
Live S2:             [=== Fallback K=5 DeepBoK 8.0s ===]
Local S1:   (0 ready -> skipped)              [BoK 0.27s]

v3.8.1 Verified Breakthrough (Lossless BF16 27B S2+S1 + Qwen3.5-9B qwen3_5_mtp 199–416ms MC + PartialKeep=1):
- Live S2 (Lossless BF16): --mm-processor-cache-gb 4 + NVLink custom all-reduce -> 80.2 tok/s (A800 K=5 = 3.72s) / 67.9 tok/s (L20X K=5 = 4.05s, warm TTFT 90.7ms)
- Async MC (Qwen3.5-9B MTP): 199ms (L20X) / 416ms (A800) / 457ms (5000P) — 8.1×–11.0× faster! Live MC_READY% jumped to 49.3%–68.6% with 97.7% #TRIGGER!
- Local S1 (Embodied 27B BF16): 81.3ms (L20X) / 285ms (A800) — eliminates 9B's 74% N-bias & beats Cloud D2 on hit rate (exp_rep 25.9%–44.6% vs Cloud 53.3%) at $0 cost!
- Partial-Move Recovery (v3.8.1): RTC_MC_KEEP_ON_PARTIAL_MOVE=1 preserves Opt B/C recovery waves on non-exception short_of_target moves (26 preserved -> 2 live hits on A800 24/24)!
```

- **Real Verified Hits & `v3.8.1` Results**:
  - *A800 `v3.8.1 @ 3c5c602` (`24/24` paired, `[verified]`)*: **`33.3% (8/24, +12.5pp vs Base)`** at **`187.4s [127.2s succ]`** (all-time fastest `33.3%` & `Succ Wall`), **`10` MC hits (`74.7s` saved)**, `227/227 (100%)` `27B` S1 OK, `pm_kept=26 -> pm_hits=2`, `$0` cloud cost.
  - *Yinhe L20X `v3.8` Arm E (Lossless `4× TP=1 BF16 27B`, `24/24`)*: **`25.0% (6/24, spatial 50% + object 50%)`**, **`103.4s` succ wall (`3.08×` vs `318.6s` clean baseline!)**, **`15` MC hits (`109.6s` saved, `exp_rep=25.9%`)**, `81.3ms` Local S1.
  - *RoboDojo `cover_blocks` (`v3.7.3`, 315.8s, 29 turns, SUCCESS)*: 5 MC hits saving **`39.4s`**, with inter-turn gaps dropping from `10–16s` down to **`0.00s / 0.15s / 0.45s`** behind `3.8–7.45s` moves.
  - *LIBERO-Pro 2.0 `libero_object_t8_S12` (`v3.7.3`, 100.9s, 19 turns, SUCCESS)*: 2 MC hits with **`0.58s / 0.59s`** total gap (including `264–287ms` Local S1), finishing directly via `opt_b (minor_misalignment)`.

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
| **`v3.7.3 @ 8d3ed23` (`K=5`, Local S1, Champion)** | **22.4% (76/339)** | **23.0% (76/330, +2.4pp)** | **25.6% (+4.9pp)** | **29.8% (+1.2pp)** | **27.7% (+3.6pp)** | **8.6% (+0.0pp)** | **191.0s `[123.5s]`** | **1.54× / 1.71×** | **`2,810/2,811` (99.96%, `133ms`), `1,110.7s` (`3.03×`)** |

- **Zero Suite Drops Across All 4 Suites**: `+4.9pp` on `spatial`, `+3.6pp` on `goal` (`goal_t6 = 54.8% [23/42]`), `+1.2pp` on `object`, exact parity on `libero_10` (`2.3×` over `v3.6.2`).
- **Verified Internal Lift (`n=330`)**: Turn-1 Deep Anchor held `t1_reas >= 50` at **`92.7%`**; Local S1 BoK overrides achieved **`24.1%` (`52/216`) vs `21.1%` (`24/114`) (`+3.0pp`)**; `turn_limit` failures cut `2×` and `time_limit` cut `12×`.

### 2. LIBERO-Pro 2.0 — Official 96-Episode Stratified & 24-Episode Paired Benchmarks

| Scope & Hardware | Variant | SR | Delta vs Paired Base | Wall Clock Mean `[Succ]` | Speedup | Notes |
|---|---|---:|---:|---:|---:|---|
| **Official `96/96` Stratified** (A800 vs Blackwell 339-Base) | Serial Baseline (`N=1`) | 27.1% (26/96) | 0.0pp | 291.0s `[218.6s]` | 1.00× | `object 37.5%, Static 20.4%` |
| **Official `96/96` Stratified** (16× A800) | `v3.6.2` (`N=5`, Local S1) | 24.0% (23/96) | -3.1pp | 223.0s `[166.0s]` | 1.30× / 1.32× | `751/751` S1; `100.4s` MC saved |
| **Official `96/96` Stratified** (16× A800) | **`v3.7.3` (`N=5`, Local S1)** | 24.0% (23/96) | -3.1pp (`object 37.5%`, **`Static +8.2pp`**) | **230.6s `[140.5s]`** | **1.26× / 1.56×** | **`778/778` (100%) S1; `313.7s` (`3.12×`) MC saved** |
| **24-Ep Paired** (16× A800, `SenseNova-27B`) | Serial Baseline / **`v3.6.2 N=5`** | 20.8% → **33.3% (8/24)** | **+12.5pp** (Pert `2.50×`) | 217.9s → **202.9s** | **1.07×** | Beats `K5-NoMC` (`29.2% / 247.5s`) by `+4.1pp & -44.6s` |
| **24-Ep Paired** (4× L20X, `DeepSeek-V4.1`) | Serial Baseline (`N=1`, single `TP=4`) | 58.3% (14/24) | 0.0pp | 153.0s `[91.7s]` | 1.00× | `BASE 62.5% / Pert 56.2%` |
| **24-Ep Paired** (4× L20X, `DeepSeek-V4.1`) | `v3.6.2` + `Qwen3.5-9B` Local S1 (`0.65/0.85`) | 54.2% (13/24) | -4.1pp (`13 both / 1 base_only`) | 224.7s `[124.8s]` | 0.68× (single `TP=4` queue) | `104ms` S1 (`103/103`); `-106s` succ vs Cloud D2 `v3.6` (`231.0s`) |

### 3. RoboDojo — Official Full 34-Task Benchmark (`max_turns=80`, Dual-5000P, Pure RGB)

| Variant | Official SR (34 Tasks) | Delta vs Baseline | Policy Wall `[Succ]` | Speedup (Mean / Succ) | S1 & MC Telemetry |
|---|---:|---:|---:|---:|---|
| **`robodive-v2` Serial Baseline (`N=1`)** | 17.6% (6/34) | 0.0pp | 1,116.8s | 1.00× | — |
| `v3.5.1` (`mc=off`, Cloud D2) | **20.6% (7/34)** | **+3.0pp** | 823.5s `[552.5s]` | 1.36× | BoK only |
| **`v3.5.3` (S2-Serves-S1, Cloud D2, Champion)** | **20.6% (7/34)** | **+3.0pp** | **740.9s `[535.5s]`** | **1.51× / 2.09×** | `187` MC hits (`806.0s` saved) |
| `v3.6.2` (Local S1 `K=3`) | 14.7% (5/34) | -2.9pp | 914.7s `[557.9s]` | 1.22× | `1,040/1,040` (100%) Local S1; `468.8s` saved |
| `v3.7.1` (Unhardened `NoThinkMC`) | 8.8% (3/34) | -8.8pp | 1,055.1s `[494.3s]` | 1.06× | `1,108/1,108` Local S1; `1,408.6s` saved |
| **`v3.7.3` (Hardened + Anchor + BoK, Local S1)** | **14.7% (5/34)** (`+5.9pp` vs `v3.7.1`) | -2.9pp | **963.6s `[539.2s]`** | **1.16× / 2.07×** | **`1,265/1,265` (100%) Local S1; `117` hits (`1,366.6s`, `2.92×` `v3.6.2`)** |

- **RoboClock `lab` 8-Task Paired (`16/16`)**: `1.09×–1.86×` speedup on all 4 multi-query tasks (`A3: 1.86×`), `1.58×` lower concurrent sim wall-clock (`0/8` zero-shot SR both arms).

---

## Ongoing Work: `v3.8` Silky Action & S2 Inference Acceleration

`v3.8.0-rc1` (`c4a51a3`, `92/92` tests passing, Codex `gpt-6.3-astra` audited with `0 P0 / 0 P1`) is live on `main` and currently under hardware micro-benchmarking across A800 (NVLink), Dual-5000P (Blackwell SM120 FP8), and L20X (Ada SM89 FP8) to close the gap toward continuous silky motion and `2.5–3×` wall speedup:

1. **Serving Infra Acceleration**: `--mm-processor-cache-gb 4` (replacing `0`), NVLink custom all-reduce on A800, `--enable-chunked-prefill`, and hardware native **`--quantization fp8 --kv-cache-dtype fp8`** (`TP=1`) on SM89/SM120.
2. **Heterogeneous Ultra-Fast MC + S1 Engine**: Dedicated `Qwen3.5-9B` `TP=1` replicas with native lossless **`qwen3_5_mtp`** speculative decoding (`<0.8s` MC branch latency covering `0.7–1.5s` short motions + `~105ms` Local S1).
3. **Zero-Dead-Air Pipeline**: `RTC_MC_EARLY_LAUNCH=1` (`+0.3–0.8s` head-start), `RTC_V38_FAST_PERC=1` (slashing non-Turn-1 read-only perception dead-air while preserving Turn-1 Deep Anchor and Action `K=5` BoK), and 0ms static AST robot-API guards.

---

## Repository Structure

```text
.
├── robodive_v3/                  # RoboDive v3 Agentic RTC implementation (zero edits to upstream)
│   ├── contingency.py            # S2-Serves-S1 speculative multiple-choice wave manager & AST guard
│   ├── decision2.py              # LocalVLMDecisionClient (open-source 104-280ms S1) & Cloud client
│   ├── gateway.py                # DeepBoK K-way race, Turn-1 Deep Anchor, Fast Perception & Early-Launch MC
│   ├── runner.py                 # PreemptibleSessionProxy & atomic MC wave confirmation
│   ├── async_rtc.py              # Async RTC runtime & candidate lifecycle
│   ├── vision_ik.py              # Multi-view pure-RGB 3D trajectory overlay projection & IK checks
│   └── admission.py              # Request admission & budget controls
├── tests/                        # Unit & regression suite (92 RoboDive v3 tests)
├── hexashell/                    # Unmodified upstream HexaShell (Apache-2.0, 0 diff)
├── robodive_v2/                  # Preserved RoboDive v2 baseline module
├── README.md                     # English README (this file)
├── README_zh.md                  # Chinese README
└── README_HEXASHELL.md           # Original upstream HexaShell README
```

---

## License

Built cleanly on top of [HexaShell](https://github.com/HexaFuture/HexaShell) under the **Apache License 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
