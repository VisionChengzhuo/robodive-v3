# Verified Sample Trajectories (Real Robot Execution Logs)

This directory contains **verbatim, sanitized excerpts from real `RoboDojo` winning episodes** executed with `SenseNova-RoboRSI-27B` under RoboDive v3's 3-clock Continuous Asynchronous Generation (`CAG`), In-Motion Pre-Arrival Visual S1, and Multi-Effort Best-of-K (`$0` cloud, Pure RGB `depth=False`, unmodified `hexashell/`).

| Sample Trace | Outcome & Wall Clock | Key Runtime Mechanisms Demonstrated | Raw Excerpt |
|---|---:|---|---|
| **1. `imitate_sorting_sequence`** *(Sequential Memory & Dual-Arm Sorting)* | **WIN** · `779.3s` · `1,175` steps | **3× live In-Motion Pre-Arrival Visual S1 commits** (`0.0 ms`, `27.7 ms`, `0.0 ms` post-arrival wait), including a **3-candidate mid-motion fresh visual switch** (`Turn 37 → 38`: `70.0 ms` total motion-to-motion gap!), **7× CAG hits (`32.97s` saved)**, and **active visual replan rejection** (`Turn 24`, rejecting 4 stale candidates after a 5 mm short move) | [imitate_sorting_sequence_win.json](imitate_sorting_sequence_win.json) |
| **2. `swap_blocks`** *(Dual-Arm Coordinated Swap, `$0`-Cloud `9/34` Record Run)* | **WIN** · `534.3s` · `370` steps | **Zero-wait (`0.0 ms` post-arrival) In-Motion Pre-Arrival Visual S1 commit** (`Turn 18`: S1 finished `449 ms` before the arm arrived, `conf = 0.9047`, `margin = 0.8093`, seamlessly transitioning from positioning into grasp-close) | [swap_blocks_win.json](swap_blocks_win.json) |
| **3. `arrange_largest_number`** *(Spatial Reasoning & Multi-Tile Placement, `$0`-Cloud `9/34` Record Run)* | **WIN** · `364.5s` · `453` steps | **5-candidate parallel Visual S1 selection** (`Turn 21`: `pool_size = 5`, `545 ms` local 27B S1, `conf = 0.9957`, `margin = 0.9923`, `0.0s` S2 wait), **2× CAG hits (`15.94s` saved)** + **Early Live-S2 head-start** (`2.64s` saved), plus active mid-episode visual rejection (`Turn 15`: `decision = "replan"`, `conf = 0.8808`) | [arrange_largest_number_win.json](arrange_largest_number_win.json) |

---

## Highlight 1 — Back-to-Back Seamless Handoff & 3-Candidate Mid-Motion Visual Switch (`imitate_sorting_sequence`, Turns 37 → 38)

From [imitate_sorting_sequence_win.json](imitate_sorting_sequence_win.json):

1. **Turn 37 (`t = 475.51s → 481.17s`, `5.65s` physical arm carry)**:
   - S1 commits pre-generated candidate `cag-0145-s0` (`conf = 0.8933`, **`0.0s` S2 wait**): carries the grasped watch above the basket (`±0 mm 0°` in 25 steps).
2. **Turn 38 (`t = 480.50s → 481.20s`, launched `669 ms` *before* Turn 37 arrives!)**:
   - While the arm is still moving in mid-air, **In-Motion Pre-Arrival Visual S1** inspects the live RGB frame against **3 pre-generated candidates (`pool_size_raw = 3`)** in `707.3 ms` and **switches to fresh mid-motion candidate `cag-0157-s1` (`decision = "hit_fresh"`, `conf = 0.8176`, `margin = 0.6351`)** to lower the watch directly into the basket.
   - **Result**: Turn 37 motion finishes at `t = 481.1655s`; Turn 38 motion begins at `t = 481.2355s` — **`27.7 ms` post-arrival wait, `70.0 ms` physical motion-to-motion gap, `0.0s` S2 wait!**
3. **Turns 23 & 56 (Zero Post-Arrival Wait)**:
   - Turn 23 (`conf = 0.7549`) finishes **`755 ms` before arm arrival** (`post_arrival_wait_ms = 0.0`).
   - Turn 56 (`conf = 0.9241`) finishes **`892 ms` before arm arrival** (`post_arrival_wait_ms = 0.0`).
4. **Turn 24 (Safety: Visual Rejection of Stale Candidates)**:
   - After Turn 23 stops `5 mm / 5°` short of target, S1 evaluates 4 pooled candidates in `421 ms` and **rejects all 4 (`decision = "replan"`, `conf = 0.2451`)**, invoking fresh live Best-of-K planning to recover cleanly and win the episode.

---

## Highlight 2 — `0.0 ms` Arrival Wait In-Motion S1 Commit (`swap_blocks`, Turn 18)

From [swap_blocks_win.json](swap_blocks_win.json) (`$0`-cloud `9/34` Pareto record run):

- Turn 17 finishes moving the right gripper above the right block at `t = 321.5657s`.
- **In-Motion Pre-Arrival S1** starts at `t = 320.6563s` (nearly `1s` before arrival) and commits `cag-0052-s0` (`conf = 0.9047`, `margin = 0.8093`) at **`t = 321.3675s` — `198 ms` *before* the arm even arrives (`post_arrival_wait_ms = 0.0 ms`)**.
- Turn 18 immediately lowers and closes the gripper (`closed on something ~4.6 cm wide (holding)`), completing the swap smoothly.

---

## Highlight 3 — 5-Candidate Parallel Visual S1 Selection (`arrange_largest_number`, Turn 21)

From [arrange_largest_number_win.json](arrange_largest_number_win.json) (`$0`-cloud `9/34` Pareto record run):

- During Turn 20's `12.8s` dual-arm positioning motion (`t = 282.02s → 294.82s`), background S2 populates **`5` distinct candidate trajectories (`pool_size_raw = 5`)**.
- At `t = 295.11s`, Local 27B S1 compares all 5 candidates against the fresh wrist RGB in `545 ms` and commits `cag-0111-s0` (**`conf = 0.9957`, `margin = 0.9923`, `0.0s` S2 wait**), immediately grasping tile `0` (`closed on something ~4.5 cm wide (holding)`).

See also the real-trace multi-lane timeline SVG: [assets/robodive_v3_inmotion_s1_timeline.svg](../../assets/robodive_v3_inmotion_s1_timeline.svg).
