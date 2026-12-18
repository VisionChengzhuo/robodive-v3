"""Paired RoboDojo Evaluation Diagnostics, Statistical Gate & Wall-Clock Breakdown (Wave 12).

Implements rev 503 + `#6 D4` + `#15/#20` fail-closed evaluation analysis:
1. **Fail-Closed Pairing Assertions (`ParityViolationError`)**:
   - `baseline.gpu_sku == candidate.gpu_sku` (non-empty & not `"unknown"` when strict)
   - `baseline.max_turns == expected_max_turns` (default `50`) and `candidate.max_turns == 50`
   - `baseline.skills is False` and `candidate.skills is False`
   - `baseline.use_depth is False` and `candidate.use_depth is False`
   - Symmetric `images_max` / `images_low` parity when recorded in `settings`
2. **Paired Success Rate & Statistical Significance**:
   - Official denominator (never shrunk for missing/crashed episodes)
   - Paired ΔSR (pp), `v2_wins`, `base_wins`, `both_pass`, `both_fail`, `net_wins`
   - Exact two-sided McNemar binomial p-value + continuity-corrected chi-square
   - Paired bootstrap 95% CI (`ci_95_lb_pp`, `ci_95_ub_pp`, deterministic seed)
3. **4-Dimension & Tight-Contact Breakdown**:
   - Loads official 34-task taxonomy (`Generalization`, `Precision`, `Long-Horizon`, `Memory`)
     and the 4-task tight-contact subset from `robodojo_taxonomy.json` (zero hardcoded task
     names in Python source).
4. **Speedup & D4 Component Attribution**:
   - Common-Success Mean / P50 / P90 speedup (Core >= 1.8x, Stretch >= 2.0x, P90 >= 1.15x)
   - All-Success & All-Valid Mean / P50 / P90 wall-clock comparisons
   - Per-turn wall clock (`sec_per_turn`) & average turns reduction
   - Full D4 wall-clock components (`cloud_ttft_s`, `cloud_decode_s`, `perception_s`,
     `ipc_poll_s`, `sim_motion_s`, `render_s`, `compaction_s`, `idle_wait_ratio`,
     `chunk_k_mean`, `get_obs_calls`, `take_action_calls`, `model_call_counts`,
     `model_ratios`, `token_usage_by_model`, `cached_tokens`, `prompt_tokens`)
5. **15-Episode Futility Stop Gate**:
   - Triggers if `net_wins <= -4` OR `common_success_mean_speedup < 1.15` OR policy crash > 0.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_TAXONOMY_PATH = Path(__file__).with_name("robodojo_taxonomy.json")


class ParityViolationError(RuntimeError):
    """Raised when paired baseline/candidate episodes fail `#15/#20` hardware or protocol parity."""


@dataclass(frozen=True)
class EpisodeRecord:
    """Normalized record loaded from one episode `result.json`."""

    key: str
    task: str
    episode_id: str
    success: bool
    score: float
    completion_time_s: float
    turns: int
    valid: bool
    crashed: bool
    gpu_sku: str
    max_turns: Optional[int]
    skills: Optional[bool]
    use_depth: Optional[bool]
    model: str
    images_max: Optional[int]
    images_low: Optional[int]
    # D4 component metrics
    cloud_ttft_s: float
    cloud_decode_s: float
    perception_s: float
    ipc_poll_s: float
    sim_motion_s: float
    render_s: float
    compaction_s: float
    idle_wait_ratio: float
    chunk_k_mean: float
    get_obs_calls: int
    take_action_calls: int
    cached_tokens: int
    prompt_tokens: int
    model_call_counts: Mapping[str, int]
    token_usage_by_model: Mapping[str, Mapping[str, int]]
    source_path: str = ""


def load_taxonomy(path: Optional[Path] = None) -> Dict[str, Any]:
    tp = Path(path) if path is not None else DEFAULT_TAXONOMY_PATH
    if not tp.is_file():
        return {"dimensions": {}, "tight_contact_subset": []}
    return json.loads(tp.read_text(encoding="utf-8"))


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_opt_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_opt_bool(val: Any) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def parse_episode_result(data: Mapping[str, Any], *, source_path: str = "", fallback_key: str = "") -> EpisodeRecord:
    """Normalize a `result.json` payload into an `EpisodeRecord`."""
    settings = data.get("settings") if isinstance(data.get("settings"), Mapping) else {}
    lb = data.get("latency_breakdown") if isinstance(data.get("latency_breakdown"), Mapping) else {}
    tokens = data.get("tokens") if isinstance(data.get("tokens"), Mapping) else {}

    task = str(data.get("task") or data.get("task_name") or settings.get("task") or "").strip()
    layout = data.get("layout_id", data.get("layout", data.get("episode_idx", data.get("seed"))))
    ep_id = str(data.get("episode_id") or (f"layout_{layout}" if layout is not None else fallback_key or "ep0")).strip()
    key = str(data.get("pair_key") or (f"{task}::{ep_id}" if task else fallback_key or ep_id))

    success = bool(data.get("success", False))
    score = _safe_float(data.get("score", data.get("progress", 1.0 if success else 0.0)), 1.0 if success else 0.0)
    wall_s = _safe_float(
        data.get("completion_time_s", lb.get("completion_time_s", data.get("seconds"))),
        0.0,
    )
    turns = int(_safe_opt_int(data.get("turns", lb.get("turns", 0))) or 0)
    end_reason = str(data.get("end") or "").strip().lower()
    crashed = bool(data.get("crashed", False)) or end_reason in ("error", "crash", "exception")
    valid = (not crashed) and (wall_s > 0.0 or turns > 0 or success)

    gpu_sku = str(data.get("gpu_sku") or settings.get("gpu_sku") or "").strip()
    max_turns = _safe_opt_int(data.get("max_turns", settings.get("max_turns")))
    skills = _safe_opt_bool(data.get("skills", settings.get("skills")))
    use_depth = _safe_opt_bool(data.get("use_depth", data.get("depth", settings.get("depth", settings.get("use_depth")))))
    model = str(data.get("model") or settings.get("model") or "").strip()
    images_max = _safe_opt_int(data.get("images_max", settings.get("images_max")))
    images_low = _safe_opt_int(data.get("images_low", settings.get("images_low")))

    raw_mcc = data.get("model_call_counts", lb.get("model_call_counts"))
    model_call_counts = (
        {str(k): int(v) for k, v in raw_mcc.items() if int(v) > 0}
        if isinstance(raw_mcc, Mapping)
        else ({model: max(1, turns)} if model and turns > 0 else {})
    )
    raw_tum = data.get("token_usage_by_model", lb.get("token_usage_by_model"))
    token_usage_by_model: Dict[str, Dict[str, int]] = {}
    if isinstance(raw_tum, Mapping):
        for mk, mv in raw_tum.items():
            if isinstance(mv, Mapping):
                token_usage_by_model[str(mk)] = {str(tk): int(tv or 0) for tk, tv in mv.items()}

    cached_tok = int(
        _safe_opt_int(data.get("cached_tokens", lb.get("cached_tokens", tokens.get("cached", 0)))) or 0
    )
    prompt_tok = int(
        _safe_opt_int(data.get("prompt_tokens", lb.get("prompt_tokens", tokens.get("prompt", 0)))) or 0
    )

    return EpisodeRecord(
        key=key,
        task=task,
        episode_id=ep_id,
        success=success,
        score=score,
        completion_time_s=wall_s,
        turns=turns,
        valid=valid,
        crashed=crashed,
        gpu_sku=gpu_sku,
        max_turns=max_turns,
        skills=skills,
        use_depth=use_depth,
        model=model,
        images_max=images_max,
        images_low=images_low,
        cloud_ttft_s=_safe_float(data.get("cloud_ttft_s", lb.get("cloud_ttft_s", 0.0))),
        cloud_decode_s=_safe_float(data.get("cloud_decode_s", lb.get("cloud_decode_s", 0.0))),
        perception_s=_safe_float(data.get("perception_s", lb.get("perception_s", lb.get("perception_wait_s", 0.0)))),
        ipc_poll_s=_safe_float(data.get("ipc_poll_s", lb.get("ipc_poll_s", 0.0))),
        sim_motion_s=_safe_float(data.get("sim_motion_s", lb.get("sim_motion_s", 0.0))),
        render_s=_safe_float(data.get("render_s", lb.get("render_s", 0.0))),
        compaction_s=_safe_float(data.get("compaction_s", lb.get("compaction_s", 0.0))),
        idle_wait_ratio=_safe_float(data.get("idle_wait_ratio", lb.get("idle_wait_ratio", 0.0))),
        chunk_k_mean=_safe_float(data.get("chunk_k_mean", lb.get("chunk_k_mean", 1.0)), 1.0),
        get_obs_calls=int(_safe_opt_int(data.get("get_obs_calls", lb.get("get_obs_calls", 0))) or 0),
        take_action_calls=int(_safe_opt_int(data.get("take_action_calls", lb.get("take_action_calls", 0))) or 0),
        cached_tokens=cached_tok,
        prompt_tokens=prompt_tok,
        model_call_counts=model_call_counts,
        token_usage_by_model=token_usage_by_model,
        source_path=source_path,
    )


def load_episodes_from_dir(root_dir: Path) -> Dict[str, EpisodeRecord]:
    """Discover and parse all `result.json` episodes under `root_dir`."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Results directory does not exist: {root}")
    records: Dict[str, EpisodeRecord] = {}
    for res_file in sorted(root.rglob("result.json")):
        rel = str(res_file.parent.relative_to(root))
        payload = json.loads(res_file.read_text(encoding="utf-8"))
        rec = parse_episode_result(payload, source_path=str(res_file), fallback_key=rel)
        records[rec.key] = rec
    return records


def mcnemar_exact_test(v2_wins: int, base_wins: int) -> Dict[str, float]:
    """Exact two-sided binomial McNemar p-value and continuity-corrected chi-square."""
    b = max(0, int(v2_wins))
    c = max(0, int(base_wins))
    n = b + c
    if n == 0:
        return {"p_value_exact": 1.0, "chi2_cc": 0.0, "discordant_n": 0}
    k = min(b, c)
    # Exact two-sided binomial tail under H0: p = 0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    p_val = min(1.0, 2.0 * tail)
    chi2_cc = (max(0.0, abs(b - c) - 1.0) ** 2) / float(n)
    return {
        "p_value_exact": round(p_val, 6),
        "chi2_cc": round(chi2_cc, 4),
        "discordant_n": n,
    }


def paired_bootstrap_delta_sr_ci(
    paired_outcomes: Sequence[Tuple[int, int]],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Paired bootstrap `(1 - alpha)` confidence interval on `ΔSR` in percentage points."""
    n = len(paired_outcomes)
    if n == 0:
        return (0.0, 0.0)
    diffs = [float(c - b) * 100.0 for (b, c) in paired_outcomes]
    rng = random.Random(int(seed))
    boot_means: List[float] = []
    inv_n = 1.0 / float(n)
    for _ in range(max(100, int(n_boot))):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s * inv_n)
    boot_means.sort()
    lo_idx = int(math.floor((alpha / 2.0) * (len(boot_means) - 1)))
    hi_idx = int(math.ceil((1.0 - alpha / 2.0) * (len(boot_means) - 1)))
    return (round(boot_means[lo_idx], 3), round(boot_means[hi_idx], 3))


def assert_paired_parity(
    pairs: Sequence[Tuple[EpisodeRecord, EpisodeRecord]],
    *,
    expected_max_turns: int = 50,
    require_gpu_sku: bool = True,
) -> List[str]:
    """Fail-closed `#15/#20` parity assertions across every paired episode."""
    violations: List[str] = []
    for base, cand in pairs:
        tag = base.key
        # 1. GPU SKU hardware parity
        if require_gpu_sku:
            if not base.gpu_sku or base.gpu_sku.lower() == "unknown":
                violations.append(f"[{tag}] baseline missing/unknown gpu_sku={base.gpu_sku!r}")
            if not cand.gpu_sku or cand.gpu_sku.lower() == "unknown":
                violations.append(f"[{tag}] candidate missing/unknown gpu_sku={cand.gpu_sku!r}")
            if base.gpu_sku and cand.gpu_sku and base.gpu_sku != cand.gpu_sku:
                violations.append(
                    f"[{tag}] gpu_sku mismatch: baseline={base.gpu_sku!r} != candidate={cand.gpu_sku!r}"
                )
        elif base.gpu_sku and cand.gpu_sku and base.gpu_sku != cand.gpu_sku:
            violations.append(
                f"[{tag}] gpu_sku mismatch: baseline={base.gpu_sku!r} != candidate={cand.gpu_sku!r}"
            )

        # 2. Symmetric max_turns == 50
        if base.max_turns != expected_max_turns:
            violations.append(
                f"[{tag}] baseline max_turns={base.max_turns!r} != expected {expected_max_turns}"
            )
        if cand.max_turns != expected_max_turns:
            violations.append(
                f"[{tag}] candidate max_turns={cand.max_turns!r} != expected {expected_max_turns}"
            )

        # 3. skills == False
        if base.skills is not False:
            violations.append(f"[{tag}] baseline skills={base.skills!r} (must be False)")
        if cand.skills is not False:
            violations.append(f"[{tag}] candidate skills={cand.skills!r} (must be False)")

        # 4. use_depth == False
        if base.use_depth is not False:
            violations.append(f"[{tag}] baseline use_depth={base.use_depth!r} (must be False)")
        if cand.use_depth is not False:
            violations.append(f"[{tag}] candidate use_depth={cand.use_depth!r} (must be False)")

        # 5. Symmetric image window caps if reported
        if base.images_max is not None and cand.images_max is not None and base.images_max != cand.images_max:
            violations.append(
                f"[{tag}] images_max mismatch: baseline={base.images_max} != candidate={cand.images_max}"
            )
        if base.images_low is not None and cand.images_low is not None and base.images_low != cand.images_low:
            violations.append(
                f"[{tag}] images_low mismatch: baseline={base.images_low} != candidate={cand.images_low}"
            )
    return violations


def _speed_summary(base_vals: Sequence[float], cand_vals: Sequence[float]) -> Dict[str, Any]:
    if not base_vals or not cand_vals:
        return {
            "n_base": len(base_vals),
            "n_cand": len(cand_vals),
            "baseline_mean_s": None,
            "candidate_mean_s": None,
            "mean_speedup": None,
            "baseline_p50_s": None,
            "candidate_p50_s": None,
            "p50_speedup": None,
            "baseline_p90_s": None,
            "candidate_p90_s": None,
            "p90_speedup": None,
        }
    b_mean = statistics.fmean(base_vals)
    c_mean = statistics.fmean(cand_vals)
    b_p50 = _percentile(base_vals, 50.0)
    c_p50 = _percentile(cand_vals, 50.0)
    b_p90 = _percentile(base_vals, 90.0)
    c_p90 = _percentile(cand_vals, 90.0)
    return {
        "n_base": len(base_vals),
        "n_cand": len(cand_vals),
        "baseline_mean_s": round(b_mean, 3),
        "candidate_mean_s": round(c_mean, 3),
        "mean_speedup": round(b_mean / c_mean, 4) if c_mean > 0 else None,
        "baseline_p50_s": round(b_p50, 3) if b_p50 is not None else None,
        "candidate_p50_s": round(c_p50, 3) if c_p50 is not None else None,
        "p50_speedup": round(b_p50 / c_p50, 4) if (b_p50 and c_p50 and c_p50 > 0) else None,
        "baseline_p90_s": round(b_p90, 3) if b_p90 is not None else None,
        "candidate_p90_s": round(c_p90, 3) if c_p90 is not None else None,
        "p90_speedup": round(b_p90 / c_p90, 4) if (b_p90 and c_p90 and c_p90 > 0) else None,
    }


def _d4_component_means(recs: Sequence[EpisodeRecord]) -> Dict[str, Any]:
    if not recs:
        return {}
    fields = (
        "completion_time_s",
        "cloud_ttft_s",
        "cloud_decode_s",
        "perception_s",
        "ipc_poll_s",
        "sim_motion_s",
        "render_s",
        "compaction_s",
        "idle_wait_ratio",
        "chunk_k_mean",
        "get_obs_calls",
        "take_action_calls",
    )
    out: Dict[str, Any] = {}
    for f in fields:
        vals = [float(getattr(r, f)) for r in recs]
        out[f] = round(statistics.fmean(vals), 4)

    total_cached = sum(r.cached_tokens for r in recs)
    total_prompt = sum(r.prompt_tokens for r in recs)
    out["cached_tokens"] = total_cached
    out["prompt_tokens"] = total_prompt
    out["prompt_cache_hit_ratio"] = round(total_cached / float(total_prompt), 4) if total_prompt > 0 else 0.0

    mcc: Dict[str, int] = {}
    tum: Dict[str, Dict[str, int]] = {}
    for r in recs:
        for m, cnt in r.model_call_counts.items():
            mcc[m] = mcc.get(m, 0) + int(cnt)
        for m, u in r.token_usage_by_model.items():
            b = tum.setdefault(m, {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0})
            for tk in ("prompt", "completion", "cached", "reasoning"):
                b[tk] += int(u.get(tk, 0) or 0)
    tot_calls = sum(mcc.values())
    out["model_call_counts"] = mcc
    out["model_ratios"] = (
        {m: round(float(c) / float(tot_calls), 4) for m, c in mcc.items()} if tot_calls > 0 else {}
    )
    out["token_usage_by_model"] = tum
    return out


def _subset_metrics(pairs: Sequence[Tuple[EpisodeRecord, EpisodeRecord]]) -> Dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"n": 0, "baseline_sr": None, "candidate_sr": None, "delta_sr_pp": None}
    b_pass = sum(1 for b, _ in pairs if b.success)
    c_pass = sum(1 for _, c in pairs if c.success)
    v2_wins = sum(1 for b, c in pairs if c.success and not b.success)
    base_wins = sum(1 for b, c in pairs if b.success and not c.success)
    cs_b = [b.completion_time_s for b, c in pairs if b.success and c.success and b.completion_time_s > 0 and c.completion_time_s > 0]
    cs_c = [c.completion_time_s for b, c in pairs if b.success and c.success and b.completion_time_s > 0 and c.completion_time_s > 0]
    return {
        "n": n,
        "baseline_sr": round(b_pass / float(n) * 100.0, 2),
        "candidate_sr": round(c_pass / float(n) * 100.0, 2),
        "delta_sr_pp": round((c_pass - b_pass) / float(n) * 100.0, 2),
        "v2_wins": v2_wins,
        "base_wins": base_wins,
        "net_wins": v2_wins - base_wins,
        "common_success_n": len(cs_b),
        "common_success_speedup": (
            round(statistics.fmean(cs_b) / statistics.fmean(cs_c), 4)
            if (cs_b and cs_c and statistics.fmean(cs_c) > 0)
            else None
        ),
    }


def evaluate_paired_runs(
    baseline_records: Mapping[str, EpisodeRecord],
    candidate_records: Mapping[str, EpisodeRecord],
    *,
    official_denom: Optional[int] = None,
    expected_max_turns: int = 50,
    strict_parity: bool = True,
    require_gpu_sku: bool = True,
    taxonomy: Optional[Mapping[str, Any]] = None,
    n_boot: int = 10_000,
    bootstrap_seed: int = 42,
    futility_min_speedup: float = 1.15,
    futility_max_net_losses: int = -4,
) -> Dict[str, Any]:
    """Compute complete paired diagnostic breakdown and fail-closed compliance/futility verdicts."""
    shared_keys = sorted(set(baseline_records.keys()) & set(candidate_records.keys()))
    pairs: List[Tuple[EpisodeRecord, EpisodeRecord]] = [
        (baseline_records[k], candidate_records[k]) for k in shared_keys
    ]

    parity_violations = assert_paired_parity(
        pairs,
        expected_max_turns=expected_max_turns,
        require_gpu_sku=require_gpu_sku,
    )
    if strict_parity and parity_violations:
        raise ParityViolationError(
            f"Fail-closed parity check failed with {len(parity_violations)} violation(s):\n"
            + "\n".join(f"  - {v}" for v in parity_violations[:20])
        )

    denom = int(official_denom) if official_denom is not None else len(pairs)
    if denom < len(pairs):
        raise ValueError(f"official_denom ({denom}) cannot be smaller than paired count ({len(pairs)})")

    both_pass = sum(1 for b, c in pairs if b.success and c.success)
    both_fail = sum(1 for b, c in pairs if (not b.success) and (not c.success))
    v2_wins = sum(1 for b, c in pairs if c.success and not b.success)
    base_wins = sum(1 for b, c in pairs if b.success and not c.success)
    net_wins = v2_wins - base_wins

    # Missing episodes relative to official_denom count as (0, 0) failures (never shrink denom!)
    missing_n = max(0, denom - len(pairs))
    paired_outcomes: List[Tuple[int, int]] = [(1 if b.success else 0, 1 if c.success else 0) for b, c in pairs]
    paired_outcomes.extend([(0, 0)] * missing_n)

    base_sr = (sum(b for b, _ in paired_outcomes) / float(denom) * 100.0) if denom > 0 else 0.0
    cand_sr = (sum(c for _, c in paired_outcomes) / float(denom) * 100.0) if denom > 0 else 0.0
    delta_sr_pp = cand_sr - base_sr

    mcnemar = mcnemar_exact_test(v2_wins, base_wins)
    ci_lb, ci_ub = paired_bootstrap_delta_sr_ci(
        paired_outcomes, n_boot=n_boot, seed=bootstrap_seed
    )

    # Speedups: Common-Success, All-Success, All-Valid
    cs_b = [b.completion_time_s for b, c in pairs if b.success and c.success and b.completion_time_s > 0 and c.completion_time_s > 0]
    cs_c = [c.completion_time_s for b, c in pairs if b.success and c.success and b.completion_time_s > 0 and c.completion_time_s > 0]
    common_success = _speed_summary(cs_b, cs_c)

    as_b = [b.completion_time_s for b, _ in pairs if b.success and b.completion_time_s > 0]
    as_c = [c.completion_time_s for _, c in pairs if c.success and c.completion_time_s > 0]
    all_success = _speed_summary(as_b, as_c)

    av_b = [b.completion_time_s for b, c in pairs if b.valid and c.valid and b.completion_time_s > 0 and c.completion_time_s > 0]
    av_c = [c.completion_time_s for b, c in pairs if b.valid and c.valid and b.completion_time_s > 0 and c.completion_time_s > 0]
    all_valid = _speed_summary(av_b, av_c)

    # Per-turn breakdown (across all valid pairs with turns > 0)
    b_turns = [b.turns for b, c in pairs if b.valid and c.valid and b.turns > 0]
    c_turns = [c.turns for b, c in pairs if b.valid and c.valid and c.turns > 0]
    b_spt = [b.completion_time_s / float(b.turns) for b, c in pairs if b.valid and c.valid and b.turns > 0 and b.completion_time_s > 0]
    c_spt = [c.completion_time_s / float(c.turns) for b, c in pairs if b.valid and c.valid and c.turns > 0 and c.completion_time_s > 0]
    b_avg_t = statistics.fmean(b_turns) if b_turns else 0.0
    c_avg_t = statistics.fmean(c_turns) if c_turns else 0.0
    turn_red_pct = ((b_avg_t - c_avg_t) / b_avg_t * 100.0) if b_avg_t > 0 else 0.0
    per_turn = {
        "baseline_avg_turns": round(b_avg_t, 3),
        "candidate_avg_turns": round(c_avg_t, 3),
        "turn_reduction_pct": round(turn_red_pct, 2),
        "baseline_sec_per_turn": round(statistics.fmean(b_spt), 3) if b_spt else None,
        "candidate_sec_per_turn": round(statistics.fmean(c_spt), 3) if c_spt else None,
    }

    # 4-Dimension & Tight-Contact breakdown
    tax = dict(taxonomy) if taxonomy is not None else load_taxonomy()
    dims_spec = tax.get("dimensions") if isinstance(tax.get("dimensions"), Mapping) else {}
    dim_breakdown: Dict[str, Any] = {}
    for dim_name, task_list in dims_spec.items():
        tset = {str(t).strip().lower() for t in task_list}
        sub = [(b, c) for b, c in pairs if b.task.strip().lower() in tset]
        dim_breakdown[str(dim_name)] = _subset_metrics(sub)

    tc_list = tax.get("tight_contact_subset") if isinstance(tax.get("tight_contact_subset"), Sequence) else []
    tc_set = {str(t).strip().lower() for t in tc_list}
    tc_pairs = [(b, c) for b, c in pairs if b.task.strip().lower() in tc_set]
    tight_contact = _subset_metrics(tc_pairs)

    # 15-ep futility stop check
    cand_crashes = sum(1 for _, c in pairs if c.crashed)
    futility_reasons: List[str] = []
    if net_wins <= int(futility_max_net_losses):
        futility_reasons.append(f"net_wins={net_wins} <= {futility_max_net_losses}")
    cs_sp = common_success.get("mean_speedup")
    if cs_sp is not None and float(cs_sp) < float(futility_min_speedup):
        futility_reasons.append(f"common_success_mean_speedup={cs_sp:.4f}x < {futility_min_speedup:.2f}x")
    if cand_crashes > 0:
        futility_reasons.append(f"candidate_crashes={cand_crashes} > 0")

    # Rev 503 acceptance gate check
    p90_sp = common_success.get("p90_speedup")
    core_pass = bool(
        (not parity_violations)
        and (delta_sr_pp >= -1.0)
        and (ci_lb >= -6.0)
        and (cs_sp is not None and float(cs_sp) >= 1.80)
    )
    stretch_pass = bool(
        (not parity_violations)
        and (delta_sr_pp >= 0.0)
        and (ci_lb >= -6.0)
        and (cs_sp is not None and float(cs_sp) >= 2.00)
        and (p90_sp is not None and float(p90_sp) >= 1.15)
    )

    return {
        "official_denom": denom,
        "paired_count": len(pairs),
        "missing_from_denom": missing_n,
        "parity_violations": parity_violations,
        "sr": {
            "baseline_sr_pct": round(base_sr, 2),
            "candidate_sr_pct": round(cand_sr, 2),
            "delta_sr_pp": round(delta_sr_pp, 2),
            "both_pass": both_pass,
            "both_fail": both_fail,
            "v2_wins": v2_wins,
            "base_wins": base_wins,
            "net_wins": net_wins,
            "mcnemar": mcnemar,
            "bootstrap_95_ci_pp": [ci_lb, ci_ub],
        },
        "speed": {
            "common_success": common_success,
            "all_success": all_success,
            "all_valid": all_valid,
            "per_turn": per_turn,
        },
        "dimensions": dim_breakdown,
        "tight_contact": tight_contact,
        "d4_components": {
            "baseline": _d4_component_means([b for b, _ in pairs]),
            "candidate": _d4_component_means([c for _, c in pairs]),
        },
        "futility_gate": {
            "triggered": bool(futility_reasons),
            "reasons": futility_reasons,
            "thresholds": {
                "max_net_losses": futility_max_net_losses,
                "min_speedup": futility_min_speedup,
            },
        },
        "rev503_acceptance": {
            "core_pass": core_pass,
            "stretch_pass": stretch_pass,
        },
    }


def format_markdown_report(report: Mapping[str, Any]) -> str:
    sr = report["sr"]
    cs = report["speed"]["common_success"]
    pt = report["speed"]["per_turn"]
    fg = report["futility_gate"]
    acc = report["rev503_acceptance"]
    lines = [
        "# RoboDive v2 Paired Diagnostic Breakdown (rev 503)",
        "",
        f"- **Official Denominator**: `{report['official_denom']}` (paired `{report['paired_count']}`, missing `{report['missing_from_denom']}`)",
        f"- **Official SR**: Baseline `{sr['baseline_sr_pct']:.2f}%` -> Candidate `{sr['candidate_sr_pct']:.2f}%` (**ΔSR `{sr['delta_sr_pp']:+.2f} pp`**, net wins `{sr['net_wins']:+d}` = `{sr['v2_wins']}` wins / `{sr['base_wins']}` losses)",
        f"- **Stats**: McNemar exact `p={sr['mcnemar']['p_value_exact']:.4f}` (`chi2_cc={sr['mcnemar']['chi2_cc']:.3f}`), Bootstrap 95% CI `[{sr['bootstrap_95_ci_pp'][0]:+.2f}, {sr['bootstrap_95_ci_pp'][1]:+.2f}] pp`",
        f"- **Common-Success Speedup** (`n={cs['n_base']}`): Mean **`{cs['mean_speedup']}x`** (`{cs['baseline_mean_s']}s -> {cs['candidate_mean_s']}s`), P50 **`{cs['p50_speedup']}x`**, P90 **`{cs['p90_speedup']}x`**",
        f"- **Per-Turn**: Turns `{pt['baseline_avg_turns']} -> {pt['candidate_avg_turns']}` (`-{pt['turn_reduction_pct']}%`), Sec/Turn `{pt['baseline_sec_per_turn']}s -> {pt['candidate_sec_per_turn']}s`",
        f"- **Futility Gate**: `{'STOP: ' + '; '.join(fg['reasons']) if fg['triggered'] else 'CLEAR'}`",
        f"- **Rev 503 Acceptance**: Core=`{acc['core_pass']}` | Stretch=`{acc['stretch_pass']}`",
        "",
        "## 4-Dimension & Tight-Contact Breakdown",
        "| Subset | N | Base SR (%) | Cand SR (%) | ΔSR (pp) | Wins/Losses | Common-Success Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dim, dm in report["dimensions"].items():
        lines.append(
            f"| {dim} | {dm['n']} | {dm['baseline_sr']} | {dm['candidate_sr']} | {dm['delta_sr_pp']} | "
            f"+{dm.get('v2_wins', 0)}/-{dm.get('base_wins', 0)} | {dm.get('common_success_speedup')}x |"
        )
    tc = report["tight_contact"]
    lines.append(
        f"| **Tight-Contact** | {tc['n']} | {tc['baseline_sr']} | {tc['candidate_sr']} | {tc['delta_sr_pp']} | "
        f"+{tc.get('v2_wins', 0)}/-{tc.get('base_wins', 0)} | {tc.get('common_success_speedup')}x |"
    )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="RoboDive v2 paired evaluation diagnostics & rev 503 gate")
    ap.add_argument("--baseline", required=True, type=Path, help="Directory with baseline result.json tree")
    ap.add_argument("--candidate", required=True, type=Path, help="Directory with candidate result.json tree")
    ap.add_argument("--official-denom", type=int, default=None, help="Official denominator (e.g. 34 or 170)")
    ap.add_argument("--expected-max-turns", type=int, default=50, help="Mandatory symmetric max_turns (default 50)")
    ap.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY_PATH, help="Path to robodojo_taxonomy.json")
    ap.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples (default 10000)")
    ap.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed")
    ap.add_argument("--allow-missing-sku", action="store_true", help="Relax non-empty gpu_sku check (still fails on mismatch)")
    ap.add_argument("--strict-compliance", action="store_true", help="Explicitly enforce fail-closed rev 503 compliance parity (default ON)")
    ap.add_argument("--no-strict-parity", action="store_true", help="Report parity violations without raising")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--md-out", type=Path, default=None, help="Optional Markdown output path")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    base_recs = load_episodes_from_dir(args.baseline)
    cand_recs = load_episodes_from_dir(args.candidate)
    tax = load_taxonomy(args.taxonomy)
    try:
        report = evaluate_paired_runs(
            base_recs,
            cand_recs,
            official_denom=args.official_denom,
            expected_max_turns=args.expected_max_turns,
            strict_parity=not args.no_strict_parity,
            require_gpu_sku=not args.allow_missing_sku,
            taxonomy=tax,
            n_boot=args.n_boot,
            bootstrap_seed=args.seed,
        )
    except ParityViolationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    md = format_markdown_report(report)
    print(md)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
