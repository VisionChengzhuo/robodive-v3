"""L0 Unit, Concurrency & Numerical Parity Tests for RoboDive v2 Wave 12 Perception & System-1.

Covers:
1. SWAN All-Turn async `sam.upload()` pre-warmer (Turn-1 TTFT + inter-turn settle) & task-agnostic
   local noun-phrase extraction (zero hardcoded task lists, pure RGB depth guard).
2. `EpisodeThingCache.try_resolve_containment(query, frame_id)`: exact & article-stripped lossless
   hit, attribute safety, automatic motion invalidation, stale write rejection, zero cross-episode leak,
   and concurrent pre-motion `measure()` batching.
3. Single-flight `CachedSam3Client`: upload & segment coalescing (0 ms duplicate RPC), bounded LRU,
   episode reset hygiene, and clean disable toggle.
4. GPU-resident SAM 3 FPN cache server wrapper (`sam3_fast_server.py`): LRU hit/eviction, shallow-copy
   isolation, zero FPN recomputation on hit, CPU fallback on eviction, autocast fallback to FP32,
   drop-in CLI parity, and numerical mask-IoU parity (GPU-cached FPN vs recomputed baseline & bf16/fp16 vs fp32).
5. Asymmetric non-blocking `AsyncSys1Verifier` (`live_hook.py` + gateway `claude-haiku-5-5` /
   `qwen3.8-omni-flash` + pluggable JEV fallback): default-OFF env gate (`ROBODIVE_ENABLE_ASYNC_SYS1=0`),
   composite `target_detail` (full frame + crop in `original_image` coords), bounded timeouts
   (1.4s text / 2.5s vision), high-confidence `silent_finish`, strictly ZERO hard veto, and strict
   timestamp/generation/cell staleness drop.
6. Zero upstream diff (`hexashell/`, `xpolicylab/`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch

from robodive_v2.perception.adapter import RoboDivePerceptionFacade
from robodive_v2.perception.config import PerceptionConfig
from robodive_v2.perception.depth_guard import SimDepthLeakError
from robodive_v2.perception.sam3_fast_server import (
    FastSam3EngineAdapter,
    GpuFpnStateCache,
    build_arg_parser,
    compute_mask_iou,
    resolve_autocast_context,
)
from robodive_v2.perception.swan_prewarmer import (
    CachedSam3Client,
    SwanScenePrewarmer,
    compute_rgb_image_id,
    extract_instruction_noun_phrases,
)
from robodive_v2.perception.thing_cache import CachedThingGeom, EpisodeThingCache, PrefetchRequest, SpeculativePerceptionPrefetcher
from robodive_v2.sys1.config import Sys1Config, is_async_sys1_enabled
from robodive_v2.sys1.live_hook import (
    AsyncSys1Verifier,
    LiveSimSys1Hook,
    Sys1AdvisoryReceipt,
    build_gateway_async_sys1_verifier,
)
from robodive_v2.sys1.motion_monitor import PureRGBMotionMonitor
from robodive_v2.sys1.types import ActionCandidate, FrameEnvelope, SubgoalVerifyRequest, TargetPlanItem


# ---------------------------------------------------------------------------
# Helpers & Deterministic Mocks
# ---------------------------------------------------------------------------
def _make_rgb(seed: int = 1, h: int = 240, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    img[90:150, 120:200] = (210, 40, 40)
    return np.ascontiguousarray(img)


@dataclass
class _MockThing:
    id: int
    label: str
    center_xyz: Tuple[float, float, float]
    size: Tuple[float, float, float]
    top: float
    on_z: float
    found: bool = True
    err_mm: float = 4.0
    grip_yaw: float = 0.0
    round: bool = False
    views: Tuple[str, ...] = ("head", "left_wrist")


class _FakeSam3Client:
    """Thread-safe fake SAM 3 client counting every upload and segment RPC with optional delay."""

    def __init__(self, *, upload_delay_s: float = 0.03, segment_delay_s: float = 0.05) -> None:
        self.url = "http://127.0.0.1:18300"
        self.upload_delay_s = upload_delay_s
        self.segment_delay_s = segment_delay_s
        self._lock = threading.Lock()
        self.upload_calls: List[str] = []
        self.segment_calls: List[Tuple[str, Optional[str]]] = []
        self.stats = {"segments": 0, "uploads": 0}

    def upload(self, image: np.ndarray) -> str:
        img_id = compute_rgb_image_id(image)
        if self.upload_delay_s > 0:
            time.sleep(self.upload_delay_s)
        with self._lock:
            self.upload_calls.append(img_id)
            self.stats["uploads"] += 1
        return img_id

    def segment(
        self,
        image: np.ndarray,
        *,
        text: str | None = None,
        points: Any = None,
        labels: Any = None,
        box: Any = None,
        max_masks: int = 8,
        min_score: float = 0.0,
        multimask: bool | None = None,
    ) -> List[Dict[str, Any]]:
        img_id = compute_rgb_image_id(image)
        if self.segment_delay_s > 0:
            time.sleep(self.segment_delay_s)
        with self._lock:
            self.segment_calls.append((img_id, text))
            self.stats["segments"] += 1
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[90:150, 120:200] = True
        return [{"mask": mask, "score": 0.94, "text": text, "image_id": img_id}]

    def health(self) -> dict:
        return {"ok": True}

    def available(self) -> bool:
        return True

    def close(self) -> None:
        pass


class _FakeHost:
    """Minimal pure-RGB HexaShell host stub for `LiveSimSys1Hook` testing."""

    def __init__(self, rgb: np.ndarray, *, step: int = 10) -> None:
        self._rgb = rgb
        self._step = step

        class _Snap:
            pass

        self.snap = _Snap()
        self.snap.step = step
        self.snap.seq = step
        self.snap.arms = {}

    def views(self) -> Dict[str, Any]:
        return self.pictures_now()

    def pictures_now(self) -> Dict[str, Any]:
        class _View:
            def __init__(self, image: np.ndarray) -> None:
                self.image = image
                self.camera = None
                self.robot = None

        return {"head": _View(self._rgb), "left_wrist": _View(self._rgb)}

    def state(self) -> Dict[str, Any]:
        return {"step": self._step, "arms": {"left": {"tcp": [0.25, 0.0, 0.22]}}}


# ---------------------------------------------------------------------------
# 1. SWAN Turn-1 + Inter-Turn Async Pre-Upload & Task-Agnostic Noun Extraction
# ---------------------------------------------------------------------------
def test_extract_instruction_noun_phrases_task_agnostic():
    phrases = extract_instruction_noun_phrases(
        "Pick up the red ceramic mug and place it onto the wooden tray near the blue pitcher."
    )
    assert "red ceramic mug" in phrases
    assert "wooden tray" in phrases
    assert "blue pitcher" in phrases
    # Never emits camera tokens or bare stop words
    assert all(p not in ("head", "wrist", "it", "table") for p in phrases)

    phrases2 = extract_instruction_noun_phrases("Move the silver cylinder into the dark bin, then close the lid.")
    assert "silver cylinder" in phrases2
    assert "dark bin" in phrases2
    assert "lid" in phrases2


def test_swan_turn1_and_interturn_async_preupload_and_depth_guard():
    raw_sam = _FakeSam3Client(upload_delay_s=0.02, segment_delay_s=0.02)
    cached_sam = CachedSam3Client(raw_sam, max_workers=4)
    thing_cache = EpisodeThingCache()
    prewarmer = SwanScenePrewarmer(cached_sam, thing_cache=thing_cache, enabled=True, max_workers=4)

    head_t1 = _make_rgb(seed=10)
    lw_t1 = _make_rgb(seed=11)
    rw_t1 = _make_rgb(seed=12)

    # Pure-RGB guard rejects any simulator depth key
    with pytest.raises(SimDepthLeakError):
        prewarmer.prewarm_turn(
            frame_id=1,
            rgb_by_cam={"head": head_t1, "sim_depth": np.zeros((240, 320), dtype=np.float32)},
            instruction="Pick up the red cup.",
            is_turn1=True,
        )

    def _mock_measure(q: str) -> _MockThing:
        return _MockThing(
            id=1 if "mug" in q else 2,
            label=q,
            center_xyz=(0.30, 0.05, 0.06),
            size=(0.08, 0.08, 0.10),
            top=0.11,
            on_z=0.01,
        )

    t0 = time.monotonic()
    h1 = prewarmer.prewarm_turn(
        frame_id=1,
        rgb_by_cam={"head": head_t1, "left_wrist": lw_t1, "right_wrist": rw_t1},
        instruction="Pick up the red mug and put it on the green coaster.",
        measure_fn=_mock_measure,
        is_turn1=True,
    )
    launch_dt = time.monotonic() - t0
    assert h1 is not None
    assert launch_dt < 0.05  # Strictly non-blocking caller!
    assert set(h1.cams) == {"head", "left_wrist", "right_wrist"}
    assert "red mug" in h1.queries and "green coaster" in h1.queries

    h1.wait_all(timeout_s=3.0)
    # All 3 cameras pre-uploaded during Turn-1 TTFT!
    assert len(raw_sam.upload_calls) == 3
    # Containment cache populated for frame_id=1
    hit = thing_cache.try_resolve_containment("the red mug", frame_id=1)
    assert hit is not None
    assert hit.frame_id == 1

    # Simulate robot motion advancing to frame_id=2 -> old frame_id=1 containment auto-invalidated!
    prewarmer.on_motion(new_frame_id=2)
    assert thing_cache.try_resolve_containment("red mug", frame_id=1) is None

    # Inter-turn pre-warm on new frame_id=2 with fresh camera frames
    head_t2 = _make_rgb(seed=20)
    lw_t2 = _make_rgb(seed=21)
    h2 = prewarmer.prewarm_turn(
        frame_id=2,
        rgb_by_cam={"head": head_t2, "left_wrist": lw_t2},
        extra_queries=("green coaster",),
        measure_fn=_mock_measure,
        is_turn1=False,
    )
    assert h2 is not None
    h2.wait_all(timeout_s=3.0)
    assert len(raw_sam.upload_calls) == 5  # 3 from Turn-1 + 2 from Turn-2
    assert thing_cache.try_resolve_containment("green coaster", frame_id=2) is not None

    st = prewarmer.stats_snapshot()
    assert st["turn1_prewarms"] == 1
    assert st["interturn_prewarms"] == 1
    assert st["images_preuploaded"] == 5

    prewarmer.close()


# ---------------------------------------------------------------------------
# 2. Single-Flight `CachedSam3Client` Coalescing & Zero Cross-Episode Leak
# ---------------------------------------------------------------------------
def test_cached_sam3_client_single_flight_coalescing_and_episode_reset():
    raw_sam = _FakeSam3Client(upload_delay_s=0.06, segment_delay_s=0.08)
    client = CachedSam3Client(raw_sam, max_workers=4)
    img = _make_rgb(seed=42)

    # Concurrent upload prewarm + live upload -> strictly ONE underlying RPC
    f_up = client.prewarm_image(img)
    time.sleep(0.01)
    live_id = client.upload(img)
    assert live_id == f_up.result(timeout=2.0)
    assert len(raw_sam.upload_calls) == 1
    assert client.stats_snapshot()["upload_coalesced"] >= 1

    # Concurrent speculative prefetch + live segment on identical (image, text) -> ONE RPC!
    f_seg = client.prefetch(img, text="red cup")
    time.sleep(0.015)
    t0 = time.monotonic()
    res_live = client.segment(img, text="  Red   Cup ")  # whitespace/case normalized
    dt = time.monotonic() - t0
    res_bg = f_seg.result(timeout=2.0)

    assert len(raw_sam.segment_calls) == 1
    assert res_live[0]["score"] == res_bg[0]["score"]
    assert client.stats_snapshot()["segment_coalesced"] >= 1
    assert dt < 0.15  # Coalesced onto remaining in-flight future, not a fresh second RPC

    # Subsequent call hits LRU cache in ~0 ms (still 1 total RPC!)
    t1 = time.monotonic()
    res_cached = client.segment(img, text="red cup")
    assert (time.monotonic() - t1) < 0.02
    assert len(raw_sam.segment_calls) == 1
    assert client.stats_snapshot()["segment_cache_hits"] >= 1
    assert res_cached is not res_live  # shallow copy isolation

    # Zero cross-episode leak: reset_episode() wipes cache & forces fresh RPC in next episode
    client.reset_episode()
    client.segment(img, text="red cup")
    assert len(raw_sam.segment_calls) == 2

    # Bypass toggle (`enabled=False`) passes directly to wrapped client
    bypass = CachedSam3Client(raw_sam, enabled=False)
    bypass.segment(img, text="red cup")
    bypass.segment(img, text="red cup")
    assert len(raw_sam.segment_calls) == 4

    client.close()
    bypass.close()


# ---------------------------------------------------------------------------
# 3. `EpisodeThingCache` Containment, Motion Invalidation, Zero Leak & Batch Measure
# ---------------------------------------------------------------------------
def test_containment_hit_motion_invalidation_zero_leak_and_concurrent_batch_measure():
    cfg = PerceptionConfig(
        enable_episode_thing_cache=True,
        enable_swan_prewarmer=True,
        enable_concurrent_measure_batch=True,
        swan_max_workers=4,
    )
    facade = RoboDivePerceptionFacade(config=cfg)

    g_red = CachedThingGeom(
        thing_key="red mug",
        thing_id=1,
        label="red mug",
        center_xyz=(0.3, 0.1, 0.05),
        size=(0.08, 0.08, 0.09),
        top_z=0.095,
        bottom_z=0.005,
        height_m=0.09,
        yaw_deg=0.0,
        is_round=True,
        frame_id=5,
        mono_ts=time.monotonic(),
    )
    facade.thing_cache.put(g_red)

    # Exact & lossless article-stripped containment hit on exact frame_id=5
    assert facade.try_resolve_containment("red mug", frame_id=5) is not None
    assert facade.try_resolve_containment("the red mug", frame_id=5) is not None
    # Never fuzzy-matches a different color or different frame_id!
    assert facade.try_resolve_containment("blue mug", frame_id=5) is None
    assert facade.try_resolve_containment("red mug", frame_id=6) is None

    # Concurrent pre-motion `batch_measure_concurrent`: hits "red mug" from cache (0 calls),
    # deduplicates "green bowl", and fans out 3 misses concurrently (~1 delay instead of 3×)!
    measure_calls: List[str] = []
    call_lock = threading.Lock()

    def _slow_measure(q: str) -> _MockThing:
        time.sleep(0.06)
        with call_lock:
            measure_calls.append(q)
        return _MockThing(
            id=len(measure_calls) + 10,
            label=q,
            center_xyz=(0.2, -0.1, 0.04),
            size=(0.07, 0.07, 0.08),
            top=0.08,
            on_z=0.0,
        )

    t0 = time.monotonic()
    batch = facade.batch_measure_concurrent(
        ["red mug", "green bowl", "Green Bowl", "yellow cube", "purple jar"],
        frame_id=5,
        measure_fn=_slow_measure,
    )
    elapsed = time.monotonic() - t0
    assert set(batch.keys()) == {"red mug", "green bowl", "Green Bowl", "yellow cube", "purple jar"}
    assert "red mug" not in measure_calls  # Served losslessly from containment cache!
    assert len(measure_calls) == 3  # Deduplicated "green bowl" / "Green Bowl"
    assert elapsed < 0.14  # Concurrent fan-out (3 * 0.06s = 0.18s serial)

    # Motion invalidation clears all older frame_id=5 entries AND rejects stale background writes
    facade.on_motion_or_disturbance(new_frame_id=6)
    assert facade.try_resolve_containment("red mug", frame_id=5) is None
    assert facade.try_resolve_containment("green bowl", frame_id=5) is None
    assert facade.thing_cache.put(g_red) is None  # Stale frame_id=5 write rejected!

    # Zero cross-episode cache leak
    g_ep1 = CachedThingGeom(
        thing_key="wooden box",
        thing_id=9,
        label="wooden box",
        center_xyz=(0.4, 0.0, 0.05),
        size=(0.1, 0.1, 0.1),
        top_z=0.1,
        bottom_z=0.0,
        height_m=0.1,
        yaw_deg=0.0,
        is_round=False,
        frame_id=7,
        mono_ts=time.monotonic(),
    )
    facade.thing_cache.put(g_ep1)
    assert facade.try_resolve_containment("wooden box", frame_id=7) is not None
    facade.reset_episode()
    assert facade.try_resolve_containment("wooden box", frame_id=7) is None
    assert facade.thing_cache.snapshot_all() == []
    facade.close()


def test_speculative_prefetcher_single_flight():
    calls = 0
    lock = threading.Lock()

    def _worker(req: PrefetchRequest) -> Dict[str, Any]:
        nonlocal calls
        time.sleep(0.05)
        with lock:
            calls += 1
        return {"query": req.query, "frame_id": req.frame_id}

    pref = SpeculativePerceptionPrefetcher(_worker, max_workers=2)
    req = PrefetchRequest(req_id="r1", query="blue cup", op_kind="find", frame_id=3, mono_ts=time.monotonic())
    pref.prefetch_perception(req)
    time.sleep(0.01)
    res = pref.get_or_submit_single_flight(req, timeout_s=2.0)
    assert res == {"query": "blue cup", "frame_id": 3}
    assert calls == 1
    assert pref.stats_snapshot()["hits"] == 1
    pref.close()


# ---------------------------------------------------------------------------
# 4. GPU-Resident SAM 3 FPN LRU Cache & Numerical Mask-IoU Parity (#20)
# ---------------------------------------------------------------------------
class _DeterministicMockSam3Engine:
    """Mock SAM 3 engine using real PyTorch tensors to verify FPN LRU caching + numerical IoU parity."""

    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        self.dtype = dtype
        self.gpu_name = "MockGPU"
        self.bf16_values = 0
        self.fpn_runs = 0
        self.trunk_replays = 0
        self._text: Dict[str, Any] = {}
        self.proc = self

    def _autocast(self):
        import contextlib
        return contextlib.nullcontext()

    def _compute_fpn_from_rgb_tensor(self, rgb_t: torch.Tensor) -> Dict[str, Any]:
        self.fpn_runs += 1
        # Simulate FPN neck: normalized channel feature maps at H/4 x W/4
        feat = rgb_t.to(torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        pooled = torch.nn.functional.avg_pool2d(feat, kernel_size=4, stride=4)
        # Cast FPN feature tensor to configured precision (simulates bf16/fp16 autocast vs fp32)
        fpn_feat = pooled.to(self.dtype)
        return {"backbone_out": {"vision_features": fpn_feat, "fpn_pos": fpn_feat * 0.5}}

    def set_image(self, img_or_blank: Any) -> Dict[str, Any]:
        if isinstance(img_or_blank, torch.Tensor):
            return self._compute_fpn_from_rgb_tensor(img_or_blank)
        arr = np.asarray(img_or_blank, dtype=np.uint8)
        return self._compute_fpn_from_rgb_tensor(torch.from_numpy(arr))

    def encode(self, rgb: np.ndarray) -> Any:
        @dataclass
        class _Pic:
            trunk: List[torch.Tensor]
            h: int
            w: int
            nbytes: int

        t = torch.from_numpy(np.ascontiguousarray(rgb))
        self.proc.set_image(t)
        return _Pic(trunk=[t.clone()], h=int(rgb.shape[0]), w=int(rgb.shape[1]), nbytes=int(rgb.nbytes))

    def _state(self, pic: Any) -> Dict[str, Any]:
        self.trunk_replays += 1
        return self.proc.set_image(pic.trunk[0])

    def by_text(self, pic: Any, text: str, max_masks: int, min_score: float) -> List[Tuple[np.ndarray, float]]:
        st = self._state(pic)
        feats = dict(st["backbone_out"])
        feats["language_features"] = text  # Mutate caller dict to verify shallow-copy isolation!
        v = feats["vision_features"].to(torch.float32)  # [1, 3, h/4, w/4]
        # Deterministic red-channel prominence logit upsampled back to H x W
        logits = (v[:, 0:1] - 0.5 * (v[:, 1:2] + v[:, 2:3])) * 6.0 - 1.2
        up = torch.nn.functional.interpolate(logits, size=(pic.h, pic.w), mode="bilinear", align_corners=False)
        mask = (up.sigmoid() > 0.5)[0, 0].cpu().numpy()
        score = float(up.sigmoid().max().item())
        return [(mask, score)] if score >= min_score else []

    def by_prompt(self, pic: Any, points, labels, box, multimask: bool, max_masks: int, min_score: float):
        return self.by_text(pic, "prompt", max_masks, min_score)

    def memory(self) -> dict:
        return {"torch_alloc_mb": 100, "torch_reserved_mb": 128, "torch_peak_mb": 128}

    def trim(self, slack_mb: float) -> None:
        pass


def test_sam3_gpu_fpn_lru_eviction_hit_isolation_and_cli_parity():
    cache = GpuFpnStateCache(capacity=2, enabled=True)
    s1 = {"backbone_out": {"feat": torch.ones((1, 16, 8, 8), dtype=torch.bfloat16)}}
    s2 = {"backbone_out": {"feat": torch.full((1, 16, 8, 8), 2.0, dtype=torch.bfloat16)}}
    s3 = {"backbone_out": {"feat": torch.full((1, 16, 8, 8), 3.0, dtype=torch.bfloat16)}}

    assert cache.put("k1", s1)
    assert cache.put("k2", s2)
    # Access k1 so k2 becomes LRU
    got1 = cache.get("k1")
    assert got1 is not None
    # Mutating caller's backbone_out dict must NOT leak into cached entry!
    got1["backbone_out"]["language_features"] = "injected"
    assert "language_features" not in cache.get("k1")["backbone_out"]

    # Insert k3 -> evicts k2, keeps k1 and k3
    assert cache.put("k3", s3)
    assert "k1" in cache and "k3" in cache and "k2" not in cache
    st = cache.stats()
    assert st["evictions"] == 1
    assert st["hits"] == 2
    assert st["bytes_cached"] > 0

    # Safe autocast fallback to FP32 when CUDA or bf16 is unavailable
    _ctx_nocuda, eff_nocuda = resolve_autocast_context("bf16", device_type="cuda", cuda_available=False)
    assert eff_nocuda == "fp32"
    _ctx_nobf16, eff_nobf16 = resolve_autocast_context("bf16", device_type="cuda", cuda_available=True, bf16_supported=False)
    assert eff_nobf16 == "fp32"
    _ctx_off, eff_off = resolve_autocast_context("off", device_type="cuda", cuda_available=True, bf16_supported=True)
    assert eff_off == "fp32"

    # Drop-in CLI compatibility with upstream `services/sam3_server.py`
    ap = build_arg_parser()
    args = ap.parse_args(
        [
            "--port", "18305",
            "--checkpoint", "/tmp/sam3.pt",
            "--cache-images", "64",
            "--text-cache", "128",
            "--slack-mb", "512",
            "--fp32-weights",
            "--pid-file", "/tmp/sam3.pid",
            "--gpu-fpn-cache",
            "--gpu-fpn-cache-size", "6",
            "--autocast", "bf16",
            "--no-warmup",
        ]
    )
    assert args.port == 18305
    assert args.cache_images == 64
    assert args.gpu_fpn_cache is True
    assert args.gpu_fpn_cache_size == 6
    assert args.autocast == "bf16"
    assert args.warmup is False


def test_sam3_fast_server_zero_fpn_recompute_and_numerical_mask_iou_parity():
    rgb1 = _make_rgb(seed=101, h=128, w=160)
    rgb2 = _make_rgb(seed=102, h=128, w=160)
    rgb3 = _make_rgb(seed=103, h=128, w=160)

    # 1. Baseline FP32 engine (recomputes FPN on every query) vs Fast GPU-FPN cached engine
    base_ref = _DeterministicMockSam3Engine(dtype=torch.float32)
    pic_ref = base_ref.encode(rgb1)
    ref_masks = base_ref.by_text(pic_ref, "red square", 4, 0.0)
    assert base_ref.trunk_replays == 1  # Baseline re-ran FPN neck on query 1

    base_fast = _DeterministicMockSam3Engine(dtype=torch.float32)
    fast = FastSam3EngineAdapter(base_fast, enable_gpu_fpn_cache=True, gpu_fpn_cache_size=2, autocast_mode="fp32")
    pic1 = fast.encode(rgb1, image_key="img1")
    out1_a = fast.by_text(pic1, "red square", 4, 0.0)
    out1_b = fast.by_text(pic1, "red square 2", 4, 0.0)
    # ZERO CPU->GPU trunk replays and ZERO FPN recomputations across multiple queries!
    assert base_fast.trunk_replays == 0
    assert fast.fast_stats()["fpn_recomputations"] == 0
    assert fast.gpu_fpn_cache.stats()["hits"] == 2
    # Exact bit-identical mask IoU == 1.0 vs baseline!
    assert compute_mask_iou(ref_masks[0][0], out1_a[0][0]) == 1.0
    assert compute_mask_iou(ref_masks[0][0], out1_b[0][0]) == 1.0

    # 2. LRU eviction fallback: fill capacity=2 with img2 & img3 -> img1 evicted -> query img1 falls back cleanly
    fast.encode(rgb2, image_key="img2")
    fast.encode(rgb3, image_key="img3")
    assert "img1" not in fast.gpu_fpn_cache
    out1_after_evict = fast.by_text(pic1, "red square", 4, 0.0)
    assert base_fast.trunk_replays == 1
    assert fast.fast_stats()["fpn_recomputations"] == 1
    assert "img1" in fast.gpu_fpn_cache  # Re-cached on fallback!
    assert compute_mask_iou(ref_masks[0][0], out1_after_evict[0][0]) == 1.0

    # 3. Numerical Mask-IoU parity: bf16 & fp16 autocast vs standard FP32 (>= 0.99 IoU!)
    for prec_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        eng_lowp = _DeterministicMockSam3Engine(dtype=dt)
        fast_lowp = FastSam3EngineAdapter(eng_lowp, enable_gpu_fpn_cache=True, gpu_fpn_cache_size=4, autocast_mode=prec_name)
        p_lowp = fast_lowp.encode(rgb1, image_key=f"img_{prec_name}")
        out_lowp = fast_lowp.by_text(p_lowp, "red square", 4, 0.0)
        iou = compute_mask_iou(ref_masks[0][0], out_lowp[0][0])
        assert iou >= 0.99, f"{prec_name} mask IoU parity failed: {iou:.4f} < 0.99"
        assert abs(ref_masks[0][1] - out_lowp[0][1]) < 0.02


# ---------------------------------------------------------------------------
# 5. Asymmetric Non-Blocking `AsyncSys1Verifier` (`live_hook.py` + Gateway)
# ---------------------------------------------------------------------------
def test_async_sys1_default_off_and_gateway_models():
    # Default-OFF gate (`ROBODIVE_ENABLE_ASYNC_SYS1=0`)
    assert is_async_sys1_enabled({}) is False
    assert is_async_sys1_enabled({"ROBODIVE_ENABLE_ASYNC_SYS1": "0"}) is False
    assert is_async_sys1_enabled({"ROBODIVE_ENABLE_ASYNC_SYS1": "1"}) is True
    assert build_gateway_async_sys1_verifier(env={}) is None

    # Default LiveSimSys1Hook stays OFF unless ROBODIVE_ENABLE_ASYNC_SYS1=1
    hook_off = LiveSimSys1Hook(PureRGBMotionMonitor(), benchmark="robodojo")
    assert hook_off.sys1_verifier is None

    # Enabled via env -> selects gateway fast vision model (claude-haiku-5-5 / qwen3.8-omni-flash)
    for model_id in ("claude-haiku-5-5", "qwen3.8-omni-flash"):
        v = build_gateway_async_sys1_verifier(
            env={"ROBODIVE_ENABLE_ASYNC_SYS1": "1", "ROBODIVE_SYS1_GATEWAY_MODEL": model_id}
        )
        assert v is not None
        assert v.config.normalized_backend() == "gateway"
        assert v.config.gateway_model == model_id
        assert v.config.text_budget_s == pytest.approx(1.4)
        assert v.config.image_budget_s == pytest.approx(2.5)
        v.close()

    # Pluggable JEV backend stays selectable when TYPESAFE_API_KEY is configured (with gateway fallback)
    v_jev = build_gateway_async_sys1_verifier(
        env={"ROBODIVE_ENABLE_ASYNC_SYS1": "1", "TYPESAFE_API_KEY": "ts-dummy-not-logged"}
    )
    assert v_jev is not None
    assert v_jev.config.normalized_backend() == "jev"
    assert v_jev.config.normalized_fallback() == "gateway"
    v_jev.close()


def test_async_sys1_target_detail_silent_finish_zero_hard_veto_and_stale_drop():
    rgb = _make_rgb(seed=77)
    host = _FakeHost(rgb, step=15)
    preempts: List[Any] = []
    captured_payloads: List[Dict[str, Any]] = []

    def _pass_gateway_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float):
        captured_payloads.append({"url": url, "payload": payload, "timeout_s": timeout_s})
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "PASS",
                                    "confidence": 0.93,
                                    "p_occluded": 0.05,
                                    "reason": "object placed cleanly on surface",
                                }
                            )
                        }
                    }
                ]
            }
        )
        return 200, {}, body

    v_pass = build_gateway_async_sys1_verifier(
        force_enable=True,
        gateway_model="claude-haiku-5-5",
        transport_fn=_pass_gateway_transport,
    )
    assert v_pass is not None
    hook = LiveSimSys1Hook(
        PureRGBMotionMonitor(),
        sys1_verifier=v_pass,
        on_preempt=preempts.append,
        benchmark="robodojo",
    )

    # 1. Non-blocking launch with Doppio `target_detail` crop & cell binding -> high-conf `silent_finish`
    hook.on_cell_change("cell_1", generation=1, turn_id=1)
    ok = hook.launch_async_subgoal_verify(
        host,
        subgoal_desc="place red mug on tray",
        holding_now=False,
        verify_mode="placement_verify",
        sim_step=15,
        turn_id=1,
        generation=1,
        cell_id="cell_1",
        target_pixel_uv=(160.0, 120.0),
        target_label="red_mug",
    )
    assert ok is True
    receipt = hook.poll_async_sys1_receipt(timeout_s=2.0)
    assert receipt is not None
    assert receipt.silent_finish is True
    assert receipt.hard_veto is False
    assert receipt.wake_system2 is False
    assert receipt.coord_frame == "original_image"
    assert receipt.backend_used == "gateway"
    assert preempts == []  # ZERO hard veto / zero motion preemption!

    # Verify gateway payload included BOTH image views (`after_tp` full frame + `target_detail` crop) and <=2.5s budget
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["timeout_s"] <= 2.5
    content_items = captured_payloads[0]["payload"]["messages"][0]["content"]
    labels = [c.get("text", "") for c in content_items if c.get("type") == "text"]
    assert any("[target_detail]" in lbl for lbl in labels)
    assert any("[after_tp]" in lbl for lbl in labels)

    # 2. Timeout / Diverge / Forbidden-action response -> STRICTLY ZERO HARD VETO (advisory receipt only!)
    def _diverge_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float):
        return (
            200,
            {},
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "verdict": "FAIL",
                                        "confidence": 0.91,
                                        "p_occluded": 0.05,
                                        "reason": "target offset from destination",
                                    }
                                )
                            }
                        }
                    ]
                }
            ),
        )

    v_div = build_gateway_async_sys1_verifier(
        force_enable=True,
        gateway_model="qwen3.8-omni-flash",
        transport_fn=_diverge_transport,
    )
    hook_div = LiveSimSys1Hook(
        PureRGBMotionMonitor(),
        sys1_verifier=v_div,
        on_preempt=preempts.append,
        benchmark="robodojo",
    )
    hook_div.on_cell_change("cell_2", generation=2, turn_id=2)
    cands = (ActionCandidate("c1", "retry grasp"), ActionCandidate("c2", "re-measure"))
    assert hook_div.launch_async_target_corroboration(
        host,
        targets=(TargetPlanItem("t1", "red mug", "head", (160.0, 120.0)),),
        generation=2,
        turn_id=2,
        cell_id="cell_2",
        candidates=cands,
    )
    div_receipt = hook_div.poll_async_sys1_receipt(timeout_s=2.0)
    assert div_receipt is not None
    assert div_receipt.status == "diverge"
    assert div_receipt.silent_finish is False
    assert div_receipt.hard_veto is False
    assert div_receipt.wake_system2 is True
    assert preempts == []  # ZERO hard veto! Never aborts ongoing motion!
    assert hook_div.peek_pending_preempt() is None
    drained = hook_div.consume_sys1_advisory_receipts()
    assert len(drained) == 1 and drained[0].req_id == div_receipt.req_id

    # Hard invariant check on Sys1AdvisoryReceipt
    with pytest.raises(ValueError):
        Sys1AdvisoryReceipt(
            req_id="bad",
            status="diverge",
            directive="continue",
            silent_finish=False,
            wake_system2=True,
            generation=1,
            turn_id=1,
            cell_id="c",
            frame_id=1,
            mono_ts=0.0,
            confidence=0.0,
            latency_s=0.0,
            backend_used="gateway",
            advisory_note="bad",
            hard_veto=True,
        )

    # 3. Timeout transport -> bounded non-blocking, advisory receipt with hard_veto=False
    def _timeout_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float):
        return 504, {}, json.dumps({"error": "timeout"})

    v_to = build_gateway_async_sys1_verifier(force_enable=True, transport_fn=_timeout_transport)
    hook_to = LiveSimSys1Hook(PureRGBMotionMonitor(), sys1_verifier=v_to, on_preempt=preempts.append, benchmark="robodojo")
    hook_to.on_cell_change("cell_3", generation=3, turn_id=3)
    assert hook_to.launch_async_subgoal_verify(
        host,
        subgoal_desc="grasp red mug",
        holding_now=True,
        verify_mode="grasp_verify",
        turn_id=3,
        generation=3,
        cell_id="cell_3",
    )
    to_receipt = hook_to.poll_async_sys1_receipt(timeout_s=2.0)
    assert to_receipt is not None
    assert to_receipt.status == "timeout"
    assert to_receipt.silent_finish is False
    assert to_receipt.hard_veto is False
    assert preempts == []

    # 4. Strict cell / timestamp staleness drop: advancing cell while call is in-flight drops late result!
    started_evt = threading.Event()
    release_evt = threading.Event()

    def _slow_pass_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float):
        started_evt.set()
        release_evt.wait(timeout=1.0)
        return _pass_gateway_transport(url, headers, payload, timeout_s)

    v_stale = build_gateway_async_sys1_verifier(force_enable=True, transport_fn=_slow_pass_transport)
    hook_stale = LiveSimSys1Hook(PureRGBMotionMonitor(), sys1_verifier=v_stale, benchmark="robodojo")
    hook_stale.on_cell_change("cell_old", generation=4, turn_id=4)
    assert hook_stale.launch_async_subgoal_verify(
        host,
        subgoal_desc="place object",
        holding_now=False,
        verify_mode="placement_verify",
        turn_id=4,
        generation=4,
        cell_id="cell_old",
    )
    assert started_evt.wait(timeout=1.0)
    # Active cell moves on BEFORE verifier finishes -> late verdict MUST be dropped!
    hook_stale.on_cell_change("cell_new", generation=4, turn_id=4)
    release_evt.set()
    dropped = hook_stale.poll_async_sys1_receipt(timeout_s=2.0)
    assert dropped is None
    assert hook_stale.telemetry_snapshot()["async_sys1_stale_dropped"] >= 1

    # 5. Text-only request enforces strict 1.4s timeout budget
    text_timeouts: List[float] = []

    def _text_capture(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: float):
        text_timeouts.append(timeout_s)
        return _pass_gateway_transport(url, headers, payload, timeout_s)

    v_txt = build_gateway_async_sys1_verifier(force_enable=True, transport_fn=_text_capture)
    assert v_txt is not None
    verdict_txt = v_txt.verify_subgoal_sync(
        SubgoalVerifyRequest(
            req_id="txt_1",
            turn_id=1,
            step_id="1",
            generation=1,
            frame_id=1,
            mono_ts=time.monotonic(),
            subgoal="text only check",
        )
    )
    assert verdict_txt.status == "pass"
    assert text_timeouts == [pytest.approx(1.4)]

    for v in (v_pass, v_div, v_to, v_stale, v_txt):
        v.close()


# ---------------------------------------------------------------------------
# 6. Zero Upstream Diff Compliance Check
# ---------------------------------------------------------------------------
def test_zero_upstream_diff_hexashell_and_xpolicylab():
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        ["git", "diff", "--name-only", "hexashell/", "xpolicylab/"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "", f"Upstream files modified: {res.stdout.strip()}"
