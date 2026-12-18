"""GPU-Resident SAM 3 FPN Cache Server Wrapper (Zero Upstream Edits).

Drop-in CLI & HTTP compatible wrapper around upstream `services/sam3_server.py` that lives
100% inside `robodive_v2/perception/`:
- Eliminates the per-request 10 MB CPU->GPU trunk copy and FPN neck recomputation in
  `services/sam3_server.py:253-264` by keeping the full encoded GPU feature state
  (`backbone_out` including FPN neck tensors) in a bounded GPU-resident LRU cache
  (`GpuFpnStateCache`, default 6 frames ~60-180 MB VRAM).
- Retains upstream's pinned-CPU `Pictures` LRU (128 frames) as seamless L2 fallback on
  GPU LRU eviction (zero 404 regressions).
- Supports configurable autocast precision (`ROBODIVE_SAM3_AUTOCAST=bf16|fp16|fp32|off`)
  with safe automatic fallback to standard FP32 when CUDA / bf16 / fp16 is unavailable.
- Supports toggles `ROBODIVE_SAM3_GPU_FPN_CACHE=1`, `ROBODIVE_SAM3_GPU_FPN_CACHE_SIZE=6`,
  and `ROBODIVE_SAM3_WARMUP=1`.
- 100% drop-in CLI compatible with `services/sam3_server.py`:
    python3 -m robodive_v2.perception.sam3_fast_server --port 18300 --checkpoint ... --pid-file ...
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, ContextManager, Dict, Mapping, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

MB = 2**20
_ENV_TRUE = frozenset({"1", "true", "yes", "on"})
_VALID_AUTOCAST_MODES = frozenset({"bf16", "fp16", "fp32", "off"})


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in _ENV_TRUE


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return int(default)
    try:
        return int(raw.strip())
    except ValueError:
        return int(default)


def normalize_autocast_mode(mode: Optional[str]) -> str:
    val = str(mode if mode is not None else os.getenv("ROBODIVE_SAM3_AUTOCAST", "bf16")).strip().lower()
    if val in ("bfloat16", "bf16"):
        return "bf16"
    if val in ("float16", "fp16", "half"):
        return "fp16"
    if val in ("float32", "fp32", "off", "none", "false", "0", ""):
        return "fp32"
    return "fp32"


def resolve_autocast_context(
    mode: str,
    *,
    device_type: str = "cuda",
    cuda_available: Optional[bool] = None,
    bf16_supported: Optional[bool] = None,
) -> Tuple[ContextManager[Any], str]:
    """Return `(context_manager, effective_mode)` with safe fallback to standard FP32."""
    req = normalize_autocast_mode(mode)
    if req == "fp32" or torch is None:
        return contextlib.nullcontext(), "fp32"

    dev = str(device_type or "cuda").lower()
    if dev == "cuda":
        has_cuda = bool(torch.cuda.is_available()) if cuda_available is None else bool(cuda_available)
        if not has_cuda:
            return contextlib.nullcontext(), "fp32"
        if req == "bf16":
            can_bf16 = (
                bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
                if bf16_supported is None
                else bool(bf16_supported)
            )
            if not can_bf16:
                return contextlib.nullcontext(), "fp32"
            return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False), "bf16"
        if req == "fp16":
            return torch.autocast("cuda", dtype=torch.float16, cache_enabled=False), "fp16"

    if dev == "cpu":
        if req == "bf16":
            try:
                return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False), "bf16"
            except Exception:
                return contextlib.nullcontext(), "fp32"
        return contextlib.nullcontext(), "fp32"

    return contextlib.nullcontext(), "fp32"


def estimate_state_nbytes(obj: Any) -> int:
    """Recursively estimate tensor/array memory footprint in bytes without copying."""
    seen: set[int] = set()

    def _walk(x: Any) -> int:
        oid = id(x)
        if oid in seen:
            return 0
        seen.add(oid)
        if torch is not None and isinstance(x, torch.Tensor):
            return int(x.numel() * x.element_size())
        if isinstance(x, np.ndarray):
            return int(x.nbytes)
        if isinstance(x, Mapping):
            return sum(_walk(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return sum(_walk(v) for v in x)
        return 0

    return _walk(obj)


def shallow_clone_fpn_state(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow dict copy of `state` and `backbone_out` (zero tensor copies!)."""
    out = dict(state)
    bo = out.get("backbone_out")
    if isinstance(bo, Mapping):
        out["backbone_out"] = dict(bo)
    return out


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute binary mask Intersection-over-Union (IoU) in `[0.0, 1.0]` for numerical parity checks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Mask shape mismatch: {a.shape} vs {b.shape}")
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(a, b).sum())
    return float(inter) / float(union)


@dataclass
class _GpuFpnEntry:
    key: str
    state: Dict[str, Any]
    nbytes: int
    created_mono_ts: float


class GpuFpnStateCache:
    """Thread-safe bounded LRU cache keeping full encoded SAM 3 FPN states resident on GPU."""

    def __init__(
        self,
        *,
        capacity: int = 6,
        enabled: bool = True,
        max_bytes: Optional[int] = None,
    ) -> None:
        self.capacity = max(0, int(capacity))
        self.enabled = bool(enabled) and self.capacity > 0
        self.max_bytes = int(max_bytes) if (max_bytes is not None and int(max_bytes) > 0) else None
        self._lock = threading.Lock()
        self._items: OrderedDict[str, _GpuFpnEntry] = OrderedDict()
        self._bytes_cached: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._puts: int = 0
        self._evictions: int = 0

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.enabled or not key:
            with self._lock:
                self._misses += 1
            return None
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._items.move_to_end(key)
            self._hits += 1
            return shallow_clone_fpn_state(entry.state)

    def put(self, key: str, state: Mapping[str, Any]) -> bool:
        if not self.enabled or not key or not isinstance(state, Mapping):
            return False
        nbytes = estimate_state_nbytes(state)
        cloned = shallow_clone_fpn_state(state)
        with self._lock:
            if self.max_bytes is not None and nbytes > self.max_bytes:
                return False
            prev = self._items.pop(key, None)
            if prev is not None:
                self._bytes_cached -= prev.nbytes
            self._items[key] = _GpuFpnEntry(
                key=key,
                state=cloned,
                nbytes=nbytes,
                created_mono_ts=time.monotonic(),
            )
            self._items.move_to_end(key)
            self._bytes_cached += nbytes
            self._puts += 1
            while len(self._items) > self.capacity or (
                self.max_bytes is not None and self._bytes_cached > self.max_bytes and len(self._items) > 1
            ):
                _ek, evicted = self._items.popitem(last=False)
                self._bytes_cached = max(0, self._bytes_cached - evicted.nbytes)
                self._evictions += 1
            return True

    def invalidate(self, key: str) -> bool:
        with self._lock:
            prev = self._items.pop(key, None)
            if prev is None:
                return False
            self._bytes_cached = max(0, self._bytes_cached - prev.nbytes)
            return True

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            self._bytes_cached = 0
            return n

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._items

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "enabled": self.enabled,
                "items": len(self._items),
                "capacity": self.capacity,
                "bytes_cached": self._bytes_cached,
                "mb_cached": round(self._bytes_cached / MB, 2),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
                "puts": self._puts,
                "evictions": self._evictions,
            }


class FastSam3EngineAdapter:
    """Device-agnostic GPU-FPN caching wrapper around any upstream `sam3_server.Engine` (or mock).

    Eliminates per-query CPU->GPU trunk copy and FPN neck recomputation:
    - On `encode(rgb, image_key=...)`, keeps the complete FPN `state` returned by
      `proc.set_image(...)` resident in `GpuFpnStateCache` keyed by `image_key` (or `id(pic)`).
    - On `_state(pic)`, serves the GPU-resident FPN state directly on LRU hit (`0` CPU->GPU
      copies, `0` FPN neck runs). On LRU miss, delegates to the wrapped engine `_state(pic)`
      (replaying pinned CPU trunk) and re-populates the GPU FPN cache.
    - Supports `bf16` / `fp16` / `fp32` autocast with safe automatic fallback to FP32.
    """

    def __init__(
        self,
        base_engine: Any,
        *,
        enable_gpu_fpn_cache: Optional[bool] = None,
        gpu_fpn_cache_size: Optional[int] = None,
        autocast_mode: Optional[str] = None,
        device_type: str = "cuda",
    ) -> None:
        self._base = base_engine
        self._orig_state_fn = base_engine._state
        fpn_on = _env_bool("ROBODIVE_SAM3_GPU_FPN_CACHE", True) if enable_gpu_fpn_cache is None else bool(enable_gpu_fpn_cache)
        fpn_sz = _env_int("ROBODIVE_SAM3_GPU_FPN_CACHE_SIZE", 6) if gpu_fpn_cache_size is None else int(gpu_fpn_cache_size)
        self.gpu_fpn_cache = GpuFpnStateCache(capacity=fpn_sz, enabled=fpn_on)
        self.requested_autocast_mode = normalize_autocast_mode(autocast_mode)
        self.device_type = str(device_type or "cuda")
        _ctx, eff = resolve_autocast_context(self.requested_autocast_mode, device_type=self.device_type)
        self.autocast_mode = eff
        self._fpn_recomputations: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _autocast(self) -> ContextManager[Any]:
        ctx, _eff = resolve_autocast_context(self.requested_autocast_mode, device_type=self.device_type)
        return ctx

    @staticmethod
    def _pic_key(pic: Any, explicit_key: Optional[str] = None) -> str:
        if explicit_key:
            return str(explicit_key)
        k = getattr(pic, "_gpu_fpn_key", None)
        if k:
            return str(k)
        return f"pic:{id(pic)}"

    def encode(self, rgb: np.ndarray, *, image_key: Optional[str] = None) -> Any:
        """Encode image once, storing pinned-CPU `Picture` AND GPU-resident FPN state."""
        captured_state: Optional[Mapping[str, Any]] = None
        proc = getattr(self._base, "proc", None)
        orig_autocast_fn = getattr(self._base, "_autocast", None)
        if orig_autocast_fn is not None:
            self._base._autocast = self._autocast
        try:
            if self.gpu_fpn_cache.enabled and proc is not None and hasattr(proc, "set_image"):
                orig_set_image = proc.set_image

                def _capturing_set_image(*args: Any, **kwargs: Any) -> Any:
                    nonlocal captured_state
                    st = orig_set_image(*args, **kwargs)
                    if isinstance(st, Mapping):
                        captured_state = st
                    return st

                proc.set_image = _capturing_set_image
                try:
                    pic = self._base.encode(rgb)
                finally:
                    proc.set_image = orig_set_image
            else:
                pic = self._base.encode(rgb)
        finally:
            if orig_autocast_fn is not None:
                self._base._autocast = orig_autocast_fn

        key = self._pic_key(pic, explicit_key=image_key)
        try:
            setattr(pic, "_gpu_fpn_key", key)
        except Exception:
            pass
        if self.gpu_fpn_cache.enabled and captured_state is not None:
            self.gpu_fpn_cache.put(key, captured_state)
        return pic

    def _state(self, pic: Any) -> Dict[str, Any]:
        """Return GPU-resident FPN state on LRU hit; fall back to CPU trunk replay on miss."""
        key = self._pic_key(pic)
        hit = self.gpu_fpn_cache.get(key)
        if hit is not None:
            return hit
        self._fpn_recomputations += 1
        state = self._orig_state_fn(pic)
        if self.gpu_fpn_cache.enabled and isinstance(state, Mapping):
            self.gpu_fpn_cache.put(key, state)
            return shallow_clone_fpn_state(state)
        return state

    def _run_with_cached_state(self, fn_name: str, pic: Any, *args: Any, **kwargs: Any) -> Any:
        orig_state_fn = self._base._state
        orig_autocast_fn = getattr(self._base, "_autocast", None)
        self._base._state = self._state
        if orig_autocast_fn is not None:
            self._base._autocast = self._autocast
        try:
            return getattr(self._base, fn_name)(pic, *args, **kwargs)
        finally:
            self._base._state = orig_state_fn
            if orig_autocast_fn is not None:
                self._base._autocast = orig_autocast_fn

    def by_text(self, pic: Any, text: str, max_masks: int, min_score: float) -> Any:
        return self._run_with_cached_state("by_text", pic, text, max_masks, min_score)

    def by_prompt(
        self,
        pic: Any,
        points: Any,
        labels: Any,
        box: Any,
        multimask: bool,
        max_masks: int,
        min_score: float,
    ) -> Any:
        return self._run_with_cached_state("by_prompt", pic, points, labels, box, multimask, max_masks, min_score)

    def warm_up(self) -> None:
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[:] = np.linspace(40, 200, 640).astype(np.uint8)[None, :, None]
        rgb[180:300, 250:390] = (200, 30, 30)
        pic = self.encode(rgb, image_key="__warmup__")
        self.by_text(pic, "red square", 2, 0.0)
        self.by_prompt(pic, [[320, 240]], [1], None, True, 3, 0.0)
        self.by_prompt(pic, [[320, 240], [100, 100]], [1, 0], [240, 170, 400, 310], False, 3, 0.0)
        if hasattr(self._base, "_text") and hasattr(self._base._text, "clear"):
            self._base._text.clear()
        self.gpu_fpn_cache.invalidate("__warmup__")

    def fast_stats(self) -> Dict[str, Any]:
        return {
            "gpu_fpn_cache": self.gpu_fpn_cache.stats(),
            "fpn_recomputations": self._fpn_recomputations,
            "requested_autocast": self.requested_autocast_mode,
            "effective_autocast": self.autocast_mode,
        }


# ---------------------------------------------------------------------------
# Upstream `services/sam3_server.py` Dynamic Loader (Zero Upstream Edits!)
# ---------------------------------------------------------------------------
def load_upstream_sam3_server_module() -> Any:
    """Dynamically load upstream `services/sam3_server.py` without modifying it."""
    mod_name = "_robodive_upstream_sam3_server"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    repo_root = Path(__file__).resolve().parents[2]
    server_path = repo_root / "services" / "sam3_server.py"
    if not server_path.is_file():
        raise FileNotFoundError(f"Upstream SAM3 server not found at {server_path}")
    spec = importlib.util.spec_from_file_location(mod_name, str(server_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module spec from {server_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_fast_sam3_service(
    upstream_mod: Any,
    *,
    engine: FastSam3EngineAdapter,
    cache_images: int,
    slack_mb: float,
    checkpoint: str,
) -> Any:
    """Subclass upstream `sam3_server.Service` to pass `image_id` into `encode` and report GPU FPN cache health."""

    class FastSam3Service(upstream_mod.Service):  # type: ignore[misc]
        def post_image(self, body: dict) -> tuple[dict, str]:
            t0 = time.perf_counter()
            rgb = upstream_mod.decode_picture(body)
            key = upstream_mod.image_id(rgb)
            h, w = rgb.shape[:2]
            cached = self.pictures.get(key) is not None
            if not cached:
                def work() -> None:
                    if self.pictures.get(key) is None:
                        self.pictures.put(key, self.engine.encode(rgb, image_key=key))
                        self.count("image_encoded")

                self._gpu(work)
            ms = (time.perf_counter() - t0) * 1000
            return (
                {"image_id": key, "cached": cached, "h": h, "w": w, "ms": round(ms, 1)},
                f"{key[:10]} {w}x{h} {'cached' if cached else 'encoded'}",
            )

        def get_health(self, body: dict) -> tuple[dict, str]:
            out, note = super().get_health(body)
            out["fast_wrapper"] = True
            if hasattr(self.engine, "fast_stats"):
                out.update(self.engine.fast_stats())
            return out, note

    return FastSam3Service(engine, cache_images, slack_mb, checkpoint)


def build_arg_parser(default_port: int = 18300, default_checkpoint: str = "") -> argparse.ArgumentParser:
    """Drop-in CLI parser 100% compatible with `services/sam3_server.py`."""
    ap = argparse.ArgumentParser(
        description="RoboDive v2 GPU-Resident SAM3 FPN Cache Service (drop-in compatible with services/sam3_server.py)."
    )
    ap.add_argument("--port", type=int, default=default_port)
    ap.add_argument("--checkpoint", default=os.environ.get("SAM3_CHECKPOINT_PATH") or default_checkpoint)
    ap.add_argument("--cache-images", type=int, default=128)
    ap.add_argument("--text-cache", type=int, default=256)
    ap.add_argument("--slack-mb", type=float, default=1024.0)
    ap.add_argument("--fp32-weights", action="store_true")
    ap.add_argument("--pid-file", default=None)
    ap.add_argument(
        "--gpu-fpn-cache",
        dest="gpu_fpn_cache",
        action="store_true",
        default=_env_bool("ROBODIVE_SAM3_GPU_FPN_CACHE", True),
        help="Keep full FPN neck state resident on GPU LRU (env: ROBODIVE_SAM3_GPU_FPN_CACHE).",
    )
    ap.add_argument("--no-gpu-fpn-cache", dest="gpu_fpn_cache", action="store_false")
    ap.add_argument(
        "--gpu-fpn-cache-size",
        type=int,
        default=_env_int("ROBODIVE_SAM3_GPU_FPN_CACHE_SIZE", 6),
        help="Number of frames kept in GPU-resident FPN LRU (env: ROBODIVE_SAM3_GPU_FPN_CACHE_SIZE).",
    )
    ap.add_argument(
        "--autocast",
        default=os.getenv("ROBODIVE_SAM3_AUTOCAST", "bf16"),
        help="Autocast precision: bf16 | fp16 | fp32 | off (env: ROBODIVE_SAM3_AUTOCAST).",
    )
    ap.add_argument(
        "--no-warmup",
        dest="warmup",
        action="store_false",
        default=_env_bool("ROBODIVE_SAM3_WARMUP", True),
        help="Skip startup CUDA kernel warm-up (env: ROBODIVE_SAM3_WARMUP=0).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    upstream = load_upstream_sam3_server_module()
    ap = build_arg_parser(
        default_port=int(upstream.DEFAULT_PORT),
        default_checkpoint=str(upstream.DEFAULT_CHECKPOINT),
    )
    args = ap.parse_args(argv)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.pid_file:
        Path(args.pid_file).write_text(f"{os.getpid()}\n")
    checkpoint = str(Path(args.checkpoint).expanduser())
    if not Path(checkpoint).is_file():
        upstream.log(f"checkpoint not found: {checkpoint}")
        return 2

    if torch is not None:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    upstream.log(
        f"starting sam3_fast_server: pid {os.getpid()}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, "
        f"port {args.port}, gpu_fpn_cache={args.gpu_fpn_cache} (cap={args.gpu_fpn_cache_size}), "
        f"autocast={args.autocast}, checkpoint {checkpoint}"
    )
    t0 = time.time()
    base_engine = upstream.Engine(checkpoint, fp32_weights=args.fp32_weights, text_cache=args.text_cache)
    engine = FastSam3EngineAdapter(
        base_engine,
        enable_gpu_fpn_cache=args.gpu_fpn_cache,
        gpu_fpn_cache_size=args.gpu_fpn_cache_size,
        autocast_mode="fp32" if args.fp32_weights else args.autocast,
    )
    loaded = base_engine.memory()["torch_alloc_mb"]
    rss = upstream.host_rss_mb()
    upstream.release_host_memory()
    upstream.log(f"CPU memory {rss} MB after load, {upstream.host_rss_mb()} MB after release")

    service = build_fast_sam3_service(
        upstream,
        engine=engine,
        cache_images=args.cache_images,
        slack_mb=args.slack_mb,
        checkpoint=checkpoint,
    )
    if args.warmup:
        service.gpu.submit(engine.warm_up).result()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    upstream.log(
        f"sam3_fast_server ready in {time.time() - t0:.0f}s on {base_engine.gpu_name}: "
        f"autocast={engine.autocast_mode}, gpu_fpn_cache={engine.gpu_fpn_cache.stats()}, "
        f"loaded={loaded} MB, mem={base_engine.memory()}"
    )

    try:
        server = upstream.Server(("127.0.0.1", args.port), upstream.Handler)
    except OSError as exc:
        upstream.log(f"cannot listen on 127.0.0.1:{args.port}: {exc}")
        return 3
    server.service = service  # type: ignore[attr-defined]

    def stop(signum: int, frame: Any) -> None:  # noqa: ARG001
        upstream.log(f"signal {signum}: shutting down sam3_fast_server")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    upstream.log(f"listening on http://127.0.0.1:{args.port}; process GPU memory {service.process_mb()} MB")
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        service.gpu.shutdown(wait=True, cancel_futures=True)
        if args.pid_file:
            try:
                if Path(args.pid_file).read_text().strip() == str(os.getpid()):
                    Path(args.pid_file).unlink()
            except OSError:
                pass
        upstream.log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
