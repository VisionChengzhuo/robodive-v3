"""Pure-RGB multi-view trajectory projection overlay + read-only `dry_run=True` IK pre-screen for `robodive_v3`.

Strict invariants:
- 100% pure RGB + calibrated `Camera.pixel` (`session.dispatch("to_pixel", (xyz, cam), {})`).
- ZERO depth, ZERO simulator object ground truth, ZERO upstream `hexashell/` modifications.
- IK checker uses strictly read-only `dry_run=True` (`armserver.py:214-230`, `robocoliseum/motion.py:1669-1871`).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from PIL import Image as _PILImage
    from PIL import ImageDraw as _PILImageDraw
except Exception:  # pragma: no cover
    _PILImage = None  # type: ignore[assignment]
    _PILImageDraw = None  # type: ignore[assignment]

_CANDIDATE_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (40, 220, 90),    # C0: green
    (255, 165, 30),   # C1: orange
    (220, 60, 220),   # C2: magenta
    (250, 230, 50),   # C3: yellow
)


def _is_session_over(session: Any) -> bool:
    """Safely check `session.over` whether it is a boolean property/attribute or a callable method."""
    raw = getattr(session, "over", False)
    if callable(raw):
        try:
            return bool(raw())
        except Exception:
            return False
    return bool(raw)


def _to_pil_rgb(frame: Any) -> Optional[Any]:
    if frame is None or _PILImage is None:
        return None
    if isinstance(frame, _PILImage.Image):
        return frame.convert("RGB")
    if isinstance(frame, np.ndarray):
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return None
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if float(np.max(arr)) <= 1.0 else arr, 0, 255).astype(np.uint8)
        return _PILImage.fromarray(arr[:, :, :3], mode="RGB")
    return None


def _is_dual_arm_session(session: Any) -> bool:
    cams_attr = getattr(session, "cameras", None)
    cam_names: List[str] = []
    if isinstance(cams_attr, Mapping):
        cam_names = [str(k) for k in cams_attr.keys()]
    elif isinstance(cams_attr, (list, tuple, set)):
        cam_names = [str(k) for k in cams_attr]
    if any(c in cam_names for c in ("head", "right_wrist", "left_wrist")):
        return True
    cls_name = type(session).__name__.lower()
    return ("robodojo" in cls_name) or ("coliseum" in cls_name) or bool(getattr(session, "two_hands", False))


def _extract_candidate_xyz(cand: Any) -> List[Tuple[float, float, float]]:
    pts: List[Tuple[float, float, float]] = []
    if not isinstance(cand, Mapping):
        return pts
    raw = cand.get("targets_xyz") or cand.get("waypoints") or cand.get("targets")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if isinstance(item, (list, tuple, np.ndarray)) and len(item) >= 3:
                try:
                    x, y, z = float(item[0]), float(item[1]), float(item[2])
                    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                        pts.append((x, y, z))
                except (TypeError, ValueError):
                    continue
    return pts


def _draw_arrow(draw: Any, p0: Tuple[float, float], p1: Tuple[float, float], color: Tuple[int, int, int]) -> None:
    x0, y0 = p0
    x1, y1 = p1
    draw.line([(x0, y0), (x1, y1)], fill=color, width=3)
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length >= 6.0:
        ux, uy = dx / length, dy / length
        ah = min(10.0, length * 0.35)
        aw = ah * 0.55
        bx, by = x1 - ux * ah, y1 - uy * ah
        left = (bx - uy * aw, by + ux * aw)
        right = (bx + uy * aw, by - ux * aw)
        draw.polygon([(x1, y1), left, right], fill=color)


def render_trajectory_overlay(
    base_rgb: Any,
    project_fn: Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]],
    *,
    candidates: Sequence[Mapping[str, Any]],
    start_xyz: Optional[Sequence[float]] = None,
    start_xyz_by_arm: Optional[Mapping[str, Sequence[float]]] = None,
    max_candidates: int = 4,
) -> Optional[Any]:
    """Project `start_xyz -> candidate targets` onto a pure-RGB copy (per-arm TCP on dual-arm); returns `None` if no point projects."""
    pil = _to_pil_rgb(base_rgb)
    if pil is None or _PILImageDraw is None or not candidates:
        return None
    img = pil.copy()
    w, h = img.size
    draw = _PILImageDraw.Draw(img)

    def _in_bounds(uv: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if uv is None:
            return None
        u, v = float(uv[0]), float(uv[1])
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        if -0.1 * w <= u <= 1.1 * w and -0.1 * h <= v <= 1.1 * h:
            return (max(0.0, min(float(w - 1), u)), max(0.0, min(float(h - 1), v)))
        return None

    def _proj_start(xyz: Optional[Sequence[float]]) -> Optional[Tuple[float, float]]:
        if xyz is None or len(xyz) < 3:
            return None
        try:
            return _in_bounds(project_fn((float(xyz[0]), float(xyz[1]), float(xyz[2]))))
        except Exception:
            return None

    default_start_uv = _proj_start(start_xyz)
    arm_start_uvs: Dict[str, Tuple[float, float]] = {}
    if isinstance(start_xyz_by_arm, Mapping):
        for arm_k, arm_xyz in start_xyz_by_arm.items():
            auv = _proj_start(arm_xyz)
            if auv is not None:
                arm_start_uvs[str(arm_k).strip().lower()] = auv

    drawn_any = False
    used_start_uvs: List[Tuple[float, float]] = []
    for idx, cand in enumerate(list(candidates)[: max(1, int(max_candidates))]):
        pts = _extract_candidate_xyz(cand)
        if not pts:
            continue
        color = _CANDIDATE_COLORS[idx % len(_CANDIDATE_COLORS)]
        proj_uvs: List[Tuple[float, float]] = []
        for xyz in pts:
            uv = _in_bounds(project_fn(xyz))
            if uv is not None:
                proj_uvs.append(uv)
        if not proj_uvs:
            continue
        drawn_any = True
        c_arm = str(cand.get("arm") or "").strip().lower() if isinstance(cand, Mapping) else ""
        if isinstance(start_xyz_by_arm, Mapping) and c_arm in ("left", "right"):
            # Dual-arm: never draw an arrow from the OTHER arm's TCP if this arm's TCP wasn't projected
            cand_start_uv = arm_start_uvs.get(c_arm)
        else:
            cand_start_uv = arm_start_uvs.get(c_arm, default_start_uv)
        if cand_start_uv is not None and cand_start_uv not in used_start_uvs:
            used_start_uvs.append(cand_start_uv)
        chain = ([cand_start_uv] + proj_uvs) if cand_start_uv is not None else proj_uvs
        for p0, p1 in zip(chain, chain[1:]):
            _draw_arrow(draw, p0, p1, color)
        end_u, end_v = proj_uvs[-1]
        r = 5
        draw.ellipse([(end_u - r, end_v - r), (end_u + r, end_v + r)], fill=color, outline=(0, 0, 0), width=1)
        draw.text((min(w - 22, end_u + 6), max(2, end_v - 10)), f"C{idx}", fill=color)

    if not drawn_any:
        return None
    if not used_start_uvs and default_start_uv is not None:
        used_start_uvs.append(default_start_uv)
    for su, sv in used_start_uvs:
        draw.ellipse([(su - 4, sv - 4), (su + 4, sv + 4)], fill=(0, 220, 255), outline=(0, 0, 0), width=1)
    return img


def build_session_rgb_overlay_renderer(
    session: Any,
) -> Callable[[Sequence[Mapping[str, Any]]], Optional[Dict[str, Any]]]:
    """Build a pure-RGB multi-view `TCP -> target` overlay renderer for `AgenticRtcGateway.render_overlay_fn`."""

    def _safe_image(cam: str) -> Any:
        if _is_session_over(session):
            return None
        disp = getattr(session, "dispatch", None)
        if callable(disp):
            try:
                img = disp("image", (cam,), {})
                if img is not None:
                    return img
            except Exception:
                pass
        fn = getattr(session, "image", None)
        if callable(fn):
            try:
                return fn(cam)
            except Exception:
                return None
        return None

    def _safe_tcp_xyz(arm: Optional[str] = None) -> Optional[Tuple[float, float, float]]:
        if _is_session_over(session):
            return None
        disp = getattr(session, "dispatch", None)
        if not callable(disp):
            return None
        try:
            st = disp("state", (), {})
        except Exception:
            return None
        if st is None:
            return None
        at = None
        arms = getattr(st, "arms", None) if not isinstance(st, Mapping) else st.get("arms")
        if isinstance(arms, Mapping) and arms:
            arm_key = str(arm or "").strip().lower()
            arm_st = (arms.get(arm_key) if arm_key in arms else None) or arms.get("right") or next(iter(arms.values()), None)
            if arm_st is not None:
                at = getattr(arm_st, "at", None) if not isinstance(arm_st, Mapping) else arm_st.get("at")
        if at is None:
            at = getattr(st, "at", None) if not isinstance(st, Mapping) else st.get("at")
        if isinstance(at, (list, tuple)) and len(at) >= 3:
            try:
                return (float(at[0]), float(at[1]), float(at[2]))
            except (TypeError, ValueError):
                return None
        return None

    def _make_projector(cam: str) -> Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]]:
        disp = getattr(session, "dispatch", None)
        to_pixel_fn = getattr(session, "to_pixel", None)

        def _parse_px(res: Any) -> Optional[Tuple[float, float]]:
            if isinstance(res, Mapping):
                u = res.get("u", res.get("x"))
                v = res.get("v", res.get("y"))
                if u is not None and v is not None:
                    return (float(u), float(v))
            elif isinstance(res, (list, tuple)) and len(res) >= 2:
                return (float(res[0]), float(res[1]))
            return None

        def _project(xyz: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
            pt = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            if callable(disp) and not _is_session_over(session):
                try:
                    px = _parse_px(disp("to_pixel", (pt, cam), {}))
                    if px is not None:
                        return px
                except Exception:
                    pass
            if callable(to_pixel_fn):
                try:
                    return _parse_px(to_pixel_fn(cam, [pt[0], pt[1], pt[2]]))
                except Exception:
                    return None
            return None

        return _project

    def _render(candidates: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
        if not candidates:
            return None
        dual = _is_dual_arm_session(session)
        view_specs: List[Tuple[str, str]] = (
            [("primary", "head"), ("wrist", "right_wrist"), ("left_wrist", "left_wrist")]
            if dual
            else [("primary", "agentview"), ("wrist", "wrist")]
        )
        cand_arm = next((str(c.get('arm')).strip().lower() for c in candidates if isinstance(c, Mapping) and c.get('arm')), None)
        start_xyz = _safe_tcp_xyz(arm=cand_arm)
        start_xyz_by_arm: Optional[Dict[str, Tuple[float, float, float]]] = None
        if dual:
            needed_arms = {
                str(c.get("arm")).strip().lower()
                for c in candidates
                if isinstance(c, Mapping) and str(c.get("arm") or "").strip().lower() in ("left", "right")
            }
            arm_map: Dict[str, Tuple[float, float, float]] = {}
            for ak in sorted(needed_arms):
                txyz = _safe_tcp_xyz(arm=ak)
                if txyz is not None:
                    arm_map[ak] = txyz
            if arm_map:
                start_xyz_by_arm = arm_map
        overlays: Dict[str, Any] = {}
        projected_primary = False
        projected_wrist = False
        for key, cam in view_specs:
            rgb = _safe_image(cam)
            if rgb is None:
                continue
            ov = render_trajectory_overlay(
                rgb,
                _make_projector(cam),
                candidates=candidates,
                start_xyz=start_xyz,
                start_xyz_by_arm=start_xyz_by_arm,
                max_candidates=min(4, len(candidates)),
            )
            if ov is not None:
                overlays[key] = ov
                if key == "primary":
                    projected_primary = True
                else:
                    projected_wrist = True
            else:
                pil_live = _to_pil_rgb(rgb)
                overlays[key] = pil_live if pil_live is not None else rgb
        if not overlays:
            return None
        raw_only = (not projected_primary) and (not projected_wrist)
        if projected_primary:
            _render.projected_primary_count += 1
        if projected_wrist:
            _render.projected_wrist_count += 1
        if raw_only:
            _render.raw_only_count += 1
            _render.fallback_raw_rgb_count += 1
        overlays["_overlay_meta"] = {
            "projected_primary": projected_primary,
            "projected_wrist": projected_wrist,
            "raw_only": raw_only,
        }
        return overlays

    _render.projected_primary_count = 0
    _render.projected_wrist_count = 0
    _render.raw_only_count = 0
    _render.fallback_raw_rgb_count = 0
    return _render


def build_session_ik_checker(
    session: Any,
) -> Optional[Callable[..., Optional[Dict[str, Any]]]]:
    """Build a strictly read-only pure-kinematics IK checker via `dispatch("goto", ..., {"dry_run": True})`."""
    disp = getattr(session, "dispatch", None)
    if not callable(disp):
        return None
    is_dual = _is_dual_arm_session(session)

    def _check_ik(
        target_xyz: Sequence[float],
        angles: Optional[Sequence[float]] = None,
        arm: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if _is_session_over(session):
            return None
        if not isinstance(target_xyz, (list, tuple)) or len(target_xyz) < 3:
            return None
        pt = [float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])]
        kw: Dict[str, Any] = {"dry_run": True}
        if isinstance(angles, (list, tuple)) and len(angles) >= 3:
            if angles[0] is not None:
                kw["pitch"] = float(angles[0])
            if angles[1] is not None:
                kw["yaw"] = float(angles[1])
            if angles[2] is not None:
                kw["roll"] = float(angles[2])
        if is_dual:
            eff_arm = str(arm or "").strip().lower()
            if eff_arm not in ("left", "right"):
                # Never silently default unknown dual-arm candidates to "right" (prevents false left-arm rejections)
                return None
            args: Tuple[Any, ...] = (eff_arm, pt)
        else:
            args = (pt,)
        try:
            move = disp("goto", args, kw)
        except Exception:
            return None
        if move is None:
            return None
        ok: Optional[bool] = None
        reach: Any = None
        if isinstance(move, Mapping):
            reach = move.get("reach")
            if isinstance(reach, Mapping) and isinstance(reach.get("ok"), bool):
                ok = reach["ok"]
            elif isinstance(move.get("reached"), bool):
                ok = move["reached"]
            elif isinstance(move.get("ok"), bool):
                ok = move["ok"]
        else:
            reach = getattr(move, "reach", None)
            if isinstance(reach, Mapping) and isinstance(reach.get("ok"), bool):
                ok = reach["ok"]
            elif hasattr(move, "reached") and isinstance(getattr(move, "reached"), bool):
                ok = getattr(move, "reached")
        if ok is None:
            return None
        err_mm: Optional[float] = None
        src_map = reach if isinstance(reach, Mapping) else (move if isinstance(move, Mapping) else None)
        if isinstance(src_map, Mapping):
            for k in ("err_mm", "pos_err_mm", "error_mm"):
                if src_map.get(k) is not None:
                    try:
                        err_mm = float(src_map[k])
                    except (TypeError, ValueError):
                        pass
                    break
        reason = ""
        if isinstance(reach, Mapping) and reach.get("why"):
            reason = str(reach["why"])[:120]
        elif isinstance(move, Mapping) and move.get("why"):
            reason = str(move["why"])[:120]
        elif not ok:
            notes = move.get("notes") if isinstance(move, Mapping) else getattr(move, "notes", "")
            reason = str(notes or str(move))[:120]
        return {"ok": ok, "err_mm": err_mm, "reason": reason}

    return _check_ik



_ACTIVE_COLOR: Tuple[int, int, int] = (0, 220, 255)  # A: cyan (exact Decision2 in-motion legend)


def render_in_motion_overlay(
    base_rgb: Any,
    project_fn: Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]],
    *,
    active_target_xyz: Sequence[float],
    candidates: Sequence[Mapping[str, Any]],
    start_xyz: Optional[Sequence[float]] = None,
    max_candidates: int = 3,
) -> Optional[Any]:
    """Project active remaining trajectory `A` (cyan) + up to 3 fresh candidates `C0..C2` (green/orange/magenta)."""
    pil = _to_pil_rgb(base_rgb)
    if pil is None or _PILImageDraw is None:
        return None
    img = pil.copy()
    w, h = img.size
    draw = _PILImageDraw.Draw(img)

    def _in_bounds(uv: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if uv is None:
            return None
        u, v = float(uv[0]), float(uv[1])
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        if -0.1 * w <= u <= 1.1 * w and -0.1 * h <= v <= 1.1 * h:
            return (max(0.0, min(float(w - 1), u)), max(0.0, min(float(h - 1), v)))
        return None

    start_uv: Optional[Tuple[float, float]] = None
    if start_xyz is not None and len(start_xyz) >= 3:
        try:
            start_uv = _in_bounds(project_fn((float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2]))))
        except Exception:
            start_uv = None

    drawn_any = False
    # 1. Draw Active trajectory A (cyan)
    if isinstance(active_target_xyz, (list, tuple, np.ndarray)) and len(active_target_xyz) >= 3:
        try:
            act_uv = _in_bounds(
                project_fn((float(active_target_xyz[0]), float(active_target_xyz[1]), float(active_target_xyz[2])))
            )
        except Exception:
            act_uv = None
        if act_uv is not None:
            drawn_any = True
            if start_uv is not None:
                _draw_arrow(draw, start_uv, act_uv, _ACTIVE_COLOR)
            au, av = act_uv
            r = 6
            draw.ellipse([(au - r, av - r), (au + r, av + r)], fill=_ACTIVE_COLOR, outline=(0, 0, 0), width=1)
            draw.text((min(w - 16, au + 6), max(2, av - 10)), "A", fill=_ACTIVE_COLOR)

    # 2. Draw Fresh Candidates C0=green, C1=orange, C2=magenta
    for idx, cand in enumerate(list(candidates)[: max(1, min(3, int(max_candidates)))]):
        pts = _extract_candidate_xyz(cand)
        if not pts:
            continue
        color = _CANDIDATE_COLORS[idx % len(_CANDIDATE_COLORS)]
        proj_uvs: List[Tuple[float, float]] = []
        for xyz in pts:
            uv = _in_bounds(project_fn(xyz))
            if uv is not None:
                proj_uvs.append(uv)
        if not proj_uvs:
            continue
        drawn_any = True
        chain = ([start_uv] + proj_uvs) if start_uv is not None else proj_uvs
        for p0, p1 in zip(chain, chain[1:]):
            _draw_arrow(draw, p0, p1, color)
        end_u, end_v = proj_uvs[-1]
        r = 5
        draw.ellipse([(end_u - r, end_v - r), (end_u + r, end_v + r)], fill=color, outline=(0, 0, 0), width=1)
        draw.text((min(w - 22, end_u + 6), max(2, end_v - 10)), f"C{idx}", fill=color)

    if not drawn_any:
        return None
    if start_uv is not None:
        su, sv = start_uv
        draw.ellipse([(su - 4, sv - 4), (su + 4, sv + 4)], fill=(255, 255, 255), outline=(0, 0, 0), width=1)
    return img


def build_session_in_motion_overlay_renderer(
    session: Any,
) -> Callable[..., Optional[Dict[str, Any]]]:
    """Build a main-thread pure-RGB in-motion overlay renderer (`A=cyan` + `C0..C2=green/orange/magenta`)."""

    def _safe_image(cam: str) -> Any:
        if _is_session_over(session):
            return None
        disp = getattr(session, "dispatch", None)
        if callable(disp):
            try:
                img = disp("image", (cam,), {})
                if img is not None:
                    return img
            except Exception:
                pass
        fn = getattr(session, "image", None)
        if callable(fn):
            try:
                return fn(cam)
            except Exception:
                return None
        return None

    def _safe_tcp_xyz(arm: Optional[str] = None) -> Optional[Tuple[float, float, float]]:
        if _is_session_over(session):
            return None
        disp = getattr(session, "dispatch", None)
        if not callable(disp):
            return None
        try:
            st = disp("state", (), {})
        except Exception:
            return None
        if st is None:
            return None
        at = None
        arms = getattr(st, "arms", None) if not isinstance(st, Mapping) else st.get("arms")
        if isinstance(arms, Mapping) and arms:
            arm_key = str(arm or "").strip().lower()
            arm_st = (arms.get(arm_key) if arm_key in arms else None) or arms.get("right") or next(iter(arms.values()), None)
            if arm_st is not None:
                at = getattr(arm_st, "at", None) if not isinstance(arm_st, Mapping) else arm_st.get("at")
        if at is None:
            at = getattr(st, "at", None) if not isinstance(st, Mapping) else st.get("at")
        if isinstance(at, (list, tuple)) and len(at) >= 3:
            try:
                return (float(at[0]), float(at[1]), float(at[2]))
            except (TypeError, ValueError):
                return None
        return None

    def _make_projector(cam: str) -> Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]]:
        disp = getattr(session, "dispatch", None)
        to_pixel_fn = getattr(session, "to_pixel", None)

        def _parse_px(res: Any) -> Optional[Tuple[float, float]]:
            if isinstance(res, Mapping):
                u = res.get("u", res.get("x"))
                v = res.get("v", res.get("y"))
                if u is not None and v is not None:
                    return (float(u), float(v))
            elif isinstance(res, (list, tuple)) and len(res) >= 2:
                return (float(res[0]), float(res[1]))
            return None

        def _project(xyz: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
            pt = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            if callable(disp) and not _is_session_over(session):
                try:
                    px = _parse_px(disp("to_pixel", (pt, cam), {}))
                    if px is not None:
                        return px
                except Exception:
                    pass
            if callable(to_pixel_fn):
                try:
                    return _parse_px(to_pixel_fn(cam, [pt[0], pt[1], pt[2]]))
                except Exception:
                    return None
            return None

        return _project

    def _render(
        active_target_xyz: Sequence[float],
        candidates: Sequence[Mapping[str, Any]],
        arm: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        dual = _is_dual_arm_session(session)
        view_specs: List[Tuple[str, str]] = (
            [("primary", "head"), ("wrist", "right_wrist"), ("left_wrist", "left_wrist")]
            if dual
            else [("primary", "agentview"), ("wrist", "wrist")]
        )
        start_xyz = _safe_tcp_xyz(arm=arm)
        overlays: Dict[str, Any] = {}
        projected_primary = False
        projected_wrist = False
        for key, cam in view_specs:
            rgb = _safe_image(cam)
            if rgb is None:
                continue
            ov = render_in_motion_overlay(
                rgb,
                _make_projector(cam),
                active_target_xyz=active_target_xyz,
                candidates=candidates,
                start_xyz=start_xyz,
                max_candidates=min(3, max(1, len(candidates))),
            )
            if ov is not None:
                overlays[key] = ov
                if key == "primary":
                    projected_primary = True
                else:
                    projected_wrist = True
            else:
                pil_live = _to_pil_rgb(rgb)
                overlays[key] = pil_live if pil_live is not None else rgb
        if not overlays:
            return None
        overlays["_overlay_meta"] = {
            "projected_primary": projected_primary,
            "projected_wrist": projected_wrist,
            "raw_only": (not projected_primary) and (not projected_wrist),
        }
        return overlays

    return _render



def _wrap_camera_pixel(cam_obj: Any) -> Optional[Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]]]:
    pixel_fn = getattr(cam_obj, "pixel", None)
    if not callable(pixel_fn):
        return None

    def _proj(xyz: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
        try:
            res = pixel_fn(np.asarray((float(xyz[0]), float(xyz[1]), float(xyz[2])), dtype=float))
        except Exception:
            return None
        if isinstance(res, Mapping):
            u = res.get("u", res.get("x"))
            v = res.get("v", res.get("y"))
            if u is not None and v is not None:
                return (float(u), float(v))
            return None
        if isinstance(res, (list, tuple, np.ndarray)) and len(res) >= 2:
            try:
                u, v = float(res[0]), float(res[1])
                if math.isfinite(u) and math.isfinite(v):
                    return (u, v)
            except (TypeError, ValueError):
                return None
        return None

    return _proj


def capture_session_camera_projectors(
    session: Any,
) -> Dict[str, Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]]]:
    """Main-thread snapshot of pure-math pinhole camera projectors (`Camera.pixel`, ZERO sim IPC after capture).

    Safe to pass to background in-flight visual discrimination threads on both LIBERO-Pro 2.0 and RoboDojo.
    """
    out: Dict[str, Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]]] = {}
    if session is None or _is_session_over(session):
        return out
    host = getattr(session, "host", None)
    if host is None:
        return out

    dual = _is_dual_arm_session(session)
    cam_map: Sequence[Tuple[str, str]] = (
        (("primary", "head"), ("wrist", "right_wrist"), ("left_wrist", "left_wrist"))
        if dual
        else (("primary", "agentview"), ("wrist", "wrist"))
    )

    # Path 1: RoboDojo RobotHost.cameras_now() (pure math from host.snap)
    cams_now_fn = getattr(host, "cameras_now", None)
    if callable(cams_now_fn):
        try:
            cams = cams_now_fn()
            if isinstance(cams, Mapping):
                for key, cam_name in cam_map:
                    cobj = cams.get(cam_name)
                    if cobj is not None:
                        fn = _wrap_camera_pixel(cobj)
                        if fn is not None:
                            out[key] = fn
                if out:
                    return out
        except Exception:
            pass

    # Path 2: LIBERO ArmHost._views / views() (pure Camera objects attached to DepthView)
    views_map: Optional[Mapping[str, Any]] = None
    cached = getattr(host, "_views", None)
    if isinstance(cached, tuple) and len(cached) >= 2 and isinstance(cached[1], Mapping):
        views_map = cached[1]
    elif callable(getattr(host, "views", None)):
        try:
            v = host.views()
            if isinstance(v, Mapping):
                views_map = v
        except Exception:
            views_map = None
    if isinstance(views_map, Mapping):
        for key, cam_name in cam_map:
            vw = views_map.get(cam_name)
            cobj = getattr(vw, "camera", None) if vw is not None else None
            if cobj is not None:
                fn = _wrap_camera_pixel(cobj)
                if fn is not None:
                    out[key] = fn
    return out


def render_in_motion_overlay_from_slot(
    slot: Any,
    active_target_xyz: Sequence[float],
    candidates: Sequence[Mapping[str, Any]],
    *,
    projectors: Optional[Mapping[str, Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]]]] = None,
    max_candidates: int = 3,
) -> Optional[Dict[str, Any]]:
    """Thread-safe in-memory pure-RGB in-motion overlay from `LatestObsSlot` (ZERO simulator calls!)."""
    if slot is None:
        return None
    proj_map = projectors if projectors is not None else (getattr(slot, "projectors", None) or {})
    start_xyz = getattr(slot, "tcp_xyz", None)
    view_frames = (
        ("primary", getattr(slot, "primary_rgb", None)),
        ("wrist", getattr(slot, "wrist_rgb", None)),
        ("left_wrist", getattr(slot, "left_wrist_rgb", None)),
    )
    overlays: Dict[str, Any] = {}
    projected_primary = False
    projected_wrist = False
    for key, rgb in view_frames:
        if rgb is None:
            continue
        proj_fn = proj_map.get(key) if isinstance(proj_map, Mapping) else None
        ov = None
        if callable(proj_fn):
            try:
                ov = render_in_motion_overlay(
                    rgb,
                    proj_fn,
                    active_target_xyz=active_target_xyz,
                    candidates=candidates,
                    start_xyz=start_xyz,
                    max_candidates=min(3, max(1, len(candidates) if candidates else 1)),
                )
            except Exception:
                ov = None
        if ov is not None:
            overlays[key] = ov
            if key == "primary":
                projected_primary = True
            else:
                projected_wrist = True
        else:
            pil_live = _to_pil_rgb(rgb)
            overlays[key] = pil_live if pil_live is not None else rgb
    if not overlays:
        return None
    overlays["_overlay_meta"] = {
        "projected_primary": projected_primary,
        "projected_wrist": projected_wrist,
        "raw_only": (not projected_primary) and (not projected_wrist),
    }
    return overlays


_CONTINGENCY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "A": (40, 220, 90),    # green
    "B": (255, 165, 30),   # orange
    "C": (220, 60, 220),   # magenta
    "D": (250, 230, 50),   # yellow
    "E": (40, 220, 255),   # cyan
    "F": (255, 85, 85),    # red
    "G": (160, 255, 60),   # lime
    "H": (160, 110, 255),  # violet
}


def render_contingency_overlay(
    base_rgb: Any,
    project_fn: Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]],
    *,
    options: Sequence[Mapping[str, Any]],
    start_xyz: Optional[Sequence[float]] = None,
    start_xyz_by_arm: Optional[Mapping[str, Sequence[float]]] = None,
    max_options: int = 8,
) -> Optional[Any]:
    """Project `start_xyz -> option targets` labeled `A..H` onto a pure-RGB copy.

    Returns `None` if no option has projectable 3D waypoints (caller may still fall back to raw live RGB).
    """
    pil = _to_pil_rgb(base_rgb)
    if pil is None or _PILImageDraw is None or not options:
        return None
    img = pil.copy()
    w, h = img.size
    draw = _PILImageDraw.Draw(img)

    def _in_bounds(uv: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if uv is None:
            return None
        u, v = float(uv[0]), float(uv[1])
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        if -0.1 * w <= u <= 1.1 * w and -0.1 * h <= v <= 1.1 * h:
            return (max(0.0, min(float(w - 1), u)), max(0.0, min(float(h - 1), v)))
        return None

    def _proj_start(xyz: Optional[Sequence[float]]) -> Optional[Tuple[float, float]]:
        if xyz is None or len(xyz) < 3:
            return None
        try:
            return _in_bounds(project_fn((float(xyz[0]), float(xyz[1]), float(xyz[2]))))
        except Exception:
            return None

    arm_start_uvs: Dict[str, Optional[Tuple[float, float]]] = {}
    default_start_uv: Optional[Tuple[float, float]] = None
    default_start_resolved = False

    def _get_start_uv(arm_name: str) -> Optional[Tuple[float, float]]:
        nonlocal default_start_uv, default_start_resolved
        if arm_name and isinstance(start_xyz_by_arm, Mapping):
            if arm_name in start_xyz_by_arm:
                if arm_name not in arm_start_uvs:
                    arm_start_uvs[arm_name] = _proj_start(start_xyz_by_arm[arm_name])
                return arm_start_uvs[arm_name]
            if arm_name in ("left", "right"):
                return None
        if not default_start_resolved:
            default_start_uv = _proj_start(start_xyz)
            default_start_resolved = True
        return default_start_uv

    drawn_any = False
    used_starts: List[Tuple[float, float]] = []
    palette = tuple(_CONTINGENCY_COLORS.values())
    for idx, opt in enumerate(list(options)[: max(1, min(8, int(max_options)))]):
        pts = _extract_candidate_xyz(opt)
        if not pts:
            continue
        oid = str(opt.get("option_id") or chr(ord("A") + idx)).strip().upper()
        color = _CONTINGENCY_COLORS.get(oid, palette[idx % len(palette)])
        proj_uvs: List[Tuple[float, float]] = []
        for xyz in pts:
            uv = _in_bounds(project_fn(xyz))
            if uv is not None:
                proj_uvs.append(uv)
        if not proj_uvs:
            continue
        drawn_any = True
        o_arm = str(opt.get("arm") or "").strip().lower() if isinstance(opt, Mapping) else ""
        o_start_uv = _get_start_uv(o_arm)
        if o_start_uv is not None:
            used_starts.append(o_start_uv)
        chain = ([o_start_uv] + proj_uvs) if o_start_uv is not None else proj_uvs
        for p0, p1 in zip(chain, chain[1:]):
            _draw_arrow(draw, p0, p1, color)
        end_u, end_v = proj_uvs[-1]
        r = 5
        draw.ellipse([(end_u - r, end_v - r), (end_u + r, end_v + r)], fill=color, outline=(0, 0, 0), width=1)
        draw.text((min(w - 18, end_u + 6), max(2, end_v - 10)), oid, fill=color)

    if not drawn_any:
        return None
    for su, sv in set(used_starts):
        draw.ellipse([(su - 4, sv - 4), (su + 4, sv + 4)], fill=(255, 255, 255), outline=(0, 0, 0), width=1)
    return img


def build_session_contingency_overlay_renderer(
    session: Any,
) -> Callable[[Sequence[Mapping[str, Any]]], Optional[Dict[str, Any]]]:
    """Build a main-thread pure-RGB multi-view overlay renderer for S1 contingency multiple-choice (`A..H`)."""

    def _safe_image(cam: str) -> Any:
        if _is_session_over(session):
            return None
        disp = getattr(session, "dispatch", None)
        if callable(disp):
            try:
                img = disp("image", (cam,), {})
                if img is not None:
                    return img
            except Exception:
                pass
        fn = getattr(session, "image", None)
        if callable(fn):
            try:
                return fn(cam)
            except Exception:
                return None
        return None

    def _safe_tcp_xyz(arm: Optional[str] = None) -> Optional[Tuple[float, float, float]]:
        if _is_session_over(session):
            return None
        disp = getattr(session, "dispatch", None)
        if not callable(disp):
            return None
        try:
            st = disp("state", (), {})
        except Exception:
            return None
        if st is None:
            return None
        at = None
        arms = getattr(st, "arms", None) if not isinstance(st, Mapping) else st.get("arms")
        if isinstance(arms, Mapping) and arms:
            arm_key = str(arm or "").strip().lower()
            arm_st = (arms.get(arm_key) if arm_key in arms else None) or arms.get("right") or next(iter(arms.values()), None)
            if arm_st is not None:
                at = getattr(arm_st, "at", None) if not isinstance(arm_st, Mapping) else arm_st.get("at")
        if at is None:
            at = getattr(st, "at", None) if not isinstance(st, Mapping) else st.get("at")
        if isinstance(at, (list, tuple)) and len(at) >= 3:
            try:
                return (float(at[0]), float(at[1]), float(at[2]))
            except (TypeError, ValueError):
                return None
        return None

    def _make_projector(cam: str) -> Callable[[Tuple[float, float, float]], Optional[Tuple[float, float]]]:
        disp = getattr(session, "dispatch", None)
        to_pixel_fn = getattr(session, "to_pixel", None)

        def _parse_px(res: Any) -> Optional[Tuple[float, float]]:
            if isinstance(res, Mapping):
                u = res.get("u", res.get("x"))
                v = res.get("v", res.get("y"))
                if u is not None and v is not None:
                    return (float(u), float(v))
            elif isinstance(res, (list, tuple)) and len(res) >= 2:
                return (float(res[0]), float(res[1]))
            return None

        def _project(xyz: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
            pt = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            if callable(disp) and not _is_session_over(session):
                try:
                    px = _parse_px(disp("to_pixel", (pt, cam), {}))
                    if px is not None:
                        return px
                except Exception:
                    pass
            if callable(to_pixel_fn):
                try:
                    return _parse_px(to_pixel_fn(cam, [pt[0], pt[1], pt[2]]))
                except Exception:
                    return None
            return None

        return _project

    def _render(options: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
        if not options:
            return None
        dual = _is_dual_arm_session(session)
        view_specs: List[Tuple[str, str]] = (
            [("primary", "head"), ("wrist", "right_wrist"), ("left_wrist", "left_wrist")]
            if dual
            else [("primary", "agentview"), ("wrist", "wrist")]
        )
        opt_arm = next((str(o.get("arm")).strip().lower() for o in options if isinstance(o, Mapping) and o.get("arm")), None)
        start_xyz = _safe_tcp_xyz(arm=opt_arm)
        start_by_arm: Optional[Dict[str, Tuple[float, float, float]]] = None
        if dual:
            arm_map: Dict[str, Tuple[float, float, float]] = {}
            for ak in ("left", "right"):
                axyz = _safe_tcp_xyz(arm=ak)
                if axyz is not None:
                    arm_map[ak] = axyz
            if arm_map:
                start_by_arm = arm_map
        overlays: Dict[str, Any] = {}
        projected_primary = False
        projected_wrist = False
        for key, cam in view_specs:
            rgb = _safe_image(cam)
            if rgb is None:
                continue
            ov = render_contingency_overlay(
                rgb,
                _make_projector(cam),
                options=options,
                start_xyz=start_xyz,
                start_xyz_by_arm=start_by_arm,
                max_options=min(8, len(options)),
            )
            if ov is not None:
                overlays[key] = ov
                if key == "primary":
                    projected_primary = True
                else:
                    projected_wrist = True
            else:
                pil_live = _to_pil_rgb(rgb)
                overlays[key] = pil_live if pil_live is not None else rgb
        if not overlays:
            return None
        overlays["_overlay_meta"] = {
            "projected_primary": projected_primary,
            "projected_wrist": projected_wrist,
            "raw_only": (not projected_primary) and (not projected_wrist),
        }
        return overlays

    return _render


__all__ = [
    "_is_session_over",
    "build_session_contingency_overlay_renderer",
    "build_session_ik_checker",
    "build_session_rgb_overlay_renderer",
    "build_session_in_motion_overlay_renderer",
    "capture_session_camera_projectors",
    "render_contingency_overlay",
    "render_in_motion_overlay",
    "render_in_motion_overlay_from_slot",
    "render_trajectory_overlay",
]
