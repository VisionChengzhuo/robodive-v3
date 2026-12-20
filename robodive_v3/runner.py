"""Unified clean `robodive_v3` episode runner (`--mode baseline | v3`, 0-line `hexashell/` diff).

Executes upstream `hexashell.runtime.episode.Episode(session, settings, result_dir).run()` directly
with ZERO legacy `robodive_v2/duplex` or `StreamingGateway` interception:
- `--mode baseline`: verbatim upstream HexaShell `Episode` + `local_vllm_parity_context`.
- `--mode v3`: injects `robodive_v3.gateway.AgenticRtcGateway` via scoped `patch_episode_gateway`,
  preserving byte-identical prompt/tools/session/REPL parity while enabling K-way racing, order-stat
  perception trimming, pure-RGB `TCP -> target` visual BoK, and read-only `dry_run=True` IK pre-screen.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence
from urllib.parse import urlparse

from .admission import LoadAdmissionController
from .decision2 import Decision2Client, Decision2Config
from .gateway import AgenticRtcGateway
from .vision_ik import build_session_ik_checker, build_session_rgb_overlay_renderer

OFFICIAL_ROBORSI_MAX_TOKENS: int = 8192
OFFICIAL_ROBORSI_TEMPERATURE: float = 1.0
OFFICIAL_ROBORSI_TOP_P: float = 0.95
OFFICIAL_ROBORSI_TOP_K: int = 20

_LOCAL_MODEL_MARKERS = ("sensenova", "roborosi", "qwen", "hexamodel")
_CLOUD_MODEL_PREFIXES = ("gpt-", "o1", "o3", "o4", "claude-", "gemini-")

# 100% task-agnostic HexaShell Python API quick reference applied identically to baseline and v3 on local vLLM.
HEXASHELL_API_CHEATSHEET: str = (
    "\n## HexaShell Python API Quick Reference (Exact Signatures & Return Types)\n"
    "- `robot.find(query, cam=...)` returns a `ThingList` (list-like, NOT a dict): index with `things[0]`, "
    "iterate, or check `len(things)`; NEVER call `.get()` on it.\n"
    "- `Mask` / `Thing` objects expose attributes (`.center`, `.size`, `.bbox`, `.score`, `.label`, `.id`, `.cam`).\n"
    "- `robot.measure(target)` takes **1 positional argument** (`Mask`, `Thing`, or `(cam, (u, v))` pixel tuple).\n"
    "- `robot.to_world(cam, (u, v))` and `robot.to_pixel(cam, (x, y, z))` take the camera name string + 2D/3D tuple.\n"
    "- `Move` (from `robot.goto(...)`) has `.reached`, `.blocked`, `.dropped`, `.at` `(x,y,z)`, `.steps`.\n"
    "- `Grip` (from `robot.gripper(...)`) has `.holding` (`bool`), `.width_m` (`float`, metres), `.opening`.\n"
    "- `Status` (from `robot.state()`): single-arm exposes `.at`, `.angles`, `.gripper`, `.holding`; "
    "dual-arm exposes `.arms['right']` / `.arms['left']`.\n"
)


def is_local_vllm_model(model: str = "", api_base: str = "") -> bool:
    m = str(model or "").strip().lower()
    if any(m.startswith(pref) for pref in _CLOUD_MODEL_PREFIXES):
        return False
    if any(tok in m for tok in _LOCAL_MODEL_MARKERS):
        return True
    base = str(api_base or "").strip()
    if not base:
        return False
    try:
        host = (urlparse(base).hostname or "").strip().lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "0.0.0.0") or host.startswith(("10.", "192.168.", "172."))


def _repair_tool_call_arguments(raw_args: Any) -> str:
    if isinstance(raw_args, Mapping):
        return json.dumps(dict(raw_args), ensure_ascii=False)
    if not isinstance(raw_args, str):
        return json.dumps({"_raw": str(raw_args)}, ensure_ascii=False)
    text = raw_args.strip()
    if not text:
        return "{}"
    try:
        json.loads(text)
        return raw_args
    except Exception:
        pass
    cleaned = re.sub(r"</(?:parameter|function|tool_call)>.*$", "", text, flags=re.DOTALL).strip()
    if cleaned and cleaned != text:
        for cand in (cleaned, cleaned + '"}', cleaned + "}"):
            try:
                json.loads(cand)
                return cand
            except Exception:
                continue
    return json.dumps({"_malformed_arguments": raw_args[:2000]}, ensure_ascii=False)


def _sanitize_messages_tool_calls(messages: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            out.append(msg)  # type: ignore[arg-type]
            continue
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            copied = dict(msg)
            new_tcs: List[Any] = []
            for tc in tcs:
                if isinstance(tc, Mapping) and isinstance(tc.get("function"), Mapping):
                    tc_c = dict(tc)
                    fn_c = dict(tc["function"])
                    fn_c["arguments"] = _repair_tool_call_arguments(fn_c.get("arguments"))
                    tc_c["function"] = fn_c
                    new_tcs.append(tc_c)
                else:
                    new_tcs.append(tc)
            copied["tool_calls"] = new_tcs
            out.append(copied)
        else:
            out.append(dict(msg))
    return out


@contextlib.contextmanager
def local_vllm_parity_context(settings: Any) -> Iterator[None]:
    """Ensure identical official SenseNova-RoboRSI-27B sampling & API cheatsheet for both baseline and v3."""
    model = str(getattr(settings, "model", "") or "")
    api_base = str(getattr(settings, "api_base", "") or "")
    if not is_local_vllm_model(model=model, api_base=api_base):
        yield
        return

    import hexashell.runtime.episode as _ep_mod  # type: ignore[import]
    _cards = _ep_mod.cards
    import hexashell.runtime.llm as _llm  # type: ignore[import]

    orig_body = _llm.Gateway.body
    orig_sys_prompt = _cards.system_prompt

    def _wrapped_body(gw_self: Any, messages: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        clean_msgs = _sanitize_messages_tool_calls(messages) if isinstance(messages, list) else messages
        body = orig_body(gw_self, clean_msgs, *args, **kwargs)
        body.setdefault("temperature", OFFICIAL_ROBORSI_TEMPERATURE)
        body.setdefault("top_p", OFFICIAL_ROBORSI_TOP_P)
        body.setdefault("top_k", OFFICIAL_ROBORSI_TOP_K)
        if not body.get("max_tokens"):
            body["max_tokens"] = OFFICIAL_ROBORSI_MAX_TOKENS
        eff = str(getattr(gw_self, "reasoning_effort", None) or body.get("reasoning_effort") or "medium").strip().lower()
        if eff == "high":
            eff = "medium"
        if eff in ("low", "medium", "xhigh"):
            body["reasoning_effort"] = eff
            ctk = dict(body.get("chat_template_kwargs") or {})
            ctk.setdefault("reasoning_effort", eff)
            body["chat_template_kwargs"] = ctk
        return body

    def _wrapped_sys_prompt(*a: Any, **kw: Any) -> str:
        base = orig_sys_prompt(*a, **kw)
        if HEXASHELL_API_CHEATSHEET.strip() not in base:
            return base.rstrip() + "\n" + HEXASHELL_API_CHEATSHEET
        return base

    _llm.Gateway.body = _wrapped_body  # type: ignore[method-assign]
    _cards.system_prompt = _wrapped_sys_prompt  # type: ignore[assignment]
    try:
        yield
    finally:
        _llm.Gateway.body = orig_body  # type: ignore[method-assign]
        _cards.system_prompt = orig_sys_prompt  # type: ignore[assignment]


@contextlib.contextmanager
def patch_episode_gateway(gateway_factory: Callable[..., Any]) -> Iterator[None]:
    """Temporarily bind `hexashell.runtime.episode.Gateway` to `gateway_factory` (0-line `hexashell/` diff)."""
    import hexashell.runtime.episode as _ep_mod  # type: ignore[import]

    orig_gateway = _ep_mod.Gateway
    _ep_mod.Gateway = gateway_factory
    try:
        yield
    finally:
        _ep_mod.Gateway = orig_gateway


def resolve_endpoints(
    *,
    endpoints_file: str = "",
    api_bases: str = "",
    fallback_url: str = "",
) -> List[str]:
    """Resolve S2 vLLM endpoint base URLs from JSON file, comma-separated env/CLI, or fallback URL."""
    urls: List[str] = []
    ep_file = str(endpoints_file or os.environ.get("V3_ENDPOINTS_FILE") or os.environ.get("ROBODIVE_RTC_S2_ENDPOINTS_FILE") or "").strip()
    if ep_file and Path(ep_file).is_file():
        try:
            raw = json.loads(Path(ep_file).read_text(encoding="utf-8"))
            items = raw.get("endpoints", raw) if isinstance(raw, Mapping) else raw
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, str) and item.strip():
                        urls.append(item.strip())
                    elif isinstance(item, Mapping) and item.get("url"):
                        urls.append(str(item["url"]).strip())
        except Exception:
            pass
    if not urls:
        bases_str = str(api_bases or os.environ.get("V3_API_BASES") or os.environ.get("ROBODIVE_RTC_API_BASES") or "").strip()
        if bases_str:
            urls = [u.strip() for u in bases_str.split(",") if u.strip()]
    if not urls and fallback_url:
        urls = [str(fallback_url).strip()]
    return urls


def _read_result_status(ep_dir: Optional[Path]) -> tuple[str, str]:
    if ep_dir is None:
        return ("", "")
    res_p = ep_dir / "result.json"
    if not res_p.is_file():
        return ("", "")
    try:
        d = json.loads(res_p.read_text(encoding="utf-8"))
        end = str(d.get("end") or "")
        err = str(d.get("error") or "")
        if not err and end == "error":
            ev_p = ep_dir / "events.jsonl"
            if ev_p.is_file():
                for line in reversed(ev_p.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    if '"kind": "error"' in line:
                        err = line[:300]
                        break
        return (end, err)
    except Exception:
        return ("", "")


def run_episode(
    session: Any,
    settings: Any,
    result_dir: Path,
    *,
    mode: str = "v3",
    endpoints_file: str = "",
    api_bases: str = "",
    decision2_url: str = "",
    decision2_model: str = "gemini-decision-2",
    decision2_backend: str = "decision2",
    decision2_timeout_s: Optional[float] = None,
    async_transport: Any = None,
    decision2_transport: Any = None,
) -> Dict[str, Any]:
    """Execute one HexaShell episode in `--mode baseline` or `--mode v3` (0-line `hexashell/` diff)."""
    from hexashell.runtime.episode import Episode  # type: ignore[import]

    eff_mode = str(mode or "v3").strip().lower()
    if eff_mode not in ("baseline", "v3"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'baseline' or 'v3'")
    if bool(getattr(settings, "depth", False)):
        raise RuntimeError("Pure-RGB compliance violation: settings.depth must be False")
    if bool(getattr(settings, "skills", False)):
        raise RuntimeError("Zero-skills compliance violation: settings.skills must be False")
    if is_local_vllm_model(
        model=str(getattr(settings, "model", "") or ""),
        api_base=str(getattr(settings, "api_base", "") or ""),
    ):
        os.environ.setdefault("OPENAI_API_KEY", "dummy")

    t0 = time.monotonic()
    ep: Any = None
    ep_dir: Optional[Path] = None

    if eff_mode == "baseline":
        with local_vllm_parity_context(settings):
            ep = Episode(session, settings, Path(result_dir))
            ep.run()
        rec = getattr(ep, "rec", None)
        ep_dir = Path(rec.dir) if getattr(rec, "dir", None) is not None else None
        res_end, res_err = _read_result_status(ep_dir)
        return {
            "mode": "baseline",
            "wall_s": round(max(0.0, time.monotonic() - t0), 3),
            "turns": int(getattr(ep, "turns", 0) or 0),
            "end": res_end,
            "error": res_err,
            "record_dir": str(ep_dir) if ep_dir is not None else "",
        }

    endpoint_urls = resolve_endpoints(
        endpoints_file=endpoints_file,
        api_bases=api_bases,
        fallback_url=str(getattr(settings, "api_base", "") or ""),
    )

    admission: Optional[LoadAdmissionController] = None
    if os.environ.get("RTC_S2_ADAPTIVE_ADMISSION", "1").strip().lower() not in ("0", "false", "no", "off"):
        if endpoint_urls:
            admission = LoadAdmissionController(endpoint_urls)

    # BoK timeout defaults to 5.0s (never clipped at 0.25s/1.0s)
    bok_env = os.environ.get("RTC_DECISION2_BOK_TIMEOUT_S", "").strip()
    if bok_env:
        try:
            eff_d2_timeout = max(0.5, float(bok_env))
        except ValueError:
            eff_d2_timeout = 5.0
    elif decision2_timeout_s is not None:
        eff_d2_timeout = max(5.0, float(decision2_timeout_s))
    else:
        eff_d2_timeout = 5.0

    d2_url = str(
        decision2_url
        or os.environ.get("V3_DECISION2_URL")
        or os.environ.get("ROBODIVE_RTC_DECISION2_URL")
        or "https://generativelanguage.googleapis.com/v1beta/decisions"
    ).strip()
    d2_backend = str(
        decision2_backend
        or os.environ.get("V3_DECISION2_BACKEND")
        or os.environ.get("ROBODIVE_RTC_DECISION2_BACKEND")
        or "decision2"
    ).strip()
    d2_model = str(
        decision2_model
        or os.environ.get("V3_DECISION2_MODEL")
        or os.environ.get("ROBODIVE_RTC_DECISION2_MODEL")
        or "gemini-decision-2"
    ).strip()

    d2_client: Optional[Decision2Client] = None
    d2_init_ok = False
    d2_init_error = ""
    if d2_url or d2_backend == "mock":
        try:
            d2_cfg = Decision2Config(
                url=d2_url,
                model=d2_model,
                backend=d2_backend,
                timeout_s=eff_d2_timeout,
            )
            d2_client = Decision2Client(d2_cfg, transport=decision2_transport)
            d2_init_ok = True
        except Exception as exc:
            d2_client = None
            d2_init_ok = False
            d2_init_error = type(exc).__name__

    overlay_fn = build_session_rgb_overlay_renderer(session)
    ik_check_fn = build_session_ik_checker(session)
    created_gateways: List[AgenticRtcGateway] = []

    def _gateway_factory(
        base_url: str,
        api_key: str,
        model: str,
        *,
        reasoning_effort: Optional[str] = "medium",
        max_tokens: Optional[int] = 8192,
        request_timeout_s: float = 900.0,
        retries: int = 40,
        stream: bool = True,
        log: Optional[Callable[[Dict[str, Any]], None]] = None,
        ca_file: Optional[str] = None,
        **extra_kwargs: Any,
    ) -> AgenticRtcGateway:
        gw = AgenticRtcGateway(
            base_url,
            api_key,
            model,
            endpoints=endpoint_urls or [base_url],
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            request_timeout_s=request_timeout_s,
            retries=retries,
            stream=stream,
            log=log,
            ca_file=ca_file,
            bok_timeout_s=eff_d2_timeout,
            admission=admission,
            decision2_client=d2_client,
            decision2_init_ok=d2_init_ok,
            decision2_init_error=d2_init_error,
            render_overlay_fn=overlay_fn,
            ik_check_fn=ik_check_fn,
            result_dir=Path(result_dir),
            async_transport=async_transport,
            **extra_kwargs,
        )
        created_gateways.append(gw)
        return gw

    try:
        with local_vllm_parity_context(settings):
            with patch_episode_gateway(_gateway_factory):
                ep = Episode(session, settings, Path(result_dir))
                ep.run()
    finally:
        rec = getattr(ep, "rec", None)
        ep_dir = Path(rec.dir) if getattr(rec, "dir", None) is not None else None
        for gw in created_gateways:
            if ep_dir is not None and hasattr(gw, "write_telemetry"):
                try:
                    gw.write_telemetry(ep_dir)
                except Exception:
                    pass
        if d2_client is not None and hasattr(d2_client, "close"):
            try:
                res = d2_client.close()
                if inspect.iscoroutine(res):
                    try:
                        asyncio.run(res)
                    except RuntimeError:
                        res.close()
            except Exception:
                pass

    turns_done = int(getattr(ep, "turns", 0) or 0)
    if created_gateways:
        turns_done = max(turns_done, int(getattr(created_gateways[-1], "_native_rtc_turns", 0) or 0))
    res_end, res_err = _read_result_status(ep_dir)
    return {
        "mode": "v3",
        "wall_s": round(max(0.0, time.monotonic() - t0), 3),
        "turns": turns_done,
        "end": res_end,
        "error": res_err,
        "record_dir": str(ep_dir) if ep_dir is not None else "",
    }


def play_robodojo(bridge: Any, info: Dict[str, Any], cfg: Dict[str, Any], result_dir: Path) -> Dict[str, Any]:
    """Clean RoboDojo episode entrypoint (`--mode baseline | v3`, plain `Bridge`, zero legacy `duplex`)."""
    from hexashell.runtime.episode import Settings  # type: ignore[import]
    from hexashell.xpl.session import RoboDojoSession  # type: ignore[import]

    settings = Settings.from_config(cfg)
    settings.depth = False
    settings.skills = False
    if os.environ.get("HEXASHELL_HISTORY_REASONING", "1").strip().lower() in ("1", "true", "yes", "on"):
        settings.history_reasoning = True
    if not getattr(settings, "sam3_url", "") and os.environ.get("HEXASHELL_SAM3_URL"):
        settings.sam3_url = os.environ["HEXASHELL_SAM3_URL"]
    mode = str(cfg.get("mode") or os.environ.get("V3_MODE") or "v3").strip().lower()
    if mode not in ("baseline", "v3"):
        mode = "baseline" if mode == "sync_baseline" else "v3"
    return run_episode(
        RoboDojoSession(bridge, info),
        settings,
        Path(result_dir),
        mode=mode,
        endpoints_file=str(cfg.get("endpoints_file") or os.environ.get("V3_ENDPOINTS_FILE") or ""),
        decision2_url=str(cfg.get("decision2_url") or os.environ.get("V3_DECISION2_URL") or ""),
        decision2_model=str(cfg.get("decision2_model") or os.environ.get("V3_DECISION2_MODEL") or "gemini-decision-2"),
        decision2_backend=str(cfg.get("decision2_backend") or os.environ.get("V3_DECISION2_BACKEND") or "decision2"),
    )


def make_robodojo_policy_host(cfg: Dict[str, Any]) -> Any:
    """Create a clean XPolicyLab `PolicyHost` routing directly to `robodive_v3.runner.play_robodojo`."""
    import traceback
    from hexashell.xpl.adapter import PolicyHost  # type: ignore[import]

    class _RoboDiveV3PolicyHost(PolicyHost):
        def _episode(self, bridge: Any, info: Dict[str, Any]) -> None:
            try:
                play_robodojo(bridge, info, self.cfg, Path(self.result_dir))
            except Exception:
                print("[RoboDiveV3] episode failed:\n" + traceback.format_exc(), flush=True)
            finally:
                bridge.finish()

    return _RoboDiveV3PolicyHost(cfg)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m robodive_v3.runner", description="RoboDive v3 unified runner (baseline | v3)")
    ap.add_argument("--bench", default="liberopro2", choices=("liberopro2",))
    ap.add_argument("--mode", default="v3", choices=("baseline", "v3"))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-base", default="")
    ap.add_argument("--model", default="sensenova-roborosi-27b")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--budget-s", type=float, default=600.0)
    ap.add_argument("--sam3-url", default="")
    ap.add_argument("--history-reasoning", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sim-python", default="")
    ap.add_argument("--sim-env-file", default="")
    ap.add_argument("--sim-socket", default="")
    ap.add_argument("--egl", default="")
    ap.add_argument("--endpoints-file", default="")
    ap.add_argument("--decision2-backend", default="decision2", choices=("decision2", "mock"))
    ap.add_argument("--decision2-url", default="https://generativelanguage.googleapis.com/v1beta/decisions")
    ap.add_argument("--decision2-model", default="gemini-decision-2")
    ap.add_argument("--decision2-timeout-s", type=float, default=5.0)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    from hexashell.benches.run import make_session  # type: ignore[import]
    from hexashell.runtime.episode import Settings  # type: ignore[import]

    args = build_arg_parser().parse_args(argv)
    settings = Settings(
        api="openai",
        api_base=args.api_base or os.environ.get("HEXASHELL_API_BASE", "http://127.0.0.1:18400/v1"),
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_turns=int(args.max_turns),
        budget_s=float(args.budget_s),
        sam3_url=args.sam3_url or os.environ.get("HEXASHELL_SAM3_URL", ""),
        history_reasoning=bool(args.history_reasoning),
        depth=False,
        skills=False,
    )
    for item in args.overrides:
        if "=" in item:
            k, v = item.split("=", 1)
            k = k.strip()
            if hasattr(settings, k):
                cur = getattr(settings, k)
                if isinstance(cur, bool):
                    setattr(settings, k, v.strip().lower() in ("1", "true", "yes", "on"))
                elif isinstance(cur, int):
                    setattr(settings, k, int(v))
                elif isinstance(cur, float):
                    setattr(settings, k, float(v))
                else:
                    setattr(settings, k, v)
    settings.depth = False
    settings.skills = False

    session = make_session(
        "liberopro2",
        args.task,
        args.seed,
        python=args.sim_python or None,
        env_file=args.sim_env_file or None,
        egl=args.egl or None,
    )
    if args.sim_socket:
        session.sim_socket = args.sim_socket

    summary = run_episode(
        session,
        settings,
        Path(args.out),
        mode=args.mode,
        endpoints_file=args.endpoints_file,
        decision2_url=args.decision2_url,
        decision2_model=args.decision2_model,
        decision2_backend=args.decision2_backend,
        decision2_timeout_s=args.decision2_timeout_s,
    )
    print(json.dumps(summary, ensure_ascii=False))
    if summary.get("end") == "error" or int(summary.get("turns", 0) or 0) == 0:
        if summary.get("error"):
            print(f"[RoboDiveV3] Episode failed (end={summary.get('end')} turns={summary.get('turns')}): {summary['error']}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "build_arg_parser",
    "local_vllm_parity_context",
    "patch_episode_gateway",
    "play_robodojo",
    "resolve_endpoints",
    "run_episode",
]
