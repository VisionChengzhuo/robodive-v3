"""S6 Dual-Arm `robot.both()` AST & Runtime Auto-Fusion (`ROBODIVE_ENABLE_BIMANUAL_FUSE=1`).

Fuses adjacent, data-independent single-arm `robot.goto("left", ...)` and
`robot.goto("right", ...)` statements into a single concurrent `robot.both(left={...},
right={...}, together=False)` call when safe and non-colliding.

100% task- and object-agnostic. Strictly fail-closed:
- Rejects same-arm pairs (`left`+`left` or `right`+`right`).
- Rejects `contact=True`, `gentle=True`, `dry_run=True`, or unknown/starred args.
- Rejects any data dependency where statement 2 reads a variable written by statement 1.
- Rejects statically colliding targets (`||xyz_left - xyz_right|| < min_target_separation_m`,
  default `0.10m`), while dynamic targets remain protected by `Driver.arms_meet()` + K=4 recovery.
- Preserves exact variable assignments (`m1 = ...; m2 = ...` -> `_fused_both_0 = robot.both(...);
  m1 = _fused_both_0.left; m2 = _fused_both_0.right`).
"""

from __future__ import annotations

import ast
import copy
import math
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Tuple

#: Exact subset of `robot.goto` kwargs accepted by upstream `RobotHost._both`.
SAFE_BOTH_ARGS = frozenset({"xyz", "by", "pitch", "yaw", "roll", "grip", "path", "contact", "gentle"})


def _env_or_cfg(cfg: Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    env_val = os.environ.get("ROBODIVE_" + key.upper())
    if env_val is not None and env_val != "":
        return env_val
    if cfg is None:
        return default
    return cfg.get(f"robodive_{key}", cfg.get(key, default))


def _as_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class BimanualFuseConfig:
    """Configuration for AST & runtime dual-arm `both()` auto-fusion."""

    enabled: bool = False
    two_hands_available: bool = True
    min_target_separation_m: float = 0.10
    allow_assigned_fusion: bool = True
    allow_grip_on_goto: bool = True
    robot_var_name: str = "robot"

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_target_separation_m", max(0.08, float(self.min_target_separation_m)))

    @classmethod
    def from_env(
        cls,
        cfg: Mapping[str, Any] | None = None,
        *,
        mode: str = "robodive_v2",
        two_hands_available: bool = True,
    ) -> "BimanualFuseConfig":
        if str(mode or "").strip().lower() == "sync_baseline" or not two_hands_available:
            return cls(enabled=False, two_hands_available=False)
        enabled = _as_bool(_env_or_cfg(cfg, "enable_bimanual_fuse", False), False)
        return cls(enabled=enabled, two_hands_available=bool(two_hands_available))


@dataclass
class BimanualFuseResult:
    """Outcome of AST bimanual `both()` auto-fusion on a Python cell."""

    code: str
    fused_count: int = 0
    skipped_reasons: list[str] = field(default_factory=list)
    changed: bool = False


@dataclass
class _ParsedGotoStmt:
    arm: str
    spec_nodes: dict[str, ast.expr]
    static_xyz: Optional[Tuple[float, float, float]]
    target_names: set[str]
    assign_target: Optional[ast.expr]
    read_names: set[str]


def _const_number(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _const_number(node.operand)
        if v is None:
            return None
        return -v if isinstance(node.op, ast.USub) else v
    return None


def _extract_static_xyz(node: Optional[ast.expr]) -> Optional[Tuple[float, float, float]]:
    if node is None or not isinstance(node, (ast.Tuple, ast.List)) or len(node.elts) != 3:
        return None
    vals = [_const_number(e) for e in node.elts]
    if any(v is None or not math.isfinite(v) for v in vals):
        return None
    return (float(vals[0]), float(vals[1]), float(vals[2]))  # type: ignore[arg-type]


def _const_bool_true(node: Optional[ast.expr]) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return bool(node.value)
    # Non-constant expression for contact/gentle/dry_run -> fail closed (treat as potentially True)
    return True


def _collect_read_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            names.add(sub.id)
    return names


def _collect_store_names(node: Optional[ast.AST]) -> set[str]:
    if node is None:
        return set()
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            names.add(sub.id)
    return names


def _parse_single_goto_stmt(
    stmt: ast.stmt,
    cfg: BimanualFuseConfig,
) -> Tuple[Optional[_ParsedGotoStmt], Optional[str]]:
    """Parse `robot.goto('left'|'right', ...)` or `var = robot.goto(...)` if fuse-eligible."""
    assign_target: Optional[ast.expr] = None
    call_node: Optional[ast.AST] = None
    if isinstance(stmt, ast.Expr):
        call_node = stmt.value
    elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        if not cfg.allow_assigned_fusion:
            return None, "assigned_fusion_disabled"
        assign_target = stmt.targets[0]
        call_node = stmt.value
    else:
        return None, None

    if not isinstance(call_node, ast.Call):
        return None, None
    func = call_node.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr == "goto"
        and isinstance(func.value, ast.Name)
        and func.value.id == cfg.robot_var_name
    ):
        return None, None

    # Disallow *args or **kwargs unpacking
    if any(isinstance(a, ast.Starred) for a in call_node.args):
        return None, "starred_args"
    if any(kw.arg is None for kw in call_node.keywords):
        return None, "double_starred_kwargs"

    # Extract arm and optional positional xyz
    arm_node: Optional[ast.expr] = None
    xyz_pos_node: Optional[ast.expr] = None
    if len(call_node.args) >= 1:
        arm_node = call_node.args[0]
    if len(call_node.args) >= 2:
        xyz_pos_node = call_node.args[1]
    if len(call_node.args) > 2:
        return None, "too_many_positional_args"

    spec_nodes: dict[str, ast.expr] = {}
    if xyz_pos_node is not None:
        spec_nodes["xyz"] = xyz_pos_node

    for kw in call_node.keywords:
        assert kw.arg is not None
        if kw.arg == "arm":
            arm_node = kw.value
            continue
        if kw.arg == "dry_run":
            if _const_bool_true(kw.value):
                return None, "dry_run_not_fusable"
            continue
        if kw.arg not in SAFE_BOTH_ARGS:
            return None, f"unsupported_kwarg:{kw.arg}"
        if kw.arg in ("contact", "gentle") and _const_bool_true(kw.value):
            return None, f"{kw.arg}_not_fusable"
        if kw.arg == "grip" and not cfg.allow_grip_on_goto:
            return None, "grip_not_fusable"
        if kw.arg in spec_nodes:
            return None, f"duplicate_kwarg:{kw.arg}"
        spec_nodes[kw.arg] = kw.value

    if not (isinstance(arm_node, ast.Constant) and isinstance(arm_node.value, str)):
        return None, "non_literal_arm"
    arm = arm_node.value.strip().lower()
    if arm not in ("left", "right"):
        return None, f"invalid_arm:{arm}"
    if not spec_nodes:
        return None, "empty_goto_spec"

    read_names = set()
    for expr in spec_nodes.values():
        read_names |= _collect_read_names(expr)
    target_names = _collect_store_names(assign_target)

    return (
        _ParsedGotoStmt(
            arm=arm,
            spec_nodes=spec_nodes,
            static_xyz=_extract_static_xyz(spec_nodes.get("xyz")),
            target_names=target_names,
            assign_target=assign_target,
            read_names=read_names,
        ),
        None,
    )


def _build_dict_expr(spec_nodes: Mapping[str, ast.expr]) -> ast.Dict:
    keys: list[Optional[ast.expr]] = [ast.Constant(value=k) for k in spec_nodes]
    values: list[ast.expr] = [copy.deepcopy(v) for v in spec_nodes.values()]
    return ast.Dict(keys=keys, values=values)


def _check_pair_safe(
    first: _ParsedGotoStmt,
    second: _ParsedGotoStmt,
    cfg: BimanualFuseConfig,
) -> Tuple[bool, str]:
    if first.arm == second.arm:
        return False, "same_arm"
    # Strict data independence: statement 2 cannot read anything written by statement 1
    if first.target_names & second.read_names:
        return False, "data_dependency"
    # Static spatial separation check if both xyz are numeric literals
    if first.static_xyz is not None and second.static_xyz is not None:
        dist = math.dist(first.static_xyz, second.static_xyz)
        if dist < cfg.min_target_separation_m:
            return False, f"targets_too_close({dist*100:.1f}cm<{cfg.min_target_separation_m*100:.0f}cm)"
    return True, "ok"


def _fuse_stmt_list(
    stmts: list[ast.stmt],
    cfg: BimanualFuseConfig,
    counter: list[int],
    skipped: list[str],
) -> list[ast.stmt]:
    # First recurse into nested bodies cleanly
    for s in stmts:
        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(s, attr, None)
            if isinstance(sub, list) and sub and all(isinstance(x, ast.stmt) for x in sub):
                setattr(s, attr, _fuse_stmt_list(sub, cfg, counter, skipped))
        if isinstance(s, ast.Try):
            for h in s.handlers:
                h.body = _fuse_stmt_list(h.body, cfg, counter, skipped)

    out: list[ast.stmt] = []
    i = 0
    n = len(stmts)
    while i < n:
        if i + 1 < n:
            p1, skip1 = _parse_single_goto_stmt(stmts[i], cfg)
            p2, skip2 = _parse_single_goto_stmt(stmts[i + 1], cfg)
            if p1 is not None and p2 is not None:
                ok, why = _check_pair_safe(p1, p2, cfg)
                if ok:
                    by_arm = {p1.arm: p1, p2.arm: p2}
                    both_call = ast.Call(
                        func=ast.Attribute(
                            value=ast.Name(id=cfg.robot_var_name, ctx=ast.Load()),
                            attr="both",
                            ctx=ast.Load(),
                        ),
                        args=[],
                        keywords=[
                            ast.keyword(arg="left", value=_build_dict_expr(by_arm["left"].spec_nodes)),
                            ast.keyword(arg="right", value=_build_dict_expr(by_arm["right"].spec_nodes)),
                            ast.keyword(arg="together", value=ast.Constant(value=False)),
                        ],
                    )
                    if p1.assign_target is None and p2.assign_target is None:
                        out.append(ast.Expr(value=both_call))
                    else:
                        tmp_name = f"_fused_both_{counter[0]}"
                        out.append(
                            ast.Assign(
                                targets=[ast.Name(id=tmp_name, ctx=ast.Store())],
                                value=both_call,
                            )
                        )
                        for p in (p1, p2):
                            if p.assign_target is not None:
                                out.append(
                                    ast.Assign(
                                        targets=[copy.deepcopy(p.assign_target)],
                                        value=ast.Attribute(
                                            value=ast.Name(id=tmp_name, ctx=ast.Load()),
                                            attr=p.arm,
                                            ctx=ast.Load(),
                                        ),
                                    )
                                )
                    counter[0] += 1
                    i += 2
                    continue
                skipped.append(why)
            elif p1 is not None and skip2 is not None:
                skipped.append(skip2)
            elif skip1 is not None and p2 is not None:
                skipped.append(skip1)
        out.append(stmts[i])
        i += 1
    return out


def fuse_bimanual_cell_source(
    source: str,
    *,
    config: Optional[BimanualFuseConfig] = None,
) -> BimanualFuseResult:
    """AST-fuse adjacent safe independent left/right `robot.goto(...)` calls into `robot.both(...)`."""
    cfg = config or BimanualFuseConfig(enabled=True)
    if not cfg.enabled or not cfg.two_hands_available or not source or "goto" not in source:
        return BimanualFuseResult(code=source, fused_count=0, changed=False)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return BimanualFuseResult(code=source, fused_count=0, skipped_reasons=["syntax_error"], changed=False)

    counter = [0]
    skipped: list[str] = []
    tree.body = _fuse_stmt_list(tree.body, cfg, counter, skipped)
    if counter[0] <= 0:
        return BimanualFuseResult(code=source, fused_count=0, skipped_reasons=skipped, changed=False)
    ast.fix_missing_locations(tree)
    new_code = ast.unparse(tree)
    return BimanualFuseResult(
        code=new_code,
        fused_count=counter[0],
        skipped_reasons=skipped,
        changed=True,
    )


class BimanualFuseCoordinator:
    """Runtime helper for validating and executing fused dual-arm `both()` dispatches."""

    def __init__(self, config: Optional[BimanualFuseConfig] = None) -> None:
        self.cfg = config or BimanualFuseConfig()
        self.ast_cells_processed: int = 0
        self.ast_pairs_fused: int = 0
        self.runtime_pairs_fused: int = 0
        self.pairs_skipped: int = 0

    def reset_episode(self) -> None:
        self.ast_cells_processed = 0
        self.ast_pairs_fused = 0
        self.runtime_pairs_fused = 0
        self.pairs_skipped = 0

    def maybe_fuse_source(self, source: str) -> BimanualFuseResult:
        self.ast_cells_processed += 1
        res = fuse_bimanual_cell_source(source, config=self.cfg)
        self.ast_pairs_fused += res.fused_count
        self.pairs_skipped += len(res.skipped_reasons)
        return res

    def can_fuse_runtime_specs(
        self,
        left_spec: Mapping[str, Any],
        right_spec: Mapping[str, Any],
        *,
        left_xyz: Optional[Sequence[float]] = None,
        right_xyz: Optional[Sequence[float]] = None,
    ) -> Tuple[bool, str]:
        if not self.cfg.enabled or not self.cfg.two_hands_available:
            return False, "disabled"
        for arm_name, spec in (("left", left_spec), ("right", right_spec)):
            if bool(spec.get("contact", False)):
                return False, f"{arm_name}_contact"
            if bool(spec.get("gentle", False)):
                return False, f"{arm_name}_gentle"
            if bool(spec.get("dry_run", False)):
                return False, f"{arm_name}_dry_run"
            unknown = set(spec.keys()) - SAFE_BOTH_ARGS
            if unknown:
                return False, f"{arm_name}_unsupported:{sorted(unknown)}"
        p_l = left_xyz if left_xyz is not None else left_spec.get("xyz")
        p_r = right_xyz if right_xyz is not None else right_spec.get("xyz")
        if p_l is not None and p_r is not None and len(p_l) >= 3 and len(p_r) >= 3:
            dist = math.dist((float(p_l[0]), float(p_l[1]), float(p_l[2])), (float(p_r[0]), float(p_r[1]), float(p_r[2])))
            if dist < self.cfg.min_target_separation_m:
                return False, f"targets_too_close({dist*100:.1f}cm)"
        return True, "ok"

    def build_both_kwargs(
        self,
        left_spec: Mapping[str, Any],
        right_spec: Mapping[str, Any],
        *,
        together: bool = False,
    ) -> Optional[dict[str, Any]]:
        ok, _ = self.can_fuse_runtime_specs(left_spec, right_spec)
        if not ok:
            self.pairs_skipped += 1
            return None
        self.runtime_pairs_fused += 1
        return {
            "left": {k: v for k, v in left_spec.items() if k in SAFE_BOTH_ARGS},
            "right": {k: v for k, v in right_spec.items() if k in SAFE_BOTH_ARGS},
            "together": bool(together),
        }

    def telemetry_dict(self) -> dict[str, Any]:
        return {
            "bimanual_fuse_enabled": bool(self.cfg.enabled),
            "bimanual_ast_cells_processed": int(self.ast_cells_processed),
            "bimanual_ast_pairs_fused": int(self.ast_pairs_fused),
            "bimanual_runtime_pairs_fused": int(self.runtime_pairs_fused),
            "bimanual_pairs_skipped": int(self.pairs_skipped),
        }
