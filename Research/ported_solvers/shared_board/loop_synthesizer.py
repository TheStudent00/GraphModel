"""Loop & Higher-Order Fold Synthesizer Adapter (`LoopSynthesizerBoardAdapter`).

Provides bounded zero-LLM synthesis of single-iterable and paired-iterable Python folds,
comprehensions, string joins, reductions, and LLM-hinted loop sketches (`HOLE` completion)
over `SharedSolverBoard`, with observational equivalence deduplication, safety AST guards,
Rung-1 negative constraint export/import, and exact `TreeTrimmingRecord` telemetry.
"""

from __future__ import annotations

import ast
import collections.abc
import inspect
import itertools
import json
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .adapters import (
    _collect_excluded_callables,
    _export_synthesized_code,
    _profile_scope_callables,
)
from .board import SharedSolverBoard, canon_json_val, values_match

_UNSAFE_AST_CALLS = frozenset({
    "exec", "eval", "compile", "open", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "input", "breakpoint",
    "exit", "quit", "system", "popen",
})
_ALLOWED_IMPORT_MODS = frozenset({"itertools", "math", "functools", "re", "string"})
_UNSAFE_PROBE_NAMES = frozenset({
    "main", "run", "exit", "quit", "abort", "system", "popen", "exec", "eval",
    "open", "close", "read", "write", "unlink", "remove", "rmdir", "mkdir",
    "makedirs", "chmod", "chown", "kill", "fork", "input", "print", "serve",
    "install", "uninstall", "load_app", "init", "rmtree",
})
_UNIVERSAL_CONSTS: Tuple[Any, ...] = (0, 1, 2, -1, "", " ", ":", "-", "|", ",", "\n", None)
_REP_LIMIT = 5000


def _is_safe_ast(source: str, *, is_expr: bool = True) -> bool:
    """Validate candidate expression or function code for side-effect & repetition safety."""
    try:
        tree = ast.parse(source, mode="eval" if is_expr else "exec")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".", 1)[0] not in _ALLOWED_IMPORT_MODS for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod not in _ALLOWED_IMPORT_MODS:
                return False
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _UNSAFE_AST_CALLS:
                return False
            if isinstance(node.func, ast.Attribute) and node.func.attr in _UNSAFE_AST_CALLS:
                return False
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for side in (node.left, node.right):
                if isinstance(side, ast.Constant) and isinstance(side.value, int) and not isinstance(side.value, bool):
                    if abs(side.value) > _REP_LIMIT:
                        return False
    return True


def _check_rep_safe(tree: ast.AST, env: Dict[str, Any]) -> bool:
    """Reject any `seq * n` multiplication where runtime `abs(n) > 5000`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for a, b in ((node.left, node.right), (node.right, node.left)):
                try:
                    va = eval(compile(ast.Expression(body=a), "<rep>", "eval"), env)
                    vb = eval(compile(ast.Expression(body=b), "<rep>", "eval"), env)
                except Exception:
                    continue
                if isinstance(va, (str, bytes, list, tuple)) and isinstance(vb, int) and not isinstance(vb, bool):
                    if abs(vb) > _REP_LIMIT:
                        return False
    return True


def _safe_eval_expr(
    expr_str: str,
    samples: Sequence[Dict[str, Any]],
    base_ns: Dict[str, Any],
) -> Optional[List[Any]]:
    if not _is_safe_ast(expr_str, is_expr=True):
        return None
    try:
        parsed = ast.parse(expr_str, mode="eval")
        code_obj = compile(parsed, "<loop_body>", "eval")
    except SyntaxError:
        return None
    outs: List[Any] = []
    for smp in samples:
        env = dict(base_ns)
        env["itertools"] = itertools
        env.update(smp)
        if not _check_rep_safe(parsed, env):
            return None
        try:
            outs.append(eval(code_obj, env))
        except Exception:
            return None
    return outs


def _extract_observed_consts(examples: Sequence[Dict[str, Any]]) -> List[Any]:
    seen: Set[Tuple[type, Any]] = set()
    consts: List[Any] = []

    def _add(v: Any) -> None:
        key = (type(v), v)
        if key not in seen:
            seen.add(key)
            consts.append(v)

    def _walk_chars(v: Any, depth: int = 0) -> None:
        if depth > 2:
            return
        if isinstance(v, str):
            for ch in v:
                if ch in ":-|,=_/ ":
                    _add(ch)
        elif isinstance(v, (list, tuple)):
            for item in v[:8]:
                _walk_chars(item, depth + 1)

    def _walk_vals(v: Any, depth: int = 0) -> None:
        if depth > 2:
            return
        if type(v) is int and -20 <= v <= 200:
            _add(v)
        elif isinstance(v, str) and len(v) <= 12:
            _add(v)
        elif isinstance(v, (list, tuple)):
            for item in v[:8]:
                _walk_vals(item, depth + 1)

    # Prioritize 1-char delimiter/space symbols appearing in expected outputs FIRST
    for ex in examples[:8]:
        _walk_chars(ex.get("output"))
    for c in _UNIVERSAL_CONSTS:
        _add(c)
    for ex in examples[:8]:
        _walk_vals(ex.get("output"))
    for ex in examples[:8]:
        for val in (ex.get("inputs") or {}).values():
            _walk_vals(val)
    return consts


def _is_int_nonbool(v: Any) -> bool:
    return type(v) is int


def _is_num_nonbool(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _enumerate_body_exprs(
    elem_vars: List[str],
    extra_params: List[str],
    elem_samples: List[Dict[str, Any]],
    live_namespace: Dict[str, Any],
    excluded_callables: Sequence[str],
    board_partial_exprs: Sequence[str],
    observed_consts: Sequence[Any],
    *,
    fn_name: str = "",
    max_exprs: int = 120,
    deadline: float = 0.0,
) -> Tuple[List[str], Dict[str, int]]:
    """Bottom-up observational equivalence enumerator for inner loop body expressions."""
    samples = elem_samples[:24]
    if not samples or not elem_vars:
        return [], {"dedup_pruned": 0, "err_pruned": 0, "excluded_pruned": 0}

    base_ns = dict(live_namespace)
    base_ns["itertools"] = itertools
    excluded_set = set(excluded_callables)
    seen_sigs: Set[str] = set()
    kept: List[Tuple[str, List[Any], bool]] = []  # (expr, sample_vals, is_const)
    stats = {"dedup_pruned": 0, "err_pruned": 0, "excluded_pruned": 0}

    def _try_add(expr: str, *, is_const: bool = False) -> Optional[Tuple[str, List[Any], bool]]:
        if len(kept) >= max_exprs or (deadline > 0 and time.monotonic() >= deadline):
            return None
        vals = _safe_eval_expr(expr, samples, base_ns)
        if vals is None:
            stats["err_pruned"] += 1
            return None
        sig = json.dumps([canon_json_val(v) for v in vals], sort_keys=True)
        if sig in seen_sigs:
            stats["dedup_pruned"] += 1
            return None
        seen_sigs.add(sig)
        item = (expr, vals, is_const)
        kept.append(item)
        return item

    # Depth 0: elem_vars, extra_params, valid board partial exprs, small constants
    allowed_names = set(elem_vars) | set(extra_params) | set(base_ns.keys())
    for v in elem_vars:
        _try_add(v, is_const=False)
    for p in extra_params:
        _try_add(p, is_const=False)
    for pe in board_partial_exprs:
        try:
            names = {n.id for n in ast.walk(ast.parse(pe, mode="eval")) if isinstance(n, ast.Name)}
        except SyntaxError:
            continue
        if names.issubset(allowed_names) and (names & (set(elem_vars) | set(extra_params))):
            _try_add(pe, is_const=False)
    for c in observed_consts:
        if len(kept) >= max(16, max_exprs // 6):
            break
        if c is None or isinstance(c, (int, str)) and (not isinstance(c, str) or len(c) <= 12):
            _try_add(repr(c), is_const=True)

    # Depth 1: unary transforms on non-constant expressions (primary conversions first!)
    d0_vars = [(e, vs) for e, vs, ic in kept if not ic]
    d1_primary_strs: List[Tuple[str, List[Any]]] = []
    for e, vs in d0_vars:
        if len(kept) >= max_exprs or (deadline > 0 and time.monotonic() >= deadline):
            break
        res_s = _try_add(f"str({e})")
        if res_s is not None:
            d1_primary_strs.append((res_s[0], res_s[1]))
        if all(isinstance(v, str) for v in vs):
            res_st = _try_add(f"{e}.strip()")
            if res_st is not None:
                d1_primary_strs.append((res_st[0], res_st[1]))

    for e, vs in d0_vars:
        if len(kept) >= max_exprs or (deadline > 0 and time.monotonic() >= deadline):
            break
        if all(isinstance(v, (str, list, tuple, dict, set, bytes)) for v in vs):
            _try_add(f"len({e})")
            if all(len(v) >= 1 for v in vs):
                _try_add(f"{e}[0]")
                _try_add(f"{e}[-1]")
            if all(len(v) >= 2 for v in vs):
                _try_add(f"{e}[1]")
        if all(isinstance(v, str) for v in vs):
            for m in ("lstrip", "rstrip", "lower", "upper", "title"):
                _try_add(f"{e}.{m}()")
        if all(_is_num_nonbool(v) for v in vs):
            _try_add(f"abs({e})")
            _try_add(f"int({e})")
        elif all(isinstance(v, str) and v.strip().lstrip("-").isdigit() for v in vs):
            _try_add(f"int({e})")
        _try_add(f"repr({e})")

    # Safe unary callables from live_namespace
    for cname, obj in sorted(base_ns.items()):
        if len(kept) >= max_exprs or (deadline > 0 and time.monotonic() >= deadline):
            break
        if cname.startswith("_") or cname == fn_name or cname in _UNSAFE_PROBE_NAMES:
            continue
        if cname in excluded_set:
            stats["excluded_pruned"] += 1
            continue
        if not callable(obj) or inspect.ismodule(obj) or inspect.isclass(obj):
            continue
        for e, _ in d0_vars[:4]:
            _try_add(f"{cname}({e})")

    # Reserve enough slots for ternary at the end if splitting predicates exist
    ternary_reserve = min(72, max(24, max_exprs // 3))
    bin_cap = max(len(kept) + 24, max_exprs - ternary_reserve)

    # Depth 1-2: string repetition, alignment, concat, arithmetic
    str_items = [(e, vs, ic) for e, vs, ic in kept if all(isinstance(v, str) for v in vs)]
    # Allow Python bool edge values (e.g., True/False) alongside ints when at least one non-bool int appears
    int_items = [
        (e, vs, ic)
        for e, vs, ic in kept
        if all(isinstance(v, int) for v in vs) and any(_is_int_nonbool(v) for v in vs)
    ]
    num_items = [(e, vs, ic) for e, vs, ic in kept if all(_is_num_nonbool(v) for v in vs)]

    # Prioritized int expressions (extra_params/elem_vars before constants; allow up to _REP_LIMIT)
    int_nonconst = [(e, vs) for e, vs, ic in int_items if not ic and all(0 <= abs(v) <= _REP_LIMIT for v in vs)]
    int_widths = int_nonconst + [(e, vs) for e, vs, ic in int_items if ic and all(1 <= v <= 20 for v in vs)]

    # String repetition `s * n` and `s * max(0, n - k)` (only punctuation/space chars!)
    short_str_consts = [
        (e, vs) for e, vs, ic in str_items
        if ic and all(len(v) == 1 and v in ":-|,=_/ *" for v in vs)
    ]
    if not short_str_consts:
        short_str_consts = [(e, vs) for e, vs, ic in str_items if ic and all(1 <= len(v) <= 2 for v in vs)]
    rep_chars_order = sorted(
        short_str_consts,
        key=lambda item: (0 if item[1][0] in ("-", " ", "_", "=", "*") else 1),
    )
    rep_added: List[Tuple[str, List[Any], bool]] = []
    for s_e, _ in rep_chars_order[:4]:
        for n_e, _n_vs in int_nonconst[:3]:
            if len(kept) >= bin_cap or len(rep_added) >= 12:
                break
            for pat in (f"({s_e} * {n_e})", f"({s_e} * max(0, {n_e} - 1))", f"({s_e} * max(0, {n_e} - 2))"):
                res = _try_add(pat)
                if res is not None:
                    rep_added.append(res)

    # String alignment methods (capped so concat & arithmetic always get budget)
    str_nonconst = [(e, vs) for e, vs, ic in str_items if not ic]
    align_count = 0
    for s_e, _ in str_nonconst[:3]:
        for w_e, _ in int_widths[:2]:
            if len(kept) >= bin_cap or align_count >= 12:
                break
            for pat in (
                f"{s_e}.center({w_e})",
                f"{s_e}.ljust({w_e})",
                f"{s_e}.rjust({w_e})",
                f"{s_e}.center({w_e}).rstrip()",
                f"{s_e}.zfill({w_e})",
            ):
                if _try_add(pat) is not None:
                    align_count += 1

    # String concat: prioritize (primary str var/str(var) pairs) and (const + rep / rep + const)
    str_all = [(e, vs, ic) for e, vs, ic in kept if all(isinstance(v, str) for v in vs)]
    str_dyn = [(e, vs) for e, vs, ic in str_all if not ic]
    primary_str_set = {e for e, _ in d0_vars} | {e for e, _ in d1_primary_strs}
    str_dyn_prio = [x for x in str_dyn if x[0] in primary_str_set] + [
        x for x in str_dyn if x[0] not in primary_str_set
    ]
    obs_seps = [
        c for c in observed_consts
        if isinstance(c, str) and len(c) == 1 and c in ":-|,=_/ "
    ][:5] or [":", "-", " ", "=", "_"]

    concat_added: List[Tuple[str, List[Any], bool]] = []
    # 1. Dynamic + dynamic (prioritizing distinct primary vars like a + ':' + str(b))
    for i, (a_e, _) in enumerate(str_dyn_prio[:5]):
        for j, (b_e, _) in enumerate(str_dyn_prio[:5]):
            if i == j:
                continue
            if len(kept) >= bin_cap or len(concat_added) >= 18:
                break
            res = _try_add(f"({a_e} + {b_e})")
            if res is not None:
                concat_added.append(res)
            for sep in obs_seps[:4]:
                if len(kept) >= bin_cap or len(concat_added) >= 18:
                    break
                res2 = _try_add(f"({a_e} + {sep!r} + {b_e})")
                if res2 is not None:
                    concat_added.append(res2)

    # 2. Short constant + rep_added (e.g. ':' + '-' * max(0, w - 1))
    # Prioritize non-space punctuation delimiters distinct from the repeated char
    punct_consts = [x for x in short_str_consts if x[1][0] != " "] or short_str_consts
    rep_concat_added: List[Tuple[str, List[Any], bool]] = []
    for a_e, a_vs, _ in rep_added[:6]:
        rep_ch = a_vs[0][0] if a_vs and isinstance(a_vs[0], str) and a_vs[0] else ""
        for c_e, c_vs in punct_consts[:3]:
            if c_vs and c_vs[0] == rep_ch:
                continue
            if len(kept) >= bin_cap or len(rep_concat_added) >= 12:
                break
            for pat in (f"({c_e} + {a_e})", f"({a_e} + {c_e})"):
                res = _try_add(pat)
                if res is not None:
                    rep_concat_added.append(res)
                    concat_added.append(res)

    # 3. Short constant + dynamic primary & chained const
    for a_e, _ in str_dyn_prio[:4]:
        for c_e, _ in short_str_consts[:3]:
            if len(kept) >= bin_cap or len(concat_added) >= 40:
                break
            for pat in (f"({c_e} + {a_e})", f"({a_e} + {c_e})"):
                res = _try_add(pat)
                if res is not None:
                    concat_added.append(res)
    for a_e, _, _ in rep_concat_added[:8]:
        for c_e, _ in short_str_consts[:2]:
            if len(kept) >= bin_cap or len(concat_added) >= 44:
                break
            res = _try_add(f"({a_e} + {c_e})")
            if res is not None:
                rep_concat_added.append(res)

    # Arithmetic on numeric expressions
    num_nonconst = [(e, vs) for e, vs, ic in num_items if not ic]
    num_pool = num_nonconst[:4] + [(e, vs) for e, vs, ic in num_items if ic][:4]
    arith_cnt = 0
    for a_e, _ in num_nonconst[:4]:
        for b_e, b_vs in num_pool:
            if a_e == b_e:
                continue
            if len(kept) >= bin_cap or arith_cnt >= 16:
                break
            for op in ("+", "-", "*"):
                if _try_add(f"({a_e} {op} {b_e})") is not None:
                    arith_cnt += 1
            if all(v != 0 for v in b_vs) and _try_add(f"({a_e} // {b_e})") is not None:
                arith_cnt += 1
            for fn in ("max", "min"):
                if _try_add(f"{fn}({a_e}, {b_e})") is not None:
                    arith_cnt += 1

    # Bounded 1-level ternary (`e1 if cond else e2`) over type-compatible pools
    conds: List[str] = []
    for v in elem_vars:
        cand_preds = [
            f"{v} is None", f"not {v}", f"{v} == ''", f"isinstance({v}, str)",
            f"{v} > 0", f"{v} < 0",
            f"{v} == 'left'", f"{v} == 'right'", f"{v} == 'center'", f"{v} == 'decimal'",
        ]
        for smp in samples[:6]:
            sv = smp.get(v)
            if isinstance(sv, str) and 1 <= len(sv) <= 10:
                p_str = f"{v} == {sv!r}"
                if p_str not in cand_preds:
                    cand_preds.append(p_str)
        for p_expr in cand_preds:
            p_vals = _safe_eval_expr(p_expr, samples, base_ns)
            if p_vals is not None and len({bool(x) for x in p_vals}) == 2:
                conds.append(p_expr)

    if conds:
        tern_seed = rep_concat_added[:12] + concat_added[:6] + rep_added[:6]
        seen_t: Set[str] = set()
        str_tern_pool: List[str] = []
        for e, _, _ in tern_seed:
            if e not in seen_t:
                seen_t.add(e)
                str_tern_pool.append(e)
        for e, vs, ic in kept:
            if not ic and e not in seen_t and all(isinstance(v, str) for v in vs):
                seen_t.add(e)
                str_tern_pool.append(e)
                if len(str_tern_pool) >= 16:
                    break
        str_tern_pool.extend([e for e, _ in short_str_consts[:2] if e not in seen_t])
        num_tern_pool = [e for e, _ in num_nonconst[:6]] + [
            e for e, _, ic in num_items if ic
        ][:3]
        for cond in conds[:4]:
            for pool in (str_tern_pool[:10], num_tern_pool[:8]):
                for i, e1 in enumerate(pool):
                    for j, e2 in enumerate(pool):
                        if i == j:
                            continue
                        if len(kept) >= max_exprs or (deadline > 0 and time.monotonic() >= deadline):
                            break
                        _try_add(f"({e1} if {cond} else {e2})")
                    if len(kept) >= max_exprs or (deadline > 0 and time.monotonic() >= deadline):
                        break

    return [e for e, _, _ in kept[:max_exprs]], stats


def _extract_loop_vars(loop_var: str) -> List[str]:
    clean = loop_var.strip()
    if (clean.startswith("(") and clean.endswith(")")) or (clean.startswith("[") and clean.endswith("]")):
        clean = clean[1:-1]
    vars_out = [p.strip() for p in clean.split(",") if p.strip().isidentifier()]
    return vars_out


def _extract_for_from_template(template_code: str) -> Tuple[str, str]:
    """Extract `(loop_var, iterator_expr)` from the first `for` loop in `template_code`."""
    try:
        tree = ast.parse(template_code)
    except SyntaxError:
        return "", ""
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            return ast.unparse(node.target), ast.unparse(node.iter)
    return "", ""


def _collect_iter_samples(
    iterator_expr: str,
    elem_vars: List[str],
    extra_params: List[str],
    examples: Sequence[Dict[str, Any]],
    live_namespace: Dict[str, Any],
    *,
    max_samples: int = 24,
) -> Tuple[List[Dict[str, Any]], int]:
    """Evaluate `iterator_expr` on ALL verified examples and sample round-robin across them.

    Round-robin sampling prevents observational-equivalence deduplication from starving when
    early seed examples all share a degenerate property (e.g. `len(x) >= colwidth` making
    `x.center(colwidth)` indistinguishable from `x` on examples 0..3 alone).
    """
    if not iterator_expr or not elem_vars or not _is_safe_ast(iterator_expr, is_expr=True):
        return [], 0
    try:
        code_obj = compile(iterator_expr, "<loop_iter>", "eval")
    except SyntaxError:
        return [], 0

    per_ex_rows: List[List[Dict[str, Any]]] = []
    ok_cnt = 0
    for ex in examples:
        env = dict(live_namespace)
        env["itertools"] = itertools
        env.update(ex["inputs"])
        try:
            it_val = list(eval(code_obj, env))
        except Exception:
            continue
        ok_cnt += 1
        extra_env = {p: ex["inputs"].get(p) for p in extra_params if p in ex["inputs"]}
        ex_rows: List[Dict[str, Any]] = []
        for item in it_val[:max_samples]:
            if len(elem_vars) == 1:
                ex_rows.append({elem_vars[0]: item, **extra_env})
            else:
                try:
                    unpacked = list(item)
                except TypeError:
                    continue
                if len(unpacked) != len(elem_vars):
                    continue
                row = {v: val for v, val in zip(elem_vars, unpacked)}
                row.update(extra_env)
                ex_rows.append(row)
        if ex_rows:
            per_ex_rows.append(ex_rows)

    samples: List[Dict[str, Any]] = []
    if per_ex_rows:
        depth = 0
        while len(samples) < max_samples:
            added_any = False
            for rows in per_ex_rows:
                if depth < len(rows):
                    samples.append(rows[depth])
                    added_any = True
                    if len(samples) >= max_samples:
                        break
            if not added_any:
                break
            depth += 1
    return samples, ok_cnt


def _instantiate_sketch_code(
    board: SharedSolverBoard,
    sketch: Dict[str, Any],
    body_expr: str,
    iterator_expr: str,
    loop_var: str,
) -> Optional[str]:
    template_code = str(sketch.get("template_code") or "").strip()
    combine_expr = str(sketch.get("combine_expr") or "").strip()
    acc_init = str(sketch.get("accumulator_init") or "").strip()

    if template_code and re.search(r"\bHOLE\b", template_code):
        code = re.sub(r"\bHOLE\b", body_expr, template_code)
        if not re.search(r"^\s*(async\s+)?def\s+", code, flags=re.MULTILINE):
            indented = "\n".join("    " + ln if ln.strip() else "" for ln in code.splitlines())
            code = f"{board.signature}\n{indented}"
    elif combine_expr and re.search(r"\bHOLE\b", combine_expr):
        filled = re.sub(r"\bHOLE\b", body_expr, combine_expr)
        if "for " in filled:
            code = f"{board.signature}\n    return {filled}"
        else:
            code = (
                f"{board.signature}\n"
                f"    items = [{body_expr} for {loop_var} in {iterator_expr}]\n"
                f"    return {filled}"
            )
    elif combine_expr in ("", "list", "[]"):
        code = f"{board.signature}\n    return [{body_expr} for {loop_var} in {iterator_expr}]"
    elif combine_expr == "tuple":
        code = f"{board.signature}\n    return tuple({body_expr} for {loop_var} in {iterator_expr})"
    elif combine_expr in ("sum", "max", "min", "any", "all"):
        code = f"{board.signature}\n    return {combine_expr}({body_expr} for {loop_var} in {iterator_expr})"
    elif ".join" in combine_expr:
        if combine_expr.endswith(".join"):
            code = f"{board.signature}\n    return {combine_expr}({body_expr} for {loop_var} in {iterator_expr})"
        else:
            code = (
                f"{board.signature}\n"
                f"    items = [{body_expr} for {loop_var} in {iterator_expr}]\n"
                f"    return {combine_expr.replace('acc', 'items')}"
            )
    elif "items" in combine_expr or "acc" in combine_expr:
        init_line = f"    acc = {acc_init}\n" if acc_init and "acc" in combine_expr else ""
        comb = combine_expr.replace("acc", "items") if not init_line else combine_expr
        code = (
            f"{board.signature}\n"
            f"{init_line}"
            f"    items = [{body_expr} for {loop_var} in {iterator_expr}]\n"
            f"    return {comb}"
        )
    else:
        code = (
            f"{board.signature}\n"
            f"    items = [{body_expr} for {loop_var} in {iterator_expr}]\n"
            f"    return {combine_expr}"
        )

    if "itertools." in code and "import itertools" not in code:
        code = "import itertools\n" + code
    if not _is_safe_ast(code, is_expr=False):
        return None
    return code


def _eval_candidate_code(
    code: str,
    fn_name: str,
    examples: Sequence[Dict[str, Any]],
    live_namespace: Dict[str, Any],
) -> int:
    """Return count of `examples` solved by `code` (0 on compile/exec/runtime error)."""
    if not _is_safe_ast(code, is_expr=False):
        return 0
    ns = dict(live_namespace)
    ns.setdefault("itertools", itertools)
    try:
        exec(compile(ast.parse(code), "<loop_cand>", "exec"), ns)
    except Exception:
        return 0
    fn = ns.get(fn_name)
    if not callable(fn):
        return 0
    solved = 0
    for ex in examples:
        try:
            got = fn(**ex["inputs"])
            if values_match(got, ex["output"]):
                solved += 1
        except Exception:
            continue
    return solved


def _infer_target_type(examples: Sequence[Dict[str, Any]]) -> str:
    types_seen = {type(ex["output"]).__name__ for ex in examples}
    if types_seen <= {"int", "float"} and "bool" not in types_seen:
        return "num"
    if len(types_seen) == 1:
        return next(iter(types_seen))
    return "any"


def _is_general_iterable(v: Any) -> bool:
    """True for general Python iterables (list, tuple, set, dict, str, custom Iterable) excluding raw bytes."""
    return isinstance(v, collections.abc.Iterable) and not isinstance(v, (bytes, bytearray))


def _iterable_len_safe(v: Any) -> int:
    if isinstance(v, collections.abc.Sized):
        try:
            return len(v)
        except Exception:
            return 0
    if _is_general_iterable(v):
        try:
            return len(list(itertools.islice(v, 64)))
        except Exception:
            return 0
    return 0


def _candidate_seps(
    examples: Sequence[Dict[str, Any]],
    extra_params: Sequence[str],
    seq_param: Optional[str] = None,
) -> List[str]:
    seps: List[str] = []
    seen: Set[str] = set()

    def _add(s: str) -> None:
        if s not in seen:
            seen.add(s)
            seps.append(s)

    # Infer scalar/separator helper types from non-empty collection examples first so
    # edge inputs on empty-collection cases (e.g., spacing=None when cols=[]) never block valid folds.
    non_empty_examples: List[Dict[str, Any]] = []
    if seq_param:
        non_empty_examples = [
            ex for ex in examples if _iterable_len_safe((ex.get("inputs") or {}).get(seq_param)) > 0
        ]
    active_examples = non_empty_examples or list(examples)

    for p in extra_params:
        vals_active = [ex["inputs"].get(p) for ex in active_examples]
        vals_all = [ex["inputs"].get(p) for ex in examples]
        if vals_active and all(isinstance(v, str) for v in vals_active):
            _add(p)
        elif vals_active and all(isinstance(v, int) for v in vals_active) and (
            any(_is_int_nonbool(v) for v in vals_active) or any(_is_int_nonbool(v) for v in vals_all)
        ):
            _add(f"(' ' * {p})")

    outputs = [str(ex["output"]) for ex in examples if isinstance(ex.get("output"), str)]
    for lit in (", ", " ", "\n", "|", "-", "/", ",", ""):
        if lit and any(lit in out for out in outputs):
            _add(repr(lit))
    for lit in ("", " ", "\n", ",", ", ", "|", "-", "/"):
        _add(repr(lit))
    return seps


class LoopSynthesizerBoardAdapter:
    """Zero-LLM mechanical loop/fold + LLM-sketch hole synthesizer over `SharedSolverBoard`."""

    name = "loop_synthesizer"

    def _build_mode_a_skeletons(
        self,
        board: SharedSolverBoard,
        examples: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Generate prioritized single-iterable and paired-iterable skeletons."""
        prim_iters: List[str] = []
        for p in board.param_names:
            vals = [ex["inputs"].get(p) for ex in examples]
            iter_vals = [v for v in vals if _is_general_iterable(v)]
            non_str_non_empty = any(
                _is_general_iterable(v) and not isinstance(v, str) and _iterable_len_safe(v) > 0
                for v in vals
            )
            if len(iter_vals) == len(vals) and non_str_non_empty:
                prim_iters.append(p)
            elif len(vals) > 0 and non_str_non_empty and all(
                _is_general_iterable(v) for v in vals if v is not None
            ) and len(iter_vals) >= max(1, (len(vals) + 1) // 2):
                # Duck-typed fallback when majority & all non-None examples are iterables
                prim_iters.append(p)

        tgt_type = _infer_target_type(examples)
        if not prim_iters and tgt_type in ("list", "tuple", "str"):
            for p in board.param_names:
                vals = [ex["inputs"].get(p) for ex in examples]
                if all(isinstance(v, str) for v in vals) and any(len(v) > 0 for v in vals):
                    prim_iters.append(p)

        if not prim_iters:
            return []

        skeletons: List[Dict[str, Any]] = []
        elem_preds = (
            "x", "bool(x)", "x is not None", "x != ''", "x.strip()",
            "x > 0", "x >= 0", "x < 0", "x % 2 == 0", "x % 2 != 0",
            "isinstance(x, str)", "isinstance(x, int)",
        )

        # Single-iterable skeletons
        for seq_p in prim_iters:
            extra_p = [p for p in board.param_names if p != seq_p]
            needs_filter = any(
                isinstance(ex["output"], (list, tuple))
                and isinstance(ex["inputs"].get(seq_p), (list, tuple, str))
                and len(ex["output"]) < len(ex["inputs"][seq_p])
                for ex in examples
            )
            if tgt_type in ("list", "any"):
                skeletons.append({
                    "skel_id": f"single_list:{seq_p}",
                    "iterator_expr": seq_p,
                    "elem_vars": ["x"],
                    "extra_params": extra_p,
                    "template": f"{board.signature}\n    return [HOLE for x in {seq_p}]",
                })
                if needs_filter:
                    for pred in elem_preds:
                        skeletons.append({
                            "skel_id": f"single_list_if:{seq_p}:{pred}",
                            "iterator_expr": seq_p,
                            "elem_vars": ["x"],
                            "extra_params": extra_p,
                            "template": f"{board.signature}\n    return [HOLE for x in {seq_p} if {pred}]",
                        })
            if tgt_type in ("tuple", "any"):
                skeletons.append({
                    "skel_id": f"single_tuple:{seq_p}",
                    "iterator_expr": seq_p,
                    "elem_vars": ["x"],
                    "extra_params": extra_p,
                    "template": f"{board.signature}\n    return tuple(HOLE for x in {seq_p})",
                })
            if tgt_type in ("str", "any"):
                for sep in _candidate_seps(examples, extra_p, seq_param=seq_p):
                    skeletons.append({
                        "skel_id": f"single_join:{seq_p}:{sep}",
                        "iterator_expr": seq_p,
                        "elem_vars": ["x"],
                        "extra_params": extra_p,
                        "template": f"{board.signature}\n    return {sep}.join(HOLE for x in {seq_p})",
                    })
                    skeletons.append({
                        "skel_id": f"single_join_rstrip:{seq_p}:{sep}",
                        "iterator_expr": seq_p,
                        "elem_vars": ["x"],
                        "extra_params": extra_p,
                        "template": f"{board.signature}\n    return {sep}.join(HOLE for x in {seq_p}).rstrip()",
                    })
            if tgt_type == "num":
                for red, default_sfx in (("sum", ""), ("max", ", default=0"), ("min", ", default=0")):
                    arg = f"(HOLE for x in {seq_p})" if not default_sfx else f"(HOLE for x in {seq_p}){default_sfx}"
                    skeletons.append({
                        "skel_id": f"single_{red}:{seq_p}",
                        "iterator_expr": seq_p,
                        "elem_vars": ["x"],
                        "extra_params": extra_p,
                        "template": f"{board.signature}\n    return {red}({arg})",
                    })
                for pred in elem_preds:
                    skeletons.append({
                        "skel_id": f"single_count:{seq_p}:{pred}",
                        "iterator_expr": seq_p,
                        "elem_vars": ["x"],
                        "extra_params": extra_p,
                        "template": f"{board.signature}\n    return len([x for x in {seq_p} if {pred}])",
                        "fixed_code": f"{board.signature}\n    return len([x for x in {seq_p} if {pred}])",
                    })
            if tgt_type == "bool":
                for red in ("any", "all"):
                    for pred in elem_preds:
                        skeletons.append({
                            "skel_id": f"single_{red}:{seq_p}:{pred}",
                            "iterator_expr": seq_p,
                            "elem_vars": ["x"],
                            "extra_params": extra_p,
                            "template": f"{board.signature}\n    return {red}({pred} for x in {seq_p})",
                            "fixed_code": f"{board.signature}\n    return {red}({pred} for x in {seq_p})",
                        })

        # Paired-iterable skeletons
        if len(prim_iters) >= 2:
            for i in range(len(prim_iters)):
                for j in range(i + 1, len(prim_iters)):
                    s1, s2 = prim_iters[i], prim_iters[j]
                    extra_p = [p for p in board.param_names if p not in (s1, s2)]
                    diff_lens = any(
                        _iterable_len_safe(ex["inputs"].get(s1)) != _iterable_len_safe(ex["inputs"].get(s2))
                        for ex in examples
                    )
                    iter_specs: List[Tuple[str, str]] = []
                    if diff_lens:
                        for fill in ("''", "0", "None"):
                            iter_specs.append((f"zip_longest:{fill}", f"itertools.zip_longest({s1}, {s2}, fillvalue={fill})"))
                    iter_specs.append(("zip", f"zip({s1}, {s2})"))
                    if not diff_lens:
                        for fill in ("''", "0", "None"):
                            iter_specs.append((f"zip_longest:{fill}", f"itertools.zip_longest({s1}, {s2}, fillvalue={fill})"))

                    for ikind, iexpr in iter_specs:
                        pfx = "import itertools\n" if "itertools." in iexpr else ""
                        if tgt_type in ("list", "any"):
                            skeletons.append({
                                "skel_id": f"pair_list:{s1},{s2}:{ikind}",
                                "iterator_expr": iexpr,
                                "elem_vars": ["a", "b"],
                                "extra_params": extra_p,
                                "template": f"{pfx}{board.signature}\n    return [HOLE for a, b in {iexpr}]",
                            })
                        if tgt_type in ("tuple", "any"):
                            skeletons.append({
                                "skel_id": f"pair_tuple:{s1},{s2}:{ikind}",
                                "iterator_expr": iexpr,
                                "elem_vars": ["a", "b"],
                                "extra_params": extra_p,
                                "template": f"{pfx}{board.signature}\n    return tuple(HOLE for a, b in {iexpr})",
                            })
                        if tgt_type in ("str", "any"):
                            for sep in _candidate_seps(examples, extra_p, seq_param=s1)[:6]:
                                skeletons.append({
                                    "skel_id": f"pair_join:{s1},{s2}:{ikind}:{sep}",
                                    "iterator_expr": iexpr,
                                    "elem_vars": ["a", "b"],
                                    "extra_params": extra_p,
                                    "template": f"{pfx}{board.signature}\n    return {sep}.join(HOLE for a, b in {iexpr})",
                                })
                        if tgt_type == "num":
                            for red in ("sum", "max", "min"):
                                skeletons.append({
                                    "skel_id": f"pair_{red}:{s1},{s2}:{ikind}",
                                    "iterator_expr": iexpr,
                                    "elem_vars": ["a", "b"],
                                    "extra_params": extra_p,
                                    "template": f"{pfx}{board.signature}\n    return {red}(HOLE for a, b in {iexpr})",
                                })
        return skeletons

    def run_step(
        self,
        board: SharedSolverBoard,
        cycle: int,
        timeout_s: float = 5.0,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        deadline = t0 + max(0.5, float(timeout_s))
        reused_profs, _ = _profile_scope_callables(board, self.name, cycle)
        excluded, imported_neg_ids = _collect_excluded_callables(board, self.name, cycle)

        examples = list(board.verified_examples)
        n_ex = len(examples)
        exported_terms: List[str] = []
        pruned_by_board = 0
        pruned_during_search = 0
        evaluated_candidates = 0
        newly_refuted_branches = 0
        unexplored_candidates = 0
        unresolved_sketches = 0
        obs_consts = _extract_observed_consts(examples)
        board_partial_exprs = [pt.expr_python for pt in board.partial_terms.values()]

        def _finish(
            *,
            solved_active: bool,
            code: str,
            surviving_frontier: int,
            notes: str,
            extra_diag: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            initial_candidates = pruned_by_board + pruned_during_search + surviving_frontier
            trim_rec = board.record_tree_trimming(
                self.name,
                cycle,
                initial_candidates=max(initial_candidates, 0),
                pruned_by_board=pruned_by_board,
                pruned_during_search=pruned_during_search,
                surviving_frontier=surviving_frontier,
                notes=notes,
            )
            return {
                "solver": self.name,
                "solved_active": solved_active,
                "code": code,
                "exported_terms": exported_terms,
                "imported_neg_ids": imported_neg_ids,
                "reused_profiles": reused_profs,
                "tree_trimming": trim_rec.to_dict(),
                "diagnostics": {"mode": notes, **(extra_diag or {})},
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        if not examples:
            return _finish(solved_active=False, code="", surviving_frontier=0, notes="no_examples")

        # ------------------------------------------------------------------
        # Mode B FIRST: LLM-hinted `loop_sketches` in `board.metadata`
        # Reserve at least 45% of step budget for Mode A so LLM sketches never starve Mode A.
        # ------------------------------------------------------------------
        mode_b_deadline = min(deadline - 0.15, t0 + max(0.6, (deadline - t0) * 0.55))
        sketches = list(board.metadata.get("loop_sketches") or [])
        falsified_negs = board.get_negative_constraints(kinds=["falsified_loop_sketch"])
        blocked_by_id = {str(nc.payload.get("sketch_id")): nc for nc in falsified_negs if nc.payload.get("sketch_id")}
        blocked_by_sig = {str(nc.payload.get("sketch_sig")): nc for nc in falsified_negs if nc.payload.get("sketch_sig")}
        blocked_by_fp = {str(nc.payload.get("fingerprint")): nc for nc in falsified_negs if nc.payload.get("fingerprint")}

        for idx, sk in enumerate(sketches):
            if time.monotonic() >= mode_b_deadline:
                break
            if not isinstance(sk, dict):
                continue
            sketch_id = str(sk.get("sketch_id") or f"sketch_{idx}")
            iterator_expr = str(sk.get("iterator_expr") or "").strip()
            loop_var = str(sk.get("loop_var") or "").strip()
            acc_init = str(sk.get("accumulator_init") or "").strip()
            combine_expr = str(sk.get("combine_expr") or "").strip()
            template_code = str(sk.get("template_code") or "").strip()
            sketch_fp = str(sk.get("fingerprint") or "").strip()
            sketch_sig = f"{iterator_expr}|{loop_var}|{acc_init}|{combine_expr}|{template_code}"

            matched_nc = (
                blocked_by_id.get(sketch_id)
                or blocked_by_sig.get(sketch_sig)
                or (blocked_by_fp.get(sketch_fp) if sketch_fp else None)
            )
            if matched_nc is not None:
                saved_sz = int(matched_nc.payload.get("body_space_size") or 16)
                pruned_by_board += saved_sz
                if matched_nc.constraint_id not in imported_neg_ids:
                    imported_neg_ids.append(matched_nc.constraint_id)
                board.log_handoff(
                    cycle,
                    self.name,
                    "import",
                    "negative_constraint:falsified_loop_sketch",
                    f"skipped falsified loop sketch {sketch_id} (pruned {saved_sz})",
                    [matched_nc.constraint_id],
                )
                continue

            if (not iterator_expr or not loop_var) and template_code:
                t_var, t_iter = _extract_for_from_template(template_code)
                loop_var = loop_var or t_var
                iterator_expr = iterator_expr or t_iter

            elem_vars = _extract_loop_vars(loop_var)
            extra_params = [p for p in board.param_names if p not in elem_vars]
            elem_samples, ok_iters = _collect_iter_samples(
                iterator_expr, elem_vars, extra_params, examples, board.live_namespace
            )
            if ok_iters == 0 or not elem_samples:
                unresolved_sketches += 1
                pruned_during_search += 16
                board.export_negative_constraint(
                    "falsified_loop_sketch",
                    self.name,
                    cycle,
                    f"loop sketch {sketch_id} iterator {iterator_expr!r} failed on all {n_ex} examples",
                    {
                        "sketch_id": sketch_id,
                        "sketch_sig": sketch_sig,
                        "iterator_expr": iterator_expr,
                        "loop_var": loop_var,
                        "accumulator_init": acc_init,
                        "combine_expr": combine_expr,
                        "fingerprint": str(sk.get("fingerprint") or ""),
                        "reason": "iterator_error",
                        "body_space_size": 16,
                    },
                )
                continue

            bodies, enum_stats = _enumerate_body_exprs(
                elem_vars,
                extra_params,
                elem_samples,
                board.live_namespace,
                excluded,
                board_partial_exprs,
                obs_consts,
                fn_name=board.fn_name,
                max_exprs=140,
                deadline=mode_b_deadline,
            )
            pruned_by_board += enum_stats["excluded_pruned"]
            pruned_during_search += enum_stats["dedup_pruned"] + enum_stats["err_pruned"]

            best_code = ""
            best_solved = 0
            sketch_evals = 0
            sketch_exhausted = True
            for b_idx, body_expr in enumerate(bodies):
                if time.monotonic() >= mode_b_deadline:
                    sketch_exhausted = False
                    unexplored_candidates += max(0, len(bodies) - b_idx)
                    break
                cand_code = _instantiate_sketch_code(board, sk, body_expr, iterator_expr, loop_var)
                if not cand_code:
                    pruned_during_search += 1
                    continue
                sketch_evals += 1
                evaluated_candidates += 1
                solved = _eval_candidate_code(cand_code, board.fn_name, examples, board.live_namespace)
                if solved == n_ex:
                    tid = _export_synthesized_code(board, cand_code, self.name, cycle)
                    if tid:
                        exported_terms.append(tid)
                    return _finish(
                        solved_active=True,
                        code=cand_code,
                        surviving_frontier=1,
                        notes=f"solved_via_loop_sketch:{sketch_id}",
                        extra_diag={"sketch_id": sketch_id, "body_expr": body_expr},
                    )
                pruned_during_search += 1
                if solved > best_solved:
                    best_solved = solved
                    best_code = cand_code

            if best_solved > 0 and best_code:
                tid = _export_synthesized_code(board, best_code, self.name, cycle)
                if tid:
                    exported_terms.append(tid)
            if sketch_exhausted:
                newly_refuted_branches += 1
            body_space_size = max(1, len(bodies) + enum_stats["dedup_pruned"] + enum_stats["err_pruned"])
            board.export_negative_constraint(
                "falsified_loop_sketch",
                self.name,
                cycle,
                f"loop sketch {sketch_id} refuted across {body_space_size} bodies (best={best_solved}/{n_ex})",
                {
                    "sketch_id": sketch_id,
                    "sketch_sig": sketch_sig,
                    "iterator_expr": iterator_expr,
                    "loop_var": loop_var,
                    "accumulator_init": acc_init,
                    "combine_expr": combine_expr,
                    "fingerprint": str(sk.get("fingerprint") or ""),
                    "reason": "no_body_matched_all_examples",
                    "body_space_size": body_space_size,
                    "best_solved": best_solved,
                    "total_examples": n_ex,
                },
            )

        # ------------------------------------------------------------------
        # Mode A: Pure Mechanical Single- & Paired-Iterable Higher-Order Folds
        # Re-open Mode A whenever new examples, partial terms, predicates, or callable profiles arrive.
        # ------------------------------------------------------------------
        if (deadline - time.monotonic()) > 0.3:
            skeletons = self._build_mode_a_skeletons(board, examples)
            board_sig = (
                n_ex,
                len(board.partial_terms),
                len(board.predicates),
                len(board.callable_profiles),
            )
            skel_negs = board.get_negative_constraints(kinds=["falsified_loop_skeleton"])
            blocked_skels = {
                str(nc.payload.get("skel_id")): nc
                for nc in skel_negs
                if nc.payload.get("skel_id")
                and int(nc.payload.get("num_examples", -1)) == board_sig[0]
                and int(nc.payload.get("num_partials", board_sig[1])) == board_sig[1]
                and int(nc.payload.get("num_predicates", board_sig[2])) == board_sig[2]
                and int(nc.payload.get("num_profiles", board_sig[3])) == board_sig[3]
            }

            body_cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[List[str], Dict[str, int]]] = {}
            best_a_code = ""
            best_a_solved = 0

            for skel in skeletons:
                if time.monotonic() >= deadline - 0.1:
                    break
                skel_id = skel["skel_id"]
                if skel_id in blocked_skels:
                    nc_s = blocked_skels[skel_id]
                    saved_sz = int(nc_s.payload.get("body_space_size") or 8)
                    pruned_by_board += saved_sz
                    if nc_s.constraint_id not in imported_neg_ids:
                        imported_neg_ids.append(nc_s.constraint_id)
                    continue

                if "fixed_code" in skel:
                    evaluated_candidates += 1
                    solved = _eval_candidate_code(skel["fixed_code"], board.fn_name, examples, board.live_namespace)
                    if solved == n_ex:
                        tid = _export_synthesized_code(board, skel["fixed_code"], self.name, cycle)
                        if tid:
                            exported_terms.append(tid)
                        return _finish(
                            solved_active=True,
                            code=skel["fixed_code"],
                            surviving_frontier=1,
                            notes="solved_via_mechanical_fold",
                            extra_diag={"skel_id": skel_id},
                        )
                    pruned_during_search += 1
                    newly_refuted_branches += 1
                    if solved > best_a_solved:
                        best_a_solved = solved
                        best_a_code = skel["fixed_code"]
                    board.export_negative_constraint(
                        "falsified_loop_skeleton",
                        self.name,
                        cycle,
                        f"skeleton {skel_id} failed on {n_ex} examples",
                        {
                            "skel_id": skel_id,
                            "num_examples": board_sig[0],
                            "num_partials": board_sig[1],
                            "num_predicates": board_sig[2],
                            "num_profiles": board_sig[3],
                            "body_space_size": 1,
                        },
                    )
                    continue

                cache_key = (skel["iterator_expr"], tuple(skel["elem_vars"]))
                if cache_key not in body_cache:
                    elem_samples, ok_iters = _collect_iter_samples(
                        skel["iterator_expr"],
                        skel["elem_vars"],
                        skel["extra_params"],
                        examples,
                        board.live_namespace,
                    )
                    if ok_iters == 0 or not elem_samples:
                        body_cache[cache_key] = ([], {"dedup_pruned": 0, "err_pruned": 1, "excluded_pruned": 0})
                    else:
                        bodies, estats = _enumerate_body_exprs(
                            skel["elem_vars"],
                            skel["extra_params"],
                            elem_samples,
                            board.live_namespace,
                            excluded,
                            board_partial_exprs,
                            obs_consts,
                            fn_name=board.fn_name,
                            max_exprs=100,
                            deadline=deadline - 0.1,
                        )
                        pruned_by_board += estats["excluded_pruned"]
                        pruned_during_search += estats["dedup_pruned"] + estats["err_pruned"]
                        body_cache[cache_key] = (bodies, estats)

                bodies, estats = body_cache[cache_key]
                exhausted_all_bodies = True
                for b_idx, body_expr in enumerate(bodies):
                    if time.monotonic() >= deadline - 0.05:
                        exhausted_all_bodies = False
                        unexplored_candidates += max(0, len(bodies) - b_idx)
                        break
                    cand_code = skel["template"].replace("HOLE", body_expr)
                    evaluated_candidates += 1
                    solved = _eval_candidate_code(cand_code, board.fn_name, examples, board.live_namespace)
                    if solved == n_ex:
                        tid = _export_synthesized_code(board, cand_code, self.name, cycle)
                        if tid:
                            exported_terms.append(tid)
                        return _finish(
                            solved_active=True,
                            code=cand_code,
                            surviving_frontier=1,
                            notes="solved_via_mechanical_fold",
                            extra_diag={"skel_id": skel_id, "body_expr": body_expr},
                        )
                    pruned_during_search += 1
                    if solved > best_a_solved:
                        best_a_solved = solved
                        best_a_code = cand_code

                if exhausted_all_bodies:
                    newly_refuted_branches += 1
                    board.export_negative_constraint(
                        "falsified_loop_skeleton",
                        self.name,
                        cycle,
                        f"skeleton {skel_id} exhausted {len(bodies)} bodies on {n_ex} examples",
                        {
                            "skel_id": skel_id,
                            "num_examples": board_sig[0],
                            "num_partials": board_sig[1],
                            "num_predicates": board_sig[2],
                            "num_profiles": board_sig[3],
                            "body_space_size": max(1, len(bodies)),
                        },
                    )

            if best_a_solved > 0 and best_a_code:
                tid = _export_synthesized_code(board, best_a_code, self.name, cycle)
                if tid:
                    exported_terms.append(tid)

        # Failed evaluated bodies are counted honestly under pruned_during_search above;
        # surviving_frontier tracks only genuinely unexplored bodies + branches explored this cycle
        # (which drop to 0 on the next cycle once pruned_by_board eliminates them).
        surviving = unexplored_candidates + unresolved_sketches + newly_refuted_branches
        return _finish(
            solved_active=False,
            code="",
            surviving_frontier=surviving,
            notes="unsolved_loop_search",
            extra_diag={"evaluated_candidates": evaluated_candidates},
        )
