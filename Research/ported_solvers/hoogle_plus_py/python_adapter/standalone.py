"""Uniform standalone operational entrypoint for literal Hoogle+ / TYGAR on Python tasks.

Provides `solve_python_task(task_spec, timeout_s=20.0) -> dict`:
  - Strictly consumes ONLY public task metadata (`fn_name`, `param_names`, `signature`,
    `one_hop_context`, `verified_train_io` / `train_io`, `package`). NEVER reads
    `verified_heldout_io` or `gold_code`.
  - Explicitly blocks the target function (`fn_name`) from ever being reflected into the
    Hoogle+ component environment (zero self-cheating).
  - Reflects 1-hop context callables, compiled regexes, imported module callables,
    observed constants, and type-matched Python builtins/methods with full Union/Optional/
    default/kwonly/*args overload expansion audited by `PythonCoverageRecorder`.
  - Runs literal Hoogle+ / TYGAR (`synthesize` + `run_python_checks` + `FilterTest`)
    in a streaming producer-consumer loop with strict wall-clock `timeout_s` and immediate
    early-stop on the first oracle-verified solution.
"""

from __future__ import annotations

import ast
import datetime
import inspect
import operator
import re
import threading
import time
from queue import Empty, Queue
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from ..hoogle_plus.checker import run_python_checks
from ..hoogle_plus.synthesize import synthesize
from ..synquid.program import add_poly_variable
from ..types.environment import Environment, empty_env
from ..types.experiments import (
    CloseStatusKind,
    CoalesceStrategy,
    MesgClose,
    MesgP,
    RefineStrategy,
    SearchParams,
)
from ..types.filtering import empty_filter_state
from ..types.program import RProgram
from ..types.type import Monotype, RType
from .coverage_gate import PythonCoverageRecorder
from .python_emitter import compile_program_to_callable
from .python_env import (
    PythonSynthesisProblem,
    build_python_goal,
    dt,
    fn_type,
    python_annotation_to_rtype,
    python_value_to_rtype,
    quantify_free_vars,
    register_python_callable,
    tv,
)


def decode_dataset_val(raw: Any) -> Any:
    """Decode JSON-serialized Python dataset values (tuple, bytes, set, frozenset, dict)."""
    if raw is None or isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, list):
        return [decode_dataset_val(x) for x in raw]
    if isinstance(raw, dict):
        t = raw.get("__type__")
        if t == "float_special":
            return float(str(raw.get("val", "nan")))
        if t == "complex":
            return complex(float(raw["real"]), float(raw["imag"]))
        if t == "tuple":
            return tuple(decode_dataset_val(x) for x in raw["items"])
        if t == "set":
            return set(decode_dataset_val(x) for x in raw["items"])
        if t == "frozenset":
            return frozenset(decode_dataset_val(x) for x in raw["items"])
        if t == "dict":
            return {decode_dataset_val(k): decode_dataset_val(v) for k, v in raw["entries"]}
        if t == "bytes":
            return str(raw["latin1"]).encode("latin1")
        if t == "bytearray":
            return bytearray(str(raw["latin1"]).encode("latin1"))
        if t == "timedelta":
            return datetime.timedelta(seconds=float(raw.get("seconds", 0.0)))
        return {k: decode_dataset_val(v) for k, v in raw.items()}
    return raw


def _parse_sig_params_and_defaults(
    signature: str, param_names: Sequence[str], exec_ns: Dict[str, Any]
) -> Tuple[List[str], Dict[str, Any], Dict[str, Any], bool]:
    """Extract ordered parameter names, annotation AST strings, evaluated defaults, and has_optional flag."""
    ordered = list(param_names)
    ann_map: Dict[str, Any] = {}
    defaults_map: Dict[str, Any] = {}
    has_optional = False
    if not signature or not signature.strip():
        return ordered, ann_map, defaults_map, has_optional
    sig_clean = signature.strip()
    if not sig_clean.endswith(":"):
        sig_clean += ":"
    try:
        tree = ast.parse(f"{sig_clean}\n    pass\n")
        fn_def = tree.body[0]
        if not isinstance(fn_def, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return ordered, ann_map, defaults_map, has_optional
        pos_args = list(fn_def.args.posonlyargs) + list(fn_def.args.args)
        kw_args = list(fn_def.args.kwonlyargs)
        all_args = pos_args + kw_args
        if not ordered:
            ordered = [a.arg for a in all_args]
        for a in all_args:
            if a.annotation is not None:
                ann_map[a.arg] = ast.unparse(a.annotation)
        if fn_def.returns is not None:
            ann_map["__return__"] = ast.unparse(fn_def.returns)
        if fn_def.args.defaults:
            has_optional = True
            for a, d in zip(pos_args[-len(fn_def.args.defaults) :], fn_def.args.defaults):
                try:
                    defaults_map[a.arg] = eval(compile(ast.Expression(d), "<default>", "eval"), dict(exec_ns))
                except Exception:
                    pass
        for a, d in zip(kw_args, fn_def.args.kw_defaults):
            if d is not None:
                has_optional = True
                try:
                    defaults_map[a.arg] = eval(compile(ast.Expression(d), "<kwdefault>", "eval"), dict(exec_ns))
                except Exception:
                    pass
    except Exception:
        pass
    return ordered, ann_map, defaults_map, has_optional


def _build_safe_one_hop_namespace(
    one_hop_context: str,
    target_fn_name: str,
) -> Tuple[Dict[str, Any], Set[str], List[Tuple[str, Any, str]], List[Tuple[str, Any]]]:
    """Execute safe non-relative statements in one_hop_context, explicitly blocking target_fn_name.

    Returns (exec_ns, imported_module_names, call_entries, constants_and_patterns).
    """
    ns: Dict[str, Any] = {"__name__": "__hoogle_one_hop__"}
    imported_mods: Set[str] = set()
    imported_callables: List[Tuple[str, Any]] = []
    local_callables: List[Tuple[str, Any]] = []
    constants: List[Tuple[str, Any]] = []
    seen_callable_names: Set[str] = set()
    seen_const_names: Set[str] = set()

    if not one_hop_context or not one_hop_context.strip():
        return ns, imported_mods, local_callables, constants

    try:
        tree = ast.parse(one_hop_context)
    except SyntaxError:
        return ns, imported_mods, local_callables, constants

    # Also detect `mod.attr` references inside one_hop_context so imported module callables are surfaced cleanly
    referenced_mod_attrs: Set[Tuple[str, str]] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            referenced_mod_attrs.add((n.value.id, n.attr))

    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and (stmt.level and stmt.level > 0):
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == target_fn_name:
            continue
        try:
            mod = ast.Module(body=[stmt], type_ignores=[])
            exec(compile(mod, "<one_hop>", "exec"), ns)
        except Exception:
            continue

        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                as_name = alias.asname or alias.name.split(".")[0]
                if as_name in ns:
                    imported_mods.add(as_name)
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                as_name = alias.asname or alias.name
                if as_name == target_fn_name or as_name == "*":
                    continue
                if as_name in ns:
                    obj = ns[as_name]
                    if callable(obj) and as_name not in seen_callable_names:
                        seen_callable_names.add(as_name)
                        imported_callables.append((as_name, obj))
                    elif isinstance(obj, (str, int, float, bool, bytes, re.Pattern, tuple, list, set, frozenset, dict)):
                        if as_name not in seen_const_names:
                            seen_const_names.add(as_name)
                            constants.append((as_name, obj))
        elif isinstance(stmt, ast.FunctionDef):
            if stmt.name != target_fn_name and stmt.name in ns and callable(ns[stmt.name]):
                if stmt.name not in seen_callable_names:
                    seen_callable_names.add(stmt.name)
                    local_callables.append((stmt.name, ns[stmt.name]))
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id != target_fn_name and tgt.id in ns:
                    val = ns[tgt.id]
                    if callable(val) and tgt.id not in seen_callable_names:
                        seen_callable_names.add(tgt.id)
                        local_callables.append((tgt.id, val))
                    elif tgt.id not in seen_const_names and not tgt.id.startswith("__"):
                        seen_const_names.add(tgt.id)
                        constants.append((tgt.id, val))

    # Surface referenced `mod.attr` callables AND live-probed public module callables (strictly excluding target_fn_name!)
    # Store tuples as (sym_name, callable_obj, call_expr)
    call_entries: List[Tuple[str, Any, str]] = [(n, f, n) for n, f in local_callables + imported_callables]
    for mod_nm, attr_nm in sorted(referenced_mod_attrs):
        if attr_nm == target_fn_name or mod_nm not in ns:
            continue
        mod_obj = ns[mod_nm]
        if inspect.ismodule(mod_obj) and hasattr(mod_obj, attr_nm):
            cand = getattr(mod_obj, attr_nm)
            if getattr(cand, "__name__", "") == target_fn_name:
                continue
            full_nm = f"{mod_nm}_{attr_nm}"
            if callable(cand) and full_nm not in seen_callable_names:
                seen_callable_names.add(full_nm)
                call_entries.append((full_nm, cand, f"{mod_nm}.{attr_nm}"))

    # Hard anti-cheat guard: NEVER expose target_fn_name in namespace
    ns.pop(target_fn_name, None)
    return ns, imported_mods, call_entries, constants


_NON_RUNTIME_MODULES = {
    "typing", "typing_extensions", "collections.abc", "abc", "dataclasses", "enum", "types", "inspect",
}
_NON_RUNTIME_CALLABLES = {
    "cast", "overload", "final", "runtime_checkable", "no_type_check", "NewType", "TypeVar",
    "ParamSpec", "TypeVarTuple", "Generic", "Protocol", "NamedTuple", "TypedDict", "Annotated",
    "total_ordering", "wraps", "update_wrapper", "lru_cache", "cache", "singledispatch",
    "singledispatchmethod", "dataclass", "field", "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag",
    "ABC", "abstractmethod",
}


def _is_non_runtime_helper(name: str, obj: Any) -> bool:
    """Detect typing/decorator/metaclass helpers that act as runtime no-ops (not real API transforms)."""
    if name in _NON_RUNTIME_CALLABLES or getattr(obj, "__name__", "") in _NON_RUNTIME_CALLABLES:
        return True
    mod = getattr(obj, "__module__", "") or ""
    if mod in _NON_RUNTIME_MODULES:
        return True
    if inspect.isclass(obj) and (mod in _NON_RUNTIME_MODULES or name in _NON_RUNTIME_CALLABLES):
        return True
    return False


def _register_type_matched_python_ops(
    env: Environment,
    exec_ns: Dict[str, Any],
    tmpls: Dict[str, str],
    cov: PythonCoverageRecorder,
    observed_types: Set[RType],
    return_type: RType,
    has_str_lit: bool,
) -> Environment:
    """Register focused, general Python builtins/methods relevant to observed task types."""
    type_names: Set[str] = set()
    for rt in list(observed_types) + [return_type]:
        s = repr(rt)
        for nm in ("Str", "Bytes", "Int", "Float", "Bool", "List", "Pair", "Dict", "Set", "NoneType", "Obj_timedelta"):
            if nm in s:
                type_names.add(nm)

    def _add(sym: str, fn: Callable[..., Any], schema: Any, template: str) -> None:
        nonlocal env
        env = register_python_callable(
            env, exec_ns, tmpls, cov, sym, fn, schema=schema, template=template
        )

    if "Str" in type_names:
        _add("py_str_strip", lambda s: s.strip(), Monotype(fn_type([dt("Str")], dt("Str"))), "({0}).strip()")
        _add("py_str_lower", lambda s: s.lower(), Monotype(fn_type([dt("Str")], dt("Str"))), "({0}).lower()")
        _add("py_str_upper", lambda s: s.upper(), Monotype(fn_type([dt("Str")], dt("Str"))), "({0}).upper()")
        _add("py_repr", repr, quantify_free_vars(fn_type([tv("a")], dt("Str"))), "repr({0})")
        if "Int" in type_names:
            _add("py_str_len", len, Monotype(fn_type([dt("Str")], dt("Int"))), "len({0})")
            _add("py_int_to_str", str, Monotype(fn_type([dt("Int")], dt("Str"))), "str({0})")
        if "Bytes" in type_names:
            _add("py_str_encode", lambda s: s.encode("utf-8"), Monotype(fn_type([dt("Str")], dt("Bytes"))), "({0}).encode('utf-8')")
            _add("py_bytes_decode", lambda b: b.decode("utf-8"), Monotype(fn_type([dt("Bytes")], dt("Str"))), "({0}).decode('utf-8')")
        if "List" in type_names:
            _add("py_str_split_ws", lambda s: s.split(), Monotype(fn_type([dt("Str")], dt("List", dt("Str")))), "({0}).split()")
            if has_str_lit:
                _add(
                    "py_str_join",
                    lambda sep, xs: sep.join(xs),
                    Monotype(fn_type([dt("Str"), dt("List", dt("Str"))], dt("Str"))),
                    "({0}).join({1})",
                )
        if has_str_lit:
            _add("py_str_concat", operator.add, Monotype(fn_type([dt("Str"), dt("Str")], dt("Str"))), "({0} + {1})")
            if "Pair" in type_names:
                _add(
                    "py_str_partition",
                    lambda s, sep: (s.partition(sep)[0], s.partition(sep)[2]),
                    Monotype(fn_type([dt("Str"), dt("Str")], dt("Pair", dt("Str"), dt("Str")))),
                    "(({0}).partition({1})[0], ({0}).partition({1})[2])",
                )

    if "Bytes" in type_names and "Str" not in type_names:
        _add("py_bytes_len", len, Monotype(fn_type([dt("Bytes")], dt("Int"))), "len({0})")

    if "Int" in type_names:
        _add("py_int_add", operator.add, Monotype(fn_type([dt("Int"), dt("Int")], dt("Int"))), "({0} + {1})")
        _add("py_int_sub", operator.sub, Monotype(fn_type([dt("Int"), dt("Int")], dt("Int"))), "({0} - {1})")
        _add("py_int_abs", abs, Monotype(fn_type([dt("Int")], dt("Int"))), "abs({0})")
        _add("py_int_bitor", operator.or_, Monotype(fn_type([dt("Int"), dt("Int")], dt("Int"))), "({0} | {1})")
        _add("py_int_bitand", operator.and_, Monotype(fn_type([dt("Int"), dt("Int")], dt("Int"))), "({0} & {1})")

    if "Float" in type_names:
        _add("py_float_abs", abs, Monotype(fn_type([dt("Float")], dt("Float"))), "abs({0})")
        _add("py_float_neg", operator.neg, Monotype(fn_type([dt("Float")], dt("Float"))), "(-({0}))")

    if "Obj_timedelta" in type_names:
        _add(
            "py_timedelta_abs",
            abs,
            Monotype(fn_type([dt("Obj_timedelta")], dt("Obj_timedelta"))),
            "abs({0})",
        )

    if "List" in type_names:
        _add(
            "py_list_len",
            len,
            quantify_free_vars(fn_type([dt("List", tv("a"))], dt("Int"))),
            "len({0})",
        )
        _add(
            "py_list_sorted",
            sorted,
            quantify_free_vars(fn_type([dt("List", tv("a"))], dt("List", tv("a")))),
            "sorted({0})",
        )
        _add(
            "py_list_singleton",
            lambda x: [x],
            quantify_free_vars(fn_type([tv("a")], dt("List", tv("a")))),
            "[{0}]",
        )

    if "Bool" in type_names:
        _add("py_bool_not", operator.not_, Monotype(fn_type([dt("Bool")], dt("Bool"))), "(not ({0}))")

    return env


def solve_python_task(
    task_spec: Dict[str, Any],
    timeout_s: float = 20.0,
    max_application_depth: int = 4,
    solution_cnt: int = 250,
    refine_strategy: RefineStrategy = RefineStrategy.TYGARQ,
    incremental_solving: bool = True,
) -> Dict[str, Any]:
    """Uniform standalone Hoogle+ / TYGAR entrypoint for arbitrary Python synthesis tasks.

    Returns:
        {
          "status": "solved" | "unsolved" | "timeout" | "error",
          "code": str,
          "elapsed_s": float,
          "diagnostics": {...},
          "coverage_summary": {...},
        }
    """
    t0 = time.monotonic()
    fn_name = str(task_spec.get("fn_name") or "target_fn")
    signature = str(task_spec.get("signature") or "")
    one_hop_context = str(task_spec.get("one_hop_context") or "")
    raw_train = task_spec.get("verified_train_io") or task_spec.get("train_io") or []

    # Strictly decode ONLY public train_io (NEVER touch verified_heldout_io / gold_code!)
    exec_ns, imported_mods, reflected_callables, reflected_consts = _build_safe_one_hop_namespace(
        one_hop_context, fn_name
    )
    if task_spec.get("extra_namespace"):
        for k, v in dict(task_spec["extra_namespace"]).items():
            if k != fn_name:
                exec_ns.setdefault(k, v)
    if task_spec.get("extra_callables"):
        for cname, cfn, call_expr in task_spec["extra_callables"]:
            if cname != fn_name and callable(cfn):
                reflected_callables.append((cname, cfn, call_expr))
                exec_ns.setdefault(cname, cfn)
    excluded_names = set(task_spec.get("excluded_callables") or ())
    if excluded_names:
        reflected_callables = [
            (cn, cf, ce)
            for (cn, cf, ce) in reflected_callables
            if cn not in excluded_names and ce not in excluded_names and getattr(cf, "__name__", "") not in excluded_names
        ]
    param_names, ann_map, defaults_map, has_optional = _parse_sig_params_and_defaults(
        signature, task_spec.get("param_names") or [], exec_ns
    )

    worked_io: List[Tuple[Tuple[Any, ...], Any]] = []
    sample_values: List[Any] = []
    param_observed: Dict[str, List[RType]] = {p: [] for p in param_names}
    output_observed: List[RType] = []

    for row in raw_train:
        raw_ins = row.get("inputs") or {}
        if isinstance(raw_ins, dict):
            args_tuple: List[Any] = []
            for p in param_names:
                if p in raw_ins:
                    val = decode_dataset_val(raw_ins[p])
                elif p in defaults_map:
                    val = defaults_map[p]
                else:
                    val = None
                args_tuple.append(val)
                sample_values.append(val)
                param_observed[p].append(python_value_to_rtype(val))
            out_val = decode_dataset_val(row.get("output"))
            output_observed.append(python_value_to_rtype(out_val))
            worked_io.append((tuple(args_tuple), out_val))

    if not worked_io:
        return {
            "status": "error",
            "code": "",
            "elapsed_s": round(time.monotonic() - t0, 4),
            "diagnostics": {"reason": "no_train_io"},
            "coverage_summary": PythonCoverageRecorder().summary(),
        }

    # Infer parameter & return RTypes from live train_io (with annotation tie-break)
    param_types: List[RType] = []
    observed_type_set: Set[RType] = set()
    for idx, p in enumerate(param_names):
        obs = list(dict.fromkeys(param_observed.get(p) or []))
        if len(obs) == 1:
            pty = obs[0]
        elif p in ann_map:
            pty = python_annotation_to_rtype(ann_map[p], var_prefix=f"arg{idx}")
        else:
            pty = tv(f"arg{idx}_poly")
        param_types.append(pty)
        observed_type_set.update(obs)
        observed_type_set.add(pty)

    out_unique = list(dict.fromkeys(output_observed))
    if len(out_unique) == 1:
        return_type = out_unique[0]
    elif "__return__" in ann_map:
        return_type = python_annotation_to_rtype(ann_map["__return__"], var_prefix="ret")
    else:
        return_type = tv("ret_poly")
    observed_type_set.add(return_type)

    cov = PythonCoverageRecorder()
    cov.start_scope(fn_name)
    env: Environment = empty_env()
    tmpls: Dict[str, str] = {}

    # 1. Register all 1-hop reflected callables with full overload expansion + multi-arg live probing
    audited_scope: List[Tuple[str, Any]] = []
    registered_ids: Set[int] = set()
    for cname, cfn, call_expr in reflected_callables:
        if cname == fn_name or getattr(cfn, "__name__", "") == fn_name:
            continue
        audited_scope.append((cname, cfn))
        registered_ids.add(id(cfn))
        if _is_non_runtime_helper(cname, cfn):
            cov.record_handled("filtered:non_runtime_helper", cname, obj_id=id(cfn))
            continue
        env = register_python_callable(
            env,
            exec_ns,
            tmpls,
            cov,
            cname,
            cfn,
            sample_values=sample_values,
            expand_overloads=True,
            max_overloads=6,
            call_expr=call_expr,
        )

    # 1b. Probe directly imported pure/safe modules (e.g. `import pwd`, `import base64`) for live-applicable
    # callables, strictly excluding impure/OS/IO/CLI modules & functions and target_fn_name!
    _SAFE_AUTO_PROBE_MODS = {
        "base64", "binascii", "bisect", "calendar", "collections", "colorsys", "datetime",
        "decimal", "difflib", "email", "email.utils", "fnmatch", "fractions", "functools",
        "hashlib", "heapq", "html", "itertools", "json", "math", "mimetypes", "operator",
        "posixpath", "pprint", "pwd", "re", "statistics", "string", "textwrap", "unicodedata",
        "urllib", "urllib.parse",
    }
    _UNSAFE_CALLABLE_NAMES = {
        "main", "cli", "exit", "quit", "abort", "kill", "system", "popen", "open", "fdopen",
        "close", "remove", "unlink", "rmdir", "mkdir", "chmod", "chown", "rename", "replace",
        "write", "print", "pprint", "prcal", "prmonth", "prweek", "input", "eval", "exec",
        "compile", "sleep", "pause", "edit", "run", "test", "dump", "load", "read", "save",
        "init", "add_type", "read_mime_types", "guess_all_extensions",
    }
    probe_samples = [v for _, v in zip(range(4), sample_values)]
    for mod_nm in sorted(imported_mods):
        mod_obj = exec_ns.get(mod_nm)
        if not inspect.ismodule(mod_obj):
            continue
        mod_real_name = getattr(mod_obj, "__name__", mod_nm)
        if mod_real_name not in _SAFE_AUTO_PROBE_MODS and mod_nm not in _SAFE_AUTO_PROBE_MODS:
            continue
        added_from_mod = 0
        for attr_nm in sorted(dir(mod_obj)):
            if added_from_mod >= 6:
                break
            if attr_nm.startswith("_") or attr_nm == fn_name or attr_nm in _UNSAFE_CALLABLE_NAMES:
                continue
            if attr_nm.startswith(("pr", "print", "write", "read", "open", "save", "dump", "exec", "spawn", "fork")):
                continue
            try:
                cand = getattr(mod_obj, attr_nm)
            except Exception:
                continue
            if not callable(cand) or inspect.isclass(cand) or id(cand) in registered_ids:
                continue
            if getattr(cand, "__name__", "") == fn_name or _is_non_runtime_helper(attr_nm, cand):
                continue
            # Only surface if callable succeeds cleanly on at least one observed train_io input value (zero bloat!)
            works = False
            for sv in probe_samples:
                try:
                    out = cand(sv)
                    if out is not None:
                        works = True
                        break
                except (Exception, SystemExit):
                    continue
            if works:
                sym = f"{mod_nm}_{attr_nm}"
                audited_scope.append((sym, cand))
                registered_ids.add(id(cand))
                env = register_python_callable(
                    env,
                    exec_ns,
                    tmpls,
                    cov,
                    sym,
                    cand,
                    sample_values=sample_values,
                    expand_overloads=True,
                    max_overloads=4,
                    call_expr=f"{mod_nm}.{attr_nm}",
                )
                added_from_mod += 1

    # 2. Register 1-hop compiled regexes & scalar/collection constants
    has_str_lit = False
    const_budget = 0
    for cname, cval in reflected_consts:
        if const_budget >= 6:
            break
        if isinstance(cval, re.Pattern):
            pat_sub = lambda s, _p=cval: _p.sub("", s) if isinstance(s, str) else ""
            pat_match = lambda s, _p=cval: bool(_p.match(s)) if isinstance(s, str) else False
            env = register_python_callable(
                env,
                exec_ns,
                tmpls,
                cov,
                f"re_{cname}_sub_empty",
                pat_sub,
                schema=Monotype(fn_type([dt("Str")], dt("Str"))),
                template=f"{cname}.sub('', {{0}})",
            )
            env = register_python_callable(
                env,
                exec_ns,
                tmpls,
                cov,
                f"re_{cname}_match",
                pat_match,
                schema=Monotype(fn_type([dt("Str")], dt("Bool"))),
                template=f"bool({cname}.match({{0}}))",
            )
            const_budget += 1
        elif isinstance(cval, (int, float, bool, str)) and not isinstance(cval, bool):
            rt = python_value_to_rtype(cval)
            sym = f"const_{re.sub(r'[^A-Za-z0-9_]', '_', cname)}"
            exec_ns[sym] = cval
            tmpls[sym] = repr(cval)
            env = add_poly_variable(sym, Monotype(rt), env)
            cov.record_handled(f"const:{type(cval).__name__}", cname, obj_id=id(cval))
            if isinstance(cval, str):
                has_str_lit = True
            const_budget += 1

    # 3. Register focused type-matched Python ops
    env = _register_type_matched_python_ops(
        env, exec_ns, tmpls, cov, observed_type_set, return_type, has_str_lit=has_str_lit
    )

    cov.finish_callable_audit(audited_scope)
    cov_summary = cov.summary()

    # 4. Run literal Hoogle+ / TYGAR in streaming mode with strict timeout_s & immediate early stop!
    problem = PythonSynthesisProblem(
        fn_name=fn_name,
        param_names=param_names,
        param_types=param_types,
        return_type=return_type,
        env=env,
        exec_namespace=exec_ns,
        symbol_templates=tmpls,
        worked_io=worked_io,
        test_inputs=[inp for inp, _ in worked_io],
        coverage=cov,
        signature_line=signature or None,
    )
    goal = build_python_goal(problem)
    remaining = max(0.25, timeout_s - (time.monotonic() - t0))
    sp = SearchParams(
        max_application_depth=max_application_depth,
        solution_cnt=solution_cnt,
        refine_strategy=refine_strategy,
        incremental_solving=incremental_solving,
        disable_black=True,
        coalesce_types=True,
        coalesce_strategy=CoalesceStrategy.LEAST_INSTANTIATED,
        disable_demand=True,  # worked_io oracle enforces exact behavioral validity
        disable_relevancy=has_optional or (len(param_names) > 1),
        disable_copy=False,
        timeout_s=remaining,
        max_pending_paths=128,
    )

    msg_q: Queue = Queue()
    synth_exc: List[BaseException] = []
    solver_state_box: List[Any] = []

    def _compile(p: RProgram) -> Tuple[str, Optional[Callable[..., Any]]]:
        return compile_program_to_callable(
            fn_name,
            param_names,
            p,
            exec_ns,
            symbol_templates=tmpls,
            signature_line=signature or None,
        )

    def _producer() -> None:
        try:
            st = synthesize(sp, goal, msg_q)
            solver_state_box.append(st)
        except BaseException as exc:
            synth_exc.append(exc)
            msg_q.put(MesgClose(status=type("_S", (), {"kind": CloseStatusKind.CS_ERROR, "error": exc})()))

    t_worker = threading.Thread(target=_producer, daemon=True)
    t_worker.start()

    filter_state = empty_filter_state()
    accepted_fns: List[Callable[..., Any]] = []
    raw_checked = 0
    found_code = ""
    crashed_callables: Dict[str, List[str]] = {}
    partial_candidates: List[Dict[str, Any]] = []
    close_kind: Optional[CloseStatusKind] = None
    deadline = t0 + timeout_s

    while True:
        wait_left = deadline - time.monotonic()
        if wait_left <= 0:
            close_kind = CloseStatusKind.CS_TIMEOUT
            break
        try:
            msg = msg_q.get(timeout=min(0.25, wait_left))
        except Empty:
            if not t_worker.is_alive():
                break
            continue

        if isinstance(msg, MesgP):
            raw_checked += 1
            ok = run_python_checks(
                sp,
                goal.g_environment,
                return_type,
                msg.program,
                filter_state,
                accepted_fns,
                _compile,
                problem.test_inputs,
                worked_io=worked_io,
            )
            if ok:
                src, fn = _compile(msg.program)
                if fn is not None and src:
                    found_code = src
                    # Immediately signal producer thread to halt cleanly
                    setattr(sp, "_stop_flag", True)
                    break
            elif raw_checked <= 40:
                src_p, fn_p = _compile(msg.program)
                if fn_p is not None and src_p:
                    hits = 0
                    errs: List[str] = []
                    for args_t, exp_v in worked_io:
                        try:
                            got_v = fn_p(*args_t)
                            if got_v == exp_v and type(got_v) is type(exp_v):
                                hits += 1
                        except Exception as exc_p:
                            errs.append(type(exc_p).__name__)
                    if hits > 0 and len(partial_candidates) < 6:
                        partial_candidates.append({"code": src_p, "hits": hits, "total": len(worked_io)})
                    elif errs and len(errs) == len(worked_io):
                        try:
                            for n_ast in ast.walk(ast.parse(src_p)):
                                if isinstance(n_ast, ast.Call):
                                    callee = ast.unparse(n_ast.func)
                                    crashed_callables.setdefault(callee, []).extend(errs)
                        except Exception:
                            pass
        elif isinstance(msg, MesgClose):
            close_kind = msg.status.kind
            break

    t_worker.join(timeout=0.5)
    elapsed = round(time.monotonic() - t0, 4)

    if found_code:
        status = "solved"
    elif synth_exc:
        status = "error"
    elif close_kind == CloseStatusKind.CS_TIMEOUT or elapsed >= timeout_s - 0.05:
        status = "timeout"
    else:
        status = "unsolved"

    stats_dict: Dict[str, Any] = {}
    if solver_state_box:
        st_obj = solver_state_box[0]
        stats_dict = {
            "iterations": st_obj.solver_stats.iterations,
            "path_length": st_obj.solver_stats.path_length,
            "solver_time_s": round(st_obj.solver_stats.solver_time, 4),
            "refine_time_s": round(st_obj.solver_stats.refine_time, 4),
        }

    return {
        "status": status,
        "code": found_code,
        "elapsed_s": elapsed,
        "diagnostics": {
            "fn_name": fn_name,
            "raw_candidates_checked": raw_checked,
            "env_symbols_count": len(env.symbols),
            "reflected_callables_count": len(reflected_callables),
            "param_types": [repr(t) for t in param_types],
            "return_type": repr(return_type),
            "close_status": close_kind.value if close_kind else None,
            "error": str(synth_exc[0]) if synth_exc else None,
            "crashed_callables": {k: sorted(set(v)) for k, v in crashed_callables.items()},
            "partial_candidates": partial_candidates,
            **stats_dict,
        },
        "coverage_summary": cov_summary,
    }
