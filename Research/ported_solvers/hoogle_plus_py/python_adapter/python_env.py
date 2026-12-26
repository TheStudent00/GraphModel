"""Python target-side reflection & dynamic-type adapter into literal Hoogle+ / TYGAR.

Maps Python runtime values, type hints (including Union / Optional / PEP-604 `A | B`),
functions, bound/unbound methods, builtins, operators, constructors, stdlib/package
callables, defaults, keyword-only args, `*args`, `**kwargs`, and 1-hop helpers into
Hoogle+ `Environment`, `RSchema`, `Goal`, and executable Python namespaces — audited by
`PythonCoverageRecorder` (adapted from PseudoCoup_v4) so ZERO callables or constructs
are silently dropped.
"""

from __future__ import annotations

import inspect
import itertools
import re
import types
from dataclasses import dataclass, field
from typing import (
    Annotated,
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Mapping,
    MutableMapping,
    MutableSequence,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from ..hoogle_plus.checker import run_python_checks
from ..hoogle_plus.synthesize import synthesize_collect
from ..synquid.logic import FTRUE
from ..synquid.program import add_argument, add_poly_variable, add_type_var, add_variable
from ..synquid.type import type_vars_of
from ..types.environment import Environment, empty_env
from ..types.experiments import RefineStrategy, SearchParams, TimeStatistics
from ..types.filtering import FilterState, empty_filter_state
from ..types.program import Goal, PHole, Program, RProgram
from ..types.type import ANY_T, DatatypeT, ForallT, FunctionT, Monotype, RSchema, RType, ScalarT, TypeVarT
from .coverage_gate import PythonCoverageRecorder
from .python_emitter import compile_program_to_callable


def dt(name: str, *args: RType) -> RType:
    """Helper constructing a Hoogle+ DatatypeT RType."""
    return ScalarT(DatatypeT(name, tuple(args), ()), FTRUE)


def tv(name: str) -> RType:
    """Helper constructing a Hoogle+ TypeVarT RType."""
    return ScalarT(TypeVarT((), name), FTRUE)


def fn_type(arg_types: Sequence[RType], ret_type: RType, arg_names: Optional[Sequence[str]] = None) -> RType:
    cur = ret_type
    names = list(arg_names) if arg_names else [f"a{i}" for i in range(len(arg_types))]
    for nm, at in reversed(list(zip(names, arg_types))):
        cur = FunctionT(nm, at, cur)
    return cur


def quantify_free_vars(t: RType, bound: Set[str] = frozenset()) -> RSchema:  # type: ignore[assignment]
    """Wrap any free TypeVarTs in `ForallT` to form a valid polymorphic RSchema."""
    free = sorted(type_vars_of(t) - set(bound))
    sch: RSchema = Monotype(t)
    for v in reversed(free):
        sch = ForallT(v, sch)
    return sch


def _is_typevar(rt: RType) -> bool:
    return isinstance(rt, ScalarT) and isinstance(rt.base_type, TypeVarT)


def _split_top_level(s: str, sep: str) -> List[str]:
    """Split `s` on `sep` only at bracket nesting depth 0."""
    parts: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in s:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _dedup_rtypes(rts: Sequence[RType]) -> List[RType]:
    out: List[RType] = []
    seen: Set[RType] = set()
    for rt in rts:
        if rt not in seen:
            seen.add(rt)
            out.append(rt)
    return out


def python_value_to_rtype(val: Any) -> RType:
    """Infer a rich Hoogle+ parametric RType from a live Python runtime value."""
    if val is None:
        return dt("NoneType")
    if isinstance(val, bool):
        return dt("Bool")
    if isinstance(val, int):
        return dt("Int")
    if isinstance(val, float):
        return dt("Float")
    if isinstance(val, str):
        return dt("Str")
    if isinstance(val, (bytes, bytearray)):
        return dt("Bytes")
    if isinstance(val, list):
        if not val:
            return dt("List", tv("a"))
        elem_tys = {python_value_to_rtype(x) for x in val[:8]}
        elem = next(iter(elem_tys)) if len(elem_tys) == 1 else tv("a")
        return dt("List", elem)
    if isinstance(val, tuple):
        if len(val) == 2:
            return dt("Pair", python_value_to_rtype(val[0]), python_value_to_rtype(val[1]))
        if not val:
            return dt("Tuple0")
        return dt(f"Tuple{len(val)}", *(python_value_to_rtype(x) for x in val))
    if isinstance(val, (set, frozenset)):
        if not val:
            return dt("Set", tv("a"))
        elem_tys = {python_value_to_rtype(x) for x in list(val)[:8]}
        elem = next(iter(elem_tys)) if len(elem_tys) == 1 else tv("a")
        return dt("Set", elem)
    if isinstance(val, dict):
        if not val:
            return dt("Dict", tv("k"), tv("v"))
        ks = {python_value_to_rtype(k) for k in list(val.keys())[:8]}
        vs = {python_value_to_rtype(v) for v in list(val.values())[:8]}
        kt = next(iter(ks)) if len(ks) == 1 else tv("k")
        vt = next(iter(vs)) if len(vs) == 1 else tv("v")
        return dt("Dict", kt, vt)
    if isinstance(val, re.Pattern):
        return dt("RegexPattern")
    if callable(val):
        return dt("Fun", tv("a"), tv("b"))
    return dt(f"Obj_{type(val).__name__}")


def python_annotation_to_rtypes(ann: Any, var_prefix: str = "t") -> List[RType]:
    """Translate a Python PEP-484 / PEP-604 type annotation into 1+ Hoogle+ RType arms.

    Expands `Union[A, B]`, `Optional[T]`, `A | B` (`types.UnionType`), and stringified
    PEP-604 unions (`"str | bytes | None"`) into distinct concrete/parametric arms so
    polymorphic Python callables become first-class Hoogle+ / TYGAR overloads.
    """
    if ann is inspect.Parameter.empty or ann is Any or ann is object:
        return [tv(f"{var_prefix}_any")]
    if ann is type(None) or ann is None:
        return [dt("NoneType")]
    if ann is bool:
        return [dt("Bool")]
    if ann is int:
        return [dt("Int")]
    if ann is float:
        return [dt("Float")]
    if ann is str:
        return [dt("Str")]
    if ann is bytes or ann is bytearray:
        return [dt("Bytes")]
    if ann is list:
        return [dt("List", tv(f"{var_prefix}_el"))]
    if ann is set or ann is frozenset:
        return [dt("Set", tv(f"{var_prefix}_el"))]
    if ann is dict:
        return [dt("Dict", tv(f"{var_prefix}_k"), tv(f"{var_prefix}_v"))]
    if ann is tuple:
        return [dt("Pair", tv(f"{var_prefix}_0"), tv(f"{var_prefix}_1"))]
    if ann is re.Pattern:
        return [dt("RegexPattern")]

    origin = get_origin(ann)
    args = get_args(ann)

    if origin is Annotated and args:
        return python_annotation_to_rtypes(args[0], var_prefix=var_prefix)

    if origin is Union or origin is types.UnionType:
        arms: List[RType] = []
        for idx, arm in enumerate(args):
            arms.extend(python_annotation_to_rtypes(arm, var_prefix=f"{var_prefix}u{idx}"))
        return _dedup_rtypes(arms) or [tv(f"{var_prefix}_u")]

    if origin in (list, Sequence, MutableSequence, Iterable, Collection):
        elem_arms = python_annotation_to_rtypes(args[0], f"{var_prefix}0") if args else [tv(f"{var_prefix}_el")]
        return _dedup_rtypes([dt("List", e) for e in elem_arms])
    if origin in (set, frozenset):
        elem_arms = python_annotation_to_rtypes(args[0], f"{var_prefix}0") if args else [tv(f"{var_prefix}_el")]
        return _dedup_rtypes([dt("Set", e) for e in elem_arms])
    if origin in (dict, Mapping, MutableMapping):
        k_arms = python_annotation_to_rtypes(args[0], f"{var_prefix}k") if len(args) > 0 else [tv(f"{var_prefix}_k")]
        v_arms = python_annotation_to_rtypes(args[1], f"{var_prefix}v") if len(args) > 1 else [tv(f"{var_prefix}_v")]
        return _dedup_rtypes([dt("Dict", k, v) for k in k_arms[:3] for v in v_arms[:3]])
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            elem_arms = python_annotation_to_rtypes(args[0], f"{var_prefix}0")
            return _dedup_rtypes([dt("List", e) for e in elem_arms])
        if len(args) == 2:
            a0 = python_annotation_to_rtypes(args[0], f"{var_prefix}0")
            a1 = python_annotation_to_rtypes(args[1], f"{var_prefix}1")
            return _dedup_rtypes([dt("Pair", x, y) for x in a0[:3] for y in a1[:3]])
        if args:
            return [
                dt(
                    f"Tuple{len(args)}",
                    *(python_annotation_to_rtypes(a, f"{var_prefix}{i}")[0] for i, a in enumerate(args)),
                )
            ]
        return [dt("Tuple0")]
    if origin is Callable or (origin is not None and getattr(origin, "__name__", "") == "Callable"):
        if len(args) == 2 and isinstance(args[0], list) and len(args[0]) == 1:
            return [
                FunctionT(
                    "farg",
                    python_annotation_to_rtypes(args[0][0], f"{var_prefix}a")[0],
                    python_annotation_to_rtypes(args[1], f"{var_prefix}r")[0],
                )
            ]
        return [dt("Fun", tv(f"{var_prefix}a"), tv(f"{var_prefix}r"))]
    if isinstance(ann, type):
        return [dt(f"Obj_{ann.__name__}")]
    if isinstance(ann, str):
        low = ann.strip()
        if low.startswith(("'", '"')) and low.endswith(("'", '"')) and len(low) >= 2:
            low = low[1:-1].strip()
        # PEP-604 string union: "str | bytes | None"
        pipe_parts = _split_top_level(low, "|")
        if len(pipe_parts) > 1:
            arms = []
            for idx, part in enumerate(pipe_parts):
                arms.extend(python_annotation_to_rtypes(part, f"{var_prefix}p{idx}"))
            return _dedup_rtypes(arms) or [tv(f"{var_prefix}_u")]
        if low.startswith("Optional[") and low.endswith("]"):
            inner = low[len("Optional[") : -1].strip()
            return _dedup_rtypes(python_annotation_to_rtypes(inner, f"{var_prefix}o") + [dt("NoneType")])
        if low.startswith("Union[") and low.endswith("]"):
            inner = low[len("Union[") : -1].strip()
            arms = []
            for idx, part in enumerate(_split_top_level(inner, ",")):
                arms.extend(python_annotation_to_rtypes(part, f"{var_prefix}u{idx}"))
            return _dedup_rtypes(arms) or [tv(f"{var_prefix}_u")]
        base_map = {
            "int": "Int",
            "float": "Float",
            "bool": "Bool",
            "str": "Str",
            "bytes": "Bytes",
            "bytearray": "Bytes",
            "None": "NoneType",
            "NoneType": "NoneType",
        }
        if low in base_map:
            return [dt(base_map[low])]
        if low in ("Any", "object"):
            return [tv(f"{var_prefix}_any")]
        for prefix in ("list[", "List[", "Sequence[", "Iterable[", "cabc.Iterable[", "Collection["):
            if low.startswith(prefix) and low.endswith("]"):
                inner = low[len(prefix) : -1].strip()
                return _dedup_rtypes([dt("List", e) for e in python_annotation_to_rtypes(inner, f"{var_prefix}0")])
        for prefix in ("set[", "Set[", "frozenset[", "FrozenSet["):
            if low.startswith(prefix) and low.endswith("]"):
                inner = low[len(prefix) : -1].strip()
                return _dedup_rtypes([dt("Set", e) for e in python_annotation_to_rtypes(inner, f"{var_prefix}0")])
        for prefix in ("dict[", "Dict[", "Mapping[", "cabc.Mapping["):
            if low.startswith(prefix) and low.endswith("]"):
                inner = low[len(prefix) : -1].strip()
                kv = _split_top_level(inner, ",")
                if len(kv) == 2:
                    ks = python_annotation_to_rtypes(kv[0], f"{var_prefix}k")
                    vs = python_annotation_to_rtypes(kv[1], f"{var_prefix}v")
                    return _dedup_rtypes([dt("Dict", k, v) for k in ks[:2] for v in vs[:2]])
        for prefix in ("tuple[", "Tuple["):
            if low.startswith(prefix) and low.endswith("]"):
                parts = _split_top_level(low[len(prefix) : -1].strip(), ",")
                if len(parts) == 2 and parts[1] == "...":
                    return _dedup_rtypes([dt("List", e) for e in python_annotation_to_rtypes(parts[0], f"{var_prefix}0")])
                if len(parts) == 2:
                    a0 = python_annotation_to_rtypes(parts[0], f"{var_prefix}0")
                    a1 = python_annotation_to_rtypes(parts[1], f"{var_prefix}1")
                    return _dedup_rtypes([dt("Pair", x, y) for x in a0[:2] for y in a1[:2]])
                if parts:
                    return [
                        dt(
                            f"Tuple{len(parts)}",
                            *(python_annotation_to_rtypes(p, f"{var_prefix}{i}")[0] for i, p in enumerate(parts)),
                        )
                    ]
        if "." in low:
            tail = low.rsplit(".", 1)[-1]
            if tail and tail[0].isidentifier():
                return [dt(f"Obj_{tail}")]
        if low.isidentifier() and low[0].isupper():
            return [dt(f"Obj_{low}")]
        return [tv(f"{var_prefix}_str")]
    return [tv(f"{var_prefix}_u")]


def python_annotation_to_rtype(ann: Any, var_prefix: str = "t") -> RType:
    """Single-type view of `python_annotation_to_rtypes` (polymorphic if multi-arm union)."""
    arms = python_annotation_to_rtypes(ann, var_prefix=var_prefix)
    if len(arms) == 1:
        return arms[0]
    return tv(f"{var_prefix}_union")


@dataclass(frozen=True)
class CallableOverload:
    """One concrete or polymorphic Hoogle+ transition overload for a Python callable."""

    symbol_name: str
    schema: RSchema
    template: str
    kind: str  # "primary" | "default_opt" | "kwonly" | "varargs" | "varkwargs" | "union_arm" | "probed"


def _probe_unannotated_overloads(
    fn: Callable[..., Any],
    base_sym: str,
    arity_choices: Sequence[int],
    sample_values: Sequence[Any],
    max_probed: int = 8,
    call_expr: Optional[str] = None,
) -> List[CallableOverload]:
    """Live-probe unannotated 1..N-arg callables on sample_values to infer concrete RTypes."""
    if not sample_values:
        return []
    callee = call_expr or base_sym
    # Deduplicate sample values by runtime type (keep up to 2 per type for coverage)
    by_type: Dict[RType, List[Any]] = {}
    for sv in sample_values:
        rt = python_value_to_rtype(sv)
        bucket = by_type.setdefault(rt, [])
        if len(bucket) < 2:
            bucket.append(sv)
    reps = [v for vals in by_type.values() for v in vals][:10]

    discovered: List[CallableOverload] = []
    seen_sigs: Set[Tuple[Tuple[RType, ...], RType]] = set()
    for arity in arity_choices:
        if arity <= 0 or arity > 4:
            continue
        pool = reps if arity <= 2 else reps[:5]
        for comb in itertools.product(pool, repeat=arity):
            arg_rts = tuple(python_value_to_rtype(x) for x in comb)
            if any(a_sig == arg_rts for a_sig, _ in seen_sigs):
                continue
            try:
                out = fn(*comb)
            except (Exception, SystemExit):
                continue
            ret_rt = python_value_to_rtype(out)
            sig_key = (arg_rts, ret_rt)
            if sig_key in seen_sigs:
                continue
            seen_sigs.add(sig_key)
            tmpl = f"{callee}({', '.join('{' + str(i) + '}' for i in range(arity))})"
            ov_sym = base_sym if not discovered else f"{base_sym}__p{len(discovered)}"
            discovered.append(
                CallableOverload(
                    symbol_name=ov_sym,
                    schema=quantify_free_vars(fn_type(arg_rts, ret_rt)),
                    template=tmpl,
                    kind="probed",
                )
            )
            if len(discovered) >= max_probed:
                break

    # If a unary callable succeeded on 2+ distinct concrete input types with the same return type
    # (e.g. Python ad-hoc union `bytes | str -> bytes`), also expose a polymorphic `forall a. a -> R`
    # overload so Hoogle+ can unify it with polymorphic query parameters (`arg0_poly`).
    if len(discovered) < max_probed:
        ret_to_in_types: Dict[RType, Set[RType]] = {}
        for arg_rts, ret_rt in seen_sigs:
            if len(arg_rts) == 1:
                ret_to_in_types.setdefault(ret_rt, set()).add(arg_rts[0])
        for ret_rt, in_set in ret_to_in_types.items():
            if len(in_set) >= 2 and len(discovered) < max_probed:
                discovered.append(
                    CallableOverload(
                        symbol_name=f"{base_sym}__poly{len(discovered)}",
                        schema=quantify_free_vars(fn_type([tv("p_poly")], ret_rt)),
                        template=f"{callee}({{0}})",
                        kind="probed",
                    )
                )
    return discovered


def expand_callable_overloads(
    name: str,
    fn: Callable[..., Any],
    sample_values: Optional[Sequence[Any]] = None,
    max_overloads: int = 12,
    enable_overload_expansion: bool = True,
    call_expr: Optional[str] = None,
) -> List[CallableOverload]:
    """Expand a Python callable into 1..N Hoogle+ / TYGAR signatures covering:
      - required & optional positional arguments (defaults omitted vs. supplied),
      - required & optional keyword-only (`*`) arguments (`kw={i}` templates),
      - variadic `*args` (arity 1..3 positional overloads) and `**kwargs` (dict unpack),
      - PEP-484 / PEP-604 `Union` & `Optional` argument arms, and
      - multi-arg live probing for unannotated callables / C builtins.
    """
    safe_sym = re.sub(r"[^A-Za-z0-9_]", "_", name)
    callee = call_expr or safe_sym
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # C builtins / descriptors without inspectable signature: probe live or register polymorphic unary/binary
        probed = _probe_unannotated_overloads(
            fn, safe_sym, [1, 2], sample_values or [], max_probed=max_overloads, call_expr=callee
        )
        if probed:
            return probed
        return [
            CallableOverload(
                symbol_name=safe_sym,
                schema=quantify_free_vars(fn_type([tv("p0_any")], tv("ret_any"), ["x"])),
                template=f"{callee}({{0}})",
                kind="primary",
            )
        ]

    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    pos_req: List[Tuple[str, List[RType]]] = []
    pos_opt: List[Tuple[str, List[RType]]] = []
    kw_req: List[Tuple[str, List[RType]]] = []
    kw_opt: List[Tuple[str, List[RType]]] = []
    var_pos_param: Optional[Tuple[str, List[RType]]] = None
    var_kw_param: Optional[Tuple[str, List[RType]]] = None

    for idx, (pname, param) in enumerate(sig.parameters.items()):
        ann = hints.get(pname, param.annotation)
        arms = python_annotation_to_rtypes(ann, var_prefix=f"p{idx}")
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            if param.default is inspect.Parameter.empty:
                pos_req.append((pname, arms))
            else:
                pos_opt.append((pname, arms))
        elif param.kind is inspect.Parameter.KEYWORD_ONLY:
            if param.default is inspect.Parameter.empty:
                kw_req.append((pname, arms))
            else:
                kw_opt.append((pname, arms))
        elif param.kind is inspect.Parameter.VAR_POSITIONAL:
            var_pos_param = (pname, arms)
        elif param.kind is inspect.Parameter.VAR_KEYWORD:
            var_kw_param = (pname, arms)

    ret_ann = hints.get("return", sig.return_annotation)
    ret_arms = python_annotation_to_rtypes(ret_ann, var_prefix="ret")
    ret_rt = ret_arms[0] if len(ret_arms) == 1 else tv("ret_union")

    # Build call shapes: list of (kind_tag, [(param_name, [RType arms], call_fragment_kind)])
    # call_fragment_kind: "pos" | "kw" | "varkw"
    call_shapes: List[Tuple[str, List[Tuple[str, List[RType], str]]]] = []

    base_shape = [(n, a, "pos") for n, a in pos_req] + [(n, a, "kw") for n, a in kw_req]
    if base_shape or (not pos_opt and not kw_opt and var_pos_param is None):
        call_shapes.append(("primary", base_shape))

    if enable_overload_expansion:
        # 1. Optional positional prefixes: required + first k optional positional args
        for k in range(1, len(pos_opt) + 1):
            shape_k = (
                [(n, a, "pos") for n, a in pos_req]
                + [(n, a, "pos") for n, a in pos_opt[:k]]
                + [(n, a, "kw") for n, a in kw_req]
            )
            call_shapes.append(("default_opt", shape_k))

        # 2. Optional keyword-only args (each individual kw-only toggle, plus all together if <=2)
        for kn, ka in kw_opt:
            call_shapes.append(("kwonly", base_shape + [(kn, ka, "kw")]))
        if len(kw_opt) == 2:
            call_shapes.append(("kwonly", base_shape + [(kn, ka, "kw") for kn, ka in kw_opt]))

        # 3. Variadic *args: add 1-arg, 2-arg, 3-arg positional instantiations
        if var_pos_param is not None:
            vn, va = var_pos_param
            for extra in (1, 2, 3):
                if len(pos_req) + extra <= 4:
                    v_shape = [(n, a, "pos") for n, a in pos_req] + [
                        (f"{vn}_{j}", va, "pos") for j in range(extra)
                    ] + [(n, a, "kw") for n, a in kw_req]
                    call_shapes.append(("varargs", v_shape))

        # 4. Variadic **kwargs: dict-unpack overload
        if var_kw_param is not None:
            kn, _ = var_kw_param
            kw_dict_ty = [dt("Dict", dt("Str"), tv("kw_v"))]
            call_shapes.append(("varkwargs", base_shape + [(kn, kw_dict_ty, "varkw")]))
    else:
        if not call_shapes and pos_opt:
            call_shapes.append(("primary", [(pos_opt[0][0], pos_opt[0][1], "pos")]))

    # Expand union arms cleanly for each call shape
    overloads: List[CallableOverload] = []
    seen_keys: Set[Tuple[RSchema, str]] = set()

    def _emit_overload(kind_tag: str, names: List[str], rts: List[RType], frag_kinds: List[str]) -> None:
        if len(overloads) >= max_overloads:
            return
        frags: List[str] = []
        for idx, (nm, fk) in enumerate(zip(names, frag_kinds)):
            if fk == "pos":
                frags.append(f"{{{idx}}}")
            elif fk == "kw":
                frags.append(f"{nm}={{{idx}}}")
            elif fk == "varkw":
                frags.append(f"**{{{idx}}}")
        tmpl = f"{callee}({', '.join(frags)})"
        full_rt = fn_type(rts, ret_rt, names) if rts else ret_rt
        sch = quantify_free_vars(full_rt)
        key = (sch, tmpl)
        if key in seen_keys:
            return
        seen_keys.add(key)
        sym = safe_sym if not overloads else f"{safe_sym}__ov{len(overloads)}"
        overloads.append(CallableOverload(symbol_name=sym, schema=sch, template=tmpl, kind=kind_tag))

    for kind_tag, items in call_shapes:
        if len(overloads) >= max_overloads:
            break
        names = [n for n, _, _ in items]
        arm_lists = [a for _, a, _ in items]
        frag_kinds = [fk for _, _, fk in items]

        # Compute union product cardinality
        prod = 1
        for al in arm_lists:
            prod *= max(1, len(al))

        has_union = any(len(al) > 1 for al in arm_lists)
        if has_union and enable_overload_expansion and prod <= max(4, max_overloads - len(overloads)):
            for comb in itertools.product(*arm_lists):
                _emit_overload("union_arm" if kind_tag == "primary" else kind_tag, names, list(comb), frag_kinds)
        elif has_union and enable_overload_expansion:
            # Large Cartesian union: emit polymorphic fallback plus up to 4 diagonal concrete arms
            poly_rts = [al[0] if len(al) == 1 else tv(f"u_{i}") for i, al in enumerate(arm_lists)]
            _emit_overload(kind_tag, names, poly_rts, frag_kinds)
            for arm_idx in range(min(4, max(len(al) for al in arm_lists))):
                diag = [al[min(arm_idx, len(al) - 1)] for al in arm_lists]
                _emit_overload("union_arm", names, diag, frag_kinds)
        else:
            single_rts = [al[0] if len(al) == 1 else tv(f"u_{i}") for i, al in enumerate(arm_lists)]
            _emit_overload(kind_tag, names, single_rts, frag_kinds)

    # Multi-arg live probing for completely unannotated positional callables
    if sample_values and overloads:
        all_unannotated = all(
            all(_is_typevar(a) for a in al) for _, items in call_shapes[:1] for _, al, _ in items
        ) and _is_typevar(ret_rt)
        if all_unannotated:
            pos_arities = sorted(
                {
                    len(items)
                    for _, items in call_shapes
                    if items and all(fk == "pos" for _, _, fk in items) and 1 <= len(items) <= 3
                }
            )
            probed = _probe_unannotated_overloads(
                fn, safe_sym, pos_arities, sample_values, max_probed=max(2, max_overloads // 2), call_expr=callee
            )
            if probed:
                # Prefer empirically grounded overloads first (while preserving primary polymorphic fallback if budget permits)
                grounded: List[CallableOverload] = []
                for p_ov in probed:
                    sym = safe_sym if not grounded else f"{safe_sym}__ov{len(grounded)}"
                    grounded.append(
                        CallableOverload(
                            symbol_name=sym, schema=p_ov.schema, template=p_ov.template, kind="probed"
                        )
                    )
                return grounded[:max_overloads]

    return overloads


@dataclass
class PythonSynthesisProblem:
    """A Python API synthesis task bridged directly into literal Hoogle+ / TYGAR."""

    fn_name: str
    param_names: List[str]
    param_types: List[RType]
    return_type: RType
    env: Environment
    exec_namespace: Dict[str, Any] = field(default_factory=dict)
    symbol_templates: Dict[str, str] = field(default_factory=dict)
    worked_io: List[Tuple[Tuple[Any, ...], Any]] = field(default_factory=list)
    test_inputs: List[Tuple[Any, ...]] = field(default_factory=list)
    coverage: PythonCoverageRecorder = field(default_factory=PythonCoverageRecorder)
    signature_line: Optional[str] = None


def register_python_callable(
    env: Environment,
    exec_ns: Dict[str, Any],
    symbol_templates: Dict[str, str],
    coverage: PythonCoverageRecorder,
    name: str,
    fn: Callable[..., Any],
    schema: Optional[RSchema] = None,
    template: Optional[str] = None,
    sample_values: Optional[Sequence[Any]] = None,
    expand_overloads: bool = True,
    max_overloads: int = 8,
    call_expr: Optional[str] = None,
) -> Environment:
    """Register ANY Python callable (arbitrary arity, defaults, kwonly, *args, **kwargs, unions, methods, builtins)."""
    safe_sym = re.sub(r"[^A-Za-z0-9_]", "_", name)
    exec_ns[safe_sym] = fn

    if schema is not None:
        if template is not None:
            symbol_templates[safe_sym] = template
        coverage.record_handled(f"callable:{type(fn).__name__}", name, obj_id=id(fn))
        return add_poly_variable(safe_sym, schema, env)

    try:
        overloads = expand_callable_overloads(
            name,
            fn,
            sample_values=sample_values,
            max_overloads=max_overloads,
            enable_overload_expansion=expand_overloads,
            call_expr=call_expr,
        )
    except Exception as exc:
        coverage.record_dropped(f"callable:{type(fn).__name__}", f"{name} ({exc})", obj_id=id(fn))
        return env

    if not overloads:
        coverage.record_dropped(f"callable:{type(fn).__name__}", f"{name} (no overloads)", obj_id=id(fn))
        return env

    cur_env = env
    for ov in overloads:
        exec_ns[ov.symbol_name] = fn
        if template is not None and ov.symbol_name == safe_sym:
            symbol_templates[ov.symbol_name] = template
        else:
            symbol_templates[ov.symbol_name] = ov.template
        cur_env = add_poly_variable(ov.symbol_name, ov.schema, cur_env)

    coverage.record_handled(f"callable:{type(fn).__name__}", f"{name} ({len(overloads)} overload(s))", obj_id=id(fn))
    return cur_env


def build_python_goal(problem: PythonSynthesisProblem) -> Goal:
    """Build a literal Hoogle+ Goal from a PythonSynthesisProblem."""
    env = problem.env.clone()
    spec_rt = fn_type(problem.param_types, problem.return_type, problem.param_names)
    for pname, pty in zip(problem.param_names, problem.param_types):
        env = add_argument(pname, pty, env)
        env = add_variable(pname, pty, env)
    free_tvs = sorted(type_vars_of(spec_rt))
    for v in free_tvs:
        env = add_type_var(v, env)
    return Goal(
        g_name=problem.fn_name,
        g_environment=env,
        g_spec=Monotype(spec_rt),
        g_impl=Program(PHole, ANY_T),
        g_depth=3,
    )


def synthesize_python_api(
    problem: PythonSynthesisProblem,
    params: Optional[SearchParams] = None,
) -> Dict[str, Any]:
    """Run literal Hoogle+ / TYGAR synthesis + Python FilterTest verification on a Python API problem."""
    sp = (
        params
        if params is not None
        else SearchParams(
            max_application_depth=5,
            solution_cnt=8,
            refine_strategy=RefineStrategy.TYGARQ,
            disable_black=True,
            coalesce_types=True,
        )
    )
    goal = build_python_goal(problem)
    progs, stats, solver_state = synthesize_collect(sp, goal)

    test_inputs = list(problem.test_inputs) or [inp for inp, _ in problem.worked_io]
    filter_state: FilterState = empty_filter_state()
    accepted_fns: List[Callable[..., Any]] = []
    verified_solutions: List[Dict[str, Any]] = []

    def _compile(p: RProgram) -> Tuple[str, Optional[Callable[..., Any]]]:
        return compile_program_to_callable(
            problem.fn_name,
            problem.param_names,
            p,
            problem.exec_namespace,
            symbol_templates=problem.symbol_templates,
            signature_line=problem.signature_line,
        )

    for prog in progs:
        ok = run_python_checks(
            sp,
            goal.g_environment,
            problem.return_type,
            prog,
            filter_state,
            accepted_fns,
            _compile,
            test_inputs,
            worked_io=problem.worked_io if problem.worked_io else None,
        )
        if ok:
            src, fn = _compile(prog)
            verified_solutions.append({"program": prog, "python_code": src, "callable": fn})

    return {
        "raw_typechecked_count": len(progs),
        "verified_solutions": verified_solutions,
        "filter_state": filter_state,
        "stats": stats,
        "solver_state": solver_state,
        "coverage": problem.coverage.summary(),
    }
