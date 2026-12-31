"""M3C Node-Scoped Behavioral Test Authoring Module.

Implements Phase B Pillar 4 (`m3_code_implementation.m3c_test_authoring`):
- Queries `ActiveRCGCircuit` directly (never bypassing with glossary-only lookup)
  to pull connected spec rules, `@rcg/input_analysis/data/*` isolated verbatim
  data nodes, `co-node` connectors, `4D` `attention_gain_v1` weights, and
  propagated `received_context`.
- Authors behavioral `IO_CASES` for BOTH top-level entrypoints AND behavioral
  helper functions/methods (`M3CTestAuthorPyramid.author_node_io_cases`).
- Scopes single-node authoring strictly to the target node's own spec handle(s),
  `M1` apex, `1`-hop `co-node` connectors, and matching `@rcg/input_analysis/data/*`
  nodes (`build_scoped_spec_pyramid`).
- Constructs canonical `V6`/`B3`/`E4b`-pure test authoring prompts (`build_emit_prompt`)
  with zero `"summary"`/`"summarize"` and zero PlanPlan internal jargon.
- Validates AST soundness, truncated suite recovery, diversity (`uniq_n / raw_n >= 0.6`),
  forbidden-symbol isolation, and spec token/exception fidelity (`validate_emitted_io_cases`).
- Preserves disagreements between `M3B` candidate implementations and `M3C`
  expectations by writing a typed `CONFLICT_FLAGGED_M3B_VS_M3C` conflict node and
  `m3b_vs_m3c_conflict` connector edge into the Active Reflective Call Graph
  (never silently dropping failing tests!) and returning strictly an `RCGReferenceEnvelope`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_MIND_DIR = _THIS_DIR.parent
_PKG_DIR = _MIND_DIR.parent
_RESEARCH_DIR = _PKG_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR)):
    if _p not in sys.path:
        sys.path.append(_p)

if (__package__ or "").startswith("Research."):
    from ...protocol import (  # noqa: E402
        RCGReferenceEnvelope,
        ReferenceOnlyViolationError,
        assert_reference_only_envelope,
        build_reference_envelope,
        dereference_envelope_bundle,
        normalize_rcg_uri,
    )
else:
    try:
        from protocol import (  # type: ignore[no-redef]
            RCGReferenceEnvelope,
            ReferenceOnlyViolationError,
            assert_reference_only_envelope,
            build_reference_envelope,
            dereference_envelope_bundle,
            normalize_rcg_uri,
        )
    except ImportError:
        from ...protocol import (
            RCGReferenceEnvelope,
            ReferenceOnlyViolationError,
            assert_reference_only_envelope,
            build_reference_envelope,
            dereference_envelope_bundle,
            normalize_rcg_uri,
        )

def _import_module_arch_m3c():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.module_arch", fromlist=["LosslessMultiBasisPyramid"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.module_arch", fromlist=["LosslessMultiBasisPyramid"]),
        lambda: __import__("module_arch", fromlist=["LosslessMultiBasisPyramid"]),
        lambda: __import__(f"{__package__.rsplit('.', 2)[0]}.lossless_trinity_pyramid", fromlist=["LosslessMultiBasisPyramid"])
        if __package__ and __package__.count(".") >= 2
        else None,
        lambda: __import__("Research.pyramid_graph_model.lossless_trinity_pyramid", fromlist=["LosslessMultiBasisPyramid"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod.LosslessMultiBasisPyramid, mod.LosslessTrinity
        except Exception:
            continue
    raise ImportError("No module_arch available")


try:
    LosslessMultiBasisPyramid, LosslessTrinity = _import_module_arch_m3c()
except ImportError:

    class LosslessMultiBasisPyramid:  # type: ignore[no-redef]
        @staticmethod
        def _chunked_mix_batch(backend: Any, ops: List[Dict[str, Any]], max_chunk_ops: int = 2) -> List[Any]:
            del max_chunk_ops
            if backend is None or not callable(getattr(backend, "mix_batch", None)):
                return [{"latent_id": f"lat_m3c_{i}", "text": ""} for i in range(len(ops))]
            return list(backend.mix_batch(ops))

    class LosslessTrinity:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = dict(kwargs)


try:
    from ...laboratory.code_runner import (
        is_component_class_node,
        is_exception_node,
        is_internal_helper_node,
    )
except ImportError:
    try:
        from Research.pyramid_graph_model.laboratory.code_runner import (  # type: ignore[no-redef]
            is_component_class_node,
            is_exception_node,
            is_internal_helper_node,
        )
    except ImportError:
        try:
            from laboratory.code_runner import (  # type: ignore[import-not-found,no-redef]
                is_component_class_node,
                is_exception_node,
                is_internal_helper_node,
            )
        except ImportError:
            is_component_class_node = None  # type: ignore[assignment]
            is_exception_node = None  # type: ignore[assignment]
            is_internal_helper_node = None  # type: ignore[assignment]

try:
    from ...general_lab_verifier import (
        _clean_synthesized_test_code,
        _deduplicate_io_cases_code,
        _extract_fenced_python,
        _io_cases_diversity_stats,
        _is_valid_test_suite_ast,
        _salvage_truncated_test_suite,
        _spec_attr,
        _worked_examples_to_io_cases,
        is_component_class_node as _legacy_is_component_class_node,
        is_exception_node as _legacy_is_exception_node,
        is_internal_helper_node as _legacy_is_internal_helper_node,
    )
    if is_component_class_node is None:
        is_component_class_node = _legacy_is_component_class_node
    if is_exception_node is None:
        is_exception_node = _legacy_is_exception_node
    if is_internal_helper_node is None:
        is_internal_helper_node = _legacy_is_internal_helper_node
except ImportError:
    try:
        from Research.pyramid_graph_model.general_lab_verifier import (  # type: ignore[no-redef]
            _clean_synthesized_test_code,
            _deduplicate_io_cases_code,
            _extract_fenced_python,
            _io_cases_diversity_stats,
            _is_valid_test_suite_ast,
            _salvage_truncated_test_suite,
            _spec_attr,
            _worked_examples_to_io_cases,
            is_component_class_node as _legacy_is_component_class_node,
            is_exception_node as _legacy_is_exception_node,
            is_internal_helper_node as _legacy_is_internal_helper_node,
        )
        if is_component_class_node is None:
            is_component_class_node = _legacy_is_component_class_node
        if is_exception_node is None:
            is_exception_node = _legacy_is_exception_node
        if is_internal_helper_node is None:
            is_internal_helper_node = _legacy_is_internal_helper_node
    except ImportError:

        def _spec_attr(spec: Any, key: str, default: Any = None) -> Any:
            if isinstance(spec, dict):
                return spec.get(key, default)
            return getattr(spec, key, default)

        if is_exception_node is None:

            def is_exception_node(node: Any) -> bool:
                kind = str(_spec_attr(node, "kind", "") or "").strip().lower()
                name = str(_spec_attr(node, "name", "") or "").strip()
                return kind == "exception" or name.endswith(("Error", "Exception"))

        if is_component_class_node is None:

            def is_component_class_node(node: Any) -> bool:
                meta = _spec_attr(node, "metadata", {}) or {}
                return isinstance(meta, dict) and meta.get("oop_role") == "component_class"

        if is_internal_helper_node is None:

            def is_internal_helper_node(node: Any) -> bool:
                meta = _spec_attr(node, "metadata", {}) or {}
                if isinstance(meta, dict) and meta.get("oop_role") == "method":
                    return True
                kind = str(_spec_attr(node, "kind", "") or "").strip().lower()
                return kind in ("helper", "leaf", "sub_node", "method")

        def _extract_fenced_python(raw_text: str) -> str:
            txt = str(raw_text or "").strip()
            fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.S | re.I)
            return max(fenced, key=len).strip() if fenced else txt

        def _clean_synthesized_test_code(raw_code: str) -> str:
            lines = [
                ln for ln in str(raw_code or "").splitlines()
                if not re.match(r"^\s*(?:from\s+(?:candidate|solution)\b|import\s+(?:candidate|solution)\b)", ln)
            ]
            return "\n".join(lines).strip()

        def _is_valid_test_suite_ast(test_code: str) -> bool:
            if not str(test_code or "").strip():
                return False
            try:
                tree = ast.parse(test_code)
            except SyntaxError:
                return False
            has_io = any(
                isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "IO_CASES" for t in s.targets)
                for s in tree.body
            )
            has_fn = any(isinstance(s, ast.FunctionDef) and s.name.startswith("test_") for s in tree.body)
            return has_io or has_fn

        def _salvage_truncated_test_suite(raw_code: str) -> str:
            lines = str(raw_code or "").splitlines()
            while lines:
                cand = "\n".join(lines).strip()
                if _is_valid_test_suite_ast(cand):
                    return cand
                lines.pop()
            return ""

        def _io_cases_diversity_stats(test_code: str) -> Tuple[int, int, bool]:
            try:
                tree = ast.parse(test_code)
            except SyntaxError:
                return 0, 0, False
            has_other = any(isinstance(s, ast.FunctionDef) and s.name.startswith("test_") for s in tree.body)
            for s in tree.body:
                if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "IO_CASES" for t in s.targets):
                    if isinstance(s.value, (ast.List, ast.Tuple)):
                        raw_elts = list(s.value.elts)
                        uniq = {ast.unparse(e) for e in raw_elts}
                        return len(raw_elts), len(uniq), has_other
            return 0, 0, has_other

        def _deduplicate_io_cases_code(test_code: str) -> str:
            try:
                tree = ast.parse(test_code)
            except SyntaxError:
                return test_code
            for s in tree.body:
                if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "IO_CASES" for t in s.targets):
                    if isinstance(s.value, ast.List):
                        seen: Set[str] = set()
                        kept: List[ast.expr] = []
                        for e in s.value.elts:
                            k = ast.unparse(e)
                            if k not in seen:
                                seen.add(k)
                                kept.append(e)
                        s.value.elts = kept
            ast.fix_missing_locations(tree)
            return ast.unparse(tree) + "\n"

        def _worked_examples_to_io_cases(target_name: str, worked_examples: Sequence[Dict[str, Any]]) -> str:
            cases: List[Dict[str, Any]] = []
            for ex in worked_examples or ():
                if not isinstance(ex, dict):
                    continue
                fn = str(ex.get("fn") or target_name)
                if fn != target_name:
                    continue
                rec: Dict[str, Any] = {
                    "fn": fn,
                    "args": list(ex.get("args") or []),
                    "kwargs": dict(ex.get("kwargs") or {}),
                }
                if "expected_exc" in ex and ex["expected_exc"]:
                    rec["expected_exc"] = str(ex["expected_exc"])
                else:
                    rec["expected"] = ex.get("expected")
                cases.append(rec)
            if not cases:
                return ""
            return "IO_CASES = " + repr(cases) + "\n"

from .m3a_architecture_planning import (
    _adapt_bridge,
    _emit_circuit_connector_edge,
    _register_hub_record,
    _safe_uri_slug,
    validate_planplan_lexicon,
)


# ---------------------------------------------------------------------------
# Canonical V6 / B3 / E4b Instructions & System Prompts
# ---------------------------------------------------------------------------

_UP_INSTRUCTION = (
    "Abstract the provided specification sections into one dense higher-level testing brief. "
    "State exact function signatures, data formats, constants, operators, cross-section couplings, "
    "boundary cases, and error conditions directly—never waste space on meta-openers or historical filler, "
    "and do not write solution code. Explicitly note `Conflict:` on any discrepancy across sections. "
    "If PRIOR NOTES & DEFINITIONS are provided, treat them as prior working knowledge rather than "
    "infallible truth: never silently overwrite explicit facts in the sections."
)
_DOWN_INSTRUCTION = (
    "Update the testing brief for SECTION TO UPDATE using BROADER CONTEXT. "
    "Preserve all verified rules, constants, operators, exceptions, signatures, normal cases, "
    "boundary cases, and error conditions in SECTION TO UPDATE, and pull in details from BROADER CONTEXT "
    "that apply to, clarify, connect to, reprioritize, or conflict with SECTION TO UPDATE "
    "(leaving out details about unrelated components). Explicitly note `Conflict:` on any value or "
    "contract discrepancy, avoid meta-openers, and do not write solution code. "
    "If PRIOR NOTES & DEFINITIONS are provided, treat them as prior working knowledge rather than "
    "infallible truth: never silently overwrite explicit facts in SECTION TO UPDATE."
)
_EMIT_SYSTEM = (
    "Write short, self-contained Python unit tests covering normal inputs, boundary cases, "
    "and expected errors. Use only the exact function signatures, input and output formats, "
    "names, and error types stated in the specification and provided examples. "
    "Output clean Python test code only. Define IO_CASES as a list of dicts with string "
    "'fn', 'args', 'kwargs', and 'expected' or string 'expected_exc' (such as 'ValueError') "
    "(plus optional 'owner_class', 'init_args', 'init_kwargs' for class methods), "
    "and/or compact zero-argument def test_*(): functions. Candidate symbols are already in "
    "globals; do not import candidate or solution."
)
_RETRY_DUPLICATE_NOTE = (
    "Previous output repeated identical IO_CASES entries. "
    "Emit 5 to 8 distinct test inputs with zero duplicates matching every rule in the specification."
)
_RETRY_SYNTAX_NOTE = (
    "Retry: previous output had invalid syntax or was truncated. "
    "Emit only 5 short, concise IO_CASES dicts (under 50 lines total) in a ```python ... ``` block."
)

_BANNED_PROMPT_JARGON = (
    "super_node",
    "sub_node",
    "co-node",
    "co_node",
    "in_file",
    "is_dense",
    "Phase-4",
    "Pass-2",
    "requires_structural_resplit",
    "LATENT_CONTEXT",
)


def _assert_m3c_prompt_purity(text: str, label: str) -> None:
    leaks = validate_planplan_lexicon(text)
    if leaks:
        raise ValueError(f"Lexical purity violation in {label}: {leaks}")
    lower_t = text.lower()
    for w in ("summary", "summarize", "summaries"):
        if w in lower_t:
            raise ValueError(f"Forbidden condensation word {w!r} in {label}")
    for j in _BANNED_PROMPT_JARGON:
        if j in text:
            raise ValueError(f"Forbidden internal jargon {j!r} in {label}")


for _tpl_name, _tpl_text in (
    ("m3c_up_instruction", _UP_INSTRUCTION),
    ("m3c_down_instruction", _DOWN_INSTRUCTION),
    ("m3c_emit_system", _EMIT_SYSTEM),
    ("m3c_retry_duplicate", _RETRY_DUPLICATE_NOTE),
    ("m3c_retry_syntax", _RETRY_SYNTAX_NOTE),
):
    _assert_m3c_prompt_purity(_tpl_text, _tpl_name)


# ---------------------------------------------------------------------------
# Dataclass & Helpers
# ---------------------------------------------------------------------------


@dataclass
class M3CTestSuiteArtifact:
    """Authored Python test suite and telemetry produced by M3C."""

    node_id: str
    node_name: str
    test_code: str
    source: str
    used_pyramid: bool = False
    upward_levels: int = 0
    slice_count: int = 0
    reprojected_raw_sections: int = 0
    front_door_glossary_hits: List[str] = field(default_factory=list)
    latent_ids_used: List[str] = field(default_factory=list)
    conflict_refs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _handle_id(handle: Any) -> str:
    if isinstance(handle, dict):
        return str(handle.get("latent_id") or handle.get("handle_id") or handle.get("id") or "").strip()
    return str(getattr(handle, "latent_id", handle) or "").strip()


def _dedup_ids(ids: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for raw in ids:
        s = str(raw or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _combine_test_slices(slices: Sequence[str]) -> str:
    """Combine valid slice test suites into one executable Python module."""
    valid_slices = [s.strip() for s in slices if s and _is_valid_test_suite_ast(s)]
    if not valid_slices:
        return ""
    if len(valid_slices) == 1:
        return valid_slices[0] + "\n"
    io_elts, imports, body_blocks = [], [], []
    seen_imports: Set[str] = set()
    seen_names: Set[str] = set()
    for idx, src in enumerate(valid_slices):
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "IO_CASES" for t in stmt.targets
            ):
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    for elt in stmt.value.elts:
                        seg = (ast.get_source_segment(src, elt) or ast.unparse(elt)).strip()
                        if seg:
                            io_elts.append(seg)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                imp_src = ast.unparse(stmt).strip()
                if imp_src not in seen_imports:
                    seen_imports.add(imp_src)
                    imports.append(imp_src)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.name in seen_names:
                    stmt.name = f"{stmt.name}_s{idx}"
                seen_names.add(stmt.name)
                body_blocks.append(ast.unparse(stmt))
            else:
                body_blocks.append(ast.unparse(stmt))
    parts = [
        p
        for p in (
            "\n".join(imports) if imports else "",
            ("IO_CASES = [\n    " + ",\n    ".join(io_elts) + ",\n]") if io_elts else "",
            "\n\n".join(body_blocks) if body_blocks else "",
        )
        if p.strip()
    ]
    combined = "\n\n".join(parts).strip()
    return (combined + "\n") if (combined and _is_valid_test_suite_ast(combined)) else (max(valid_slices, key=len) + "\n")


# ---------------------------------------------------------------------------
# Public Module-Level Functions: `build_emit_prompt` & `validate_emitted_io_cases`
# ---------------------------------------------------------------------------


def build_emit_prompt(
    task_spec: str,
    target_node: Any,
    co_node_specs: Sequence[Any],
    *,
    worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
    forbidden_symbols: Sequence[str] = (),
    section_focus: str = "",
    slice_index: Optional[int] = None,
    total_slices: Optional[int] = None,
) -> str:
    """Build canonical plain-English `M3C` test-authoring prompt using `description` payload keys."""
    raw_meta = _spec_attr(target_node, "metadata", None)
    meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    calling_form = str(meta.get("calling_form") or "").strip()
    ratified_sym = str(meta.get("ratified_symbol") or "").strip()
    owner_cls = str(meta.get("oop_owner_class") or _spec_attr(target_node, "owner_class", "") or "").strip()
    method_name = str(meta.get("oop_method_name") or "").strip()
    if "." in ratified_sym:
        r_cls, r_meth = (p.strip() for p in ratified_sym.split(".", 1))
        owner_cls = owner_cls or r_cls
        method_name = method_name or r_meth
    init_sig = str(meta.get("init_signature") or "").strip()
    self_fields = list(meta.get("self_fields") or ())
    return_shape = str(meta.get("return_shape") or "").strip()

    ratified_iface: Dict[str, Any] = {}
    if calling_form:
        ratified_iface["calling_form"] = calling_form
    if owner_cls:
        ratified_iface["owner_class"] = owner_cls
    if method_name:
        ratified_iface["method_name"] = method_name
    if init_sig:
        ratified_iface["init_signature"] = init_sig
    if self_fields:
        ratified_iface["self_fields"] = self_fields
    if return_shape:
        ratified_iface["return_shape"] = return_shape

    t_info = {
        "name": _spec_attr(target_node, "name", ""),
        "kind": _spec_attr(target_node, "kind", ""),
        "signature": _spec_attr(target_node, "signature", "") or _spec_attr(target_node, "contract_signature", ""),
        "inputs": _spec_attr(target_node, "inputs", []),
        "outputs": _spec_attr(target_node, "outputs", []),
        "dependencies": _spec_attr(target_node, "dependencies", []),
        "description": (
            _spec_attr(target_node, "description", "")
            or _spec_attr(target_node, "summary", "")
            or _spec_attr(target_node, "definition", "")
        ),
    }
    related = [
        {
            "name": _spec_attr(c, "name", ""),
            "kind": _spec_attr(c, "kind", ""),
            "signature": _spec_attr(c, "signature", "") or _spec_attr(c, "contract_signature", ""),
            "description": (
                _spec_attr(c, "description", "")
                or _spec_attr(c, "summary", "")
                or _spec_attr(c, "definition", "")
            ),
        }
        for c in (co_node_specs or ())
        if str(_spec_attr(c, "name", "") or "").strip()
    ]
    forb = [str(s).strip() for s in (forbidden_symbols or ()) if str(s).strip()]
    parts: List[str] = []
    if not is_internal_helper_node(target_node) and str(task_spec or "").strip():
        parts.append(f"SPECIFICATION:\n{str(task_spec).strip()}")
    if str(section_focus or "").strip():
        lbl = f"SECTION FOCUS ({slice_index + 1}/{total_slices})" if slice_index is not None and total_slices else "SECTION FOCUS"
        parts.append(f"{lbl}:\n{str(section_focus).strip()}")
    target_block = f"TARGET:\n{json.dumps(t_info, indent=2, default=str)}"
    if ratified_iface:
        target_block += f"\nRATIFIED INTERFACE:\n{json.dumps(ratified_iface, indent=2, default=str)}"
    parts.append(target_block)
    if related:
        parts.append(f"RELATED ITEMS:\n{json.dumps(related, indent=2, default=str)}")
    if worked_examples:
        parts.append(f"PROVIDED EXAMPLES:\n{json.dumps(list(worked_examples), indent=2, default=str)}")
    if forb:
        parts.append(f"Do not call or reference these later-stage functions yet: {', '.join(forb)}.")
    target_name = str(t_info["name"] or "").strip() or "target"
    target_sig = str(t_info["signature"] or target_name).strip()
    if calling_form == "class_method" and owner_cls:
        eff_meth = method_name or target_name
        meth_alias = f" (or {target_name})" if eff_meth != target_name else ""
        parts.append(
            f"Write Python unit tests ONLY for method {eff_meth}{meth_alias} on class {owner_cls} ({target_sig}). "
            f"Do NOT call {eff_meth} as a bare top-level function: either emit IO_CASES dicts with "
            f"\"owner_class\": \"{owner_cls}\", \"init_args\": [...], optional \"init_kwargs\": {{...}}, "
            f"\"fn\": \"{eff_meth}\", \"args\": [...], and \"expected\"/\"expected_exc\", "
            f"OR write compact def test_*(): functions that instantiate obj = {owner_cls}(...) and call obj.{eff_meth}(...)."
        )
    else:
        parts.append(
            f"Write Python unit tests ONLY for {target_name} ({target_sig}); "
            f"every test must target {target_name} directly and never test a different function name."
        )
    parts.append(
        "Emit only a concise ```python ... ``` block containing 5 to 8 short IO_CASES dicts and 1 to 2 compact def test_*(): functions."
    )
    prompt = "\n\n".join(parts)
    _assert_m3c_prompt_purity(prompt, "build_emit_prompt")
    return prompt


def validate_emitted_io_cases(
    raw_text: str,
    *,
    target_name: str,
    expected_tokens: Sequence[str] = (),
    expected_exceptions: Sequence[str] = (),
    forbidden_symbols: Sequence[str] = (),
    min_unique_ratio: float = 0.6,
    oop_owner_class: str = "",
    oop_method_name: str = "",
) -> Dict[str, Any]:
    """Validate synthesized `IO_CASES` / `test_*` code for syntax, diversity, forbidden symbols, and spec fidelity."""
    cand = _clean_synthesized_test_code(_extract_fenced_python(raw_text))
    valid = cand if _is_valid_test_suite_ast(cand) else ""
    if not valid:
        salvaged = _salvage_truncated_test_suite(cand)
        if salvaged and _is_valid_test_suite_ast(salvaged):
            valid = salvaged
    if not valid:
        return {
            "valid": False,
            "cleaned_code": "",
            "retry_reason": "syntax_or_truncated",
            "raw_count": 0,
            "unique_count": 0,
        }

    try:
        tree = ast.parse(valid)
    except SyntaxError:
        return {
            "valid": False,
            "cleaned_code": "",
            "retry_reason": "syntax_or_truncated",
            "raw_count": 0,
            "unique_count": 0,
        }

    eff_owner = str(oop_owner_class or "").strip()
    eff_meth = str(oop_method_name or "").strip()
    allowed_names = {nm for nm in (target_name, eff_meth, eff_owner) if str(nm or "").strip()}
    allowed_target_fns: Set[str] = set()
    if target_name:
        allowed_target_fns.add(target_name)
    if eff_meth:
        allowed_target_fns.add(eff_meth)
    if eff_owner and eff_meth:
        allowed_target_fns.add(f"{eff_owner}.{eff_meth}")
    if eff_owner and target_name:
        allowed_target_fns.add(f"{eff_owner}.{target_name}")

    forb_set = {str(s).strip() for s in (forbidden_symbols or ()) if str(s).strip()} - allowed_names
    # Reject imports of candidate/solution or forbidden symbols, and verify target_name is targeted
    referenced_names: Set[str] = set()
    referenced_attrs: Set[str] = set()
    io_case_fns: List[str] = []
    io_case_excs: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                if mod in ("candidate", "solution") or mod in forb_set:
                    return {
                        "valid": False,
                        "cleaned_code": "",
                        "retry_reason": "spec_or_forbidden_violation",
                        "raw_count": 0,
                        "unique_count": 0,
                    }
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "").split(".")[0]
            imported = {a.name for a in node.names}
            if mod in ("candidate", "solution") or mod in forb_set or (imported & forb_set):
                return {
                    "valid": False,
                    "cleaned_code": "",
                    "retry_reason": "spec_or_forbidden_violation",
                    "raw_count": 0,
                    "unique_count": 0,
                }
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            referenced_names.add(node.func.id)
        elif isinstance(node, ast.Attribute):
            referenced_attrs.add(node.attr)
        elif isinstance(node, ast.Name):
            referenced_names.add(node.id)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "IO_CASES" for t in node.targets
        ):
            if isinstance(node.value, (ast.List, ast.Tuple)):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Dict):
                        for k, v in zip(elt.keys, elt.values):
                            if isinstance(k, ast.Constant) and k.value == "fn" and isinstance(v, ast.Constant) and isinstance(v.value, str):
                                io_case_fns.append(v.value)
                            elif isinstance(k, ast.Constant) and k.value == "expected_exc" and isinstance(v, ast.Constant) and isinstance(v.value, str):
                                io_case_excs.add(v.value)

    if forb_set and (referenced_names & forb_set):
        return {
            "valid": False,
            "cleaned_code": "",
            "retry_reason": "spec_or_forbidden_violation",
            "raw_count": 0,
            "unique_count": 0,
        }
    if allowed_names:
        if io_case_fns and not any(fn in allowed_target_fns for fn in io_case_fns):
            return {
                "valid": False,
                "cleaned_code": "",
                "retry_reason": "spec_or_forbidden_violation",
                "raw_count": 0,
                "unique_count": 0,
            }
        if not io_case_fns and not any(nm in (referenced_names | referenced_attrs) for nm in allowed_names):
            return {
                "valid": False,
                "cleaned_code": "",
                "retry_reason": "spec_or_forbidden_violation",
                "raw_count": 0,
                "unique_count": 0,
            }

    raw_n, uniq_n, has_other = _io_cases_diversity_stats(valid)
    if raw_n >= 4 and not has_other and (uniq_n < 3 or (uniq_n / max(1, raw_n)) < float(min_unique_ratio)):
        return {
            "valid": False,
            "cleaned_code": "",
            "retry_reason": "duplicate_cases",
            "raw_count": raw_n,
            "unique_count": uniq_n,
        }

    # Check expected_exceptions and expected_tokens if caller requested strict checks
    if expected_exceptions:
        has_exc_check = any(exc in io_case_excs or exc in valid for exc in expected_exceptions)
        if not has_exc_check:
            return {
                "valid": False,
                "cleaned_code": "",
                "retry_reason": "spec_or_forbidden_violation",
                "raw_count": raw_n,
                "unique_count": uniq_n,
            }
    if expected_tokens:
        if not any(tok in valid for tok in expected_tokens):
            return {
                "valid": False,
                "cleaned_code": "",
                "retry_reason": "spec_or_forbidden_violation",
                "raw_count": raw_n,
                "unique_count": uniq_n,
            }

    cleaned = _deduplicate_io_cases_code(valid) if raw_n > uniq_n else valid
    return {
        "valid": True,
        "cleaned_code": cleaned,
        "retry_reason": "",
        "raw_count": raw_n,
        "unique_count": uniq_n,
    }


# ---------------------------------------------------------------------------
# Conflict Probe Helper (M3B-vs-M3C Disagreement Detection)
# ---------------------------------------------------------------------------


def _probe_m3b_vs_m3c_conflicts(
    candidate_code: str,
    test_code: str,
    target_name: str,
    *,
    oop_owner_class: str = "",
    oop_method_name: str = "",
) -> List[Dict[str, Any]]:
    """Execute authored `IO_CASES` against candidate code in an isolated namespace to surface non-crashing mismatches."""
    if not candidate_code.strip() or not test_code.strip() or not target_name.strip():
        return []
    try:
        ast.parse(candidate_code)
        ast.parse(test_code)
    except SyntaxError:
        return []

    cand_ns: Dict[str, Any] = {}
    try:
        exec(compile(candidate_code, "<m3b_candidate>", "exec"), cand_ns)
        test_ns: Dict[str, Any] = {k: v for k, v in cand_ns.items() if not k.startswith("__")}
        exec(compile(test_code, "<m3c_tests>", "exec"), test_ns)
    except Exception:
        return []

    io_cases = test_ns.get("IO_CASES")
    if not isinstance(io_cases, (list, tuple)):
        return []

    eff_default_owner = str(oop_owner_class or "").strip()
    eff_default_meth = str(oop_method_name or "").strip()
    allowed_fns: Set[str] = {target_name}
    if eff_default_meth:
        allowed_fns.add(eff_default_meth)
    if eff_default_owner and eff_default_meth:
        allowed_fns.add(f"{eff_default_owner}.{eff_default_meth}")
    if eff_default_owner:
        allowed_fns.add(f"{eff_default_owner}.{target_name}")

    conflicts: List[Dict[str, Any]] = []
    for idx, case in enumerate(io_cases):
        if not isinstance(case, dict):
            continue
        case_fn_name = str(case.get("fn") or eff_default_meth or target_name).strip()
        case_owner = str(case.get("owner_class") or eff_default_owner or "").strip()
        if "." in case_fn_name:
            dot_cls, dot_meth = (p.strip() for p in case_fn_name.split(".", 1))
            eff_owner = case_owner or dot_cls
            eff_meth = dot_meth
        else:
            eff_owner = case_owner
            eff_meth = case_fn_name

        if case_fn_name not in allowed_fns and not eff_owner:
            continue

        args = case.get("args") or []
        kwargs = case.get("kwargs") or {}
        if "expected_exc" in case and case["expected_exc"]:
            continue
        if "expected" not in case:
            continue
        expected = case["expected"]

        fn: Any = None
        if eff_owner:
            cls_obj = cand_ns.get(eff_owner)
            if not isinstance(cls_obj, type):
                continue
            init_args = list(case.get("init_args") or ())
            init_kwargs = dict(case.get("init_kwargs") or {})
            try:
                inst = cls_obj(*init_args, **init_kwargs)
            except Exception:
                continue
            for m_cand in (eff_meth, eff_default_meth, target_name):
                if m_cand and callable(getattr(inst, m_cand, None)):
                    fn = getattr(inst, m_cand)
                    break
        else:
            for s_cand in (eff_meth, eff_default_meth, target_name):
                if s_cand and callable(cand_ns.get(s_cand)):
                    fn = cand_ns[s_cand]
                    break
        if not callable(fn):
            continue

        try:
            actual = fn(*args, **kwargs)
        except Exception:
            continue  # Crash errors go through normal M4/M3B repair; non-crashing mismatches raise CONFLICT_FLAGGED_M3B_VS_M3C
        if actual != expected:
            conflicts.append(
                {
                    "case_index": idx,
                    "fn": case_fn_name,
                    "args": repr(args),
                    "kwargs": repr(kwargs),
                    "m3b_actual": repr(actual),
                    "m3c_expected": repr(expected),
                    "status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                }
            )
    return conflicts


# ---------------------------------------------------------------------------
# M3C Test Authoring Pyramid Engine
# ---------------------------------------------------------------------------


class M3CTestAuthorPyramid:
    """Node-scoped M3C Test Authoring Engine wired to ActiveRCGCircuit & RCGReferenceEnvelope."""

    def __init__(
        self,
        *,
        max_retries: int = 1,
        recurrent_steps: int = 2,
        section_size: int = 480,
    ) -> None:
        self.max_retries = max(0, int(max_retries))
        self.recurrent_steps = max(1, int(recurrent_steps))
        self.section_size = max(120, int(section_size))
        self.trinity = LosslessTrinity(
            module_name="code_implementation.m3c_test_author",
            section_size=self.section_size,
            local_depth=1,
            recurrent_steps=self.recurrent_steps,
        )
        self._test_cache: Dict[str, M3CTestSuiteArtifact] = {}
        self._node_suite_cache: Dict[str, M3CTestSuiteArtifact] = {}

    @staticmethod
    def _filter_live_handles(
        candidate_ids: Sequence[str],
        backend: Any,
        *,
        has_raw_fallback: bool = False,
    ) -> List[str]:
        cleaned = _dedup_ids(candidate_ids)
        if not cleaned or backend is None:
            return []
        local_h = getattr(backend, "local_handles", None)
        store = getattr(backend, "latent_store", None)
        if isinstance(local_h, dict) and local_h:
            return [lid for lid in cleaned if lid in local_h or (isinstance(store, dict) and lid in store)]
        if isinstance(store, dict) and store:
            return [lid for lid in cleaned if lid in store]
        return [] if (isinstance(local_h, dict) and has_raw_fallback) else cleaned

    @staticmethod
    def _apply_front_door(
        prompt_text: str,
        bridge: Any,
        backend: Any,
    ) -> Tuple[str, List[str], List[str]]:
        if bridge is None:
            return prompt_text, [], []
        hook = getattr(bridge, "attach_core_front_door_context", None)
        if callable(hook):
            try:
                res = hook(prompt_text, backend=backend, source_node_id="@rcg/m3c")
            except TypeError:
                try:
                    res = hook(prompt_text, backend=backend)
                except TypeError:
                    res = hook(prompt_text)
            if isinstance(res, dict):
                prior = str(res.get("prior_notes_block") or res.get("prior_notes") or "").strip()
                enriched = str(res.get("enriched_text") or "").strip()
                lids = _dedup_ids([str(x) for x in (res.get("latent_ids") or ())])
                raw_hits = (
                    res.get("front_door_glossary_hits")
                    or res.get("glossary_hits")
                    or res.get("glossary_matches")
                    or res.get("matched_glossary")
                    or ()
                )
                hits = list(
                    dict.fromkeys(
                        (str(x.get("term") or x.get("name") or "") if isinstance(x, dict) else str(x)).strip()
                        for x in raw_hits
                        if (str(x.get("term") or x.get("name") or "") if isinstance(x, dict) else str(x)).strip()
                    )
                )
                out_prompt = enriched or (f"{prior}\n\n{prompt_text}" if prior else prompt_text)
                return out_prompt, lids, hits
        return prompt_text, [], []

    @staticmethod
    def _build_emit_prompt(
        task_spec: str,
        target_node: Any,
        co_node_specs: Sequence[Any],
        *,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        forbidden_symbols: Sequence[str] = (),
        section_focus: str = "",
        slice_index: Optional[int] = None,
        total_slices: Optional[int] = None,
    ) -> str:
        return build_emit_prompt(
            task_spec,
            target_node,
            co_node_specs,
            worked_examples=worked_examples,
            forbidden_symbols=forbidden_symbols,
            section_focus=section_focus,
            slice_index=slice_index,
            total_slices=total_slices,
        )

    def _emit_single_slice(
        self,
        prompt_text: str,
        latent_ids: Sequence[str],
        backend: Any,
        bridge: Any,
        *,
        target_name: str = "",
        forbidden_symbols: Sequence[str] = (),
        oop_owner_class: str = "",
        oop_method_name: str = "",
    ) -> Tuple[str, List[str], List[str]]:
        full_prompt, fd_lids, fd_hits = self._apply_front_door(prompt_text, bridge, backend)
        lids = _dedup_ids([*latent_ids, *fd_lids]) or ["m3c_test_spec"]
        retry_note = ""
        for attempt in range(self.max_retries + 1):
            cur_prompt = full_prompt if attempt == 0 else f"{full_prompt}\n\n{retry_note}"
            try:
                raw = backend.generate(system=_EMIT_SYSTEM, latent_ids=lids, prompt=cur_prompt, max_tokens=1600, temperature=0.0)
            except TypeError:
                raw = backend.generate(_EMIT_SYSTEM, lids, cur_prompt)
            txt = raw.get("text", "") if isinstance(raw, dict) else str(raw or "")
            verdict = validate_emitted_io_cases(
                txt,
                target_name=target_name,
                forbidden_symbols=forbidden_symbols,
                oop_owner_class=oop_owner_class,
                oop_method_name=oop_method_name,
            )
            if verdict["valid"]:
                return str(verdict["cleaned_code"]), lids, fd_hits
            retry_note = _RETRY_DUPLICATE_NOTE if verdict["retry_reason"] == "duplicate_cases" else _RETRY_SYNTAX_NOTE
        return "", lids, fd_hits

    def _run_service_core_pyramid(self, section_ids: Sequence[str], backend: Any) -> Tuple[List[str], int]:
        """Fold >1 section handles upward in O(log N) rounds, then push apex down to leaves."""
        cur, upward_levels = list(section_ids), 0
        while len(cur) > 1:
            ops = [
                {
                    "role": "up",
                    "instruction": _UP_INSTRUCTION,
                    "inputs": [cur[i], cur[i + 1]],
                    "anchor_id": cur[i],
                    "max_vecs": 0,
                    "recurrent_steps": self.recurrent_steps,
                }
                for i in range(0, len(cur) - 1, 2)
            ]
            carry = [cur[-1]] if len(cur) % 2 == 1 else []
            cur = [_handle_id(h) for h in LosslessMultiBasisPyramid._chunked_mix_batch(backend, ops, max_chunk_ops=2)] + carry
            upward_levels += 1
        global_apex_id = cur[0]
        down_ops = [
            {
                "role": "down",
                "instruction": _DOWN_INSTRUCTION,
                "inputs": [global_apex_id, sec_id],
                "anchor_id": sec_id,
                "max_vecs": 0,
                "recurrent_steps": self.recurrent_steps,
            }
            for sec_id in section_ids
        ]
        down_handles = LosslessMultiBasisPyramid._chunked_mix_batch(backend, down_ops, max_chunk_ops=2)
        return [_handle_id(h) or sec_id for h, sec_id in zip(down_handles, section_ids)], upward_levels

    def build_scoped_spec_pyramid(
        self,
        target_node: Any,
        *,
        bridge: Optional[Any] = None,
        backend: Optional[Any] = None,
        section_latent_ids: Sequence[str] = (),
        spec_sections: Sequence[str] = (),
        grounding_latent_ids: Sequence[str] = (),
        m1_apex_id: str = "",
    ) -> Tuple[List[str], List[str], List[str], int, int]:
        """Scope test authoring strictly to target node's spec handle(s), M1 apex, 1-hop co-nodes, and M1 data nodes."""
        node_name = str(_spec_attr(target_node, "name", "") or "").strip()
        node_id = str(_spec_attr(target_node, "node_id", node_name) or node_name)
        node_lid = str(_spec_attr(target_node, "latent_id", "") or _spec_attr(target_node, "kv_handle_id", "") or "").strip()

        raw_secs = [str(s) for s in (spec_sections or ()) if str(s or "").strip()]
        cand_sec_ids = list(section_latent_ids or ())
        if not cand_sec_ids and node_lid:
            cand_sec_ids = [node_lid]

        # Query ActiveRCGCircuit directly for 1-hop co-node handles and matching @rcg/input_analysis/data/* handles
        extra_grounding: List[str] = list(grounding_latent_ids or ())
        if m1_apex_id:
            extra_grounding.append(m1_apex_id)

        circuit = getattr(bridge, "circuit", None) if bridge is not None else None
        if circuit is not None:
            headers = getattr(circuit, "headers", None)
            if isinstance(headers, dict):
                # 1-hop neighbors via circuit edges
                one_hop_ids: Set[str] = set()
                for edge in getattr(circuit, "edges", []) or []:
                    src = getattr(edge, "src_id", None)
                    dst = getattr(edge, "dst_id", None)
                    if src == node_id and dst:
                        one_hop_ids.add(str(dst))
                    elif dst == node_id and src:
                        one_hop_ids.add(str(src))
                for nid in one_hop_ids:
                    hdr = headers.get(nid)
                    if hdr is not None:
                        lid = str((getattr(hdr, "metadata", {}) or {}).get("latent_id") or "")
                        if lid:
                            extra_grounding.append(lid)
                # Matching isolated M1 verbatim data nodes
                for hid, hdr in headers.items():
                    if str(hid).startswith("@rcg/input_analysis/data/"):
                        meta = getattr(hdr, "metadata", {}) or {}
                        syms = set(meta.get("symbols") or ())
                        if not syms or node_name in syms:
                            lid = str(meta.get("latent_id") or "")
                            if lid:
                                extra_grounding.append(lid)

        live_sec_ids = self._filter_live_handles(cand_sec_ids, backend, has_raw_fallback=bool(raw_secs))
        live_grounding_ids = self._filter_live_handles(extra_grounding, backend)
        reprojected = 0

        if not live_sec_ids:
            encode_texts = raw_secs or [node_name or "target"]
            enc_fn = getattr(backend, "encode_batch", None) if backend is not None else None
            if callable(enc_fn):
                items = [{"text": txt, "role": "m3c_test_section"} for txt in encode_texts]
                try:
                    encoded = enc_fn(items, max_vecs=0)
                except TypeError:
                    encoded = enc_fn(items)
                live_sec_ids = [_handle_id(h) for h in encoded if _handle_id(h)]
                reprojected = len(encode_texts)
            if not live_sec_ids:
                live_sec_ids = ["m3c_test_section_0"]

        slice_texts = raw_secs if len(raw_secs) == len(live_sec_ids) else [""] * len(live_sec_ids)
        used_pyramid = len(live_sec_ids) > 1 and backend is not None and callable(getattr(backend, "mix_batch", None))
        if used_pyramid:
            leaf_ids, upward_levels = self._run_service_core_pyramid(live_sec_ids, backend)
        else:
            leaf_ids, upward_levels = list(live_sec_ids), 0

        return leaf_ids, slice_texts, live_grounding_ids, upward_levels, reprojected

    # ------------------------------------------------------------------
    # Reference-Only Entrypoint (`author_node_io_cases`)
    # ------------------------------------------------------------------

    def author_node_io_cases(
        self,
        envelope: RCGReferenceEnvelope,
        *,
        bridge: Any,
        backend: Any = None,
        force_regenerate: bool = False,
        tick: Optional[int] = None,
    ) -> RCGReferenceEnvelope:
        """Dereference `envelope`, query `ActiveRCGCircuit` directly, author behavioral `IO_CASES` & conflict nodes, and return `RCGReferenceEnvelope`."""
        eff_bridge = _adapt_bridge(bridge, getattr(bridge, "circuit", None))
        verify_reg = bridge is not None and callable(getattr(bridge, "dereference_rcg_refs", None))
        assert_reference_only_envelope(envelope, bridge=eff_bridge, verify_registered=verify_reg)
        bundle = dereference_envelope_bundle(envelope, eff_bridge, verify_registered=verify_reg)

        circuit = getattr(eff_bridge, "circuit", None)
        target_rec = dict(bundle.target_record or {})
        all_records = dict(bundle.referenced_records or {})

        # Locate ratified PlanPlan record from target_ref (@rcg/plan/<nid>) or ref_ids
        plan_uri = ""
        plan_rec: Optional[Dict[str, Any]] = None
        if envelope.target_ref.startswith("@rcg/plan/") or str(target_rec.get("kind") or "").lower() == "plan":
            plan_uri = envelope.target_ref
            plan_rec = target_rec
        else:
            for ref_uri in envelope.ref_ids:
                if str(ref_uri).startswith("@rcg/plan/"):
                    cand_plan = all_records.get(ref_uri)
                    if isinstance(cand_plan, dict):
                        plan_uri = str(ref_uri)
                        plan_rec = cand_plan
                        break

        plan_spec = plan_rec.get("node_spec") if isinstance(plan_rec, dict) and plan_rec.get("node_spec") is not None else plan_rec
        spec_src = plan_spec if plan_spec is not None else target_rec

        node_name = str(
            _spec_attr(spec_src, "name", "")
            or (plan_rec.get("name") if isinstance(plan_rec, dict) else "")
            or target_rec.get("name")
            or target_rec.get("symbol_name")
            or envelope.target_ref.rsplit("/", 1)[-1]
        ).strip() or "node"
        node_id = str(
            _spec_attr(spec_src, "node_id", "")
            or (plan_rec.get("node_id") if isinstance(plan_rec, dict) else "")
            or target_rec.get("node_id")
            or envelope.target_ref
        )
        node_kind = str(
            _spec_attr(spec_src, "kind", "")
            or _spec_attr(spec_src, "node_kind", "")
            or (plan_rec.get("node_kind") or plan_rec.get("kind") if isinstance(plan_rec, dict) else "")
            or target_rec.get("node_kind")
            or target_rec.get("kind")
            or "function"
        ).strip()
        node_meta: Dict[str, Any] = dict(target_rec.get("metadata") or {})
        if isinstance(plan_rec, dict) and isinstance(plan_rec.get("metadata"), dict):
            node_meta.update(plan_rec["metadata"])
        raw_spec_meta = _spec_attr(spec_src, "metadata", None)
        if isinstance(raw_spec_meta, dict):
            node_meta.update(raw_spec_meta)

        target_node = {
            "node_id": node_id,
            "name": node_name,
            "kind": node_kind,
            "signature": str(
                _spec_attr(spec_src, "signature", "")
                or _spec_attr(spec_src, "contract_signature", "")
                or (plan_rec.get("signature") if isinstance(plan_rec, dict) else "")
                or target_rec.get("signature")
                or target_rec.get("contract_signature")
                or ""
            ),
            "inputs": list(
                _spec_attr(spec_src, "inputs", None)
                or (plan_rec.get("inputs") if isinstance(plan_rec, dict) else None)
                or target_rec.get("inputs")
                or []
            ),
            "outputs": list(
                _spec_attr(spec_src, "outputs", None)
                or (plan_rec.get("outputs") if isinstance(plan_rec, dict) else None)
                or target_rec.get("outputs")
                or []
            ),
            "dependencies": list(
                _spec_attr(spec_src, "dependencies", None)
                or (plan_rec.get("dependencies") if isinstance(plan_rec, dict) else None)
                or target_rec.get("dependencies")
                or []
            ),
            "description": str(
                _spec_attr(spec_src, "description", "")
                or _spec_attr(spec_src, "summary", "")
                or (plan_rec.get("description") or plan_rec.get("summary") or plan_rec.get("rcg1_spec") if isinstance(plan_rec, dict) else "")
                or target_rec.get("description")
                or target_rec.get("summary")
                or target_rec.get("rcg1_spec")
                or ""
            ),
            "latent_id": str(
                _spec_attr(spec_src, "kv_handle_id", "")
                or _spec_attr(spec_src, "latent_id", "")
                or (plan_rec.get("kv_handle_id") or plan_rec.get("latent_id") if isinstance(plan_rec, dict) else "")
                or target_rec.get("kv_handle_id")
                or target_rec.get("latent_id")
                or ""
            ),
            "owner_class": str(
                _spec_attr(spec_src, "owner_class", "")
                or node_meta.get("oop_owner_class")
                or target_rec.get("owner_class")
                or ""
            ).strip(),
            "metadata": node_meta,
        }
        for _extra_k in ("level", "in_file", "is_public_entrypoint", "is_entrypoint", "sub_node_ids"):
            _ev = _spec_attr(spec_src, _extra_k, None)
            if _ev is not None:
                target_node[_extra_k] = _ev

        # Collect connected spec rules, @rcg/input_analysis/data/* verbatim data nodes, co-nodes, and M3B candidate code
        spec_sections: List[str] = []
        section_latent_ids: List[str] = []
        grounding_latent_ids: List[str] = []
        co_node_specs: List[Dict[str, Any]] = []
        worked_examples: List[Dict[str, Any]] = []
        # NOTE: candidate_code is strictly for post-authoring conflict probing, never passed to prompt/test authoring.
        candidate_code = str(target_rec.get("code") or "")
        m1_apex_id = str(
            target_rec.get("m1_apex_id")
            or (plan_rec.get("m1_apex_id") if isinstance(plan_rec, dict) else "")
            or ""
        )
        forbidden_symbols: List[str] = list(
            target_rec.get("forbidden_symbols")
            or (plan_rec.get("forbidden_symbols") if isinstance(plan_rec, dict) else None)
            or ()
        )

        if target_node["latent_id"]:
            section_latent_ids.append(target_node["latent_id"])

        code_match_names = {
            nm
            for nm in (
                node_name,
                str(node_meta.get("ratified_symbol") or "").strip(),
                str(node_meta.get("oop_method_name") or "").strip(),
            )
            if nm
        }
        for uri, rec in all_records.items():
            if uri == envelope.target_ref or uri == plan_uri or not isinstance(rec, dict):
                continue
            rk = str(rec.get("kind") or "").lower()
            lid = str(rec.get("kv_handle_id") or rec.get("latent_id") or "").strip()
            if uri.startswith("@rcg/input_analysis/data/") or rk == "data":
                if lid:
                    grounding_latent_ids.append(lid)
                wx_map = rec.get("worked_examples_by_symbol") or {}
                if isinstance(wx_map, dict) and node_name in wx_map:
                    for ex in wx_map[node_name] or ():
                        if isinstance(ex, dict):
                            worked_examples.append(dict(ex))
                elif isinstance(rec.get("worked_examples"), list):
                    for ex in rec["worked_examples"]:
                        if isinstance(ex, dict):
                            worked_examples.append(dict(ex))
                raw_data_txt = str(rec.get("rcg1_spec") or rec.get("raw_text") or rec.get("description") or "").strip()
                if raw_data_txt:
                    spec_sections.append(raw_data_txt)
            elif (uri.startswith("@rcg/code/node/") or rk in ("code", "candidate")) and not candidate_code:
                rec_sym = str(rec.get("symbol_name") or rec.get("name") or "").strip()
                rec_nid = str(rec.get("node_id") or "").strip()
                if rec_nid == node_id or rec_sym in code_match_names or (uri.startswith("@rcg/code/node/") and not rec_sym):
                    candidate_code = str(rec.get("code") or "")
            elif rk in ("ontology_node", "co_node", "plan"):
                co_node_specs.append(
                    {
                        "name": str(rec.get("name") or uri.rsplit("/", 1)[-1]),
                        "kind": str(rec.get("node_kind") or rec.get("kind") or "function"),
                        "signature": str(rec.get("signature") or ""),
                        "description": str(rec.get("description") or rec.get("summary") or rec.get("rcg1_spec") or ""),
                    }
                )
                if lid:
                    grounding_latent_ids.append(lid)
            else:
                txt = str(rec.get("rcg1_spec") or rec.get("spec_text") or rec.get("description") or "").strip()
                if txt:
                    spec_sections.append(txt)
                if lid:
                    section_latent_ids.append(lid)

        # Query ActiveRCGCircuit directly for propagated received_context, headers, and 1-hop co-node connectors
        if circuit is not None:
            rc_map = getattr(circuit, "received_context", None) or {}
            if isinstance(rc_map, dict):
                for cid in dict.fromkeys([envelope.target_ref, node_id, node_name, *bundle.propagated_context.keys()]):
                    ctx = rc_map.get(cid)
                    if not isinstance(ctx, dict):
                        continue
                    for rc_key in ("inherited_contracts", "inherited_negatives", "inherited_callable_profiles", "inherited_partials"):
                        vals = ctx.get(rc_key)
                        if isinstance(vals, (list, tuple)):
                            for item in vals:
                                txt = item if isinstance(item, str) else json.dumps(item, sort_keys=True, default=str)
                                if txt.strip() and txt.strip() not in spec_sections:
                                    spec_sections.append(txt.strip())

            headers = getattr(circuit, "headers", None)
            if isinstance(headers, dict):
                for hid, hdr in headers.items():
                    if str(hid).startswith("@rcg/input_analysis/data/"):
                        meta = getattr(hdr, "metadata", {}) or {}
                        wx_map = meta.get("worked_examples_by_symbol") or {}
                        if isinstance(wx_map, dict) and node_name in wx_map:
                            for ex in wx_map[node_name] or ():
                                if isinstance(ex, dict) and ex not in worked_examples:
                                    worked_examples.append(dict(ex))

        for edge in bundle.neighborhood_edges or ():
            if isinstance(edge, dict):
                rule = str(edge.get("shared_format_rule") or edge.get("description") or "").strip()
                if rule and rule not in spec_sections:
                    spec_sections.append(rule)

        task_spec = "\n\n".join(spec_sections) or str(target_node["description"])
        node_slug = _safe_uri_slug(node_id.replace(".", "/"))
        tests_uri = normalize_rcg_uri(f"@rcg/tests/{node_slug}", field_name="target_ref")

        # Author tests for BOTH top-level entrypoints AND behavioral helper functions/methods
        # (only pure exception classes and structural component_class shells are skipped)
        is_behavioral_helper = is_internal_helper_node(target_node) and bool(
            target_node["signature"]
            or node_meta.get("oop_role") == "method"
            or node_meta.get("calling_form") == "class_method"
        )
        art = self.author_tests_for_node(
            task_spec,
            target_node,
            backend=backend,
            bridge=eff_bridge,
            co_node_specs=co_node_specs,
            worked_examples=worked_examples or None,
            section_latent_ids=section_latent_ids,
            spec_sections=spec_sections,
            grounding_latent_ids=grounding_latent_ids,
            forbidden_symbols=forbidden_symbols,
            allow_helper_synthesis=is_behavioral_helper,
            force_regenerate=force_regenerate,
            m1_apex_id=m1_apex_id,
        )

        # Detect M3B-vs-M3C disagreements without ever dropping failing test cases
        conflict_uris: List[str] = []
        has_authoritative_rung0 = bool(node_meta.get("verified_rung0"))
        if art.test_code and candidate_code and not has_authoritative_rung0:
            conflicts = _probe_m3b_vs_m3c_conflicts(
                candidate_code,
                art.test_code,
                node_name,
                oop_owner_class=str(node_meta.get("oop_owner_class") or ""),
                oop_method_name=str(node_meta.get("oop_method_name") or ""),
            )
            for idx, c_item in enumerate(conflicts):
                c_uri = normalize_rcg_uri(f"@rcg/conflict/{node_slug}/c{idx}", field_name="ref_ids")
                _register_hub_record(
                    eff_bridge,
                    c_uri,
                    {
                        "kind": "CONFLICT_FLAGGED_M3B_VS_M3C",
                        "status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                        "node_id": node_id,
                        "target_symbol": node_name,
                        **c_item,
                        "certainty_u": 0.65,
                    },
                )
                if circuit is not None and callable(getattr(circuit, "register_node", None)):
                    conflict_nid = f"conflict::m3b_vs_m3c::{node_id}::{idx}"
                    circuit.register_node(
                        node_id=conflict_nid,
                        designation="node",
                        text_for_sig=f"{conflict_nid}:{c_item}",
                        certainty=0.65,
                        mismatch_tension=0.90,
                        status="falsified",
                        metadata={"status": "CONFLICT_FLAGGED_M3B_VS_M3C", **c_item},
                    )
                    _emit_circuit_connector_edge(
                        circuit,
                        eff_bridge,
                        tests_uri,
                        conflict_nid,
                        "m3b_vs_m3c_conflict",
                        metadata=c_item,
                    )
                else:
                    _emit_circuit_connector_edge(
                        circuit,
                        eff_bridge,
                        tests_uri,
                        c_uri,
                        "m3b_vs_m3c_conflict",
                        metadata=c_item,
                    )
                conflict_uris.append(c_uri)

        art.conflict_refs = list(conflict_uris)

        # Write-Before-Send: commit authored IO_CASES artifact into Hub before building envelope
        _register_hub_record(
            eff_bridge,
            tests_uri,
            {
                "kind": "test",
                "node_id": node_id,
                "node_name": node_name,
                "test_code": art.test_code,
                "source": art.source,
                "used_pyramid": art.used_pyramid,
                "upward_levels": art.upward_levels,
                "slice_count": art.slice_count,
                "conflict_refs": list(conflict_uris),
                "certainty_u": 0.85 if art.test_code else 0.50,
            },
        )
        _emit_circuit_connector_edge(
            circuit,
            eff_bridge,
            tests_uri,
            envelope.target_ref,
            "verifies",
            metadata={"source": art.source, "node_name": node_name},
        )

        out_tick = int(tick if tick is not None else max(envelope.tick + 1, 1))
        return build_reference_envelope(
            sender_module="code_builder",
            receiver_module="operations_coordinating",
            target_ref=tests_uri,
            ref_ids=conflict_uris,
            relation="flags_conflict" if conflict_uris else "supplies_context",
            intent="escalate_conflict" if conflict_uris else "author_tests",
            tick=out_tick,
            bridge=eff_bridge,
            verify_registered=True,
        )

    def author_tests_for_node(
        self,
        task_spec: str,
        target_node: Any,
        *,
        backend: Any = None,
        bridge: Any = None,
        co_node_specs: Sequence[Any] = (),
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        section_latent_ids: Sequence[str] = (),
        spec_sections: Sequence[str] = (),
        grounding_latent_ids: Sequence[str] = (),
        forbidden_symbols: Sequence[str] = (),
        allow_helper_synthesis: bool = False,
        force_regenerate: bool = False,
        m1_apex_id: str = "",
    ) -> M3CTestSuiteArtifact:
        """Author behavioral unit tests for a single target node (entrypoint or behavioral helper)."""
        node_id = str(_spec_attr(target_node, "node_id", "") or "")
        node_name = str(_spec_attr(target_node, "name", "") or "").strip() or "node"
        if is_exception_node(target_node) or is_component_class_node(target_node):
            return M3CTestSuiteArtifact(node_id=node_id, node_name=node_name, test_code="", source="skipped_structural_node")

        node_sig = str(_spec_attr(target_node, "signature", "") or _spec_attr(target_node, "contract_signature", "") or "").strip()
        raw_node_meta = _spec_attr(target_node, "metadata", None)
        node_meta = dict(raw_node_meta) if isinstance(raw_node_meta, dict) else {}
        ratified_sym = str(node_meta.get("ratified_symbol") or "").strip()
        oop_owner_class = str(node_meta.get("oop_owner_class") or _spec_attr(target_node, "owner_class", "") or "").strip()
        oop_method_name = str(node_meta.get("oop_method_name") or "").strip()
        if "." in ratified_sym:
            r_cls, r_meth = (p.strip() for p in ratified_sym.split(".", 1))
            oop_owner_class = oop_owner_class or r_cls
            oop_method_name = oop_method_name or r_meth
        calling_form = str(node_meta.get("calling_form") or "").strip()
        is_beh_helper = bool(
            node_sig
            or node_meta.get("oop_role") == "method"
            or calling_form == "class_method"
        )
        if is_internal_helper_node(target_node) and not worked_examples and not allow_helper_synthesis and not is_beh_helper:
            return M3CTestSuiteArtifact(node_id=node_id, node_name=node_name, test_code="", source="skipped_internal_helper")

        key_blob = json.dumps(
            {
                "spec": str(task_spec or ""),
                "name": node_name,
                "sig": node_sig,
                "co": [str(_spec_attr(c, "name", "") or "") for c in co_node_specs],
                "wx": list(worked_examples or ()),
                "sec_ids": list(section_latent_ids),
                "secs": list(spec_sections),
                "forb": sorted(str(x) for x in forbidden_symbols),
                "helper": bool(allow_helper_synthesis or is_beh_helper),
                "owner_cls": oop_owner_class,
                "meth": oop_method_name,
                "calling_form": calling_form,
            },
            sort_keys=True,
            default=repr,
        )
        cache_key = hashlib.sha256(key_blob.encode("utf-8")).hexdigest()[:24]
        if not force_regenerate and cache_key in self._test_cache:
            return self._test_cache[cache_key]

        if backend is None or not callable(getattr(backend, "generate", None)):
            wx_code = _worked_examples_to_io_cases(node_name, worked_examples or ()) if worked_examples else ""
            art = M3CTestSuiteArtifact(
                node_id=node_id,
                node_name=node_name,
                test_code=wx_code,
                source="worked_examples" if wx_code else "no_backend",
            )
            if wx_code:
                self._test_cache[cache_key] = art
            return art

        eff_spec_sections = list(spec_sections or ())
        if not eff_spec_sections and str(task_spec or "").strip():
            eff_spec_sections = [str(task_spec).strip()]

        leaf_ids, slice_texts, live_grounding_ids, upward_levels, reprojected = self.build_scoped_spec_pyramid(
            target_node,
            bridge=bridge,
            backend=backend,
            section_latent_ids=section_latent_ids,
            spec_sections=eff_spec_sections,
            grounding_latent_ids=grounding_latent_ids,
            m1_apex_id=m1_apex_id,
        )
        used_pyramid = upward_levels > 0

        slice_codes: List[str] = []
        all_lids: List[str] = []
        all_hits: List[str] = []
        total_slices = len(leaf_ids)
        for idx, (leaf_id, sec_hint) in enumerate(zip(leaf_ids, slice_texts)):
            prompt_txt = build_emit_prompt(
                task_spec,
                target_node,
                co_node_specs,
                worked_examples=worked_examples,
                forbidden_symbols=forbidden_symbols,
                section_focus=sec_hint,
                slice_index=idx if total_slices > 1 else None,
                total_slices=total_slices if total_slices > 1 else None,
            )
            code, used_lids, hits = self._emit_single_slice(
                prompt_txt,
                [leaf_id, *live_grounding_ids],
                backend,
                bridge,
                target_name=node_name,
                forbidden_symbols=forbidden_symbols,
                oop_owner_class=oop_owner_class,
                oop_method_name=oop_method_name,
            )
            if code:
                slice_codes.append(code)
            all_lids.extend(used_lids)
            all_hits.extend(hits)

        combined_code = _combine_test_slices(slice_codes)
        source = "m3c_pyramid" if used_pyramid else "m3c_single"
        if not combined_code and worked_examples:
            combined_code = _worked_examples_to_io_cases(node_name, worked_examples)
            source = "worked_examples_fallback" if combined_code else source
        artifact = M3CTestSuiteArtifact(
            node_id=node_id,
            node_name=node_name,
            test_code=combined_code,
            source=source,
            used_pyramid=used_pyramid,
            upward_levels=upward_levels,
            slice_count=total_slices,
            reprojected_raw_sections=reprojected,
            front_door_glossary_hits=list(dict.fromkeys(all_hits)),
            latent_ids_used=_dedup_ids(all_lids),
        )
        if combined_code:
            self._test_cache[cache_key] = artifact
            spec_digest = hashlib.sha256(str(task_spec or "").encode("utf-8")).hexdigest()[:16]
            self._node_suite_cache[f"{spec_digest}::{node_name}"] = artifact
        return artifact

    def author_tests_for_module(
        self,
        task_spec: str,
        target_nodes: Sequence[Any],
        *,
        backend: Any = None,
        bridge: Any = None,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        section_latent_ids: Sequence[str] = (),
        spec_sections: Sequence[str] = (),
        grounding_latent_ids: Sequence[str] = (),
        force_regenerate: bool = False,
    ) -> M3CTestSuiteArtifact:
        """Author module-level integration tests across entrypoints and behavioral helpers."""
        nodes_list = list(target_nodes or ())
        non_root = [
            n
            for n in nodes_list
            if str(_spec_attr(n, "kind", "") or "").lower() != "package"
            and int(_spec_attr(n, "level", 1) or 0) > 0
        ]
        eff_nodes = non_root or nodes_list
        testable = [
            n
            for n in eff_nodes
            if not is_exception_node(n)
            and not is_component_class_node(n)
        ]
        if not testable and eff_nodes:
            testable = [eff_nodes[0]]
        spec_digest = hashlib.sha256(str(task_spec or "").encode("utf-8")).hexdigest()[:16]
        arts: List[M3CTestSuiteArtifact] = []
        for tn in testable:
            tn_name = str(_spec_attr(tn, "name", "") or "").strip() or "node"
            cached = None if force_regenerate else self._node_suite_cache.get(f"{spec_digest}::{tn_name}")
            if cached is not None and cached.test_code:
                arts.append(cached)
            else:
                tn_lid = str(_spec_attr(tn, "latent_id", "") or "").strip()
                tn_sec_ids = [tn_lid] if tn_lid else section_latent_ids
                tn_spec_secs = () if tn_lid else spec_sections
                arts.append(
                    self.author_tests_for_node(
                        task_spec,
                        tn,
                        backend=backend,
                        bridge=bridge,
                        co_node_specs=eff_nodes,
                        worked_examples=worked_examples,
                        section_latent_ids=tn_sec_ids,
                        spec_sections=tn_spec_secs,
                        grounding_latent_ids=grounding_latent_ids,
                        allow_helper_synthesis=True,
                        force_regenerate=force_regenerate,
                    )
                )
        combined = _combine_test_slices([a.test_code for a in arts if a.test_code])
        root_node = next(
            (n for n in nodes_list if str(_spec_attr(n, "kind", "") or "").lower() == "package" or int(_spec_attr(n, "level", 1) or 0) == 0),
            None,
        )
        mod_id = str(_spec_attr(root_node, "node_id", "") or "module::root") if root_node is not None else (arts[0].node_id if arts else "module::root")
        mod_name = str(_spec_attr(root_node, "name", "") or "assembled_module") if root_node is not None else (arts[0].node_name if arts else "assembled_module")
        return M3CTestSuiteArtifact(
            node_id=mod_id,
            node_name=mod_name,
            test_code=combined,
            source=arts[0].source if arts else "m3c_module",
            used_pyramid=any(a.used_pyramid for a in arts),
            upward_levels=max((a.upward_levels for a in arts), default=0),
            slice_count=sum(a.slice_count for a in arts),
            reprojected_raw_sections=sum(a.reprojected_raw_sections for a in arts),
            front_door_glossary_hits=list(dict.fromkeys(h for a in arts for h in a.front_door_glossary_hits)),
            latent_ids_used=_dedup_ids([lid for a in arts for lid in a.latent_ids_used]),
        )


__all__ = [
    "M3CTestAuthorPyramid",
    "M3CTestSuiteArtifact",
    "build_emit_prompt",
    "validate_emitted_io_cases",
]
