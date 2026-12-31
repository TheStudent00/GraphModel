"""M1 Input Analysis Module (Pillar 4, `[0_5_4_0]`).

Acts as the exclusive entry outer-door boundary where raw external task
specifications enter `FiveModulePyramidMind`:
- `normalize_example_cases`: deterministic zero-LLM normalizer for JSON, JSONL,
  CSV, Python literals, markdown call lines, and markdown pipe tables.
- `M1InputAnalysisModule.isolate_rules_vs_verbatim_data`: separates verbatim
  fixture blocks and external data paths into `@rcg/input_analysis/data/*`
  artifacts while preserving clean prose rules for `LosslessTrinity`.
- `M1InputAnalysisModule.extract_overview_concepts_and_glossary`: extracts
  structured overview, typed `@rcg/input_analysis/concept/*` specs, and
  harness-clean, multi-line-intact glossary pairs.
- `M1InputAnalysisModule.ingest_outer_door_input`: commits Write-Before-Send
  Reflective Call Graph (RCG 1 / RCG 2) nodes, handles, and typed connectors
  and emits strictly a validated `RCGReferenceEnvelope` to `M2`.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

_THIS_FILE = os.path.abspath(__file__)
_MIND_DIR = Path(os.path.dirname(_THIS_FILE))
_PKG_DIR = Path(os.path.dirname(str(_MIND_DIR)))
_RESEARCH_DIR = Path(os.path.dirname(str(_PKG_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if (__package__ or "").startswith("Research."):
    from ..protocol import (  # noqa: E402
        RCGReferenceEnvelope,
        assert_reference_only_envelope,
        build_reference_envelope,
    )
else:
    try:
        from protocol import (  # type: ignore[no-redef] # noqa: E402
            RCGReferenceEnvelope,
            assert_reference_only_envelope,
            build_reference_envelope,
        )
    except ImportError:
        from ..protocol import (  # noqa: E402
            RCGReferenceEnvelope,
            assert_reference_only_envelope,
            build_reference_envelope,
        )

try:  # noqa: E402
    import rcg_epistemic_engine as rcg_ee
except ImportError:  # pragma: no cover - standalone stub fallback
    rcg_ee = None  # type: ignore[assignment]

try:  # noqa: E402
    from ..module_arch import LosslessTrinity
except ImportError:
    try:
        from Research.pyramid_graph_model.module_arch import LosslessTrinity  # type: ignore[no-redef]
    except ImportError:
        try:
            from module_arch import LosslessTrinity  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.pyramid_graph_model.lossless_trinity_pyramid import (  # type: ignore[no-redef]
                    LosslessTrinity,
                )
            except ImportError:
                try:
                    from lossless_trinity_pyramid import LosslessTrinity  # type: ignore[no-redef]
                except ImportError:  # pragma: no cover - standalone stub fallback
                    LosslessTrinity = None  # type: ignore[assignment,misc]

try:  # noqa: E402
    from ..rcg.certainty import evaluate_multi_axis_input_certainty
except ImportError:
    try:
        from Research.pyramid_graph_model.rcg.certainty import (  # type: ignore[no-redef]
            evaluate_multi_axis_input_certainty,
        )
    except ImportError:
        try:
            from rcg.certainty import evaluate_multi_axis_input_certainty  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.pyramid_graph_model.rcg_input_certainty import (  # type: ignore[no-redef]
                    evaluate_multi_axis_input_certainty,
                )
            except ImportError:
                try:
                    from rcg_input_certainty import evaluate_multi_axis_input_certainty  # type: ignore[no-redef]
                except ImportError:  # pragma: no cover - standalone stub fallback
                    evaluate_multi_axis_input_certainty = None  # type: ignore[assignment]

try:  # noqa: E402
    from ..rcg.node import PlanPlanNodeSpec, TwoRCGBridge
except ImportError:
    try:
        from Research.pyramid_graph_model.rcg.node import (  # type: ignore[no-redef]
            PlanPlanNodeSpec,
            TwoRCGBridge,
        )
    except ImportError:
        try:
            from rcg.node import PlanPlanNodeSpec, TwoRCGBridge  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.pyramid_graph_model.two_rcg_bridge import (  # type: ignore[no-redef]
                    PlanPlanNodeSpec,
                    TwoRCGBridge,
                )
            except ImportError:
                try:
                    from two_rcg_bridge import PlanPlanNodeSpec, TwoRCGBridge  # type: ignore[no-redef]
                except ImportError:  # pragma: no cover - standalone stub fallback
                    TwoRCGBridge = Any  # type: ignore[assignment,misc]

                    @dataclass
                    class PlanPlanNodeSpec:  # type: ignore[no-redef]
                        """Fallback PlanPlan node record when Pillar 0/2 is absent."""

                        node_id: str
                        name: str
                        level: int
                        designation: str = "grouping"
                        status: str = "draft"
                        settled_by: str = "project-lead"
                        in_file: bool = False
                        super_node_id: Optional[str] = None
                        sub_node_ids: List[str] = field(default_factory=list)
                        co_node_ids: List[str] = field(default_factory=list)
                        definition: str = ""
                        contract_signature: str = ""
                        certainty_u: float = 0.65
                        verified_rung0: bool = False

try:  # noqa: E402
    from ..rcg.connector import RCGConnector
except ImportError:
    try:
        from Research.pyramid_graph_model.rcg.connector import RCGConnector  # type: ignore[no-redef]
    except ImportError:
        try:
            from rcg.connector import RCGConnector  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.pyramid_graph_model.rcg_connectors import RCGConnector  # type: ignore[no-redef]
            except ImportError:
                try:
                    from rcg_connectors import RCGConnector  # type: ignore[no-redef]
                except ImportError:  # pragma: no cover - standalone stub fallback
                    RCGConnector = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Lexical Purity, Regexes, and Hygiene Constants
# ---------------------------------------------------------------------------

_FALLBACK_FORBIDDEN_LEXICAL_RE = re.compile(
    r"\b(parent|parents|child|children|sibling|siblings|ancestor|ancestors|"
    r"descendant|descendants|cousin|cousins|family|families|orphan|orphans|"
    r"dead|die|dies|died|kill|kills|killed)\b",
    re.IGNORECASE,
)

_STOP_TOKENS: Set[str] = {
    "the", "and", "for", "with", "from", "that", "this", "into", "when", "then",
    "else", "none", "true", "false", "return", "def", "class", "str", "int",
    "float", "bool", "list", "dict", "tuple", "set", "any", "optional",
}

_SCANNER_STOP_LABELS: Set[str] = {
    "goal", "section", "note", "notes", "example", "examples", "input", "output",
    "inputs", "outputs", "instruction", "instructions", "rule", "rules",
    "prior notes", "defined terms", "target", "purpose", "signature",
    "module identity", "relation to prior notes", "needs verification",
    "conflict", "error", "warning", "status", "result", "results",
    "return", "returns", "args", "arguments", "parameters", "params",
    "http", "https", "url", "uri", "todo", "description", "overview",
    "context", "state", "service", "step", "wave", "pass", "phase",
    "format", "kind", "name", "type", "value", "key", "path", "file",
    "line", "lines", "code", "test", "tests", "case", "cases", "check",
    "checks", "reason", "detail", "details", "requirement", "requirements",
    "constraint", "constraints", "contract", "contracts", "interface",
    "interfaces", "definition", "definitions", "term", "terms", "scope",
    "source", "ref", "refs", "hint", "tip", "important", "caution",
    "true", "false", "none", "target specification", "related items",
    "function interface", "broader context", "section to update",
    "prior working notes", "worked examples",
}

_HARNESS_METADATA_KEYS: Set[str] = {
    "run_id",
    "checkpoint",
    "timeout",
    "seed",
    "model_id",
    "max_tokens",
    "temperature",
    "work_dir",
    "output_dir",
    "log_path",
    "timestamp",
    "task_id",
    "eval_mode",
    "batch_size",
}

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_NUMBERED_SEC_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)[.)]\s+(.+?)\s*$")
_SYMBOL_DEF_RE = re.compile(
    r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?"
)
_DEFINE_LINE_RE = re.compile(r"^\s*DEFINE\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)$")
_REQUIRED_SYMS_RE = re.compile(r"^\s*REQUIRED_SYMBOLS\s*:\s*(.+)$")
_RULE_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(Rule|Contract|Invariant|Requirement)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_GLOSSARY_COLON_RE = re.compile(
    r"^\s*(?:[-*]\s*)?"
    r"(?:\*\*([A-Za-z_][A-Za-z0-9_ .-]{1,48}?):?\*\*\s*(?::|-|=)?|"
    r"`([A-Za-z_][A-Za-z0-9_.-]{1,48})`\s*(?::|-|=)|"
    r"([A-Za-z_][A-Za-z0-9_ .-]{1,48}?)\s*(?::|-|=))"
    r"\s*(.*)$"
)
_ENTRYPOINT_RE = re.compile(r"(?:[A-Za-z0-9_./-]+\.py|@rcg(?:/[A-Za-z0-9_.-]+)+)")
_OBJECTIVE_SKIP_RE = re.compile(
    r"^\s*(?:DEFINE\s+[A-Za-z_]|REQUIRED_SYMBOLS\s*:|===|\[DATA_REF:|"
    r"(?:async\s+)?(?:def|class)\s+|[-*]\s+|\d+[.)]\s+)"
)
_SPEC_GROUNDING_DECL_RE = re.compile(
    r"(?:\bDEFINE\s+[A-Za-z_][A-Za-z0-9_]*\s*:|\bREQUIRED_SYMBOLS\s*:|"
    r"(?:async\s+)?\b(?:def|class)\s+[A-Za-z_][A-Za-z0-9_]*\s*[:(]|->\s*[A-Za-z_\[])"
)
_SPEC_GROUNDING_RULE_RE = re.compile(
    r"(?:\braise\s+[A-Za-z_][A-Za-z0-9_]*|\b(?:Rule|Contract|Invariant|Requirement)\s*:|"
    r"\b(?:must|shall|never|always|invariant|otherwise)\b|`[^`]+`|(?:==|!=|<=|>=))",
    re.IGNORECASE,
)
_FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_-]*)[ \t]*\n(.*?)```", re.DOTALL)
_EXAMPLES_HDR_RE = re.compile(
    r"^\s*(?:#{1,6}\s*(?:Worked\s+)?Examples?\b.*|(?:Worked\s+)?Examples?\s*:.*)$",
    re.IGNORECASE,
)
_CALL_EXAMPLE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*(->|=>|==|=|:|\braises?\b)\s*(.+?)\s*$"
)
_EXT_DATA_FILE_RE = re.compile(
    r'(?:^|[\s`"\'(])((?:[A-Za-z]:)?(?:\./|\.\./|/)?[A-Za-z0-9_./-]+\.(?:jsonl|json|csv))'
    r'(?=$|[\s`"\'),;:])'
)
_PIPE_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")


def _assert_lexical_purity(text: str, *, context_label: str) -> None:
    if rcg_ee is not None and hasattr(rcg_ee, "assert_lexical_purity"):
        rcg_ee.assert_lexical_purity(text, context_label=context_label)
        return
    cleaned = re.sub(r"\bfont-fam" + r"ily\b", "font_prop", str(text or ""), flags=re.IGNORECASE)
    match = _FALLBACK_FORBIDDEN_LEXICAL_RE.search(cleaned)
    if match:
        raise ValueError(
            f"Lexical purity violation in {context_label}: forbidden term {match.group(0)!r}"
        )


def _is_lexical_pure(text: str) -> bool:
    try:
        _assert_lexical_purity(text, context_label="lexical_probe")
        return True
    except ValueError:
        return False


def _has_spec_grounding(text: str) -> bool:
    src = str(text or "")
    return bool(_SPEC_GROUNDING_DECL_RE.search(src) or _SPEC_GROUNDING_RULE_RE.search(src))


def _truncate_title(raw: str, max_len: int = 80) -> str:
    clean = re.sub(r"\s+", " ", str(raw or "").lstrip("#").strip()).rstrip(":").strip()
    if not clean:
        return "Untitled Task Specification"
    if len(clean) <= max_len:
        return clean
    clipped = clean[: max_len - 3].rsplit(" ", 1)[0].rstrip(",;:")
    if not clipped:
        clipped = clean[: max_len - 3]
    return f"{clipped}..."


def _extract_entrypoints(task_spec: str) -> List[str]:
    entrypoints: List[str] = []
    for raw_line in (task_spec or "").splitlines():
        req_m = _REQUIRED_SYMS_RE.match(raw_line)
        if req_m:
            for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", req_m.group(1)):
                entrypoints.append(tok)
        def_m = _DEFINE_LINE_RE.match(raw_line)
        if def_m:
            entrypoints.append(def_m.group(1))
        sym_m = _SYMBOL_DEF_RE.match(raw_line)
        if sym_m:
            entrypoints.append(sym_m.group(2))
    for inline_m in re.finditer(
        r"(?:^|\b)(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*[:(]", task_spec or ""
    ):
        entrypoints.append(inline_m.group(1))
    for path_ref in _ENTRYPOINT_RE.findall(task_spec or ""):
        entrypoints.append(path_ref)
    return list(dict.fromkeys(entrypoints))


def _slugify_concept(label: str, fallback: str = "concept") -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", str(label or "").strip().lower()).strip("_")
    return (slug[:48] if slug else fallback) or fallback


def _fallback_evaluate_certainty(
    source_kind: str,
    *,
    source_node_id: str,
    is_spec_locked: bool = False,
) -> SimpleNamespace:
    u = 0.86 if (source_kind == "spec_axiom" or is_spec_locked) else 0.65
    if source_kind == "callable_profile":
        u = 0.88
    return SimpleNamespace(
        source_kind=source_kind,
        source_node_id=source_node_id,
        composite_u=u,
        rung_band=1 if u >= 0.625 else 2,
        action_directive="PROCEED_GROUNDED" if u >= 0.65 else "VERIFY_SPEC",
    )


def _score_certainty(
    source_kind: str,
    *,
    source_node_id: str,
    focal_node_id: str,
    circuit: Any,
    is_spec_locked: bool,
    statement_text: str,
    current_commit_sha: str,
) -> Any:
    if evaluate_multi_axis_input_certainty is not None and hasattr(circuit, "headers"):
        return evaluate_multi_axis_input_certainty(
            source_kind,
            source_node_id=source_node_id,
            focal_node_id=focal_node_id,
            circuit=circuit,
            is_spec_locked=is_spec_locked,
            statement_text=statement_text,
            current_commit_sha=current_commit_sha,
        )
    return _fallback_evaluate_certainty(
        source_kind,
        source_node_id=source_node_id,
        is_spec_locked=is_spec_locked,
    )


def _certainty_to_dict(cert: Any) -> Dict[str, Any]:
    if hasattr(cert, "__dataclass_fields__"):
        return asdict(cert)
    if isinstance(cert, dict):
        return dict(cert)
    return dict(vars(cert))


# ---------------------------------------------------------------------------
# Worked-Example Case Normalizer (`[0_5_4_0_1]`)
# ---------------------------------------------------------------------------


def _build_canonical_case(
    sym: str,
    args: List[Any],
    kwargs: Dict[str, Any],
    *,
    expected: Any = None,
    raises_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Build canonical case dict preserving both Phase B and compat keys."""
    case: Dict[str, Any] = {
        "fn": sym,
        "input_args": list(args),
        "input_kwargs": dict(kwargs),
        "expected": None if raises_type else expected,
        "raises_type": raises_type,
        "args": list(args),
        "kwargs": dict(kwargs),
    }
    if raises_type:
        case["expected_exc"] = raises_type
    return case


def _normalize_example_cases(
    parsed: Any,
    default_sym: str = "",
) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """Normalize parsed JSON/Python/CSV/table structures into per-symbol case dicts."""
    by_sym: Dict[str, List[Dict[str, Any]]] = {}
    items: List[Tuple[str, Dict[str, Any]]] = []
    row_count = 0

    if isinstance(parsed, dict):
        if any(k in parsed for k in ("fn", "fn_name", "symbol", "function")):
            items.append((default_sym, parsed))
            row_count = 1
        elif any(isinstance(parsed.get(k), list) for k in ("examples", "cases", "rows")):
            for k in ("examples", "cases", "rows"):
                if isinstance(parsed.get(k), list):
                    row_count = len(parsed[k])
                    for el in parsed[k]:
                        if isinstance(el, dict):
                            items.append((default_sym, el))
                    break
        else:
            for sym_k, val in parsed.items():
                if isinstance(val, list):
                    row_count += len(val)
                    for el in val:
                        if isinstance(el, dict):
                            items.append((str(sym_k), el))
    elif isinstance(parsed, list):
        row_count = len(parsed)
        for el in parsed:
            if isinstance(el, dict):
                items.append((default_sym, el))

    for fallback_sym, item in items:
        sym = str(
            item.get("fn")
            or item.get("fn_name")
            or item.get("symbol")
            or item.get("function")
            or fallback_sym
            or ""
        ).strip()
        if not sym:
            continue

        raw_kwargs = item.get("input_kwargs") if "input_kwargs" in item else item.get("kwargs")
        kwargs = dict(raw_kwargs) if isinstance(raw_kwargs, dict) else {}

        if "input_args" in item or "args" in item:
            raw_args = item["input_args"] if "input_args" in item else item.get("args")
            args = (
                list(raw_args)
                if isinstance(raw_args, (list, tuple))
                else ([] if raw_args is None else [raw_args])
            )
        elif "inputs" in item or "input" in item:
            inp = item["inputs"] if "inputs" in item else item["input"]
            if isinstance(inp, (list, tuple)):
                args = list(inp)
            elif isinstance(inp, dict):
                args = []
                kwargs = {**inp, **kwargs}
            else:
                args = [inp]
        elif isinstance(raw_kwargs, dict):
            args = []
        else:
            continue

        raw_exc = item.get("raises_type") or item.get("expected_exc")
        if raw_exc and str(raw_exc).strip().lower() not in ("none", "null", "-", "n/a"):
            case = _build_canonical_case(
                sym, args, kwargs, raises_type=str(raw_exc).strip()
            )
        elif "expected" in item or "output" in item:
            exp = item["expected"] if "expected" in item else item["output"]
            if isinstance(exp, dict) and exp.get("__type__") == "exception":
                exc_name = str(exp.get("exc_type") or "Exception").strip()
                case = _build_canonical_case(sym, args, kwargs, raises_type=exc_name)
            else:
                case = _build_canonical_case(sym, args, kwargs, expected=exp)
        else:
            continue
        by_sym.setdefault(sym, []).append(case)
    return by_sym, row_count


def _decode_table_cell(raw_cell: str, *, is_expected: bool = False) -> Any:
    vs = raw_cell.strip()
    if vs.startswith("`") and vs.endswith("`") and len(vs) >= 2:
        vs = vs[1:-1].strip()
    if not vs:
        return None if is_expected else ""
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(vs)
        except Exception:
            pass
    if is_expected and re.fullmatch(r"-?\d+(?:\.\d+)?", vs):
        return float(vs) if "." in vs else int(vs)
    return vs


def _parse_markdown_table_cases(
    raw_text: str,
    default_sym: str = "",
) -> Tuple[Dict[str, List[Dict[str, Any]]], int, bool]:
    lines = [ln.strip() for ln in str(raw_text or "").splitlines() if ln.strip()]
    table_lines = [ln for ln in lines if "|" in ln]
    if len(table_lines) < 3:
        return {}, 0, False

    sep_idx: Optional[int] = None
    for idx in range(1, len(table_lines)):
        if _PIPE_TABLE_SEP_RE.match(table_lines[idx]):
            sep_idx = idx
            break
    if sep_idx is None or sep_idx < 1:
        return {}, 0, False

    def _split_row(row_ln: str) -> List[str]:
        s = row_ln.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [cell.strip() for cell in s.split("|")]

    headers = [h.strip().lower().strip("`*") for h in _split_row(table_lines[sep_idx - 1])]
    if not headers or len(headers) < 2:
        return {}, 0, False

    decoded_rows: List[Dict[str, Any]] = []
    for row_ln in table_lines[sep_idx + 1 :]:
        if _PIPE_TABLE_SEP_RE.match(row_ln):
            continue
        cells = _split_row(row_ln)
        if len(cells) < 2:
            continue
        d_row: Dict[str, Any] = {}
        for col_idx, col_name in enumerate(headers):
            if col_idx >= len(cells):
                break
            cell_raw = cells[col_idx]
            is_exp = col_name in ("expected", "output")
            if col_name in ("raises_type", "expected_exc"):
                cleaned_exc = cell_raw.strip().strip("`")
                if cleaned_exc and cleaned_exc.lower() not in ("none", "null", "-", "n/a", ""):
                    d_row[col_name] = cleaned_exc
                continue
            d_row[col_name] = _decode_table_cell(cell_raw, is_expected=is_exp)
        if d_row:
            decoded_rows.append(d_row)

    if not decoded_rows:
        return {}, 0, False
    sym_map, cnt = _normalize_example_cases(decoded_rows, default_sym=default_sym)
    return sym_map, cnt, bool(sym_map)


def _parse_structured_text_cases(
    raw_text: str,
    fmt: str,
    default_sym: str = "",
) -> Tuple[Dict[str, List[Dict[str, Any]]], int, bool]:
    """Parse raw text in json/jsonl/csv/python/markdown format into normalized cases."""
    txt = str(raw_text or "").strip()
    if not txt:
        return {}, 0, False
    fmt_low = fmt.lower().strip()

    if fmt_low == "csv":
        rows = list(csv.DictReader(io.StringIO(txt)))
        if not rows:
            return {}, 0, False
        decoded_rows: List[Dict[str, Any]] = []
        for row in rows:
            d_row: Dict[str, Any] = {}
            for k, v in row.items():
                if k is None:
                    continue
                vs = str(v or "").strip()
                if vs.startswith(("[", "{")) or vs in ("true", "false", "null"):
                    try:
                        d_row[k] = json.loads(vs)
                        continue
                    except Exception:
                        pass
                if k in ("expected", "output") and re.fullmatch(r"-?\d+(?:\.\d+)?", vs):
                    d_row[k] = float(vs) if "." in vs else int(vs)
                else:
                    d_row[k] = vs
            decoded_rows.append(d_row)
        sym_map, cnt = _normalize_example_cases(decoded_rows, default_sym=default_sym)
        return sym_map, cnt, bool(sym_map)

    if fmt_low in ("json", "jsonl", "data", "examples"):
        if fmt_low != "jsonl":
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(txt)
                    if isinstance(parsed, (dict, list)):
                        sym_map, cnt = _normalize_example_cases(parsed, default_sym=default_sym)
                        return (
                            sym_map,
                            max(cnt, 1 if isinstance(parsed, dict) else len(parsed)),
                            bool(sym_map),
                        )
                except Exception:
                    pass
        jl_rows: List[Any] = []
        for ln in txt.splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                jl_rows.append(json.loads(s))
            except Exception:
                jl_rows = []
                break
        if jl_rows:
            sym_map, cnt = _normalize_example_cases(jl_rows, default_sym=default_sym)
            return sym_map, cnt, bool(sym_map)
        return {}, 0, False

    if fmt_low == "python":
        try:
            tree = ast.parse(txt)
            val_node: Optional[ast.AST] = None
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
                val_node = tree.body[0].value
            elif len(tree.body) == 1 and isinstance(tree.body[0], ast.Assign):
                val_node = tree.body[0].value
            if val_node is not None:
                parsed = ast.literal_eval(val_node)
                if isinstance(parsed, (dict, list)):
                    sym_map, cnt = _normalize_example_cases(parsed, default_sym=default_sym)
                    return sym_map, cnt, bool(sym_map)
        except Exception:
            pass
        return {}, 0, False

    if fmt_low == "markdown_table":
        return _parse_markdown_table_cases(txt, default_sym=default_sym)

    if fmt_low == "markdown_examples":
        by_sym: Dict[str, List[Dict[str, Any]]] = {}
        cnt = 0
        tbl_map, tbl_cnt, tbl_ok = _parse_markdown_table_cases(txt, default_sym=default_sym)
        if tbl_ok:
            for k, v in tbl_map.items():
                by_sym.setdefault(k, []).extend(v)
            cnt += tbl_cnt

        for ln in txt.splitlines():
            s = ln.strip()
            if not s or "|" in s and _PIPE_TABLE_SEP_RE.match(s):
                continue
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    s_map, n_r = _normalize_example_cases(parsed, default_sym=default_sym)
                    for k, v in s_map.items():
                        by_sym.setdefault(k, []).extend(v)
                    cnt += n_r
                    continue
                except Exception:
                    pass
            cm = _CALL_EXAMPLE_RE.match(ln)
            if not cm:
                continue
            sym, arg_src, sep, rhs = (
                cm.group(1),
                cm.group(2),
                cm.group(3),
                cm.group(4).strip(),
            )
            try:
                call_expr = ast.parse(f"_f({arg_src})", mode="eval").body
                if not isinstance(call_expr, ast.Call):
                    continue
                args = [ast.literal_eval(a) for a in call_expr.args]
                kwargs = {
                    kw.arg: ast.literal_eval(kw.value)
                    for kw in call_expr.keywords
                    if kw.arg
                }
                exc_m = re.match(r"^(?:raises?\s+)?([A-Za-z_][A-Za-z0-9_]*)\b", rhs)
                if sep.lower().startswith("raise") or re.match(
                    r"^raises?\s+[A-Za-z_]", rhs, re.IGNORECASE
                ):
                    if not exc_m:
                        continue
                    case = _build_canonical_case(
                        sym, args, kwargs, raises_type=exc_m.group(1)
                    )
                else:
                    try:
                        exp_val = ast.literal_eval(rhs)
                    except Exception:
                        exp_val = json.loads(rhs)
                    case = _build_canonical_case(sym, args, kwargs, expected=exp_val)
                by_sym.setdefault(sym, []).append(case)
                cnt += 1
            except Exception:
                continue
        return by_sym, cnt, bool(by_sym)

    return {}, 0, False


def normalize_example_cases(
    parsed_or_raw: Any,
    fmt: str = "auto",
    default_sym: str = "",
) -> Tuple[Dict[str, List[Dict[str, Any]]], int, bool]:
    """Normalize heterogeneous worked examples into canonical per-symbol case records."""
    fmt_low = str(fmt or "auto").strip().lower()
    if fmt_low == "auto" and isinstance(parsed_or_raw, (dict, list)):
        sym_map, cnt = _normalize_example_cases(parsed_or_raw, default_sym=default_sym)
        return sym_map, cnt, bool(sym_map)

    if not isinstance(parsed_or_raw, str):
        if isinstance(parsed_or_raw, (dict, list)):
            sym_map, cnt = _normalize_example_cases(parsed_or_raw, default_sym=default_sym)
            return sym_map, cnt, bool(sym_map)
        return {}, 0, False

    txt = parsed_or_raw.strip()
    if not txt:
        return {}, 0, False

    if fmt_low != "auto":
        return _parse_structured_text_cases(txt, fmt_low, default_sym=default_sym)

    # Auto-detect structured text format safely without executing untrusted code.
    if any(_PIPE_TABLE_SEP_RE.match(ln) for ln in txt.splitlines()):
        sym_map, cnt, ok = _parse_markdown_table_cases(txt, default_sym=default_sym)
        if ok:
            return sym_map, cnt, True

    for cand_fmt in ("json", "jsonl", "python", "markdown_examples", "csv"):
        sym_map, cnt, ok = _parse_structured_text_cases(txt, cand_fmt, default_sym=default_sym)
        if ok:
            return sym_map, cnt, True
    return {}, 0, False


# ---------------------------------------------------------------------------
# Fallback Trinity Wrapper (only used if LosslessTrinity is unavailable)
# ---------------------------------------------------------------------------


class _FallbackTrinity:
    """Minimal duck-typed Trinity fallback when Pillar 2 module is absent."""

    def __init__(
        self,
        module_name: str,
        section_size: int = 480,
        local_depth: int = 1,
        pyramid_basis: str = "2d",
        recurrent_steps: int = 4,
    ) -> None:
        self.module_name = module_name
        self.service = SimpleNamespace(
            section_size=int(section_size),
            local_depth=int(local_depth),
            pyramid_basis=str(pyramid_basis),
            recurrent_steps=int(recurrent_steps),
        )

    def step(
        self,
        service_text: str,
        backend: Any,
        *,
        state_text: str = "",
        context_text: str = "",
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
        bridge: Any = None,
    ) -> Dict[str, Any]:
        del state_text, context_text, prior_rcg_summary, prior_latent_ids, bridge
        sec_sz = max(1, self.service.section_size)
        txt = str(service_text or "")
        sections = [txt[i : i + sec_sz] for i in range(0, max(1, len(txt)), sec_sz)] or [txt]
        if hasattr(backend, "encode_batch"):
            encoded = backend.encode_batch(
                [{"text": sec, "tag": f"{self.module_name}.L0[{i}]"} for i, sec in enumerate(sections)],
                max_vecs=0,
            )
            leaf_handles = [
                h if hasattr(h, "latent_id") else SimpleNamespace(latent_id=str(h.get("latent_id")))
                for h in encoded
            ]
        else:
            leaf_handles = [
                SimpleNamespace(latent_id=f"fallback_leaf_{i}_{hashlib.sha256(sec.encode('utf-8')).hexdigest()[:8]}")
                for i, sec in enumerate(sections)
            ]
        apex_handle = leaf_handles[0]
        svc_res = SimpleNamespace(
            sections=sections,
            apex_handle=apex_handle,
            leaf_handles=leaf_handles,
            local_depth_used=self.service.local_depth,
        )
        return {
            "module_name": self.module_name,
            "apex_handle": apex_handle,
            "leaf_handles": leaf_handles,
            "core_results": {"state": svc_res, "context": svc_res, "service": svc_res},
        }


# ---------------------------------------------------------------------------
# Bridge / Connector Duck-Typed Helpers
# ---------------------------------------------------------------------------


def _ensure_connector_archetype(registry: Any, slug: str, circuit_edge_type: str = "co_node_of") -> None:
    if RCGConnector is None or registry is None:
        return
    if not (hasattr(registry, "connectors") and hasattr(registry, "register_connector")):
        return
    cid = f"@rcg/connector/{slug}"
    if cid not in registry.connectors:
        registry.register_connector(
            RCGConnector(
                connector_id=cid,
                archetype_slug=slug,
                circuit_edge_type=circuit_edge_type,
                semantic_rule=f"Typed {slug} connector linking RCG endpoints.",
                transformation_contract=f"{slug}_src -> {slug}_dst",
                default_source_kind="spec_axiom",
            )
        )


def _bind_connector(
    bridge: Any,
    slug: str,
    src: str,
    dst: str,
    *,
    circuit_edge_type: str = "co_node_of",
    registered_connectors: List[Dict[str, str]],
) -> None:
    reg = getattr(bridge, "connector_registry", None)
    commit_epoch = str(getattr(bridge, "current_commit_sha", "") or "")
    if reg is not None and hasattr(reg, "bind"):
        _ensure_connector_archetype(reg, slug, circuit_edge_type=circuit_edge_type)
        binding = reg.bind(slug, src, dst, commit_epoch=commit_epoch)
        cid = str(getattr(binding, "connector_id", f"@rcg/connector/{slug}"))
    elif isinstance(reg, dict):
        reg.setdefault(dst, []).append({"relation": slug, "source": src, "target": dst})
        reg.setdefault(src, []).append({"relation": slug, "source": src, "target": dst})
        cid = f"@rcg/connector/{slug}"
    elif hasattr(bridge, "add_connector") and callable(bridge.add_connector):
        bridge.add_connector(dst, {"relation": slug, "source": src, "target": dst})
        cid = f"@rcg/connector/{slug}"
    else:
        cid = f"@rcg/connector/{slug}"

    circuit = getattr(bridge, "circuit", None)
    headers = getattr(circuit, "headers", None)
    if (
        circuit is not None
        and hasattr(circuit, "add_edge")
        and isinstance(headers, dict)
        and src in headers
        and dst in headers
    ):
        circuit.add_edge(src, dst, circuit_edge_type)

    registered_connectors.append({"connector_id": cid, "src": src, "dst": dst})


def _register_node_compat(
    bridge: Any,
    spec: PlanPlanNodeSpec,
    backend: Any,
) -> Dict[str, Any]:
    if hasattr(bridge, "translate_node_to_rcg2") and callable(bridge.translate_node_to_rcg2):
        return bridge.translate_node_to_rcg2(spec, backend)
    if hasattr(bridge, "register_node") and callable(bridge.register_node):
        bridge.register_node(
            spec.node_id,
            {
                "node_id": spec.node_id,
                "name": spec.name,
                "level": spec.level,
                "designation": spec.designation,
                "definition": spec.definition,
                "contract_signature": spec.contract_signature,
                "certainty_u": spec.certainty_u,
                "verified_rung0": spec.verified_rung0,
            },
        )
    circuit = getattr(bridge, "circuit", None)
    if circuit is not None and hasattr(circuit, "register_node"):
        desig_map = {
            "grouping": "super_node",
            "code (module)": "super_node",
            "code (class)": "node",
            "code (function)": "node",
            "code (method)": "sub_node",
            "co-node": "co_node",
        }
        circuit.register_node(
            spec.node_id,
            designation=desig_map.get(spec.designation, "node"),
            text_for_sig=spec.definition or spec.name,
            certainty=spec.certainty_u,
            status="solved" if spec.verified_rung0 else "pending",
        )
    return {"node_id": spec.node_id, "latent_id": f"stub_{spec.name}", "cache_hit": False}


def _bridge_has_ref(bridge: Any, uri: str) -> bool:
    if hasattr(bridge, "has_rcg_ref") and callable(bridge.has_rcg_ref):
        return bool(bridge.has_rcg_ref(uri))
    if hasattr(bridge, "dereference_rcg_refs") and callable(bridge.dereference_rcg_refs):
        res = bridge.dereference_rcg_refs((uri,))
        return uri in res and res[uri] is not None
    circuit = getattr(bridge, "circuit", None)
    if circuit is not None and isinstance(getattr(circuit, "headers", None), dict):
        if uri in circuit.headers:
            return True
    vault = getattr(bridge, "vault", None)
    if vault is not None and isinstance(getattr(vault, "headers", None), dict):
        if uri in vault.headers:
            return True
    nodes = getattr(bridge, "nodes", None)
    if isinstance(nodes, dict) and uri in nodes:
        return True
    return False


# ---------------------------------------------------------------------------
# M1 Input Analysis Module (`[0_5_4_0_0]`)
# ---------------------------------------------------------------------------


class M1InputAnalysisModule:
    """M1 Input Analysis: outer-door isolation, glossary grounding, Trinity, and RCG 1/2 commit."""

    def __init__(
        self,
        section_size: int = 480,
        local_depth: int = 1,
        pyramid_basis: str = "2d",
        recurrent_steps: int = 4,
    ) -> None:
        trinity_cls = LosslessTrinity if LosslessTrinity is not None else _FallbackTrinity
        self.trinity = trinity_cls(
            "input_analysis",
            section_size=section_size,
            local_depth=local_depth,
            pyramid_basis=pyramid_basis,
            recurrent_steps=recurrent_steps,
        )
        self._replay_cache: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    @staticmethod
    def isolate_rules_vs_verbatim_data(
        task_spec: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], str]:
        """Isolate verbatim fixtures and external files into `@rcg/input_analysis/data/*` artifacts."""
        src = str(task_spec or "")
        artifacts: List[Dict[str, Any]] = []
        aggregated: Dict[str, List[Dict[str, Any]]] = {}
        seen_cases: Dict[str, Set[str]] = {}
        used_slugs: Set[str] = set()
        fenced_spans: List[Tuple[int, int]] = []
        isolated_fence_replacements: Dict[Tuple[int, int], str] = {}

        def _alloc_slug(raw_label: str) -> str:
            base = _slugify_concept(raw_label, fallback="data_artifact")
            cand, idx = base, 2
            while cand in used_slugs:
                cand = f"{base}_{idx}"
                idx += 1
            used_slugs.add(cand)
            return cand

        def _merge_sym_map(sym_map: Dict[str, List[Dict[str, Any]]]) -> None:
            for sym, cases in sym_map.items():
                bucket = seen_cases.setdefault(sym, set())
                dest = aggregated.setdefault(sym, [])
                for c in cases:
                    sig = json.dumps(c, sort_keys=True, default=str)
                    if sig not in bucket:
                        bucket.add(sig)
                        dest.append(c)

        # 1. Inline fenced data/example blocks (executable python spec code is preserved)
        for idx, m in enumerate(_FENCED_BLOCK_RE.finditer(src), 1):
            span = (m.start(), m.end())
            fenced_spans.append(span)
            tag = (m.group(1) or "").strip().lower()
            body = (m.group(2) or "").strip()
            if tag not in ("json", "jsonl", "examples", "data", "csv", "python", ""):
                continue
            fmt = tag if tag else "python"
            sym_map, row_count, ok = _parse_structured_text_cases(body, fmt)
            if not ok or (fmt == "python" and not sym_map):
                continue
            slug = _alloc_slug(f"inline_{fmt}_{idx}")
            node_id = f"@rcg/input_analysis/data/{slug}"
            _merge_sym_map(sym_map)
            artifacts.append(
                {
                    "node_id": node_id,
                    "name": slug,
                    "kind": "inline_data",
                    "format": fmt,
                    "description": f"Inline {fmt} data block ({row_count} row(s))",
                    "file_path": None,
                    "raw_text": body[:2000],
                    "row_count": row_count,
                    "worked_examples_by_symbol": sym_map,
                    "target_symbols": sorted(sym_map.keys()),
                }
            )
            isolated_fence_replacements[span] = f"[DATA_REF: {node_id}]"

        # Build masked text with isolated fenced spans replaced by spaces (preserving line numbers)
        masked_chars = list(src)
        for s_i, e_i in fenced_spans:
            for p_i in range(s_i, e_i):
                if masked_chars[p_i] != "\n":
                    masked_chars[p_i] = " "
        masked_lines = "".join(masked_chars).splitlines()

        consumed_line_indices: Set[int] = set()
        line_replacements: Dict[int, str] = {}
        ex_sec_idx = 0

        # 2a. Explicit Examples / Worked Examples sections outside fenced blocks
        ln_idx = 0
        while ln_idx < len(masked_lines):
            if _EXAMPLES_HDR_RE.match(masked_lines[ln_idx]):
                block_lines: List[str] = []
                j = ln_idx + 1
                while j < len(masked_lines):
                    nxt = masked_lines[j]
                    if _HEADING_RE.match(nxt):
                        break
                    if not nxt.strip() and block_lines and j + 1 < len(masked_lines):
                        peek = masked_lines[j + 1].strip()
                        if (
                            peek
                            and not peek.startswith(("-", "*", "{", "|"))
                            and not _CALL_EXAMPLE_RE.match(peek)
                        ):
                            break
                    block_lines.append(nxt)
                    j += 1
                raw_sec = "\n".join(block_lines).strip()
                sym_map, row_count, ok = _parse_structured_text_cases(
                    raw_sec, "markdown_examples"
                )
                if ok and sym_map:
                    ex_sec_idx += 1
                    slug = _alloc_slug(f"worked_examples_{ex_sec_idx}")
                    node_id = f"@rcg/input_analysis/data/{slug}"
                    _merge_sym_map(sym_map)
                    artifacts.append(
                        {
                            "node_id": node_id,
                            "name": slug,
                            "kind": "inline_data",
                            "format": "markdown_examples",
                            "description": f"Markdown worked examples section ({row_count} case(s))",
                            "file_path": None,
                            "raw_text": raw_sec[:2000],
                            "row_count": row_count,
                            "worked_examples_by_symbol": sym_map,
                            "target_symbols": sorted(sym_map.keys()),
                        }
                    )
                    line_replacements[ln_idx] = f"[DATA_REF: {node_id}]"
                    for k_i in range(ln_idx + 1, j):
                        consumed_line_indices.add(k_i)
                ln_idx = j
            else:
                ln_idx += 1

        # 2b. Standalone GitHub-flavored pipe-delimited markdown example tables outside fences
        ln_idx = 0
        while ln_idx + 2 < len(masked_lines):
            if ln_idx in consumed_line_indices or ln_idx in line_replacements:
                ln_idx += 1
                continue
            hdr_ln = masked_lines[ln_idx]
            sep_ln = masked_lines[ln_idx + 1]
            if "|" in hdr_ln and _PIPE_TABLE_SEP_RE.match(sep_ln):
                j = ln_idx + 2
                while j < len(masked_lines) and "|" in masked_lines[j] and masked_lines[j].strip():
                    j += 1
                tbl_txt = "\n".join(masked_lines[ln_idx:j]).strip()
                sym_map, row_count, ok = _parse_markdown_table_cases(tbl_txt)
                if ok and sym_map:
                    ex_sec_idx += 1
                    slug = _alloc_slug(f"worked_examples_{ex_sec_idx}")
                    node_id = f"@rcg/input_analysis/data/{slug}"
                    _merge_sym_map(sym_map)
                    artifacts.append(
                        {
                            "node_id": node_id,
                            "name": slug,
                            "kind": "inline_data",
                            "format": "markdown_table",
                            "description": f"Markdown example table ({row_count} row(s))",
                            "file_path": None,
                            "raw_text": tbl_txt[:2000],
                            "row_count": row_count,
                            "worked_examples_by_symbol": sym_map,
                            "target_symbols": sorted(sym_map.keys()),
                        }
                    )
                    line_replacements[ln_idx] = f"[DATA_REF: {node_id}]"
                    for k_i in range(ln_idx + 1, j):
                        consumed_line_indices.add(k_i)
                ln_idx = j
            else:
                ln_idx += 1

        # 3. External .json / .jsonl / .csv data file references
        seen_paths: Set[str] = set()
        for pm in _EXT_DATA_FILE_RE.finditer(src):
            fp = pm.group(1).strip()
            if not fp or fp in seen_paths:
                continue
            seen_paths.add(fp)
            fmt = Path(fp).suffix.lstrip(".").lower() or "json"
            sym_map = {}
            row_count = 0
            raw_preview = ""
            readable = False
            try:
                p = Path(fp)
                if p.is_file():
                    raw_preview = p.read_text(encoding="utf-8", errors="replace")[:524288]
                    readable = True
                    sym_map, row_count, _ = _parse_structured_text_cases(raw_preview, fmt)
            except OSError:
                readable = False
            slug = _alloc_slug(f"file_{Path(fp).stem}")
            _merge_sym_map(sym_map)
            status_note = f"{row_count} row(s)" if readable else "referenced path"
            artifacts.append(
                {
                    "node_id": f"@rcg/input_analysis/data/{slug}",
                    "name": slug,
                    "kind": "external_file",
                    "format": fmt,
                    "description": f"External {fmt} data file {fp} ({status_note})",
                    "file_path": fp,
                    "raw_text": raw_preview[:2000],
                    "row_count": row_count,
                    "worked_examples_by_symbol": sym_map,
                    "target_symbols": sorted(sym_map.keys()),
                }
            )

        # 4. Construct clean rule-only specification text (excluding isolated inline fixture blobs)
        # First strip consumed non-fenced worked-example/table lines using original lines,
        # then replace isolated fenced spans by character offset on the original string.
        if line_replacements or consumed_line_indices:
            orig_lines = src.splitlines(keepends=True)
            # Ensure character offsets of fenced spans stay valid by cleaning non-fenced lines
            # only after replacing fenced spans on src.
            fenced_cleaned_parts: List[str] = []
            cursor = 0
            for span in sorted(isolated_fence_replacements.keys()):
                s_i, e_i = span
                fenced_cleaned_parts.append(src[cursor:s_i])
                fenced_cleaned_parts.append(isolated_fence_replacements[span])
                cursor = e_i
            fenced_cleaned_parts.append(src[cursor:])
            temp_cleaned = "".join(fenced_cleaned_parts)

            # Also drop consumed line indices corresponding to non-fenced sections
            # by mapping original line numbers to temp_cleaned lines when line counts match,
            # otherwise filter out the exact consumed raw lines.
            if len(temp_cleaned.splitlines()) == len(orig_lines):
                out_lines: List[str] = []
                for idx_l, raw_ln in enumerate(temp_cleaned.splitlines()):
                    if idx_l in line_replacements:
                        out_lines.append(line_replacements[idx_l])
                    elif idx_l not in consumed_line_indices:
                        out_lines.append(raw_ln)
                cleaned_rules_text = "\n".join(out_lines).strip()
            else:
                consumed_texts = {
                    orig_lines[idx_l].rstrip("\r\n")
                    for idx_l in consumed_line_indices
                    if idx_l < len(orig_lines) and orig_lines[idx_l].strip()
                }
                repl_texts = {
                    orig_lines[idx_l].rstrip("\r\n"): rep
                    for idx_l, rep in line_replacements.items()
                    if idx_l < len(orig_lines)
                }
                out_lines = []
                for raw_ln in temp_cleaned.splitlines():
                    if raw_ln in repl_texts:
                        out_lines.append(repl_texts[raw_ln])
                    elif raw_ln in consumed_texts:
                        continue
                    else:
                        out_lines.append(raw_ln)
                cleaned_rules_text = "\n".join(out_lines).strip()
        elif isolated_fence_replacements:
            parts: List[str] = []
            cursor = 0
            for span in sorted(isolated_fence_replacements.keys()):
                s_i, e_i = span
                parts.append(src[cursor:s_i])
                parts.append(isolated_fence_replacements[span])
                cursor = e_i
            parts.append(src[cursor:])
            cleaned_rules_text = "".join(parts).strip()
        else:
            cleaned_rules_text = src.strip()

        return artifacts, aggregated, cleaned_rules_text

    @staticmethod
    def _extract_verbatim_data_artifacts(
        task_spec: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
        """Compat wrapper returning `(artifacts, worked_examples_by_symbol)`."""
        artifacts, aggregated, _cleaned = M1InputAnalysisModule.isolate_rules_vs_verbatim_data(
            task_spec
        )
        return artifacts, aggregated

    @staticmethod
    def extract_overview_concepts_and_glossary(
        task_spec: str,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Tuple[str, str]]]:
        """Extract structured task overview, `@rcg/input_analysis/concept/*` nodes, and glossary pairs."""
        data_artifacts, worked_examples_by_symbol, cleaned_spec = (
            M1InputAnalysisModule.isolate_rules_vs_verbatim_data(task_spec)
        )
        lines = cleaned_spec.splitlines()
        non_empty = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("[DATA_REF:")]
        entrypoints = _extract_entrypoints(cleaned_spec)

        requirements: List[str] = []
        concepts: List[Dict[str, Any]] = []
        glossary_pairs: List[Tuple[str, str]] = []
        seen_terms: Set[str] = set()
        used_slugs: Set[str] = set()

        def _unique_slug(raw: str) -> str:
            base = _slugify_concept(raw)
            cand = base
            idx = 2
            while cand in used_slugs:
                cand = f"{base}_{idx}"
                idx += 1
            used_slugs.add(cand)
            return cand

        def _finalize_heading(heading_rec: Optional[Dict[str, Any]]) -> None:
            if heading_rec is None:
                return
            lbl_low = str(heading_rec.get("title") or "").lower()
            grounded = (
                "rule" in lbl_low
                or "contract" in lbl_low
                or _has_spec_grounding(str(heading_rec.get("definition") or ""))
            )
            heading_rec["source_kind"] = "spec_axiom" if grounded else "partial_sub_node"
            heading_rec["is_spec_locked"] = grounded
            concepts.append(heading_rec)

        def _is_valid_glossary_term(term_s: str, defn_s: str) -> bool:
            t_low = term_s.lower().strip()
            if not term_s or not defn_s or len(term_s) < 2:
                return False
            if t_low in seen_terms:
                return False
            if t_low in _STOP_TOKENS or t_low in _SCANNER_STOP_LABELS or t_low in _HARNESS_METADATA_KEYS:
                return False
            if term_s.startswith("@rcg") or t_low.startswith("http") or defn_s.startswith("//"):
                return False
            return True

        current_heading: Optional[Dict[str, Any]] = None
        i = 0
        while i < len(lines):
            raw_line = lines[i]
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("[DATA_REF:"):
                i += 1
                continue

            h_match = _HEADING_RE.match(raw_line)
            n_match = _NUMBERED_SEC_RE.match(raw_line) if not h_match else None
            s_match = _SYMBOL_DEF_RE.match(raw_line)
            d_match = _DEFINE_LINE_RE.match(raw_line)
            r_match = _RULE_LINE_RE.match(raw_line)

            if h_match or n_match:
                _finalize_heading(current_heading)
                heading_label = (h_match.group(2) if h_match else n_match.group(2)).strip()
                slug = _unique_slug(heading_label)
                current_heading = {
                    "node_id": f"@rcg/input_analysis/concept/{slug}",
                    "slug": slug,
                    "name": slug,
                    "title": heading_label,
                    "designation": "grouping",
                    "definition": stripped,
                    "contract_signature": "",
                    "source_kind": (
                        "spec_axiom"
                        if "rule" in heading_label.lower() or "contract" in heading_label.lower()
                        else "partial_sub_node"
                    ),
                    "is_spec_locked": (
                        "rule" in heading_label.lower() or "contract" in heading_label.lower()
                    ),
                }
                i += 1
                continue

            if current_heading is not None:
                current_heading["definition"] = f"{current_heading['definition']}\n{stripped}"

            if d_match:
                sym_name, sym_body = d_match.group(1), d_match.group(2).strip()
                slug = _unique_slug(sym_name)
                body_low = sym_body.lower()
                desig = (
                    "code (class)"
                    if any(k in body_low for k in ("exception", "subclass", "class "))
                    else "code (function)"
                )
                sig_m = re.search(
                    rf"({re.escape(sym_name)}\([^)]*\)(?:\s*->\s*[^.\n`]+)?)", sym_body
                )
                concepts.append(
                    {
                        "node_id": f"@rcg/input_analysis/concept/{slug}",
                        "slug": slug,
                        "name": slug,
                        "title": sym_name,
                        "designation": desig,
                        "definition": stripped,
                        "contract_signature": sig_m.group(1).strip() if sig_m else stripped,
                        "source_kind": "spec_axiom",
                        "is_spec_locked": True,
                    }
                )
                if _is_valid_glossary_term(sym_name, sym_body):
                    seen_terms.add(sym_name.lower())
                    glossary_pairs.append((sym_name, sym_body))

            if s_match:
                kind_kw, sym_name, sym_sig = (
                    s_match.group(1),
                    s_match.group(2),
                    (s_match.group(3) or ""),
                )
                slug = _unique_slug(sym_name)
                desig = "code (class)" if kind_kw == "class" else "code (function)"
                concepts.append(
                    {
                        "node_id": f"@rcg/input_analysis/concept/{slug}",
                        "slug": slug,
                        "name": slug,
                        "title": sym_name,
                        "designation": desig,
                        "definition": stripped,
                        "contract_signature": f"{kind_kw} {sym_name}{sym_sig}".strip(),
                        "source_kind": "callable_profile",
                        "is_spec_locked": True,
                    }
                )
                if _is_valid_glossary_term(sym_name, stripped):
                    seen_terms.add(sym_name.lower())
                    glossary_pairs.append((sym_name, stripped))

            if r_match:
                rule_kind, rule_body = r_match.group(1).strip(), r_match.group(2).strip()
                requirements.append(stripped)
                slug = _unique_slug(f"{rule_kind}_{len(concepts) + 1}")
                concepts.append(
                    {
                        "node_id": f"@rcg/input_analysis/concept/{slug}",
                        "slug": slug,
                        "name": slug,
                        "title": f"{rule_kind}: {rule_body}",
                        "designation": "co-node",
                        "definition": stripped,
                        "contract_signature": rule_body,
                        "source_kind": "spec_axiom",
                        "is_spec_locked": True,
                    }
                )
            elif stripped.startswith(("-", "*")) or re.search(
                r"\b(?:must|shall|require[sd]?|invariant|never|always)\b",
                stripped,
                re.IGNORECASE,
            ):
                requirements.append(stripped.lstrip("-* ").strip())

            # Multi-line colon-heading glossary extraction + harness metadata filter
            g_match = _GLOSSARY_COLON_RE.match(raw_line)
            if g_match and not d_match and not s_match:
                term = next(
                    (g for g in (g_match.group(1), g_match.group(2), g_match.group(3)) if g),
                    "",
                ).strip()
                # Check if the raw line actually has a colon/dash/equals delimiter
                has_delim = bool(
                    re.search(r"(?:\*\*[^*]+:?\*\*|`[^`]+`|[A-Za-z0-9_ .-]+)\s*(?::|-|=)", raw_line)
                    or raw_line.rstrip().endswith((":", ":**"))
                )
                inline_defn = (g_match.group(4) or "").strip()
                if has_delim and term:
                    defn_parts: List[str] = [inline_defn] if inline_defn else []
                    base_indent = len(raw_line) - len(raw_line.lstrip(" "))
                    j = i + 1
                    while j < len(lines):
                        nxt_raw = lines[j]
                        nxt_s = nxt_raw.strip()
                        if not nxt_s or nxt_s.startswith("[DATA_REF:"):
                            break
                        if (
                            _HEADING_RE.match(nxt_raw)
                            or _NUMBERED_SEC_RE.match(nxt_raw)
                            or _DEFINE_LINE_RE.match(nxt_raw)
                            or _SYMBOL_DEF_RE.match(nxt_raw)
                        ):
                            break
                        nxt_indent = len(nxt_raw) - len(nxt_raw.lstrip(" "))
                        is_cont_bullet = nxt_s.startswith(("-", "*")) and (
                            nxt_indent > base_indent or not inline_defn
                        )
                        is_indented = nxt_indent > base_indent
                        # Stop if a new top-level glossary key begins
                        nxt_gm = _GLOSSARY_COLON_RE.match(nxt_raw)
                        if nxt_gm and not is_cont_bullet and nxt_indent <= base_indent:
                            break
                        if nxt_gm and nxt_s.startswith(("-", "*")) and (
                            nxt_gm.group(1) or nxt_gm.group(2)
                        ):
                            break
                        if not (is_cont_bullet or is_indented):
                            break
                        defn_parts.append(nxt_s)
                        if current_heading is not None:
                            current_heading["definition"] = (
                                f"{current_heading['definition']}\n{nxt_s}"
                            )
                        if nxt_s.startswith(("-", "*")) or re.search(
                            r"\b(?:must|shall|require[sd]?|invariant|never|always)\b",
                            nxt_s,
                            re.IGNORECASE,
                        ):
                            requirements.append(nxt_s.lstrip("-* ").strip())
                        j += 1

                    full_defn = "\n".join(defn_parts).strip()
                    if _is_valid_glossary_term(term, full_defn):
                        seen_terms.add(term.lower())
                        glossary_pairs.append((term, full_defn))
                    if j > i + 1:
                        i = j
                        continue

            i += 1

        _finalize_heading(current_heading)

        heading_line = next((ln for ln in non_empty if _HEADING_RE.match(ln)), "")
        objective_line = next((ln for ln in non_empty if not _OBJECTIVE_SKIP_RE.match(ln)), "")
        if heading_line:
            title = _truncate_title(heading_line, 80)
        elif objective_line:
            title = _truncate_title(objective_line, 80)
        elif entrypoints:
            title = _truncate_title(f"Specification defining {', '.join(entrypoints)}", 80)
        elif non_empty:
            title = _truncate_title(non_empty[0], 80)
        else:
            title = "Untitled Task Specification"

        if not concepts:
            slug = _unique_slug("primary_task_contract")
            fallback_grounded = (
                bool(requirements)
                or bool(entrypoints)
                or _has_spec_grounding(task_spec or "")
            )
            concepts.append(
                {
                    "node_id": f"@rcg/input_analysis/concept/{slug}",
                    "slug": slug,
                    "name": slug,
                    "title": title,
                    "designation": "grouping",
                    "definition": task_spec,
                    "contract_signature": "",
                    "source_kind": "spec_axiom" if fallback_grounded else "partial_sub_node",
                    "is_spec_locked": fallback_grounded,
                }
            )

        overview = {
            "title": title,
            "canonical_overview": task_spec,
            "requirements": list(dict.fromkeys(requirements)),
            "entrypoints": entrypoints,
            "concept_count": len(concepts),
            "data_artifacts": data_artifacts,
            "worked_examples_by_symbol": worked_examples_by_symbol,
        }
        return overview, concepts, glossary_pairs

    @staticmethod
    def _extract_overview_and_concepts(
        task_spec: str,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Tuple[str, str]]]:
        """Compat alias preserving raw `task_spec` text field without condensation wording."""
        return M1InputAnalysisModule.extract_overview_concepts_and_glossary(task_spec)

    def ingest_outer_door_input(
        self,
        task_spec: str,
        backend: Any,
        bridge: Any,
        prior_rcg_context: str = "",
        force_recompute: bool = False,
        logistics_bus: Any = None,
        write_rcg1: bool = True,
    ) -> Dict[str, Any]:
        """Ingest untruncated task_spec at M1 outer door, commit RCG 1/2, and emit RCGReferenceEnvelope."""
        _assert_lexical_purity(task_spec, context_label="M1InputAnalysisModule.task_spec")
        spec_sha = hashlib.sha256(task_spec.encode("utf-8")).hexdigest()
        cfg_sha = hashlib.sha256(
            f"{self.trinity.service.section_size}|{self.trinity.service.local_depth}|"
            f"{self.trinity.service.pyramid_basis}|{prior_rcg_context}".encode("utf-8")
        ).hexdigest()
        model_id = str(getattr(bridge, "model_id", "default_model"))
        session_epoch = str(getattr(bridge, "session_epoch", "epoch_0"))
        key = (model_id, session_epoch, spec_sha, cfg_sha)

        cached = self._replay_cache.get(key)
        if not force_recompute and cached is not None:
            apex_id = getattr(cached["apex_handle"], "latent_id", None)
            has_store = hasattr(backend, "local_handles") or hasattr(backend, "latent_store")
            local_h = getattr(backend, "local_handles", {}) or {}
            store = getattr(backend, "latent_store", {}) or {}
            if (has_store and (apex_id in local_h or apex_id in store)) or (
                not has_store and bool(apex_id)
            ):
                return {**cached, "cache_hit": True}

        data_artifacts, worked_examples_by_symbol, cleaned_rules_text = (
            self.isolate_rules_vs_verbatim_data(task_spec)
        )
        overview, concept_nodes, glossary_pairs = self.extract_overview_concepts_and_glossary(
            task_spec
        )
        if not data_artifacts:
            data_artifacts = list(overview.get("data_artifacts") or [])
        if not worked_examples_by_symbol:
            worked_examples_by_symbol = dict(overview.get("worked_examples_by_symbol") or {})

        # 1. Immediate RCG 2 glossary registration
        registered_glossary_terms: List[Dict[str, Any]] = []
        for term, defn in glossary_pairs:
            if not _is_lexical_pure(f"{term} {defn}"):
                continue
            if hasattr(bridge, "register_glossary_term") and callable(
                bridge.register_glossary_term
            ):
                try:
                    registered_glossary_terms.append(
                        bridge.register_glossary_term(
                            term,
                            defn,
                            backend=backend,
                            scope_node_id="@rcg/global",
                            source_node_id="@rcg/input_analysis",
                        )
                    )
                except TypeError:
                    registered_glossary_terms.append(
                        bridge.register_glossary_term(term, defn, backend=backend)
                    )
            else:
                g_uri = f"@rcg/glossary/{_slugify_concept(term, fallback='term')}"
                if hasattr(bridge, "register_node") and callable(bridge.register_node):
                    bridge.register_node(g_uri, {"term": term, "definition": defn})
                registered_glossary_terms.append(
                    {"term": term, "definition": defn, "node_id": g_uri, "latent_id": None}
                )

        # 2. Data artifact registration (Write-Before-Send)
        registered_data_artifacts: List[Dict[str, Any]] = []
        for art in data_artifacts:
            art_nid = str(art["node_id"])
            if hasattr(bridge, "register_data_artifact") and callable(
                bridge.register_data_artifact
            ):
                reg_art = bridge.register_data_artifact(art, backend=backend)
            else:
                if hasattr(bridge, "register_node") and callable(bridge.register_node):
                    bridge.register_node(art_nid, dict(art))
                reg_art = {"node_id": art_nid, "name": art.get("name"), "latent_id": None}
            circuit = getattr(bridge, "circuit", None)
            if (
                circuit is not None
                and hasattr(circuit, "register_node")
                and isinstance(getattr(circuit, "headers", None), dict)
                and art_nid not in circuit.headers
            ):
                circuit.register_node(
                    art_nid,
                    designation="co_node",
                    text_for_sig=str(art.get("description") or art_nid),
                    certainty=0.95,
                    status="solved",
                    metadata={"verified_rung0": True, "kind": art.get("kind", "inline_data")},
                )
            registered_data_artifacts.append(reg_art)

        # 3. Front-door scan & LosslessTrinity digestion over rule-cleaned prose
        if hasattr(bridge, "scan_input_glossary_and_rcg_matches") and callable(
            bridge.scan_input_glossary_and_rcg_matches
        ):
            scan = bridge.scan_input_glossary_and_rcg_matches(task_spec, backend=backend)
        else:
            scan = {
                "rcg_refs": [],
                "glossary_matches": [],
                "matched_node_ids": [],
                "latent_ids": [],
                "latent_gains": {},
            }

        digest_text = cleaned_rules_text if cleaned_rules_text.strip() else task_spec
        trinity_runner = (
            self.trinity
            if (
                isinstance(self.trinity, _FallbackTrinity)
                or (hasattr(backend, "encode_batch") and hasattr(backend, "mix_batch"))
            )
            else _FallbackTrinity(
                "input_analysis",
                section_size=self.trinity.service.section_size,
                local_depth=self.trinity.service.local_depth,
                pyramid_basis=self.trinity.service.pyramid_basis,
                recurrent_steps=self.trinity.service.recurrent_steps,
            )
        )
        trinity_out = trinity_runner.step(
            digest_text,
            backend,
            state_text=(
                f"M1 state: matched_nodes={len(scan.get('matched_node_ids', []))} "
                f"concepts={len(concept_nodes)}"
            ),
            context_text=(
                f"M1 glossary_hits={len(scan.get('glossary_matches', []))} "
                f"rcg_refs={len(scan.get('rcg_refs', []))}"
            ),
            prior_rcg_summary=prior_rcg_context,
            prior_latent_ids=scan.get("latent_ids", ()),
            bridge=bridge,
        )

        # 4. 7-Axis Mechanical Certainty + RCG 1 / RCG 2 node commits
        circuit = getattr(bridge, "circuit", None)
        commit_sha = str(getattr(bridge, "current_commit_sha", "") or "")
        spec_grounded = (
            bool(overview["requirements"])
            or bool(overview["entrypoints"])
            or _has_spec_grounding(task_spec)
        )
        overview_cert = _score_certainty(
            "spec_axiom" if spec_grounded else "partial_sub_node",
            source_node_id="@rcg/input_analysis/overview",
            focal_node_id="@rcg/input_analysis/overview",
            circuit=circuit,
            is_spec_locked=spec_grounded,
            statement_text=task_spec,
            current_commit_sha=commit_sha,
        )

        svc_res = trinity_out["core_results"]["service"]
        concept_ids = [c["node_id"] for c in concept_nodes]
        section_ids = [f"@rcg/input_analysis/section_{i}" for i in range(len(svc_res.sections))]

        concept_certs: List[Dict[str, Any]] = []
        concept_specs: List[PlanPlanNodeSpec] = []
        for c in concept_nodes:
            c_cert = _score_certainty(
                c.get("source_kind", "partial_sub_node"),
                source_node_id=c["node_id"],
                focal_node_id="@rcg/input_analysis/overview",
                circuit=circuit,
                is_spec_locked=bool(c.get("is_spec_locked", False)),
                statement_text=c["definition"],
                current_commit_sha=commit_sha,
            )
            concept_certs.append(_certainty_to_dict(c_cert))
            concept_specs.append(
                PlanPlanNodeSpec(
                    node_id=c["node_id"],
                    name=c["name"],
                    level=2,
                    designation=c["designation"],
                    in_file=False,
                    super_node_id="@rcg/input_analysis/overview",
                    definition=c["definition"],
                    contract_signature=c.get("contract_signature", ""),
                    certainty_u=float(c_cert.composite_u),
                )
            )

        section_certs: List[Dict[str, Any]] = []
        section_specs: List[PlanPlanNodeSpec] = []
        for i, sec in enumerate(svc_res.sections):
            sid = section_ids[i]
            sec_grounded = _has_spec_grounding(sec)
            s_cert = _score_certainty(
                "spec_axiom" if sec_grounded else "partial_sub_node",
                source_node_id=sid,
                focal_node_id="@rcg/input_analysis/overview",
                circuit=circuit,
                is_spec_locked=sec_grounded,
                statement_text=sec,
                current_commit_sha=commit_sha,
            )
            section_certs.append(_certainty_to_dict(s_cert))
            section_specs.append(
                PlanPlanNodeSpec(
                    node_id=sid,
                    name=f"section_{i}",
                    level=2,
                    designation="code (module)",
                    in_file=False,
                    super_node_id="@rcg/input_analysis/overview",
                    definition=sec,
                    certainty_u=float(s_cert.composite_u),
                )
            )

        all_u = (
            [float(overview_cert.composite_u)]
            + [float(c["composite_u"]) for c in concept_certs]
            + [float(s["composite_u"]) for s in section_certs]
        )
        input_certainty = {
            "mean_composite_u": round(sum(all_u) / max(1, len(all_u)), 4),
            "min_composite_u": round(min(all_u), 4),
            "max_composite_u": round(max(all_u), 4),
            "overview": _certainty_to_dict(overview_cert),
            "concepts": concept_certs,
            "sections": section_certs,
        }

        apex_spec = PlanPlanNodeSpec(
            node_id="@rcg/input_analysis/apex",
            name="input_analysis_apex",
            level=0,
            designation="grouping",
            super_node_id=None,
            sub_node_ids=["@rcg/input_analysis/overview"],
            definition=f"Input analysis apex for: {overview['title']}",
            certainty_u=float(overview_cert.composite_u),
        )
        overview_spec = PlanPlanNodeSpec(
            node_id="@rcg/input_analysis/overview",
            name="input_analysis_overview",
            level=1,
            designation="grouping",
            super_node_id="@rcg/input_analysis/apex",
            sub_node_ids=[*concept_ids, *section_ids],
            definition=task_spec,
            contract_signature="; ".join(overview["entrypoints"][:6]),
            certainty_u=float(overview_cert.composite_u),
        )

        all_m1_specs = [apex_spec, overview_spec, *concept_specs, *section_specs]
        for spec in all_m1_specs:
            _register_node_compat(bridge, spec, backend)

        # 5. Bind typed connectors (`sub_node_of`, `co_node_of`, `specifies`, `data_for`, etc.)
        registered_connectors: List[Dict[str, str]] = []
        _bind_connector(
            bridge,
            "sub_node_of",
            "@rcg/input_analysis/overview",
            "@rcg/input_analysis/apex",
            circuit_edge_type="sub_node_of",
            registered_connectors=registered_connectors,
        )
        concept_by_sym: Dict[str, List[str]] = {}
        for c_node, c_spec in zip(concept_nodes, concept_specs):
            _bind_connector(
                bridge,
                "sub_node_of",
                c_spec.node_id,
                "@rcg/input_analysis/overview",
                circuit_edge_type="sub_node_of",
                registered_connectors=registered_connectors,
            )
            _bind_connector(
                bridge,
                "specifies",
                "@rcg/input_analysis/overview",
                c_spec.node_id,
                circuit_edge_type="co_node_of",
                registered_connectors=registered_connectors,
            )
            sym_title = str(c_node.get("title") or "").strip()
            if sym_title:
                concept_by_sym.setdefault(sym_title, []).append(c_spec.node_id)
            concept_by_sym.setdefault(c_spec.name, []).append(c_spec.node_id)

            edge_slug = (
                "guards_reachability_of"
                if c_spec.designation == "co-node"
                else "defines_to_uses_var"
            )
            for s_spec in section_specs:
                _bind_connector(
                    bridge,
                    edge_slug,
                    c_spec.node_id,
                    s_spec.node_id,
                    circuit_edge_type="calls",
                    registered_connectors=registered_connectors,
                )
        for s_spec in section_specs:
            _bind_connector(
                bridge,
                "sub_node_of",
                s_spec.node_id,
                "@rcg/input_analysis/overview",
                circuit_edge_type="sub_node_of",
                registered_connectors=registered_connectors,
            )

        for art in data_artifacts:
            art_nid = str(art.get("node_id") or "")
            if not art_nid:
                continue
            _bind_connector(
                bridge,
                "data_for",
                art_nid,
                "@rcg/input_analysis/overview",
                circuit_edge_type="co_node_of",
                registered_connectors=registered_connectors,
            )
            for sym in art.get("target_symbols") or art.get("worked_examples_by_symbol", {}).keys():
                for c_nid in concept_by_sym.get(str(sym), ()):
                    _bind_connector(
                        bridge,
                        "data_for",
                        art_nid,
                        c_nid,
                        circuit_edge_type="co_node_of",
                        registered_connectors=registered_connectors,
                    )

        if hasattr(bridge, "persist_connector_registry") and callable(
            bridge.persist_connector_registry
        ):
            bridge.persist_connector_registry()

        rcg1_plan_path: Optional[Path] = None
        if (
            write_rcg1
            and hasattr(bridge, "write_rcg1_planplan_tree")
            and callable(bridge.write_rcg1_planplan_tree)
        ):
            rcg1_plan_path = bridge.write_rcg1_planplan_tree(all_m1_specs, plan_subdir="Planning")

        # 6. Build and validate strict reference-only RCGReferenceEnvelope (M1 -> M2)
        data_artifact_ids = [
            str(a["node_id"])
            for a in data_artifacts
            if isinstance(a, dict) and a.get("node_id")
        ]
        glossary_refs = [
            str(g["node_id"])
            for g in registered_glossary_terms
            if isinstance(g, dict) and g.get("node_id") and _bridge_has_ref(bridge, str(g["node_id"]))
        ]
        all_ref_ids = tuple(
            dict.fromkeys((*concept_ids, *section_ids, *data_artifact_ids, *glossary_refs))
        )

        handoff_envelope: RCGReferenceEnvelope = build_reference_envelope(
            sender_module="input_analysis",
            receiver_module="operations_coordinating",
            target_ref="@rcg/input_analysis/overview",
            ref_ids=all_ref_ids,
            relation="supplies_context",
            intent="ingest_complete",
            control_ref=None,
            bridge=bridge,
            verify_registered=True,
        )
        handoff_envelope = assert_reference_only_envelope(
            handoff_envelope,
            bridge=bridge,
            verify_registered=True,
            outer_door_context="m1_entry",
        )

        if logistics_bus is not None:
            if hasattr(logistics_bus, "record_outer_door_event") and callable(
                logistics_bus.record_outer_door_event
            ):
                logistics_bus.record_outer_door_event("m1_entry", "@rcg/input_analysis/overview")
            if hasattr(logistics_bus, "route_logistics_envelope") and callable(
                logistics_bus.route_logistics_envelope
            ):
                handoff_envelope = logistics_bus.route_logistics_envelope(
                    handoff_envelope,
                    bridge=bridge,
                    urgency_llm=0.85,
                )

        handoff_audit = handoff_envelope.to_audit_dict()
        result: Dict[str, Any] = {
            "cache_hit": False,
            "scan": scan,
            "apex_handle": trinity_out["apex_handle"],
            "leaf_handles": trinity_out["leaf_handles"],
            "core_results": trinity_out["core_results"],
            "task_spec_full": task_spec,
            "task_spec_chars": len(task_spec),
            "cleaned_rules_text": cleaned_rules_text,
            "overview": overview,
            "concept_nodes": concept_nodes,
            "data_artifacts": data_artifacts,
            "worked_examples_by_symbol": worked_examples_by_symbol,
            "registered_data_artifacts": registered_data_artifacts,
            "input_certainty": input_certainty,
            "registered_glossary_terms": registered_glossary_terms,
            "registered_connectors": registered_connectors,
            "rcg1_plan_path": str(rcg1_plan_path) if rcg1_plan_path is not None else None,
            "handoff_envelope": handoff_envelope,
            "handoff_message": handoff_audit,
        }
        self._replay_cache[key] = result
        return dict(result)

    def analyze(
        self,
        task_spec: str,
        backend: Any,
        bridge: Any,
        prior_rcg_summary: str = "",
        force_recompute: bool = False,
        logistics_bus: Any = None,
        write_rcg1: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Compat alias forwarding to `ingest_outer_door_input`."""
        prior_ctx = str(kwargs.get("prior_rcg_context", prior_rcg_summary) or "")
        return self.ingest_outer_door_input(
            task_spec,
            backend,
            bridge,
            prior_rcg_context=prior_ctx,
            force_recompute=force_recompute,
            logistics_bus=logistics_bus,
            write_rcg1=write_rcg1,
        )


__all__ = [
    "M1InputAnalysisModule",
    "_normalize_example_cases",
    "_parse_structured_text_cases",
    "normalize_example_cases",
]
