"""Zero-LLM empirical verdict, Rung 0 stamping, fault localization, and blame routing.

Implements `[0_5_3_2]` (`laboratory.blame_and_verdict`):
- `LabVerdict` (`[0_5_3_2_0]`): Immutable pure-M4 empirical verdict dataclass (`m4_llm_calls == 0`).
- `exclude_exception_class_symbols` / `is_exception_class_symbol` (`[0_5_3_2_1]`):
  Zero-LLM AST + base-class + naming-convention exception classifier.
- `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`): Anti-rubber-stamp tier classifier
  separating `behavioral_proven` (`>= 0.92`, `DIRECT=1.00`) from `structural_only`
  (`STRUCTURAL_OOP_PASS`, `[0.45, 0.65]`, `< 0.70`, `DIRECT=0.50`) and `exception_structural_pass`.
- `localize_failing_symbols` & `select_repair_target_respecting_shield` (`[0_5_3_2_3]`):
  5-tier upstream-first fault localizer with verified-node shielding and exception exclusion.
- `VerdictAndBlameRouter` (`[0_5_3_2_4]`): Strict Write-Before-Send RCG committer exposing
  `stamp_rung0_observation` (`[0_5_3_2_4_0]`) and `route_implicated_subnode_blame` (`[0_5_3_2_4_1]`),
  returning strictly `@rcg/...` references validated by `assert_reference_only_envelope`.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_PKG_DIR = _THIS_DIR.parent
_RESEARCH_DIR = _PKG_DIR.parent
_REPO_ROOT = _RESEARCH_DIR.parent
for _path in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Dual import for Pillar 1 strict reference-only protocol (`[0_5_1_0]` & `[0_5_1_1]`).
try:
    from ..protocol import (
        RCGReferenceEnvelope,
        ReferenceOnlyViolationError,
        assert_reference_only_envelope,
        build_reference_envelope,
        normalize_rcg_uri,
    )
except ImportError:
    from protocol import (  # type: ignore[import-not-found,no-redef]
        RCGReferenceEnvelope,
        ReferenceOnlyViolationError,
        assert_reference_only_envelope,
        build_reference_envelope,
        normalize_rcg_uri,
    )

# Optional sibling code_runner / general_lab_verifier types via clean duck-typed fallback.
try:
    from .code_runner import BehavioralVerificationResult, TestCaseFailure
except ImportError:
    try:
        from Research.pyramid_graph_model.general_lab_verifier import (  # type: ignore[import-not-found,no-redef]
            BehavioralVerificationResult,
            TestCaseFailure,
        )
    except ImportError:
        BehavioralVerificationResult = Any  # type: ignore[assignment,misc]
        TestCaseFailure = Any  # type: ignore[assignment,misc]

# Continuum certainty (`[0_5_0_3]`).
def _import_continuum_fn():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.rcg.certainty", fromlist=["compute_stepping_sine_continuum"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.rcg.certainty", fromlist=["compute_stepping_sine_continuum"]),
        lambda: __import__("rcg.certainty", fromlist=["compute_stepping_sine_continuum"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod.compute_stepping_sine_continuum
        except ImportError:
            continue
    try:
        from Research.functional_v1.epistemic_rcg_adapter import (  # type: ignore[import-not-found]
            stepping_certainty_continuum as _fn,
        )
        return _fn
    except ImportError:
        from Research.proto_graph_model.active_rcg_circuit import (  # type: ignore[import-not-found]
            stepping_certainty_continuum as _fn,
        )
        return _fn


try:
    compute_stepping_sine_continuum = _import_continuum_fn()
except ImportError:

    def compute_stepping_sine_continuum(
        u: float, alpha: float = 0.65, num_rungs: int = 4
    ) -> float:
        """Smooth strictly monotonic continuum f(u) = u - (alpha / (2*pi*N)) * sin(2*pi*N*u)."""
        uc = max(0.0, min(1.0, float(u)))
        n = max(1, int(num_rungs))
        a = max(0.0, min(0.99, float(alpha)))
        val = uc - (a / (2.0 * math.pi * n)) * math.sin(2.0 * math.pi * n * uc)
        return max(0.0, min(1.0, val))


# Active RCG Circuit & Connector Registry (`[0_5_0_1]` & `[0_5_0_2]`).
try:
    from ..rcg.active_circuit import ActiveRCGCircuit  # type: ignore[import-not-found]
except ImportError:
    try:
        from Research.pyramid_graph_model.rcg.active_circuit import ActiveRCGCircuit  # type: ignore[import-not-found,no-redef]
    except ImportError:
        try:
            from rcg.active_circuit import ActiveRCGCircuit  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.proto_graph_model.active_rcg_circuit import ActiveRCGCircuit  # type: ignore[import-not-found,no-redef]
            except ImportError:
                ActiveRCGCircuit = None  # type: ignore[assignment,misc]

try:
    from ..rcg.connector import (  # type: ignore[import-not-found]
        ConnectorOperatorHook,
        RCGConnector,
        RCGConnectorRegistry,
    )
except ImportError:
    try:
        from Research.pyramid_graph_model.rcg.connector import (  # type: ignore[import-not-found,no-redef]
            ConnectorOperatorHook,
            RCGConnector,
            RCGConnectorRegistry,
        )
    except ImportError:
        try:
            from rcg.connector import (  # type: ignore[import-not-found,no-redef]
                ConnectorOperatorHook,
                RCGConnector,
                RCGConnectorRegistry,
            )
        except ImportError:
            try:
                from Research.pyramid_graph_model.rcg_connectors import (  # type: ignore[import-not-found,no-redef]
                    ConnectorOperatorHook,
                    RCGConnector,
                    RCGConnectorRegistry,
                )
            except ImportError:
                try:
                    from rcg_connectors import (  # type: ignore[import-not-found,no-redef]
                        ConnectorOperatorHook,
                        RCGConnector,
                        RCGConnectorRegistry,
                    )
                except ImportError:
                    ConnectorOperatorHook = None  # type: ignore[assignment,misc]
                    RCGConnector = None  # type: ignore[assignment,misc]
                    RCGConnectorRegistry = None  # type: ignore[assignment,misc]

# StratifiedMaxSAT belief revision & conflict recording (`[0_5_0_4]`).
def _import_belief_revision_mod():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.rcg.belief_revision", fromlist=["BeliefAtom"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.rcg.belief_revision", fromlist=["BeliefAtom"]),
        lambda: __import__("rcg.belief_revision", fromlist=["BeliefAtom"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod
        except ImportError:
            continue
    return None


_belief_mod = _import_belief_revision_mod()
if _belief_mod is not None:
    BeliefAtom = _belief_mod.BeliefAtom
    continuous_stiffness_weight = _belief_mod.continuous_stiffness_weight
    _rcg_record_m3b_vs_m3c_conflict = _belief_mod.record_m3b_vs_m3c_conflict
    _rcg_revise_stratified_beliefs = _belief_mod.revise_stratified_beliefs
    solve_with_stratified_assumptions = _belief_mod.solve_with_stratified_assumptions
else:
    _rcg_record_m3b_vs_m3c_conflict = None
    _rcg_revise_stratified_beliefs = None
    try:
        from Research.proto_graph_model.stratified_maxsat import (  # type: ignore[import-not-found,no-redef]
            BeliefAtom,
            continuous_stiffness_weight,
            solve_with_stratified_assumptions,
        )
    except ImportError:

        @dataclass
        class BeliefAtom:  # type: ignore[no-redef]
            """Minimal BeliefAtom fallback when proto_graph_model is absent."""

            belief_id: str
            formula: Any
            certainty: float
            sacred: bool = False
            description: str = ""
            node_id: Optional[str] = None

            def __post_init__(self) -> None:
                self.certainty = max(0.0, min(1.0, float(self.certainty)))

            @property
            def is_hard(self) -> bool:
                return bool(self.sacred) or self.certainty >= 0.95

        def continuous_stiffness_weight(  # type: ignore[no-redef]
            u: float,
            alpha: float = 0.65,
            num_rungs: int = 4,
            base_scale: float = 10.0,
        ) -> int:
            f_u = compute_stepping_sine_continuum(u, alpha=alpha, num_rungs=num_rungs)
            return max(1, int(round(100.0 * (float(base_scale) ** (4.0 * f_u)))))

        solve_with_stratified_assumptions = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EXC_BASES: FrozenSet[str] = frozenset(
    {
        "Exception",
        "BaseException",
        "ValueError",
        "TypeError",
        "RuntimeError",
        "KeyError",
        "IndexError",
        "LookupError",
        "ArithmeticError",
        "OSError",
        "SyntaxError",
        "AssertionError",
    }
)

CERTAINTY_TIERS: FrozenSet[str] = frozenset(
    {
        "behavioral_proven",
        "structural_only",
        "behavioral_failed",
        "exception_structural_pass",
    }
)

_LAB_CONNECTOR_SPECS: Tuple[Tuple[str, str, str, str, str, Dict[str, Any], float], ...] = (
    (
        "blames_sub_node",
        "falsifies",
        "Rung-0 empirical failure or Repair Report implicates invoked sub_node helper.",
        "blame_counterexample -> implicated_sub_node",
        "lab_counterexample",
        {
            "direct_u": 1.0,
            "assoc_hop_decay": 0.95,
            "scope_mode": "VERIFIED_LOCAL_SCOPE",
            "polarity_tier": "FALSIFYING_COUNTEREXAMPLE_VETO",
            "verified_rung0": True,
        },
        1.0,
    ),
    (
        "depends_on",
        "calls",
        "Enclosing super_node depends on invoked sub_node contract.",
        "super_node -> sub_node_dependency",
        "conode_contract",
        {
            "direct_u": 0.85,
            "assoc_hop_decay": 0.88,
            "scope_mode": "COMPATIBLE_NEIGHBOR_SCOPE",
            "polarity_tier": "CONSTRUCTIVE_PRESCRIPTION",
        },
        1.0,
    ),
    (
        "conflicts_with",
        "falsifies",
        "Non-crashing value mismatch between M3B implementation and M3C authored test expectation.",
        "m3b_node <-> m3c_test_node",
        "negative_constraint",
        {
            "direct_u": 0.75,
            "assoc_hop_decay": 0.90,
            "scope_mode": "VERIFIED_LOCAL_SCOPE",
            "polarity_tier": "HARD_VETO_ONLY",
        },
        1.0,
    ),
)

_RCG_EDGE_ALLOWED: FrozenSet[str] = frozenset(
    {"calls", "sub_node_of", "co_node_of", "verifies", "falsifies"}
)


def _sanitize_rcg_segment(raw: str, default: str = "node") -> str:
    """Sanitize an arbitrary identifier into a strict `[A-Za-z0-9_.-]+` URI segment."""
    txt = str(raw or "").strip()
    if txt.startswith("@rcg/"):
        txt = txt[5:]
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", txt).strip("_")
    return cleaned or default


# ---------------------------------------------------------------------------
# Data Models (`[0_5_3_2_0]` & `ProposeGlobalUpdate`)
# ---------------------------------------------------------------------------


@dataclass
class ProposeGlobalUpdate:
    """Pure M4 proposal packet emitted for MindsEye adjudication (`rcg_global`)."""

    source_module: str = "laboratory"
    target_aor: str = "rcg_global"
    node_id: str = ""
    symbol_name: str = ""
    verified: bool = False
    certainty_u: float = 0.5
    structural_only: bool = False
    certainty_tier: str = ""
    direct_weight: float = 1.0
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    diagnoses: List[Dict[str, Any]] = field(default_factory=list)
    failure_witnesses: List[str] = field(default_factory=list)
    verdict_note: str = ""
    solver_proven: bool = False
    winning_solver: str = ""
    pool_passed: int = 0
    pool_total: int = 0
    m4_llm_calls: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize proposal payload into a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class LabVerdict:
    """Immutable pure-M4 verification verdict with zero mutations to M3 or global RCG."""

    node_id: str
    symbol_name: str
    passed: bool
    structural_only: bool
    certainty_tier: str
    certainty_u: float
    direct_weight: float
    report: str
    counterexample_trace: str = ""
    concrete_evidence: str = ""
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    belief_revision: Dict[str, Any] = field(default_factory=dict)
    mechanical_solution_code: str = ""
    mechanical_solver_name: str = ""
    is_non_crashing_value_mismatch: bool = False
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    implicated_subnode_refs: List[str] = field(default_factory=list)
    m4_llm_calls: int = 0
    verdict_rcg_ref: str = ""
    outbound_envelope: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if isinstance(self.m4_llm_calls, bool) or int(self.m4_llm_calls) != 0:
            raise ValueError(
                f"LabVerdict enforces strict zero-LLM guarantee (m4_llm_calls == 0), got {self.m4_llm_calls!r}"
            )
        if self.certainty_tier not in CERTAINTY_TIERS:
            raise ValueError(
                f"Invalid certainty_tier {self.certainty_tier!r}; expected one of {sorted(CERTAINTY_TIERS)}"
            )
        cert_u = float(self.certainty_u)
        if math.isnan(cert_u) or cert_u < 0.0 or cert_u > 1.0:
            raise ValueError(f"certainty_u must lie in [0.0, 1.0], got {self.certainty_u!r}")
        if self.structural_only and self.certainty_tier == "structural_only" and cert_u >= 0.70:
            raise ValueError(
                f"Anti-rubber-stamp violation: structural_only certainty_u must be < 0.70, got {cert_u!r}"
            )
        dw = float(self.direct_weight)
        if dw not in (0.5, 1.0):
            raise ValueError(
                f"direct_weight must be strictly 1.00 (Rung 0) or 0.50 (structural_only), got {self.direct_weight!r}"
            )

        if self.verdict_rcg_ref:
            if not str(self.verdict_rcg_ref).startswith("@rcg/"):
                raise ValueError(f"verdict_rcg_ref must start with '@rcg/', got {self.verdict_rcg_ref!r}")
            normalize_rcg_uri(self.verdict_rcg_ref, field_name="verdict_rcg_ref")

        for idx, sub_ref in enumerate(self.implicated_subnode_refs):
            if not isinstance(sub_ref, str) or not sub_ref.startswith("@rcg/"):
                raise ValueError(
                    f"implicated_subnode_refs[{idx}] must start with '@rcg/', got {sub_ref!r}"
                )
            normalize_rcg_uri(sub_ref, field_name="implicated_subnode_refs")

        if self.outbound_envelope is not None:
            if isinstance(self.outbound_envelope, RCGReferenceEnvelope):
                env = assert_reference_only_envelope(
                    self.outbound_envelope,
                    bridge=None,
                    verify_registered=False,
                )
                object.__setattr__(self, "outbound_envelope", env.to_audit_dict())
            elif isinstance(self.outbound_envelope, dict):
                env = RCGReferenceEnvelope.from_audit_dict(self.outbound_envelope)
            else:
                raise ValueError(
                    f"outbound_envelope must be a dict or RCGReferenceEnvelope, got {type(self.outbound_envelope).__name__}"
                )
            if self.verdict_rcg_ref:
                refs = env.all_refs(include_control=True, include_endpoints=False)
                if self.verdict_rcg_ref not in refs:
                    raise ValueError(
                        f"Write-Before-Send violation: outbound_envelope does not reference verdict_rcg_ref {self.verdict_rcg_ref!r}"
                    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize LabVerdict into a plain JSON-serializable dictionary."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Exception-Class Exclusion (`[0_5_3_2_1]`)
# ---------------------------------------------------------------------------


def _is_exception_class_in_tree(tree: Optional[ast.Module], sym: str) -> bool:
    sym_clean = str(sym or "").strip()
    if not sym_clean:
        return False
    if tree is not None:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == sym_clean:
                return False
            if isinstance(node, ast.ClassDef) and node.name == sym_clean:
                for base in node.bases:
                    bname = (
                        base.id
                        if isinstance(base, ast.Name)
                        else (base.attr if isinstance(base, ast.Attribute) else "")
                    )
                    if bname in _EXC_BASES or bname.endswith(("Error", "Exception")):
                        return True
                non_doc = [
                    stmt
                    for stmt in node.body
                    if not (
                        isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)
                    )
                ]
                if sym_clean.endswith(("Error", "Exception")) and (
                    not non_doc or all(isinstance(stmt, ast.Pass) for stmt in non_doc)
                ):
                    return True
                return False
    return bool(sym_clean[0].isupper() and sym_clean.endswith(("Error", "Exception")))


def is_exception_class_symbol(code: str, sym: str) -> bool:
    """Return True iff `sym` is a pure exception class (never a buggy callable target)."""
    sym_clean = str(sym or "").strip()
    if not sym_clean:
        return False
    try:
        tree: Optional[ast.Module] = ast.parse(code or "")
    except SyntaxError:
        tree = None
    return _is_exception_class_in_tree(tree, sym_clean)


_is_exception_class_symbol = is_exception_class_symbol


def exclude_exception_class_symbols(
    code: str,
    symbols: Sequence[str],
) -> Tuple[List[str], Set[str]]:
    """Partition `symbols` into `(behavioral_symbols, excluded_exception_symbols)` preserving order."""
    try:
        tree: Optional[ast.Module] = ast.parse(code or "")
    except SyntaxError:
        tree = None

    behavioral_symbols: List[str] = []
    excluded_exception_symbols: Set[str] = set()
    seen: Set[str] = set()

    for raw_sym in symbols or ():
        sym = str(raw_sym or "").strip()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        if _is_exception_class_in_tree(tree, sym):
            excluded_exception_symbols.add(sym)
        else:
            behavioral_symbols.append(sym)

    return behavioral_symbols, excluded_exception_symbols


# ---------------------------------------------------------------------------
# Anti-Rubber-Stamp Structural vs. Behavioral Classifier (`[0_5_3_2_2]`)
# ---------------------------------------------------------------------------


def classify_structural_vs_behavioral_tier(
    *,
    passed: bool,
    behavioral_cases_executed: int,
    u_cont: float,
    solver_proven: bool = False,
    is_exception_class: bool = False,
    verified_shield_active: bool = False,
    stage_reached: str = "",
) -> Dict[str, Any]:
    """Classify deterministic verification outcomes without inflating structural-only passes."""
    u_clamped = max(0.0, min(1.0, float(u_cont)))
    cases_executed = max(0, int(behavioral_cases_executed))
    stage_str = str(stage_reached or "")

    # Branch 1: Empirical or structural failure (`Rung 0` refutation truth).
    if not passed:
        return {
            "certainty_tier": "behavioral_failed",
            "structural_only": False,
            "certainty_u": min(0.45, u_clamped),
            "direct_weight": 1.00,
            "behavioral_verification_pending_at_super_node": False,
            "needs_blame_and_revision": True,
            "exclude_from_repair_queue": False,
            "behavioral_cases_executed": cases_executed,
            "stage_reached": stage_str,
            "m4_llm_calls": 0,
        }

    # Branch 2: Passing exception-class structural validation (`_verify_exception_fast`).
    if is_exception_class:
        return {
            "certainty_tier": "exception_structural_pass",
            "structural_only": True,
            "certainty_u": 0.80,
            "direct_weight": 0.50,
            "behavioral_verification_pending_at_super_node": False,
            "needs_blame_and_revision": False,
            "exclude_from_repair_queue": True,
            "behavioral_cases_executed": cases_executed,
            "stage_reached": stage_str,
            "m4_llm_calls": 0,
        }

    # Branch 3: Behavioral execution or mechanical solver proof succeeded.
    if cases_executed > 0 or solver_proven:
        cert = 1.0 if (solver_proven or verified_shield_active) else max(0.92, u_clamped)
        return {
            "certainty_tier": "behavioral_proven",
            "structural_only": False,
            "certainty_u": cert,
            "direct_weight": 1.00,
            "behavioral_verification_pending_at_super_node": False,
            "needs_blame_and_revision": False,
            "exclude_from_repair_queue": False,
            "behavioral_cases_executed": cases_executed,
            "stage_reached": stage_str,
            "m4_llm_calls": 0,
        }

    # Branch 4: Structural/AST/OOP gate only (`STRUCTURAL_OOP_PASS`) -> strictly < 0.70.
    return {
        "certainty_tier": "structural_only",
        "structural_only": True,
        "certainty_u": min(0.65, max(0.45, u_clamped)),
        "direct_weight": 0.50,
        "behavioral_verification_pending_at_super_node": True,
        "needs_blame_and_revision": False,
        "exclude_from_repair_queue": False,
        "behavioral_cases_executed": cases_executed,
        "stage_reached": stage_str,
        "m4_llm_calls": 0,
    }


# ---------------------------------------------------------------------------
# Fault Localization & Verified-Node Shield (`[0_5_3_2_3]`)
# ---------------------------------------------------------------------------


def _outcome_field(outcome: Any, key: str, default: Any = None) -> Any:
    if isinstance(outcome, dict):
        return outcome.get(key, default)
    return getattr(outcome, key, default)


def _node_field(node: Any, key: str, default: Any = None) -> Any:
    if isinstance(node, dict):
        return node.get(key, default)
    return getattr(node, key, default)


def _is_prior_verified_shielded(prior: Any, sym: str, rep_text: str) -> bool:
    if prior is None:
        return False
    passed = _outcome_field(prior, "passed", None)
    if passed is not True:
        return False
    certainty_u = float(_outcome_field(prior, "certainty_u", 0.0) or 0.0)
    if certainty_u >= 0.99:
        return True
    if f"in {sym}" not in rep_text and f"{sym}(" not in rep_text:
        return True
    return False


def select_repair_target_respecting_shield(
    ordered_ids: Sequence[str],
    nodes_by_id: Dict[str, Any],
    node_outcomes: Dict[str, Any],
    implicated_symbols: Sequence[str],
    failure_report: str,
    repaired_nids_seen: Sequence[str] = (),
    clean_composer_ids: Sequence[str] = (),
) -> Optional[str]:
    """Select the next repair target while strictly shielding already-passing nodes."""
    rep_text = str(failure_report or "")
    implicated_set = {str(s) for s in (implicated_symbols or ()) if str(s)}
    seen_set = {str(nid) for nid in (repaired_nids_seen or ())}
    clean_set = {str(nid) for nid in (clean_composer_ids or ())}

    def _node_sym(nid: str) -> str:
        node = nodes_by_id.get(nid)
        if node is not None:
            meta = _node_field(node, "metadata", None)
            if isinstance(meta, dict) and meta.get("oop_method_name"):
                return str(meta["oop_method_name"])
            return str(_node_field(node, "name", "") or "")
        out = node_outcomes.get(nid)
        return str(_outcome_field(out, "symbol_name", "") or "")

    def _is_verified_shielded(nid: str, sym: str) -> bool:
        return _is_prior_verified_shielded(node_outcomes.get(nid), sym, rep_text)

    def _is_non_exc(nid: str) -> bool:
        node = nodes_by_id.get(nid)
        if node is None:
            sym = _node_sym(nid)
            return not is_exception_class_symbol("", sym) if sym else True
        kind = str(_node_field(node, "kind", "") or "").strip().lower()
        name = _node_sym(nid)
        code = str(_node_field(node, "code", "") or "")
        return kind != "exception" and not is_exception_class_symbol(code, name)

    # Step 1: First untried, non-shielded, non-exception, non-clean-composer implicated node.
    for nid in ordered_ids:
        sym = _node_sym(nid)
        if nid in seen_set or nid in clean_set or not _is_non_exc(nid):
            continue
        if _is_verified_shielded(nid, sym):
            continue
        if sym in implicated_set or nid in implicated_set:
            return nid

    # Step 2: First untried, non-shielded, non-exception, non-clean-composer failing/untested node.
    for nid in ordered_ids:
        sym = _node_sym(nid)
        if nid in seen_set or nid in clean_set or not _is_non_exc(nid):
            continue
        if _is_verified_shielded(nid, sym):
            continue
        out = node_outcomes.get(nid)
        if out is None or _outcome_field(out, "passed", None) is False:
            return nid

    # Step 3: First non-shielded, non-exception implicated node (even if previously tried).
    for prefer_non_clean in (True, False):
        for nid in ordered_ids:
            if prefer_non_clean and nid in clean_set:
                continue
            if not _is_non_exc(nid):
                continue
            sym = _node_sym(nid)
            if _is_verified_shielded(nid, sym):
                continue
            if sym in implicated_set or nid in implicated_set:
                return nid

    # Step 4: First non-shielded, non-exception failing node in reverse order.
    for nid in reversed(list(ordered_ids)):
        if not _is_non_exc(nid):
            continue
        sym = _node_sym(nid)
        if _is_verified_shielded(nid, sym):
            continue
        out = node_outcomes.get(nid)
        if out is not None and _outcome_field(out, "passed", None) is False:
            return nid

    # Step 5: All candidates are verified-shielded or exception classes.
    return None


def localize_failing_symbols(
    code: str,
    raw_report: str,
    candidate_symbols: Sequence[str],
    worked_examples_map: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    *,
    node_outcomes: Optional[Dict[str, Any]] = None,
    ordered_ids: Sequence[str] = (),
    nodes_by_id: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Localize buggy non-exception symbols across 5 upstream-first tiers respecting shields."""
    defined_fns: List[str] = []
    ast_exc_classes: Set[str] = set()
    try:
        tree = ast.parse(code or "")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("placeholder_"):
                    defined_fns.append(node.name)
            elif isinstance(node, ast.ClassDef):
                if is_exception_class_symbol(code, node.name):
                    ast_exc_classes.add(node.name)
    except SyntaxError:
        pass

    node_map = nodes_by_id or {}
    extra_from_nodes: List[str] = []
    for nid in ordered_ids or node_map.keys():
        n_obj = node_map.get(nid)
        if n_obj is not None:
            meta = _node_field(n_obj, "metadata", None)
            nm = str(
                (meta.get("oop_method_name") if isinstance(meta, dict) else "")
                or _node_field(n_obj, "name", "")
                or ""
            ).strip()
            kind = str(_node_field(n_obj, "kind", "") or "").strip().lower()
            if kind == "exception" and nm:
                ast_exc_classes.add(nm)
            elif nm and not nm.startswith("placeholder_"):
                extra_from_nodes.append(nm)

    combined_candidates = list(candidate_symbols or ()) + defined_fns + extra_from_nodes
    non_exc_candidates, exc_classes = exclude_exception_class_symbols(code, combined_candidates)
    exc_classes |= ast_exc_classes
    non_exc_candidates = [s for s in non_exc_candidates if s not in exc_classes]
    non_exc_set = set(non_exc_candidates)
    report = str(raw_report or "")

    # Pre-compute verified-node shield status per symbol when node_outcomes is supplied.
    outcomes = node_outcomes or {}
    shielded_symbols: Set[str] = set()
    if outcomes:
        sym_to_nids: Dict[str, List[str]] = {}
        for nid, n_obj in node_map.items():
            meta = _node_field(n_obj, "metadata", None)
            nm = str(
                (meta.get("oop_method_name") if isinstance(meta, dict) else "")
                or _node_field(n_obj, "name", "")
                or ""
            ).strip()
            if nm:
                sym_to_nids.setdefault(nm, []).append(str(nid))
        for nid, out_obj in outcomes.items():
            nm = str(_outcome_field(out_obj, "symbol_name", "") or "").strip()
            if nm:
                sym_to_nids.setdefault(nm, []).append(str(nid))

        for sym in non_exc_candidates:
            candidate_keys = [sym, f"node::{sym}", *sym_to_nids.get(sym, ())]
            for key in candidate_keys:
                prior = outcomes.get(key)
                if prior is not None and _is_prior_verified_shielded(prior, sym, report):
                    shielded_symbols.add(sym)
                    break

    prioritized: List[str] = []

    def _push(name: str) -> None:
        if (
            name
            and name not in exc_classes
            and name not in shielded_symbols
            and name not in prioritized
        ):
            prioritized.append(name)

    # Tier 1: Upstream-first failing test prefix token overlap (`FAIL t<NN>_<slug>:`).
    fail_lines = [ln for ln in report.splitlines() if re.match(r"^\s*FAIL\s+t\d+_", ln)]
    for ln in fail_lines:
        m_tn = re.match(r"^\s*FAIL\s+t\d+_([A-Za-z0-9_]+)\s*:", ln)
        if not m_tn:
            continue
        t_slug = m_tn.group(1).lower()
        t_tokens = {tok for tok in t_slug.split("_") if len(tok) >= 4}
        if not t_tokens:
            continue
        for sym in non_exc_candidates:
            s_tokens = {tok for tok in sym.lower().split("_") if len(tok) >= 4}
            if t_tokens & s_tokens:
                _push(sym)

    # Tier 2: Exact runtime traceback frames (`-> in <fn> line N` and `File "...", line N, in <fn>`).
    tb_frames: List[str] = []
    for m in re.finditer(r"->\s*in\s+([A-Za-z_][A-Za-z0-9_]*)\s+line\s+\d+", report):
        tb_frames.append(m.group(1))
    for m in re.finditer(r'File\s+"[^"]+",\s*line\s+\d+,\s*in\s+([A-Za-z_][A-Za-z0-9_]*)', report):
        tb_frames.append(m.group(1))
    for fn in tb_frames:
        if fn in non_exc_set and not re.match(r"^t\d+_", fn):
            _push(fn)

    # Tier 3: Non-exception candidates explicitly mentioned by word boundary in report.
    for sym in non_exc_candidates:
        if re.search(rf"\b{re.escape(sym)}\b", report):
            _push(sym)

    # Tier 4: Non-exception candidates with extracted worked examples.
    for sym in non_exc_candidates:
        if worked_examples_map and worked_examples_map.get(sym):
            _push(sym)

    # Tier 5: Fallback for remaining non-exception, non-shielded candidates.
    for sym in non_exc_candidates:
        _push(sym)

    return prioritized


# ---------------------------------------------------------------------------
# Minimal In-Memory Fallback Circuit & Registry (when external RCG modules absent)
# ---------------------------------------------------------------------------


@dataclass
class _FallbackHeader:
    node_id: str
    designation: str = "node"
    certainty: float = 0.5
    mismatch_tension: float = 0.0
    status: str = "pending"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_sacred_rung0(self) -> bool:
        return bool(self.metadata.get("verified_rung0")) or self.certainty >= 0.95


@dataclass
class _FallbackEdge:
    src_id: str
    dst_id: str
    edge_type: str
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class _FallbackCircuit:
    def __init__(self, *, alpha: float = 0.35, num_rungs: int = 4) -> None:
        self.alpha = float(alpha)
        self.num_rungs = int(num_rungs)
        self.headers: Dict[str, _FallbackHeader] = {}
        self.edges: List[_FallbackEdge] = []
        self._in_memory_deep: Dict[str, List[Dict[str, Any]]] = {}
        self.received_context: Dict[str, Dict[str, Any]] = {}

    def register_node(
        self,
        node_id: str,
        designation: str = "node",
        text_for_sig: str = "",
        key_sig64: Optional[Sequence[float]] = None,
        certainty: float = 0.5,
        mismatch_tension: float = 0.0,
        archetype_ptr: str = "shared_code_archetype",
        status: str = "pending",
        metadata: Optional[Dict[str, Any]] = None,
        deep_payload: Optional[Dict[str, Any]] = None,
    ) -> _FallbackHeader:
        del text_for_sig, key_sig64, archetype_ptr
        hdr = _FallbackHeader(
            node_id=node_id,
            designation=designation,
            certainty=max(0.0, min(1.0, float(certainty))),
            mismatch_tension=max(0.0, min(1.0, float(mismatch_tension))),
            status=status,
            metadata=dict(metadata or {}),
        )
        self.headers[node_id] = hdr
        if deep_payload is not None:
            self._in_memory_deep.setdefault(node_id, []).append(dict(deep_payload))
        return hdr

    def add_edge(
        self,
        src_id: str,
        dst_id: str,
        edge_type: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> _FallbackEdge:
        if src_id not in self.headers or dst_id not in self.headers:
            raise KeyError(f"Both endpoints must be registered before adding edge: {src_id} -> {dst_id}")
        rec = _FallbackEdge(
            src_id=src_id,
            dst_id=dst_id,
            edge_type=edge_type,
            weight=float(weight),
            metadata=dict(metadata or {}),
        )
        self.edges.append(rec)
        return rec

    def apply_maxsat_revision(self, revision_result: Any) -> Dict[str, Any]:
        retracted_nodes: List[str] = []
        for nid in getattr(revision_result, "retracted_node_ids", None) or ():
            hdr = self.headers.get(nid)
            if hdr is None or hdr.is_sacred_rung0:
                continue
            hdr.status = "falsified"
            hdr.mismatch_tension = min(1.0, round(hdr.mismatch_tension + 0.50, 6))
            retracted_nodes.append(nid)
        return {"retracted_nodes": retracted_nodes, "differentiated_nodes": []}


# ---------------------------------------------------------------------------
# VerdictAndBlameRouter (`[0_5_3_2_4]`, `[0_5_3_2_4_0]`, `[0_5_3_2_4_1]`)
# ---------------------------------------------------------------------------


class VerdictAndBlameRouter:
    """Zero-LLM Active RCG verdict committer and typed connector blame router."""

    def __init__(
        self,
        bridge: Any = None,
        circuit: Optional[Any] = None,
        connector_registry: Optional[Any] = None,
        *,
        alpha: float = 0.35,
        num_rungs: int = 4,
    ) -> None:
        self.bridge = bridge
        self.m4_llm_calls: int = 0
        self.alpha: float = (
            float(getattr(bridge, "alpha"))
            if bridge is not None and hasattr(bridge, "alpha")
            else float(alpha)
        )
        self.num_rungs: int = (
            int(getattr(bridge, "num_rungs"))
            if bridge is not None and hasattr(bridge, "num_rungs")
            else int(num_rungs)
        )

        resolved_circuit = circuit if circuit is not None else getattr(bridge, "circuit", None)
        if resolved_circuit is not None and hasattr(resolved_circuit, "register_node") and hasattr(resolved_circuit, "headers"):
            self.circuit = resolved_circuit
        elif ActiveRCGCircuit is not None:
            self.circuit = ActiveRCGCircuit(alpha=self.alpha, num_rungs=self.num_rungs)
        else:
            self.circuit = _FallbackCircuit(alpha=self.alpha, num_rungs=self.num_rungs)

        resolved_reg = (
            connector_registry
            if connector_registry is not None
            else getattr(bridge, "connector_registry", None)
        )
        self._dict_connector_store: Optional[Dict[str, List[Dict[str, Any]]]] = (
            resolved_reg if isinstance(resolved_reg, dict) else None
        )
        if resolved_reg is not None and hasattr(resolved_reg, "bind"):
            self.connector_registry = resolved_reg
        elif RCGConnectorRegistry is not None:
            self.connector_registry = RCGConnectorRegistry.with_default_archetypes()
        else:
            self.connector_registry = resolved_reg

        self._ensure_lab_connector_archetypes()

    def _ensure_lab_connector_archetypes(self) -> None:
        reg = self.connector_registry
        if reg is None or not hasattr(reg, "register_connector") or RCGConnector is None:
            return
        existing = getattr(reg, "connectors", {})
        for slug, edge_type, semantic_rule, contract, source_kind, profile, gain in _LAB_CONNECTOR_SPECS:
            cid = f"@rcg/connector/{slug}"
            if cid not in existing:
                hook = (
                    ConnectorOperatorHook(mode="scalar_gain", default_gain=gain)
                    if ConnectorOperatorHook is not None
                    else None
                )
                kwargs: Dict[str, Any] = {
                    "connector_id": cid,
                    "archetype_slug": slug,
                    "circuit_edge_type": edge_type,
                    "semantic_rule": semantic_rule,
                    "transformation_contract": contract,
                    "default_source_kind": source_kind,
                    "base_certainty_profile": dict(profile),
                }
                if hook is not None:
                    kwargs["operator_slot"] = hook
                reg.register_connector(RCGConnector(**kwargs))

    def _lookup_prior_certainty(
        self,
        node_id: str,
        symbol_name: str,
        *,
        default: float,
    ) -> float:
        headers = getattr(self.circuit, "headers", None)
        if isinstance(headers, dict):
            for key in (node_id, f"node::{symbol_name}", _sanitize_rcg_segment(node_id)):
                hdr = headers.get(key)
                if hdr is not None and hasattr(hdr, "certainty"):
                    return float(hdr.certainty)
        bridge_nodes = getattr(self.bridge, "nodes", None)
        if isinstance(bridge_nodes, dict):
            for key in (node_id, f"node::{symbol_name}"):
                rec = bridge_nodes.get(key)
                if isinstance(rec, dict) and "certainty_u" in rec:
                    return float(rec["certainty_u"])
        return float(default)

    def _persist_rcg_node(
        self,
        uri: str,
        *,
        designation: str,
        certainty: float,
        mismatch_tension: float = 0.0,
        status: str = "pending",
        text_for_sig: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        deep_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        meta_dict = dict(metadata or {})
        self.circuit.register_node(
            uri,
            designation=designation,
            text_for_sig=text_for_sig or uri,
            certainty=max(0.0, min(1.0, float(certainty))),
            mismatch_tension=max(0.0, min(1.0, float(mismatch_tension))),
            status=status,
            metadata=meta_dict,
            deep_payload=deep_payload,
        )
        if self.bridge is not None:
            reg_fn = getattr(self.bridge, "register_node", None)
            if callable(reg_fn):
                record = {
                    "node_id": uri,
                    "designation": designation,
                    "certainty_u": float(certainty),
                    "status": status,
                    **meta_dict,
                }
                try:
                    reg_fn(uri, record)
                except TypeError:
                    pass
            vault = getattr(self.bridge, "vault", None)
            if vault is not None and hasattr(vault, "register_node"):
                try:
                    vault.register_node(
                        uri,
                        designation=designation,
                        anchor_summary=str(text_for_sig or uri)[:160],
                        certainty_u=float(certainty),
                    )
                except Exception:
                    pass

    def _ensure_endpoint_registered(
        self,
        node_id: str,
        *,
        designation: str = "node",
        certainty: float = 0.5,
        status: str = "pending",
    ) -> None:
        headers = getattr(self.circuit, "headers", None)
        if isinstance(headers, dict) and node_id not in headers:
            self.circuit.register_node(
                node_id,
                designation=designation,
                text_for_sig=node_id,
                certainty=certainty,
                status=status,
            )

    def _add_circuit_edge(
        self,
        src_id: str,
        dst_id: str,
        edge_type: str,
        *,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        eff_type = edge_type if edge_type in _RCG_EDGE_ALLOWED else "calls"
        if hasattr(self.circuit, "add_edge"):
            self.circuit.add_edge(
                src_id,
                dst_id,
                eff_type,
                weight=float(weight),
                metadata=dict(metadata or {}),
            )

    def _bind_connector(
        self,
        archetype_slug: str,
        src_id: str,
        dst_id: str,
        *,
        circuit_edge_type: str,
        weight: float = 1.0,
        instance_payload_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        meta_full = {
            "connector_id": f"@rcg/connector/{archetype_slug}",
            "archetype_slug": archetype_slug,
            "relation": archetype_slug,
            **dict(metadata or {}),
        }
        reg = self.connector_registry
        if reg is not None and hasattr(reg, "bind"):
            reg.bind(
                archetype_slug,
                src_id,
                dst_id,
                pyramid_weight=float(weight),
                instance_payload_ref=instance_payload_ref,
            )
        if self._dict_connector_store is not None:
            self._dict_connector_store.setdefault(dst_id, []).append(
                {
                    "relation": archetype_slug,
                    "connector_id": f"@rcg/connector/{archetype_slug}",
                    "source": src_id,
                    "target": dst_id,
                    "weight": float(weight),
                    **dict(metadata or {}),
                }
            )
        self._add_circuit_edge(
            src_id,
            dst_id,
            circuit_edge_type,
            weight=weight,
            metadata=meta_full,
        )

    def _has_committed_ref(self, uri: str) -> bool:
        headers = getattr(self.circuit, "headers", None)
        if isinstance(headers, dict) and uri in headers:
            return True
        if self.bridge is not None and hasattr(self.bridge, "has_rcg_ref"):
            try:
                return bool(self.bridge.has_rcg_ref(uri))
            except Exception:
                return False
        return False

    def _can_verify_bridge_refs(self) -> bool:
        return self.bridge is not None and (
            callable(getattr(self.bridge, "has_rcg_ref", None))
            or callable(getattr(self.bridge, "dereference_rcg_refs", None))
        )

    @staticmethod
    def _format_witness_tuples(witnesses: Sequence[Any]) -> List[str]:
        formatted: List[str] = []
        for w in witnesses or ():
            if isinstance(w, dict):
                ins = w.get("inputs", w.get("args", ""))
                exc = w.get("exception") or w.get("observed_exc") or w.get("expected_exc")
                out = exc if exc else w.get("output", w.get("observed", w.get("expected", "")))
                formatted.append(f"({ins!r} -> {out!r})")
            else:
                ins = (
                    w.bound_inputs()
                    if hasattr(w, "bound_inputs") and callable(w.bound_inputs)
                    else getattr(w, "inputs", getattr(w, "args", ""))
                )
                exc = getattr(w, "observed_exc", None) or getattr(w, "expected_exc", None)
                out = exc if exc else getattr(w, "observed", getattr(w, "expected", ""))
                formatted.append(f"({ins!r} -> {out!r})")
        return formatted

    def _run_belief_revision(
        self,
        *,
        node_id: str,
        symbol_name: str,
        passed: bool,
        tier: Dict[str, Any],
        round_idx: int,
        report: str,
        is_exception_class: bool,
    ) -> Dict[str, Any]:
        """Execute StratifiedMaxSAT (when Z3 present) or deterministic host_continuum_fallback."""
        certainty_u = float(tier["certainty_u"])
        if is_exception_class:
            return {
                "revision_result": {
                    "hard_consistent": True,
                    "surviving_belief_ids": [f"{node_id}::exception_structural_r{round_idx}"],
                    "retracted_belief_ids": [],
                    "retracted_node_ids": [],
                    "stiffness_weights": {},
                    "excluded_exception_symbols": [symbol_name],
                },
                "circuit_revision": {"mode": "exception_excluded"},
            }

        if passed:
            bid = f"{node_id}::rung0_pass_r{round_idx}" if not tier["structural_only"] else f"{node_id}::structural_r{round_idx}"
            w = continuous_stiffness_weight(certainty_u, alpha=self.alpha, num_rungs=self.num_rungs)
            return {
                "revision_result": {
                    "hard_consistent": True,
                    "surviving_belief_ids": [bid],
                    "retracted_belief_ids": [],
                    "retracted_node_ids": [],
                    "stiffness_weights": {bid: w},
                },
                "circuit_revision": {"mode": "verified_pass"},
            }

        # Empirical refutation (`passed=False`): Rung 0 observation stays sacred; prior assumption peels.
        obs_bid = f"{node_id}::rung0_refutation_r{round_idx}"
        prior_bid = f"{node_id}::contract"
        obs_cert = 1.0
        prior_cert = min(0.60, certainty_u)

        try:
            import z3  # type: ignore[import-not-found]
        except ImportError:
            z3 = None

        if z3 is not None and (
            _rcg_revise_stratified_beliefs is not None
            or solve_with_stratified_assumptions is not None
        ):
            sym_ok = z3.Bool(f"ok_{_sanitize_rcg_segment(symbol_name)}")
            atoms = [
                BeliefAtom(
                    belief_id=obs_bid,
                    formula=z3.Not(sym_ok),
                    certainty=obs_cert,
                    sacred=True,
                    description=str(report or "")[:160],
                    node_id=None,
                ),
                BeliefAtom(
                    belief_id=prior_bid,
                    formula=sym_ok,
                    certainty=prior_cert,
                    sacred=False,
                    description=f"{symbol_name} prior contract hypothesis",
                    node_id=node_id,
                ),
            ]
            if _rcg_revise_stratified_beliefs is not None:
                rev_res, c_rev = _rcg_revise_stratified_beliefs(
                    atoms,
                    circuit=self.circuit,
                    alpha=self.alpha,
                    num_rungs=self.num_rungs,
                )
                return {
                    "revision_result": rev_res.to_dict() if hasattr(rev_res, "to_dict") else dict(rev_res),
                    "circuit_revision": c_rev,
                }
            rev_res = solve_with_stratified_assumptions(
                atoms,
                alpha=self.alpha,
                num_rungs=self.num_rungs,
            )
            c_rev = (
                self.circuit.apply_maxsat_revision(rev_res)
                if hasattr(self.circuit, "apply_maxsat_revision")
                else {"retracted_nodes": list(getattr(rev_res, "retracted_node_ids", []))}
            )
            return {
                "revision_result": rev_res.to_dict() if hasattr(rev_res, "to_dict") else dict(rev_res),
                "circuit_revision": c_rev,
            }

        # Deterministic host continuum fallback when Z3 is absent.
        w_obs = continuous_stiffness_weight(obs_cert, alpha=self.alpha, num_rungs=self.num_rungs)
        w_prior = continuous_stiffness_weight(prior_cert, alpha=self.alpha, num_rungs=self.num_rungs)
        stiffness = {obs_bid: w_obs, prior_bid: w_prior}
        # Sacred Rung 0 observation dominates continuous stiffness weight and never retracts.
        surviving = [obs_bid]
        retracted = [prior_bid]
        retracted_nodes = [node_id]

        class _FallbackRev:
            retracted_node_ids = retracted_nodes

        c_rev = (
            self.circuit.apply_maxsat_revision(_FallbackRev())
            if hasattr(self.circuit, "apply_maxsat_revision")
            else {"retracted_nodes": []}
        )
        c_rev["mode"] = "host_continuum_fallback"
        return {
            "revision_result": {
                "hard_consistent": True,
                "surviving_belief_ids": surviving,
                "retracted_belief_ids": retracted,
                "retracted_node_ids": retracted_nodes,
                "stiffness_weights": stiffness,
            },
            "circuit_revision": c_rev,
        }

    def stamp_rung0_observation(
        self,
        *,
        node_id: str,
        symbol_name: str,
        passed: bool,
        round_idx: int,
        report: str,
        behavioral_cases_executed: int = 0,
        solver_proven: bool = False,
        is_exception_class: bool = False,
        verified_shield_active: bool = False,
        stage_reached: str = "",
        witnesses: Sequence[Dict[str, Any]] = (),
        callable_profiles: Sequence[Dict[str, Any]] = (),
        negative_constraints: Sequence[Dict[str, Any]] = (),
        winning_solver: str = "",
        pool_passed: int = 0,
        pool_total: int = 0,
    ) -> Dict[str, Any]:
        """Stamp sacred Rung 0 observation + ProposeGlobalUpdate into RCG before dispatch."""
        safe_nid = _sanitize_rcg_segment(node_id)
        r_idx = max(0, int(round_idx))
        obs_ref = normalize_rcg_uri(f"@rcg/lab/observation/{safe_nid}/r{r_idx}", field_name="observation_ref")
        prop_ref = normalize_rcg_uri(f"@rcg/lab/proposal/{safe_nid}/r{r_idx}", field_name="proposal_ref")

        u_raw = self._lookup_prior_certainty(
            node_id,
            symbol_name,
            default=0.92 if passed else 0.35,
        )
        u_cont = float(compute_stepping_sine_continuum(u_raw, alpha=self.alpha, num_rungs=self.num_rungs))
        tier = classify_structural_vs_behavioral_tier(
            passed=bool(passed),
            behavioral_cases_executed=behavioral_cases_executed,
            u_cont=u_cont,
            solver_proven=bool(solver_proven),
            is_exception_class=bool(is_exception_class),
            verified_shield_active=bool(verified_shield_active),
            stage_reached=stage_reached,
        )

        is_empirical_rung0 = tier["certainty_tier"] in ("behavioral_proven", "behavioral_failed")
        witness_tuples = self._format_witness_tuples(witnesses)
        obs_status = "solved" if (passed and not tier["structural_only"]) else ("partial" if passed else "falsified")
        obs_certainty = 1.0 if is_empirical_rung0 else float(tier["certainty_u"])

        obs_meta = {
            "kind": "lab_observation",
            "node_id": str(node_id),
            "symbol_name": str(symbol_name),
            "round_idx": r_idx,
            "passed": bool(passed),
            "rung": 0 if is_empirical_rung0 else 1,
            "verified_rung0": bool(is_empirical_rung0),
            "direct_weight": float(tier["direct_weight"]),
            "advisory_source": False,
            "certainty_tier": tier["certainty_tier"],
            "certainty_u": float(tier["certainty_u"]),
            "structural_only": bool(tier["structural_only"]),
            "behavioral_verification_pending_at_super_node": bool(
                tier["behavioral_verification_pending_at_super_node"]
            ),
            "witness_tuples": witness_tuples,
            "report_excerpt": str(report or "")[:800],
            "m4_llm_calls": 0,
        }
        self._persist_rcg_node(
            obs_ref,
            designation="co_node",
            certainty=obs_certainty,
            mismatch_tension=0.0 if passed else 0.75,
            status=obs_status,
            text_for_sig=f"{symbol_name} {tier['certainty_tier']} {' '.join(witness_tuples[:3])}",
            metadata=obs_meta,
            deep_payload={
                "canonical_text": str(report or "")[:4000],
                "entry_kind": "lab_observation",
                "witness_tuples": witness_tuples,
            },
        )

        # Update WarmHeader certainty on the target node when present (never promote structural_only).
        headers = getattr(self.circuit, "headers", None)
        if isinstance(headers, dict):
            for key in (node_id, f"node::{symbol_name}"):
                hdr = headers.get(key)
                if hdr is not None:
                    hdr.certainty = float(tier["certainty_u"])
                    hdr.metadata["certainty_tier"] = tier["certainty_tier"]
                    hdr.metadata["structural_only"] = bool(tier["structural_only"])
                    hdr.metadata["behavioral_verification_pending_at_super_node"] = bool(
                        tier["behavioral_verification_pending_at_super_node"]
                    )
                    if is_empirical_rung0 and passed:
                        hdr.metadata["verified_rung0"] = True
                        hdr.status = "solved"
                    elif tier["structural_only"] and passed:
                        hdr.metadata["verified_rung0"] = False
                        hdr.status = "partial"
                    self._add_circuit_edge(
                        obs_ref,
                        key,
                        "verifies" if passed else "falsifies",
                        weight=float(tier["direct_weight"]),
                        metadata={
                            "relation": "observation_of",
                            "rung": 0 if is_empirical_rung0 else 1,
                            "direct_weight": float(tier["direct_weight"]),
                        },
                    )
                    break

        belief_rev = self._run_belief_revision(
            node_id=str(node_id),
            symbol_name=str(symbol_name),
            passed=bool(passed),
            tier=tier,
            round_idx=r_idx,
            report=str(report or ""),
            is_exception_class=bool(is_exception_class),
        )

        verdict_note = (
            f"Verified ({tier['certainty_tier']}, u={tier['certainty_u']:.2f}) at round {r_idx}."
            if passed
            else f"Refuted ({tier['certainty_tier']}, u={tier['certainty_u']:.2f}) at round {r_idx}."
        )
        proposal = ProposeGlobalUpdate(
            source_module="laboratory",
            target_aor="rcg_global",
            node_id=str(node_id),
            symbol_name=str(symbol_name),
            verified=bool(passed),
            certainty_u=float(tier["certainty_u"]),
            structural_only=bool(tier["structural_only"]),
            certainty_tier=str(tier["certainty_tier"]),
            direct_weight=float(tier["direct_weight"]),
            callable_profiles=[dict(cp) for cp in callable_profiles],
            negative_constraints=[dict(nc) for nc in negative_constraints],
            failure_witnesses=witness_tuples if not passed else [],
            verdict_note=verdict_note[:240],
            solver_proven=bool(solver_proven),
            winning_solver=str(winning_solver or ""),
            pool_passed=int(pool_passed),
            pool_total=int(pool_total),
            m4_llm_calls=0,
        ).to_dict()

        self._persist_rcg_node(
            prop_ref,
            designation="co_node",
            certainty=float(tier["certainty_u"]),
            mismatch_tension=0.0 if passed else 0.50,
            status=obs_status,
            text_for_sig=f"proposal {symbol_name} {tier['certainty_tier']}",
            metadata={
                "kind": "propose_global_update",
                "node_id": str(node_id),
                "symbol_name": str(symbol_name),
                "verified": bool(passed),
                "certainty_u": float(tier["certainty_u"]),
                "structural_only": bool(tier["structural_only"]),
                "proposal": proposal,
                "m4_llm_calls": 0,
            },
            deep_payload={"canonical_text": verdict_note, "entry_kind": "propose_global_update", "proposal": proposal},
        )
        if isinstance(headers, dict):
            for key in (node_id, f"node::{symbol_name}"):
                if key in headers:
                    self._add_circuit_edge(
                        prop_ref,
                        key,
                        "co_node_of",
                        weight=float(tier["direct_weight"]),
                        metadata={"relation": "proposal_for"},
                    )
                    break

        if not (self._has_committed_ref(obs_ref) and self._has_committed_ref(prop_ref)):
            raise RuntimeError(
                f"Failed to commit Rung 0 observation/proposal to ActiveRCGCircuit: {obs_ref}, {prop_ref}"
            )

        return {
            "observation_ref": obs_ref,
            "proposal_ref": prop_ref,
            "tier": tier,
            "belief_revision": belief_rev,
            "propose_global_update": proposal,
            "m4_llm_calls": 0,
        }

    def route_implicated_subnode_blame(
        self,
        *,
        super_node_id: str,
        super_symbol_name: str,
        code: str,
        failure_report: str,
        repair_report: str = "",
        sub_nodes: Sequence[Any] = (),
        localized_symbols: Optional[Sequence[str]] = None,
        node_outcomes: Optional[Dict[str, Any]] = None,
        is_non_crashing_value_mismatch: bool = False,
        test_source: str = "",
        conflict_reports: Sequence[Dict[str, Any]] = (),
        round_idx: int = 0,
    ) -> Dict[str, Any]:
        """Attribute failing super_node traces to culprit non-exception, non-shielded sub_nodes."""
        safe_super = _sanitize_rcg_segment(super_node_id)
        r_idx = max(0, int(round_idx))
        diag_text = f"{failure_report or ''}\n{repair_report or ''}"

        # Map registered sub_nodes by symbol name and node_id.
        sub_entries: List[Tuple[str, str, Any]] = []
        sub_by_sym: Dict[str, Tuple[str, Any]] = {}
        sub_by_id: Dict[str, Tuple[str, str, Any]] = {}
        nodes_by_id: Dict[str, Any] = {}
        ordered_ids: List[str] = []

        for sub in sub_nodes or ():
            sub_id = str(_node_field(sub, "node_id", "") or "").strip()
            meta = _node_field(sub, "metadata", None)
            raw_name = str(
                (meta.get("oop_method_name") if isinstance(meta, dict) else "")
                or _node_field(sub, "name", "")
                or ""
            ).strip()
            if not sub_id and raw_name:
                sub_id = f"node::{raw_name}"
            if not raw_name and sub_id:
                raw_name = sub_id.rsplit("::", 1)[-1].rsplit("/", 1)[-1]
            if not sub_id or not raw_name:
                continue
            sub_entries.append((sub_id, raw_name, sub))
            sub_by_sym.setdefault(raw_name, (sub_id, sub))
            sub_by_id[sub_id] = (sub_id, raw_name, sub)
            nodes_by_id[sub_id] = sub
            ordered_ids.append(sub_id)

        # Extract calls made directly inside super_symbol_name AST if parseable.
        super_called_names: Set[str] = set()
        try:
            tree = ast.parse(code or "")
            for stmt in ast.walk(tree):
                if (
                    isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and stmt.name == super_symbol_name
                ):
                    for call_node in ast.walk(stmt):
                        if isinstance(call_node, ast.Call):
                            if isinstance(call_node.func, ast.Name):
                                super_called_names.add(call_node.func.id)
                            elif isinstance(call_node.func, ast.Attribute):
                                super_called_names.add(call_node.func.attr)
        except SyntaxError:
            pass

        candidate_sub_syms = [sym for _, sym, _ in sub_entries]
        if localized_symbols is not None:
            raw_ranked = [str(s).strip() for s in localized_symbols if str(s).strip()]
            explicit_mode = True
        else:
            raw_ranked = localize_failing_symbols(
                code,
                diag_text,
                candidate_sub_syms,
                node_outcomes=node_outcomes,
                ordered_ids=ordered_ids,
                nodes_by_id=nodes_by_id,
            )
            explicit_mode = False

        behavioral_ranked, exc_syms = exclude_exception_class_symbols(code, raw_ranked)
        outcomes = node_outcomes or {}
        fail_txt = str(failure_report or "")

        culprit_pairs: List[Tuple[str, str]] = []
        seen_sub_ids: Set[str] = set()

        for cand in behavioral_ranked:
            if cand in exc_syms or is_exception_class_symbol(code, cand):
                continue
            resolved: Optional[Tuple[str, str]] = None
            if cand in sub_by_sym:
                resolved = (sub_by_sym[cand][0], cand)
            elif cand in sub_by_id:
                resolved = (cand, sub_by_id[cand][1])
            if resolved is None:
                continue
            sub_id, sub_sym = resolved
            if sub_id == super_node_id or sub_sym == super_symbol_name or sub_id in seen_sub_ids:
                continue
            if sub_sym in exc_syms or is_exception_class_symbol(code, sub_sym):
                continue

            # Respect verified-node shield on both sub_id and symbol_name keys.
            shielded = False
            for o_key in (sub_id, sub_sym, f"node::{sub_sym}"):
                prior = outcomes.get(o_key)
                if prior is not None and _is_prior_verified_shielded(prior, sub_sym, fail_txt):
                    shielded = True
                    break
            if shielded:
                continue

            if not explicit_mode:
                esc = re.escape(sub_sym)
                diag_hit = bool(
                    re.search(rf"\bself\.{esc}\b|\bin\s+{esc}\b|\b{esc}\(|\b{esc}\b", diag_text)
                )
                if not (diag_hit or sub_sym in super_called_names):
                    continue

            seen_sub_ids.add(sub_id)
            culprit_pairs.append((sub_id, sub_sym))

        # Persist blame nodes & typed connectors before building outbound envelope.
        self._ensure_endpoint_registered(super_node_id, designation="super_node", status="falsified")
        blame_refs: List[str] = []
        implicated_ids: List[str] = []
        bounded_trace = "\n".join(str(failure_report or "").splitlines()[:25])[:1200]

        for sub_id, sub_sym in culprit_pairs:
            safe_sub = _sanitize_rcg_segment(sub_id)
            blame_ref = normalize_rcg_uri(
                f"@rcg/lab/blame/{safe_super}/{safe_sub}",
                field_name="blame_ref",
            )
            self._ensure_endpoint_registered(sub_id, designation="sub_node", status="partial")
            self._persist_rcg_node(
                blame_ref,
                designation="co_node",
                certainty=1.0,
                mismatch_tension=0.80,
                status="falsified",
                text_for_sig=f"blame {super_symbol_name} -> {sub_sym}",
                metadata={
                    "kind": "lab_blame",
                    "super_node_id": str(super_node_id),
                    "super_symbol_name": str(super_symbol_name),
                    "sub_node_id": sub_id,
                    "sub_symbol_name": sub_sym,
                    "verified_rung0": True,
                    "direct_weight": 1.00,
                    "counterexample_trace": bounded_trace,
                    "m4_llm_calls": 0,
                },
                deep_payload={
                    "canonical_text": f"super={super_symbol_name} sub={sub_sym}\n{bounded_trace}",
                    "entry_kind": "lab_blame",
                },
            )
            self._bind_connector(
                "blames_sub_node",
                blame_ref,
                sub_id,
                circuit_edge_type="falsifies",
                weight=1.0,
                instance_payload_ref=blame_ref,
                metadata={
                    "super_node_id": str(super_node_id),
                    "sub_node_id": sub_id,
                    "sub_symbol": sub_sym,
                },
            )
            self._bind_connector(
                "depends_on",
                super_node_id,
                sub_id,
                circuit_edge_type="calls",
                weight=1.0,
                instance_payload_ref=blame_ref,
                metadata={
                    "super_node_id": str(super_node_id),
                    "sub_node_id": sub_id,
                    "sub_symbol": sub_sym,
                },
            )
            blame_refs.append(blame_ref)
            implicated_ids.append(sub_id)

        # Persist CONFLICT_FLAGGED_M3B_VS_M3C nodes & conflicts_with edges (never drop failing tests).
        conflict_refs: List[str] = []
        if is_non_crashing_value_mismatch and str(test_source or "").strip() == "m3c":
            eff_conflicts: List[Dict[str, Any]] = [
                dict(c) for c in (conflict_reports or ()) if isinstance(c, dict)
            ]
            if not eff_conflicts:
                eff_conflicts = [
                    {
                        "node_id": str(super_node_id),
                        "node_name": str(super_symbol_name),
                        "status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                        "m4_raw_trace": str(failure_report or "")[:800],
                    }
                ]

            if _rcg_record_m3b_vs_m3c_conflict is not None:
                try:
                    _rcg_record_m3b_vs_m3c_conflict(
                        {"node_id": super_node_id, "name": super_symbol_name},
                        (),
                        circuit=self.circuit,
                        connector_registry=self.connector_registry,
                        raw_trace=str(failure_report or "")[:800],
                        test_source="m3c",
                    )
                except Exception:
                    pass

            m3c_test_ref = normalize_rcg_uri(
                f"@rcg/test/{safe_super}/m3c",
                field_name="m3c_test_ref",
            )
            self._persist_rcg_node(
                m3c_test_ref,
                designation="co_node",
                certainty=0.75,
                mismatch_tension=0.75,
                status="partial",
                text_for_sig=f"m3c_test {super_symbol_name}",
                metadata={"kind": "m3c_test", "node_id": str(super_node_id)},
            )

            for idx, c_rep in enumerate(eff_conflicts):
                c_payload = dict(c_rep)
                c_payload.setdefault("status", "CONFLICT_FLAGGED_M3B_VS_M3C")
                conflict_ref = normalize_rcg_uri(
                    f"@rcg/lab/conflict/{safe_super}/{idx}",
                    field_name="conflict_ref",
                )
                self._persist_rcg_node(
                    conflict_ref,
                    designation="co_node",
                    certainty=0.75,
                    mismatch_tension=0.75,
                    status="falsified",
                    text_for_sig=f"CONFLICT_FLAGGED_M3B_VS_M3C {super_symbol_name}",
                    metadata={
                        "kind": "lab_conflict",
                        "status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                        "node_id": str(super_node_id),
                        "round_idx": r_idx,
                        "conflict": c_payload,
                        "m4_llm_calls": 0,
                    },
                    deep_payload={
                        "canonical_text": str(c_payload.get("m4_raw_trace") or bounded_trace)[:2000],
                        "entry_kind": "m3b_vs_m3c_conflict",
                        "conflict": c_payload,
                    },
                )
                self._bind_connector(
                    "conflicts_with",
                    super_node_id,
                    m3c_test_ref,
                    circuit_edge_type="falsifies",
                    weight=0.75,
                    instance_payload_ref=conflict_ref,
                    metadata={
                        "conflict_ref": conflict_ref,
                        "status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                    },
                )
                self._add_circuit_edge(
                    conflict_ref,
                    super_node_id,
                    "falsifies",
                    weight=0.75,
                    metadata={
                        "relation": "conflicts_with",
                        "status": "CONFLICT_FLAGGED_M3B_VS_M3C",
                    },
                )
                conflict_refs.append(conflict_ref)

        # Write-Before-Send: determine primary target_ref already committed to ActiveRCGCircuit.
        if blame_refs:
            target_ref = blame_refs[0]
            ref_ids = tuple(blame_refs[1:] + conflict_refs)
            relation = "routes_blame"
            intent = "repair_node"
        elif conflict_refs:
            target_ref = conflict_refs[0]
            ref_ids = tuple(conflict_refs[1:])
            relation = "flags_conflict"
            intent = "escalate_conflict"
        else:
            fallback_obs_ref = normalize_rcg_uri(
                f"@rcg/lab/observation/{safe_super}/r{r_idx}",
                field_name="observation_ref",
            )
            if not self._has_committed_ref(fallback_obs_ref):
                self._persist_rcg_node(
                    fallback_obs_ref,
                    designation="co_node",
                    certainty=1.0,
                    mismatch_tension=0.75,
                    status="falsified",
                    text_for_sig=f"{super_symbol_name} self_contained_failure",
                    metadata={
                        "kind": "lab_observation",
                        "node_id": str(super_node_id),
                        "symbol_name": str(super_symbol_name),
                        "round_idx": r_idx,
                        "passed": False,
                        "verified_rung0": True,
                        "direct_weight": 1.00,
                        "m4_llm_calls": 0,
                    },
                )
            target_ref = fallback_obs_ref
            ref_ids = ()
            relation = "reports_verdict"
            intent = "repair_node"

        envelope = build_reference_envelope(
            sender_module="laboratory",
            receiver_module="operations_coordinating",
            receiver_ref="@rcg/liaison/laboratory_liaison",
            target_ref=target_ref,
            ref_ids=ref_ids,
            relation=relation,
            intent=intent,
            tick=r_idx,
            bridge=self.bridge,
            verify_registered=self._can_verify_bridge_refs(),
        )
        envelope = assert_reference_only_envelope(
            envelope,
            bridge=self.bridge,
            verify_registered=self._can_verify_bridge_refs(),
        )

        return {
            "blame_refs": blame_refs,
            "conflict_refs": conflict_refs,
            "implicated_subnode_ids": implicated_ids,
            "outbound_envelope": envelope,
            "m4_llm_calls": 0,
        }


__all__ = [
    "CERTAINTY_TIERS",
    "LabVerdict",
    "ProposeGlobalUpdate",
    "VerdictAndBlameRouter",
    "_EXC_BASES",
    "_is_exception_class_symbol",
    "classify_structural_vs_behavioral_tier",
    "compute_stepping_sine_continuum",
    "exclude_exception_class_symbols",
    "is_exception_class_symbol",
    "localize_failing_symbols",
    "select_repair_target_respecting_shield",
]
