"""Standalone pytest suite for Pillar 4 (`mind`: `[0_5_4]`).

Tests all 14 `mind/` modules and Phase B / Turn-10 contracts using only REAL
`protocol` + REAL `mind` and clean in-memory stub Hub/Circuit/Backend doubles,
so Cloud Tower runs only need to mount `mind/`, `protocol/`, and
`tests/test_pillar4_mind.py`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pytest

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import protocol  # noqa: E402
from protocol import (  # noqa: E402
    ETA_FIREWALL_VIOLATION,
    MindLogisticsBus,
    RCGReferenceEnvelope,
    ReferenceOnlyViolationError,
    assert_reference_only_envelope,
    build_reference_envelope,
)
import mind  # noqa: E402
from mind.m1_input_analysis import (  # noqa: E402
    M1InputAnalysisModule,
    normalize_example_cases,
)
from mind.m2 import (  # noqa: E402
    DeliveryLiaison,
    ImplementationLiaison,
    LaboratoryLiaison,
    M2OperationsCoordinatingModule,
)
from mind.m3.m3a_architecture_planning import (  # noqa: E402
    M3ATwoPassOntologyPyramid,
    OntologyNodeSpec,
    _m3a_down_instruction,
    _m3a_up_instruction,
    _normalize_subnode_entries,
)
from mind.m3.m3b_code_building_and_repair import (  # noqa: E402
    M3BTodoDepthPyramid,
    detect_missing_symbol_short_circuit,
    group_target_body_ast_blocks,
    sanitize_generated_code,
)
from mind.m3.m3c_test_authoring import (  # noqa: E402
    M3CTestAuthorPyramid,
    build_emit_prompt,
    validate_emitted_io_cases,
)
from mind.m4_laboratory_verification import (  # noqa: E402
    M4LaboratoryVerificationModule,
    classify_structural_vs_behavioral_tier,
)
from mind.m5_final_delivery import (  # noqa: E402
    M5FinalDeliveryModule,
    STATUS_ESCALATED_SOLVED_VS_OPEN,
    STATUS_VERIFIED_DELIVERED,
    audit_delivery_boundaries,
    compile_rcg1_planplan_tree,
)
from mind.orchestrator import (  # noqa: E402
    FiveModulePyramidMind,
    grade_post_hoc_held_out,
)


@pytest.fixture(scope="session", autouse=True)
def _tower_progress_banner():
    print("[TOWER_STEP 1/2] Starting Pillar 4 mind standalone pytest suite", flush=True)
    yield
    print("[TOWER_PROGRESS 1/1 suite] Completed Pillar 4 mind pytest suite", flush=True)


# ---------------------------------------------------------------------------
# Isolated In-Memory Test Doubles (Hub, Circuit, Connectors, Backend)
# ---------------------------------------------------------------------------


@dataclass
class StubWarmHeader:
    node_id: str
    designation: str = "node"
    key_sig64: List[float] = field(default_factory=lambda: [0.1] * 64)
    certainty: float = 0.65
    mismatch_tension: float = 0.0
    archetype_ptr: str = "shared_code_archetype"
    status: str = "pending"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_sacred_rung0(self) -> bool:
        return bool(self.metadata.get("verified_rung0")) or self.certainty >= 0.99


@dataclass
class StubCircuitEdge:
    src_id: str
    dst_id: str
    edge_type: str
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class StubCircuit:
    def __init__(self) -> None:
        self.headers: Dict[str, StubWarmHeader] = {}
        self.edges: List[StubCircuitEdge] = []
        self.received_context: Dict[str, Dict[str, Any]] = {}

    def register_node(
        self,
        node_id: str,
        designation: str = "node",
        text_for_sig: str = "",
        key_sig64: Optional[Sequence[float]] = None,
        certainty: float = 0.65,
        mismatch_tension: float = 0.0,
        archetype_ptr: str = "shared_code_archetype",
        status: str = "pending",
        metadata: Optional[Dict[str, Any]] = None,
        deep_payload: Optional[Dict[str, Any]] = None,
    ) -> StubWarmHeader:
        del deep_payload
        if key_sig64 is not None:
            sig = list(key_sig64)
        else:
            digest = hashlib.sha256((text_for_sig or node_id).encode("utf-8")).digest()
            sig = [round((digest[i % len(digest)] / 255.0) * 2.0 - 1.0, 4) for i in range(64)]
        hdr = StubWarmHeader(
            node_id=node_id,
            designation=designation,
            key_sig64=sig,
            certainty=float(certainty),
            mismatch_tension=float(mismatch_tension),
            archetype_ptr=archetype_ptr,
            status=status,
            metadata=dict(metadata or {}),
        )
        self.headers[node_id] = hdr
        return hdr

    def add_edge(
        self,
        src_id: str,
        dst_id: str,
        edge_type: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> StubCircuitEdge:
        edge = StubCircuitEdge(
            src_id=src_id,
            dst_id=dst_id,
            edge_type=edge_type,
            weight=weight,
            metadata=dict(metadata or {}),
        )
        self.edges.append(edge)
        return edge

    def set_received_context(self, uri: str, ctx: Dict[str, Any]) -> None:
        self.received_context[uri] = dict(ctx)


@dataclass
class StubBinding:
    connector_id: str
    src_node_id: str
    dst_node_id: str
    commit_epoch: str = ""
    instance_payload_ref: str = ""


class StubConnectorRegistry:
    def __init__(self) -> None:
        self.connectors: Dict[str, Any] = {}
        self.bindings: List[StubBinding] = []

    def register_connector(self, connector: Any) -> None:
        cid = str(getattr(connector, "connector_id", connector))
        self.connectors[cid] = connector

    def bind(
        self,
        slug: str,
        src_node_id: str,
        dst_node_id: str,
        *,
        commit_epoch: str = "",
        instance_payload_ref: str = "",
    ) -> StubBinding:
        cid = slug if str(slug).startswith("@rcg/connector/") else f"@rcg/connector/{slug}"
        b = StubBinding(
            connector_id=cid,
            src_node_id=src_node_id,
            dst_node_id=dst_node_id,
            commit_epoch=commit_epoch,
            instance_payload_ref=instance_payload_ref,
        )
        self.bindings.append(b)
        return b

    def lookup_bindings_for_uri(self, target_ref: str) -> Tuple[Dict[str, Any], ...]:
        out: List[Dict[str, Any]] = []
        for b in self.bindings:
            if b.src_node_id == target_ref or b.dst_node_id == target_ref:
                out.append(
                    {
                        "connector_id": b.connector_id,
                        "relation": b.connector_id.rsplit("/", 1)[-1],
                        "source": b.src_node_id,
                        "target": b.dst_node_id,
                        "instance_payload_ref": b.instance_payload_ref,
                    }
                )
        return tuple(out)


class StubHubBridge:
    """In-memory Hub double supporting Pillar 1 dereferencing + Pillar 4 M1-M5 hooks."""

    def __init__(self, archive_root: Optional[Path] = None) -> None:
        self.archive_root = Path(archive_root) if archive_root is not None else Path(".")
        self.current_commit_sha = "0000000deadbeef"
        self.model_id = "stub_model"
        self.session_epoch = "epoch_test"
        self.alpha = 0.65
        self.num_rungs = 4
        self.circuit = StubCircuit()
        self.connector_registry = StubConnectorRegistry()
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.glossary_terms: Dict[str, str] = {}
        self.data_artifacts: Dict[str, Dict[str, Any]] = {}
        self.vault = SimpleNamespace(headers={}, vault_dir=None)

    def register_node(self, uri: str, record: Dict[str, Any]) -> None:
        self.nodes[uri] = dict(record)
        if uri not in self.circuit.headers:
            status = str(record.get("status", "pending") or "pending")
            if status not in ("pending", "solved", "falsified"):
                status = "solved" if record.get("passed") else "pending"
            self.circuit.register_node(
                uri,
                designation=str(record.get("circuit_designation") or "node"),
                certainty=float(record.get("certainty_u", 0.65)),
                status=status,
                metadata=dict(record),
            )
        else:
            hdr = self.circuit.headers[uri]
            hdr.metadata.update(record)
            if "certainty_u" in record:
                hdr.certainty = float(record["certainty_u"])
            if record.get("status") in ("pending", "solved", "falsified"):
                hdr.status = str(record["status"])

    def register_ops_node(self, uri: str, record: Dict[str, Any]) -> None:
        self.register_node(uri, {"kind": "ops", **record})

    def register_ops_reroute_node(self, uri: str, record: Dict[str, Any]) -> None:
        self.register_node(uri, {"kind": "ops_reroute", **record})

    def register_glossary_term(
        self, term: str, definition: str, *, backend: Any = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del backend, kwargs
        slug = re.sub(r"[^a-z0-9_]+", "_", term.lower()).strip("_") or "term"
        uri = f"@rcg/glossary/{slug}"
        self.glossary_terms[term] = definition
        self.register_node(uri, {"kind": "glossary", "term": term, "definition": definition, "certainty_u": 0.9})
        return {"term": term, "definition": definition, "node_id": uri, "latent_id": f"lat_gl_{slug}"}

    def register_data_artifact(self, art: Dict[str, Any], *, backend: Any = None) -> Dict[str, Any]:
        del backend
        uri = str(art["node_id"])
        self.data_artifacts[uri] = dict(art)
        self.register_node(uri, {"kind": "data", **art, "certainty_u": 0.95})
        return {"node_id": uri, "name": art.get("name"), "latent_id": f"lat_data_{art.get('name', 'x')}"}

    def add_connector(self, target_ref: str, edge: Dict[str, Any]) -> None:
        self.connector_registry.bind(
            str(edge.get("relation") or "co_node_of"),
            str(edge.get("source") or target_ref),
            str(edge.get("target") or target_ref),
        )

    def has_rcg_ref(self, uri: str) -> bool:
        return uri in self.nodes

    def dereference_rcg_refs(self, uris: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return {uri: dict(self.nodes[uri]) for uri in uris if uri in self.nodes}

    @staticmethod
    def certainty_to_attention_gain(certainty_u: float) -> float:
        return math.log(max(0.05, min(1.0, float(certainty_u))))

    def scan_input_glossary_and_rcg_matches(self, text: str, *, backend: Any = None) -> Dict[str, Any]:
        del backend
        matches = [
            {"term": t, "definition": d}
            for t, d in self.glossary_terms.items()
            if t.lower() in text.lower()
        ]
        return {
            "rcg_refs": [],
            "glossary_matches": matches,
            "matched_node_ids": [],
            "latent_ids": [],
            "latent_gains": {},
        }

    def attach_core_front_door_context(
        self, prompt_text: str, *, backend: Any = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del backend, kwargs
        return {
            "enriched_text": prompt_text,
            "latent_ids": [],
            "glossary_hits": list(self.glossary_terms.keys())[:3],
        }


class StubLatentBackend:
    """Deterministic in-memory latent KV + generate backend double."""

    def __init__(self, generate_handler: Optional[Callable[[str, str, Sequence[str]], str]] = None) -> None:
        self._counter = 0
        self.local_handles: Dict[str, SimpleNamespace] = {}
        self.latent_store: Dict[str, Dict[str, Any]] = {}
        self.encode_calls: List[List[Dict[str, Any]]] = []
        self.mix_calls: List[List[Dict[str, Any]]] = []
        self.generate_calls: List[Dict[str, Any]] = []
        self.generate_handler = generate_handler

    def _alloc_handle(self, text: str, role: str) -> SimpleNamespace:
        self._counter += 1
        lid = f"lat_{self._counter:04d}"
        digest = hashlib.sha256(f"{lid}:{text}".encode("utf-8")).digest()
        sig = [round((digest[i % len(digest)] / 255.0) * 2.0 - 1.0, 4) for i in range(64)]
        h = SimpleNamespace(
            latent_id=lid,
            shape=(1, 4),
            sig64=sig,
            top_tokens=[],
            elapsed_ms=0.1,
            role=role,
            source_text=text,
        )
        self.local_handles[lid] = h
        self.latent_store[lid] = {"latent_id": lid, "text": text, "role": role, "sig64": sig}
        return h

    def encode_batch(self, items: Sequence[Dict[str, Any]], max_vecs: int = 0) -> List[SimpleNamespace]:
        del max_vecs
        batch = list(items)
        self.encode_calls.append(batch)
        return [self._alloc_handle(str(it.get("text", "")), str(it.get("tag", it.get("role", "enc")))) for it in batch]

    def mix_batch(self, ops: Sequence[Dict[str, Any]]) -> List[SimpleNamespace]:
        batch = list(ops)
        self.mix_calls.append(batch)
        return [self._alloc_handle(str(op.get("instruction", "")), str(op.get("role", "mix"))) for op in batch]

    def generate(
        self,
        *,
        system: str = "",
        latent_ids: Sequence[str] = (),
        prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.generate_calls.append(
            {
                "system": system,
                "latent_ids": list(latent_ids),
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                **kwargs,
            }
        )
        txt = self.generate_handler(system, prompt, latent_ids) if self.generate_handler else ""
        return {"text": txt}

    def export_handles_snapshot(self, latent_ids: Sequence[str]) -> Dict[str, Any]:
        return {
            "handles": {
                lid: dict(self.latent_store[lid])
                for lid in latent_ids
                if lid in self.latent_store
            }
        }

    def import_handles_snapshot(self, snapshot: Dict[str, Any]) -> None:
        for lid, rec in (snapshot.get("handles") or {}).items():
            self.latent_store[lid] = dict(rec)
            self.local_handles[lid] = SimpleNamespace(
                latent_id=lid,
                shape=(1, 4),
                sig64=list(rec.get("sig64") or [0.0] * 64),
                top_tokens=[],
                elapsed_ms=0.0,
                role=str(rec.get("role", "restored")),
                source_text=str(rec.get("text", "")),
            )


# ===========================================================================
# 1. Package Exports, Canon & Hygiene Across All 14 `mind/` Files
# ===========================================================================


def test_package_exports_and_14_mind_files_canon_hygiene() -> None:
    mind_dir = _PKG_ROOT / "mind"
    py_files = sorted(mind_dir.rglob("*.py"))
    assert len(py_files) == 14, f"Expected 14 mind/ files, found {[str(p.relative_to(mind_dir)) for p in py_files]}"

    # Every export in mind.__all__ imports cleanly and is non-None
    assert len(mind.__all__) >= 40
    for sym in mind.__all__:
        val = getattr(mind, sym, None)
        assert val is not None, f"mind.__all__ export {sym!r} is None"

    drifted_rcg_re = re.compile(
        r"(?:Relational\s+Context\s+Graph|Relational\s+Concept\s+Graph|"
        r"Research\s+Context\s+Graph|Recursive\s+Call\s+Graph)",
        re.IGNORECASE,
    )
    banned_task_leaks = (
        "mini_query_dsl",
        "QuerySyntaxError",
        "QueryEvalError",
        "tokenize_query",
        "evaluate_query",
        "handle_comparison",
        "field_value_resolver",
        "recursive_expression_evaluator",
    )

    for path in py_files:
        text = path.read_text(encoding="utf-8")
        ast.parse(text, filename=str(path))
        assert not drifted_rcg_re.search(text), f"Drifted RCG expansion in {path.name}"
        for leak in banned_task_leaks:
            assert leak not in text, f"Task-specific benchmark leak {leak!r} in {path.name}"

    # AST verification: M4 and M5 make ZERO LLM calls (.generate, .mix_batch, .encode_batch)
    for zero_llm_file in (
        mind_dir / "m4_laboratory_verification.py",
        mind_dir / "m5_final_delivery.py",
    ):
        tree = ast.parse(zero_llm_file.read_text(encoding="utf-8"))
        forbidden_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("generate", "mix_batch", "encode_batch"):
                    forbidden_calls.append(f"{zero_llm_file.name}:{node.lineno}:.{node.func.attr}()")
        assert forbidden_calls == [], f"Zero-LLM violation in {zero_llm_file.name}: {forbidden_calls}"


# ===========================================================================
# 2. M1 Input Analysis (`mind.m1_input_analysis`)
# ===========================================================================


def test_m1_normalize_example_cases_all_formats_and_untrusted_code_rejection() -> None:
    # JSON
    cases, cnt, ok = normalize_example_cases('[{"fn": "add_one", "args": [2], "expected": 3}]')
    assert ok and cnt == 1 and cases["add_one"][0]["expected"] == 3

    # JSONL
    jsonl = '{"fn": "inc", "args": [1], "expected": 2}\n{"fn": "inc", "args": [4], "raises_type": "ValueError"}'
    cases, cnt, ok = normalize_example_cases(jsonl, fmt="jsonl")
    assert ok and cnt == 2 and cases["inc"][1]["expected_exc"] == "ValueError"

    # CSV
    csv_txt = "fn,args,expected\ndouble,[3],6\ndouble,[5],10\n"
    cases, cnt, ok = normalize_example_cases(csv_txt, fmt="csv")
    assert ok and cnt == 2 and cases["double"][1]["expected"] == 10

    # Markdown call lines
    md_calls = "- scale(2, factor=3) -> 6\n- scale(-1) raises ValueError"
    cases, cnt, ok = normalize_example_cases(md_calls, fmt="markdown_examples")
    assert ok and cnt == 2 and cases["scale"][0]["input_kwargs"] == {"factor": 3}
    assert cases["scale"][1]["raises_type"] == "ValueError"

    # Markdown pipe table
    pipe_tbl = "| fn | args | expected |\n| --- | --- | --- |\n| mul | [2, 5] | 10 |"
    cases, cnt, ok = normalize_example_cases(pipe_tbl)
    assert ok and cnt == 1 and cases["mul"][0]["expected"] == 10

    # Untrusted code rejection (must NOT execute arbitrary code)
    malicious = "__import__('sys').exit(99)"
    cases, cnt, ok = normalize_example_cases(malicious)
    assert not ok and cnt == 0 and cases == {}
    cases2, cnt2, ok2 = normalize_example_cases("def evil():\n    return 42", fmt="python")
    assert not ok2 and cnt2 == 0 and cases2 == {}


def test_m1_isolate_rules_vs_verbatim_data_and_glossary(tmp_path: Path) -> None:
    ext_json = tmp_path / "fixtures.json"
    ext_json.write_text('[{"fn": "parse_rec", "args": ["a=1"], "expected": {"a": "1"}}]', encoding="utf-8")

    spec = f"""# Spec Title

```python
def parse_rec(raw: str) -> dict:
    return {{}}
```

Rule: parse_rec must raise ValueError on empty input.

```json
[{{"fn": "parse_rec", "args": ["k=v"], "expected": {{"k": "v"}}}}]
```

| fn | args | expected |
| --- | --- | --- |
| parse_rec | ["x=9"] | {{"x": "9"}} |

Data file: {ext_json}

TokenRule:
  - Must preserve span boundaries
  - Must reject blank strings
run_id: should_be_skipped_99
timeout: 30
Goal: should_be_skipped_stop_label
"""
    artifacts, by_sym, cleaned = M1InputAnalysisModule.isolate_rules_vs_verbatim_data(spec)
    assert len(artifacts) >= 3
    assert all(a["node_id"].startswith("@rcg/input_analysis/data/") for a in artifacts)
    assert len(by_sym["parse_rec"]) == 3
    assert "def parse_rec(raw: str) -> dict:" in cleaned
    assert "[DATA_REF: @rcg/input_analysis/data/" in cleaned

    overview, concepts, glossary = M1InputAnalysisModule.extract_overview_concepts_and_glossary(spec)
    assert overview["title"] == "Spec Title"
    assert "parse_rec" in overview["entrypoints"]
    assert any(c["node_id"].startswith("@rcg/input_analysis/concept/") for c in concepts)

    glossary_dict = dict(glossary)
    assert "TokenRule" in glossary_dict
    assert "Must preserve span boundaries" in glossary_dict["TokenRule"]
    assert "Must reject blank strings" in glossary_dict["TokenRule"]
    assert "run_id" not in glossary_dict
    assert "timeout" not in glossary_dict
    assert "Goal" not in glossary_dict


def test_m1_ingest_outer_door_input_commits_hub_and_emits_envelope() -> None:
    bridge = StubHubBridge()
    backend = StubLatentBackend()
    bus = MindLogisticsBus()
    m1 = M1InputAnalysisModule(section_size=240, local_depth=1, recurrent_steps=2)

    spec = """# Math Module
DEFINE clamp_val: clamp_val(x: int, lo: int, hi: int) -> int
Rule: clamp_val must return lo if x < lo and hi if x > hi.
ClampBound:
  - Lower inclusive integer bound
  - Upper inclusive integer bound

```json
[{"fn": "clamp_val", "args": [12, 0, 10], "expected": 10}]
```
"""
    res = m1.ingest_outer_door_input(spec, backend, bridge, logistics_bus=bus)
    env = res["handoff_envelope"]
    assert isinstance(env, RCGReferenceEnvelope)
    assert_reference_only_envelope(env, bridge=bridge, verify_registered=True, outer_door_context="m1_entry")
    assert env.sender_module == "input_analysis"
    assert env.receiver_module == "operations_coordinating"
    assert env.target_ref == "@rcg/input_analysis/overview"
    assert any(r.startswith("@rcg/input_analysis/data/") for r in env.ref_ids)
    assert len(res["registered_connectors"]) > 0
    assert len(bus.outer_door_events) == 1 and bus.outer_door_events[0]["door"] == "m1_entry"


# ===========================================================================
# 3. M2 Operations Coordinator & Liaisons (`mind.m2`)
# ===========================================================================


def test_m2_schedule_bottom_up_waves_shield_blame_conflict_and_cycle() -> None:
    bridge = StubHubBridge()
    m2 = M2OperationsCoordinatingModule()

    root_ref = "@rcg/node/root"
    leaf_shielded = "@rcg/node/leaf_ok"
    caller_node = "@rcg/node/caller"
    conflict_node = "@rcg/node/conflict_fn"

    bridge.register_node(root_ref, {"node_id": root_ref, "status": "pending", "certainty_u": 0.6})
    bridge.register_node(
        leaf_shielded,
        {"node_id": leaf_shielded, "status": "solved", "certainty_u": 1.0, "is_sacred_rung0": True, "verified_rung0": True},
    )
    bridge.register_node(caller_node, {"node_id": caller_node, "status": "pending", "certainty_u": 0.5})
    bridge.register_node(
        conflict_node,
        {"node_id": conflict_node, "status": "CONFLICT_FLAGGED_M3B_VS_M3C", "certainty_u": 0.6},
    )

    bridge.add_connector(root_ref, {"relation": "depends_on", "source": root_ref, "target": caller_node})
    bridge.add_connector(caller_node, {"relation": "depends_on", "source": caller_node, "target": leaf_shielded})
    bridge.add_connector(root_ref, {"relation": "depends_on", "source": root_ref, "target": conflict_node})
    # Blaming a sacred Rung 0 leaf without traced error frames escalates blame to caller_node!
    bridge.add_connector(leaf_shielded, {"relation": "blames_sub_node", "source": root_ref, "target": leaf_shielded})

    plan = m2.schedule_bottom_up_waves(bridge, root_ref)
    assert leaf_shielded in plan["shielded_refs"]
    assert caller_node in plan["blame_priority_refs"]
    assert conflict_node in plan["open_conflict_refs"]
    # Topological ordering: caller_node & conflict_node precede root_ref
    flat = plan["pending_refs"]
    assert flat.index(caller_node) < flat.index(root_ref)
    assert flat.index(conflict_node) < flat.index(root_ref)

    # Cycle detection raises ValueError
    cyc_bridge = StubHubBridge()
    cyc_bridge.register_node("@rcg/node/a", {"status": "pending"})
    cyc_bridge.register_node("@rcg/node/b", {"status": "pending"})
    cyc_bridge.add_connector("@rcg/node/a", {"relation": "depends_on", "source": "@rcg/node/a", "target": "@rcg/node/b"})
    cyc_bridge.add_connector("@rcg/node/b", {"relation": "depends_on", "source": "@rcg/node/b", "target": "@rcg/node/a"})
    with pytest.raises(ValueError, match="Cyclic"):
        m2.schedule_bottom_up_waves(cyc_bridge, "@rcg/node/a")


def test_m2_chronology_gate_ops_state_and_overrun_escalation() -> None:
    bridge = StubHubBridge()
    backend = StubLatentBackend()
    m2 = M2OperationsCoordinatingModule()

    # ChronologyInertGate stays 0.0 below 8 runs
    for _ in range(7):
        tel = m2.record_cycle_telemetry(turns_elapsed=2, snr_delta=0.9)
        assert tel["gate_g"] == 0.0
    tel8 = m2.record_cycle_telemetry(turns_elapsed=2, snr_delta=0.9)
    assert tel8["recorded_runs"] == 8 and tel8["gate_g"] > 0.0

    # Commit @rcg/ops/* and verify ETA is scrubbed from wave_queue
    refs = m2.update_ops_rcg_state(
        bridge,
        base_build=4.0,
        base_debug=2.0,
        turns_elapsed=3,
        wave_plan={"waves": [["@rcg/node/a"]], "eta_build": 99, "turns_remaining": 5},
        open_conflicts=["@rcg/node/c1"],
        backend=backend,
    )
    assert refs["wave_queue_ref"] == "@rcg/ops/wave_queue"
    wq = bridge.dereference_rcg_refs(["@rcg/ops/wave_queue"])["@rcg/ops/wave_queue"]
    assert "eta_build" not in wq and "turns_remaining" not in wq

    # Within budget -> returns None
    bridge.register_node("@rcg/input_analysis/overview", {"kind": "overview"})
    bridge.register_node("@rcg/node/solved_1", {"status": "solved"})
    bridge.register_node("@rcg/node/open_1", {"status": "falsified"})
    assert (
        m2.check_and_escalate_if_overrun(
            bridge,
            backend,
            turns_elapsed=3,
            solved_node_refs=["@rcg/node/solved_1"],
            open_node_refs=["@rcg/node/open_1"],
        )
        is None
    )

    # Overrun -> escalates solved-vs-open via DeliveryLiaison
    esc = m2.check_and_escalate_if_overrun(
        bridge,
        backend,
        turns_elapsed=50,
        solved_node_refs=["@rcg/node/solved_1"],
        open_node_refs=["@rcg/node/open_1"],
    )
    assert esc is not None and esc["overrun_escalated"] is True
    assert esc["dispatched"]["delivery_mode"] == "solved_vs_open_escalation"
    assert_reference_only_envelope(esc["envelope"], bridge=bridge, verify_registered=True)


def test_m2_three_liaisons_local_depth_zero_and_firewalls() -> None:
    with pytest.raises(ValueError):
        ImplementationLiaison(local_depth=1)
    with pytest.raises(ValueError):
        LaboratoryLiaison(local_depth=1)
    with pytest.raises(ValueError):
        DeliveryLiaison(local_depth=1)

    bridge = StubHubBridge()
    backend = StubLatentBackend()
    bridge.register_node("@rcg/node/fn1", {"kind": "node"})
    bridge.register_node("@rcg/ops/budget", {"kind": "ops_budget"})
    bridge.register_node("@rcg/ops/chronology", {"kind": "ops_chronology"})
    bridge.register_node("@rcg/ops/wave_queue", {"kind": "ops_wave_queue"})
    bridge.register_node("@rcg/input_analysis/data/d1", {"kind": "data"})
    bridge.register_node("@rcg/tests/fn1", {"kind": "test"})
    bridge.register_node("@rcg/lab/obs/fn1", {"kind": "lab_observation"})

    imp = ImplementationLiaison(local_depth=0)
    assert imp.local_depth == 0
    for forbidden_ctrl in ("@rcg/ops/budget", "@rcg/ops/chronology"):
        with pytest.raises(ReferenceOnlyViolationError) as exc_info:
            imp.dispatch_m3_reference_envelope(
                bridge=bridge,
                backend=backend,
                sub_module="m3b",
                target_ref="@rcg/node/fn1",
                control_ref=forbidden_ctrl,
            )
        assert exc_info.value.violation_code == ETA_FIREWALL_VIOLATION

    scrubbed = imp.dispatch_m3_reference_envelope(
        bridge=bridge,
        backend=backend,
        sub_module="m3b",
        target_ref="@rcg/node/fn1",
        control_ref="@rcg/ops/budget",
        scrub_eta_control_for_m3=True,
    )
    assert scrubbed["local_depth_used"] == 0
    assert scrubbed["envelope"].control_ref is None
    assert_reference_only_envelope(scrubbed["envelope"], bridge=bridge, verify_registered=True)

    lab = LaboratoryLiaison(local_depth=0)
    assert lab.local_depth == 0
    with pytest.raises(ReferenceOnlyViolationError):
        lab.dispatch_m4_reference_envelope(
            bridge=bridge,
            backend=backend,
            candidate_ref="@rcg/node/fn1",
            test_refs=("@rcg/tests/fn1",),
            data_refs=("@rcg/input_analysis/data/d1",),
            lab_executor=lambda _env: {"traceback": "raw trace", "code": "def f(): pass"},
        )
    lab_ok = lab.dispatch_m4_reference_envelope(
        bridge=bridge,
        backend=backend,
        candidate_ref="@rcg/node/fn1",
        test_refs=("@rcg/tests/fn1",),
        data_refs=("@rcg/input_analysis/data/d1",),
        lab_executor=lambda env: build_reference_envelope(
            sender_module="laboratory",
            receiver_module="operations_coordinating",
            target_ref="@rcg/lab/obs/fn1",
            relation="reports_verdict",
            intent="verify_node",
            tick=env.tick + 1,
            bridge=bridge,
        ),
    )
    assert lab_ok["request_envelope"].relation == "submits_for_verification"
    assert lab_ok["request_envelope"].intent == "verify_node"
    assert lab_ok["verdict_ref"] == "@rcg/lab/obs/fn1"

    deliv = DeliveryLiaison(local_depth=0)
    assert deliv.local_depth == 0
    d_full = deliv.dispatch_m5_reference_envelope(
        bridge=bridge,
        backend=backend,
        target_ref="@rcg/node/fn1",
        settled_refs=("@rcg/lab/obs/fn1",),
    )
    assert d_full["delivery_mode"] == "verified_full"
    assert_reference_only_envelope(d_full["envelope"], bridge=bridge, verify_registered=True)

    d_esc = deliv.dispatch_m5_reference_envelope(
        bridge=bridge,
        backend=backend,
        target_ref="@rcg/node/fn1",
        open_refs=("@rcg/lab/obs/fn1",),
    )
    assert d_esc["delivery_mode"] == "solved_vs_open_escalation"


# ===========================================================================
# 4. M3A Architecture Planning (`mind.m3.m3a_architecture_planning`)
# ===========================================================================


def test_m3a_instructions_and_subnode_normalization() -> None:
    up_txt = _m3a_up_instruction("check type invariants")
    dn_txt = _m3a_down_instruction("align error codes")
    for txt in (up_txt, dn_txt):
        low = txt.lower()
        assert "summary" not in low
        assert "summarize" not in low
        for jargon in ("super_node", "sub_node", "co-node", "co_node"):
            assert jargon not in low

    raw_doc = {
        "parts": [
            {
                "name": "parse_token",
                "kind": "function",
                "needs_subparts": False,
                "estimated_lines": 20,
                "description": "Parse a single token from input string and return pair.",
                "signature": "def parse_token(raw: str) -> tuple[str, int]:",
                "inputs": [{"name": "raw", "type": "str", "description": "input text"}],
                "outputs": [{"name": "tok", "type": "tuple", "description": "parsed token"}],
            },
            {
                "name": "bad_placeholder",
                "kind": "function",
                "signature": "def bad_placeholder(...):",
                "description": "Invalid ellipsis signature.",
            },
            {
                "name": "example_fn",
                "kind": "function",
                "signature": "def example_fn(x: int) -> int:",
            },
        ]
    }
    norm = _normalize_subnode_entries(raw_doc, spec_text="def parse_token(raw: str):")
    names = [e["name"] for e in norm]
    assert "example_fn" not in names  # leaked placeholder rejected
    good = next(e for e in norm if e["name"] == "parse_token")
    bad = next(e for e in norm if e["name"] == "bad_placeholder")
    assert good["signature_valid"] is True
    assert bad["signature_valid"] is False


def test_m3a_turn10_bug1_dedup_and_pass2_pruning_with_received_context() -> None:
    bridge = StubHubBridge()
    circuit = bridge.circuit

    def _gen(system: str, prompt: str, _lids: Sequence[str]) -> str:
        if "component: run_pipeline" in prompt:
            # Propose existing top-level sibling `validate_input` plus one real new sub_node `format_output`
            return """
needs_subparts: true
description: Coordinate validation and formatting for pipeline records.
parts:
  - name: validate_input
    kind: function
    needs_subparts: false
    estimated_lines: 18
    description: Validate input payload dictionary and raise ValueError on invalid fields.
    signature: "def validate_input(data: dict) -> dict:"
    inputs:
      - name: data
        type: dict
        description: input payload
    outputs:
      - name: validated
        type: dict
        description: validated dictionary
  - name: format_output
    kind: function
    needs_subparts: false
    estimated_lines: 18
    description: Format validated payload dictionary into canonical output string.
    signature: "def format_output(data: dict) -> str:"
    inputs:
      - name: data
        type: dict
        description: validated payload
    outputs:
      - name: formatted
        type: str
        description: formatted string
"""
        if "planned_functions:" in prompt:
            return """
merge_groups:
  - target_name: helper_a
    sources: [helper_a, helper_b]
    estimated_lines: 24
shared_interfaces: []
"""
        return "needs_subparts: false\ndescription: Leaf component handling its assigned contract cleanly.\n"

    backend = StubLatentBackend(_gen)
    m3a = M3ATwoPassOntologyPyramid(backend, rcg_circuit=circuit, rcg_bridge=bridge, recurrent_steps=2)
    m3a._active_spec_text = "def validate_input(data: dict) -> dict:\ndef run_pipeline(data: dict) -> str:"

    # Test Turn-10 Bug #1 directly on _expand_branch_pass1
    root_n = OntologyNodeSpec(node_id="root", name="mod", kind="package", level=0, addr="0", in_file=False)
    val_n = OntologyNodeSpec(
        node_id="mod.validate_input",
        name="validate_input",
        kind="function",
        level=1,
        addr="0_0",
        in_file=True,
        super_node_id="root",
        signature="def validate_input(data: dict) -> dict:",
        latent_id=backend.encode_batch([{"text": "validate_input"}])[0].latent_id,
    )
    run_n = OntologyNodeSpec(
        node_id="mod.run_pipeline",
        name="run_pipeline",
        kind="function",
        level=1,
        addr="0_1",
        in_file=False,
        super_node_id="root",
        signature="def run_pipeline(data: dict) -> str:",
        latent_id=backend.encode_batch([{"text": "run_pipeline"}])[0].latent_id,
    )
    draft_nodes = {"root": root_n, "mod.validate_input": val_n, "mod.run_pipeline": run_n}
    from mind.m3.m3a_architecture_planning import M1FallbackPyramid, TwoPassExpansionStats

    sec_h = backend.encode_batch([{"text": "sec"}])[0].latent_id
    apex_h = backend.encode_batch([{"text": "apex"}])[0].latent_id
    m1_view = M1FallbackPyramid(
        apex_handle=apex_h,
        overview_handle=apex_h,
        global_up_tiers=[[sec_h], [apex_h]],
        global_down_tiers=[[apex_h], [sec_h]],
        section_handles=[sec_h],
        sections=[
            {
                "section_id": "sec_0",
                "text": "def validate_input(data: dict) -> dict:\ndef run_pipeline(data: dict) -> str:",
                "latent_id": sec_h,
            }
        ],
    )
    stats = TwoPassExpansionStats()
    subs = m3a._expand_branch_pass1(run_n, draft_nodes, m1_view, stats, is_subpyramid=False)
    sub_names = [s["name"] for s in subs]
    assert "validate_input" not in sub_names
    assert "run_pipeline_validate_input" not in sub_names
    assert "format_output" in sub_names
    assert stats.depends_on_deduplicated == 1
    assert "validate_input" in run_n.dependencies
    assert any(
        e.src_id == "mod.run_pipeline" and e.dst_id == "mod.validate_input" and e.edge_type == "depends_on"
        for e in circuit.edges
    )

    # Test _pass2_way_down pruning from final plan & ActiveRCGCircuit + received_context consumption
    h_a = OntologyNodeSpec(
        node_id="mod.helper_a",
        name="helper_a",
        kind="function",
        level=1,
        addr="0_2",
        in_file=True,
        super_node_id="root",
        summary="Parse raw records into normalized items cleanly.",
        signature="def helper_a(x: str) -> list:",
        inputs=[{"name": "x", "type": "str", "description": "raw"}],
        outputs=[{"name": "out", "type": "list", "description": "parsed"}],
        estimated_lines=12,
        latent_id=backend.encode_batch([{"text": "helper_a"}])[0].latent_id,
    )
    h_b = OntologyNodeSpec(
        node_id="mod.helper_b",
        name="helper_b",
        kind="function",
        level=1,
        addr="0_3",
        in_file=True,
        super_node_id="root",
        summary="Parse raw records into normalized items safely.",
        signature="def helper_b(x: str) -> list:",
        inputs=[{"name": "x", "type": "str", "description": "raw"}],
        outputs=[{"name": "out", "type": "list", "description": "parsed"}],
        estimated_lines=10,
        latent_id=backend.encode_batch([{"text": "helper_b"}])[0].latent_id,
    )
    root_n.sub_node_ids = ["mod.helper_a", "mod.helper_b"]
    circuit.register_node("mod.helper_a", designation="node")
    circuit.register_node("mod.helper_b", designation="node")
    circuit.set_received_context("@rcg/input_analysis/overview", {"inherited_contracts": ["Never return None from helper_a"]})

    final_nodes, _ = m3a._pass2_way_down(
        root_id="root",
        draft_nodes={"root": root_n, "mod.helper_a": h_a, "mod.helper_b": h_b},
        cleanup_apex=m1_view.apex_handle,
        req_syms=["helper_a"],
        stats=stats,
    )
    assert "mod.helper_a" in final_nodes
    assert "mod.helper_b" not in final_nodes
    assert "mod.helper_b" not in circuit.headers

    # Also verify dereferenced received_context consumption via run_two_pass_planning
    bridge.register_node(
        "@rcg/input_analysis/overview",
        {"kind": "overview", "name": "mini_mod", "spec_text": "DEFINE helper_a: helper_a(x: str) -> list", "required_symbols": ["helper_a"]},
    )
    env_in = build_reference_envelope(
        sender_module="operations_coordinating",
        receiver_module="code_builder",
        target_ref="@rcg/input_analysis/overview",
        relation="dispatches",
        intent="plan_architecture",
        bridge=bridge,
    )
    env_out = m3a.run_two_pass_planning(env_in)
    assert_reference_only_envelope(env_out, bridge=bridge, verify_registered=True)
    notes = m3a._collect_received_context_notes(["@rcg/input_analysis/overview"])
    assert any("Never return None from helper_a" in n for n in notes)


# ===========================================================================
# 5. M3B Code Building & Repair (`mind.m3.m3b_code_building_and_repair`)
# ===========================================================================


def test_m3b_sanitize_short_circuit_simplify_ast_blocks_and_3d_repair() -> None:
    # 1. sanitize_generated_code strips __future__ annotations & preserves clean Round-0 Python
    raw = (
        "```python\n"
        "from __future__ import annotations\n\n"
        "def add_nums(a: int, b: int) -> int:\n"
        "    total = a + b\n"
        "    return total\n"
        "```"
    )
    cleaned, ok = sanitize_generated_code(raw, "add_nums", locked_signature="def add_nums(a: int, b: int) -> int:")
    assert ok
    assert "from __future__ import annotations" not in cleaned
    assert "_step_" not in cleaned and "_cond_" not in cleaned
    ast.parse(cleaned)

    # 2. detect_missing_symbol_short_circuit (stdlib import + misnamed symbol + bailout on AssertionError)
    buggy_re = "def parse_digits(s: str) -> list:\n    return re.findall(r'\\d+', s)\n"
    sc = detect_missing_symbol_short_circuit(
        buggy_re,
        failure_report="NameError: name 're' is not defined",
        target_fn_name="parse_digits",
    )
    assert sc is not None and "import re" in sc["patched_code"]
    ns: Dict[str, Any] = {}
    exec(compile(sc["patched_code"], "<sc>", "exec"), ns)
    assert ns["parse_digits"]("a1b22") == ["1", "22"]

    buggy_typo = "def run_calc(x: int) -> int:\n    return compute_totl(x)\n"
    sc_typo = detect_missing_symbol_short_circuit(
        buggy_typo,
        failure_report="NameError: name 'compute_totl' is not defined",
        target_fn_name="run_calc",
        known_symbols={"compute_total"},
    )
    assert sc_typo is not None and "compute_total(x)" in sc_typo["patched_code"]

    assert (
        detect_missing_symbol_short_circuit(
            "def f(x): return x + 1\n",
            failure_report="AssertionError: Expected 5, got 4",
            target_fn_name="f",
        )
        is None
    )

    # 3. simplify_compound_lines_on_escalation: dormant on clean Round-0, active on dense escalated line
    m3b = M3BTodoDepthPyramid()
    backend = StubLatentBackend()
    clean_r0 = "def simple(x: int) -> int:\n    y = x + 1\n    return y\n"
    out_r0, mod_r0, lns_r0 = m3b.simplify_compound_lines_on_escalation(
        clean_r0, backend, target_fn_name="simple", round_idx=0, prior_failure_present=False
    )
    assert not mod_r0 and lns_r0 == [] and out_r0 == clean_r0

    dense_fn = "def dense(a: int, b: int) -> int:\n    return outer(inner(abs(a)), helper(max(a, b)))\n"
    out_esc, mod_esc, lns_esc = m3b.simplify_compound_lines_on_escalation(
        dense_fn, backend, target_fn_name="dense", round_idx=1, prior_failure_present=True
    )
    assert mod_esc and len(lns_esc) >= 1 and "_step_" not in out_esc and "_cond_" not in out_esc
    ast.parse(out_esc)

    # 4. group_target_body_ast_blocks excludes preamble classes and gives 100% body line coverage
    combo = (
        "class PreambleErr(ValueError):\n"
        "    pass\n\n"
        "def target_fn(items: list) -> int:\n"
        "    \"\"\"Docstring excluded.\"\"\"\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item\n"
        "    return total\n"
    )
    blocks = group_target_body_ast_blocks(combo, "target_fn")
    assert len(blocks) >= 2
    covered_lines = {ln for b in blocks for ln in b["line_numbers"]}
    assert 1 not in covered_lines and 2 not in covered_lines  # PreambleErr excluded
    assert {6, 7, 8, 9}.issubset(covered_lines)  # 100% executable body lines covered

    # 5. run_repair_report_3d_pyramid + rewrite_from_repair_report: helper blame & validated envelope
    bridge = StubHubBridge()
    node = OntologyNodeSpec(
        node_id="mod.compose_score",
        name="compose_score",
        kind="function",
        level=1,
        addr="0_0",
        signature="def compose_score(x: int) -> int:",
        dependencies=["helper_scale"],
    )
    buggy_compose = "def compose_score(x: int) -> int:\n    val = helper_scale(x)\n    return val + 1\n"

    def _m3b_gen(system: str, prompt: str, _lids: Sequence[str]) -> str:
        if "You are diagnosing" in system:
            return (
                "(1) Root cause: defect in called helper helper_scale returning unscaled int; "
                "Conflict: compose_score assumes doubled value.\n"
                "(2) Coordinated code changes: double the value returned by helper_scale."
            )
        return "def compose_score(x: int) -> int:\n    val = helper_scale(x)\n    return val * 2\n"

    gen_backend = StubLatentBackend(_m3b_gen)
    rep_text, rep_ctx = m3b.run_repair_report_3d_pyramid(
        node,
        buggy_compose,
        ["AssertionError: compose_score(3) returned 4, expected 6"],
        gen_backend,
        bridge,
        required_sub_nodes=["helper_scale"],
    )
    assert not rep_ctx["short_circuited"]
    assert "helper_scale" in rep_ctx["implicated_sub_nodes"]
    assert bridge.has_rcg_ref("@rcg/repair_report/mod_compose_score")

    rw_env = m3b.rewrite_from_repair_report(
        node, buggy_compose, rep_text, rep_ctx, gen_backend, bridge, tick=2
    )
    assert isinstance(rw_env, RCGReferenceEnvelope)
    assert_reference_only_envelope(rw_env, bridge=bridge, verify_registered=True)
    assert rw_env.relation == "routes_blame"
    assert any(r.startswith("@rcg/blame/") for r in rw_env.ref_ids)
    rewritten_rec = bridge.dereference_rcg_refs([rw_env.target_ref])[rw_env.target_ref]
    assert "val * 2" in rewritten_rec["code"]


# ===========================================================================
# 6. M3C Test Authoring (`mind.m3.m3c_test_authoring`)
# ===========================================================================


def test_m3c_prompt_validation_circuit_query_helpers_and_conflict_recording() -> None:
    target = {"name": "normalize_tag", "kind": "helper", "signature": "def normalize_tag(tag: str) -> str:", "description": "Strip and lowercase tag."}
    prompt = build_emit_prompt("Spec text", target, [{"name": "other_fn", "kind": "function", "signature": "def other_fn():"}])
    assert "summary" not in prompt.lower() and "sub_node" not in prompt.lower()
    assert "normalize_tag" in prompt

    # Valid suite + duplicate rejection + forbidden symbol rejection + truncated salvage
    ok_suite = validate_emitted_io_cases(
        "```python\nIO_CASES = [\n  {'fn': 'normalize_tag', 'args': [' A '], 'kwargs': {}, 'expected': 'a'},\n  {'fn': 'normalize_tag', 'args': ['B'], 'kwargs': {}, 'expected': 'b'},\n]\n```",
        target_name="normalize_tag",
    )
    assert ok_suite["valid"] is True

    dup_suite = validate_emitted_io_cases(
        "IO_CASES = [" + ", ".join(["{'fn': 'normalize_tag', 'args': ['A'], 'kwargs': {}, 'expected': 'a'}"] * 4) + "]",
        target_name="normalize_tag",
    )
    assert dup_suite["valid"] is False and dup_suite["retry_reason"] == "duplicate_cases"

    forb_suite = validate_emitted_io_cases(
        "IO_CASES = [{'fn': 'normalize_tag', 'args': [later_fn()], 'kwargs': {}, 'expected': 'a'}]",
        target_name="normalize_tag",
        forbidden_symbols=("later_fn",),
    )
    assert forb_suite["valid"] is False and forb_suite["retry_reason"] == "spec_or_forbidden_violation"

    # Authoring for helper via ActiveRCGCircuit + data node + received_context + M3B-vs-M3C conflict preservation
    bridge = StubHubBridge()
    bridge.register_node(
        "@rcg/input_analysis/data/cases",
        {
            "kind": "data",
            "worked_examples_by_symbol": {
                "normalize_tag": [{"fn": "normalize_tag", "args": [" Tag "], "kwargs": {}, "expected": "tag"}]
            },
            "description": "Verbatim data cases for normalize_tag",
        },
    )
    bridge.register_node(
        "@rcg/code/node/normalize_tag",
        {
            "kind": "code",
            "node_id": "mod.normalize_tag",
            "name": "normalize_tag",
            "node_kind": "helper",
            "signature": "def normalize_tag(tag: str) -> str:",
            "description": "Normalize tag to lowercase stripped string.",
            # M3B buggy candidate returns uppercase instead of lowercase -> non-crashing disagreement!
            "code": "def normalize_tag(tag: str) -> str:\n    return tag.strip().upper()\n",
        },
    )
    bridge.circuit.set_received_context(
        "mod.normalize_tag",
        {"inherited_contracts": ["normalize_tag must always return lowercase text."]},
    )

    def _m3c_gen(_sys: str, _prompt: str, _lids: Sequence[str]) -> str:
        return (
            "```python\n"
            "IO_CASES = [\n"
            "    {'fn': 'normalize_tag', 'args': [' Alpha '], 'kwargs': {}, 'expected': 'alpha'},\n"
            "    {'fn': 'normalize_tag', 'args': ['Beta'], 'kwargs': {}, 'expected': 'beta'},\n"
            "]\n"
            "```"
        )

    m3c = M3CTestAuthorPyramid()
    backend = StubLatentBackend(_m3c_gen)
    req_env = build_reference_envelope(
        sender_module="operations_coordinating",
        receiver_module="code_builder",
        target_ref="@rcg/code/node/normalize_tag",
        ref_ids=("@rcg/input_analysis/data/cases",),
        relation="requests_test_authoring",
        intent="author_tests",
        bridge=bridge,
    )
    out_env = m3c.author_node_io_cases(req_env, bridge=bridge, backend=backend)
    assert_reference_only_envelope(out_env, bridge=bridge, verify_registered=True)
    assert out_env.relation == "flags_conflict"
    assert any(r.startswith("@rcg/conflict/") for r in out_env.ref_ids)
    test_rec = bridge.dereference_rcg_refs([out_env.target_ref])[out_env.target_ref]
    assert "alpha" in test_rec["test_code"]  # Failing test preserved, NOT dropped
    assert any(e.edge_type == "m3b_vs_m3c_conflict" for e in bridge.circuit.edges)


# ===========================================================================
# 7. M4 Laboratory Verification (`mind.m4_laboratory_verification`)
# ===========================================================================


def test_m4_behavioral_structural_shield_blame_conflict_and_assembled() -> None:
    m4 = M4LaboratoryVerificationModule()
    bridge = StubHubBridge()

    # 1. Anti-rubber-stamp structural_only clamping (< 0.70)
    st_tier = classify_structural_vs_behavioral_tier(passed=True, behavioral_cases_executed=0, u_cont=0.95)
    assert st_tier["structural_only"] is True and st_tier["certainty_u"] < 0.70

    bridge.register_node(
        "@rcg/code/node/struct_only",
        {"kind": "code", "node_id": "n_struct", "symbol_name": "f_struct", "code": "def f_struct(x):\n    return x + 1\n"},
    )
    env_st = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/node/struct_only",
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    res_st = m4.verify_node_bottom_up(env_st, bridge=bridge)
    assert_reference_only_envelope(res_st, bridge=bridge, verify_registered=True)
    obs_st = bridge.dereference_rcg_refs([res_st.target_ref])[res_st.target_ref]
    assert obs_st["structural_only"] is True and obs_st["certainty_u"] < 0.70 and obs_st["m4_llm_calls"] == 0

    # 2. Behavioral pass (>= 0.92, rung=0, m4_llm_calls=0)
    bridge.register_node(
        "@rcg/code/node/beh_ok",
        {
            "kind": "code",
            "node_id": "n_beh",
            "symbol_name": "double_val",
            "code": "def double_val(x: int) -> int:\n    return x * 2\n",
            "worked_examples": [{"fn": "double_val", "args": [4], "kwargs": {}, "expected": 8}],
        },
    )
    env_ok = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/node/beh_ok",
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    res_ok = m4.verify_node_bottom_up(env_ok, bridge=bridge)
    obs_ok = bridge.dereference_rcg_refs([res_ok.target_ref])[res_ok.target_ref]
    assert obs_ok["passed"] is True and obs_ok["certainty_u"] >= 0.92 and obs_ok["rung"] == 0 and m4.m4_llm_calls == 0

    # 3. Sacred Rung 0 verified_shield=True
    res_sh = m4.verify_node_bottom_up(env_ok, bridge=bridge, round_idx=1, verified_shield=True)
    obs_sh = bridge.dereference_rcg_refs([res_sh.target_ref])[res_sh.target_ref]
    assert obs_sh["certainty_u"] == 1.0 and obs_sh["rung"] == 0

    # 4. Blame + CONFLICT_FLAGGED_M3B_VS_M3C emission on mismatch
    sub_spec = {"node_id": "n_sub", "name": "helper_mul", "kind": "function"}
    bridge.register_node(
        "@rcg/code/node/conflict_caller",
        {
            "kind": "code",
            "node_id": "n_conf",
            "symbol_name": "calc",
            "code": "def calc(x: int) -> int:\n    return helper_mul(x)\n",
            "assembled_deps_code": "def helper_mul(x: int) -> int:\n    return x + 1\n",
            "direct_sub_nodes": [sub_spec],
            "test_code": "IO_CASES = [{'fn': 'calc', 'args': [3], 'kwargs': {}, 'expected': 9}]\n",
            "test_source": "m3c",
            "repair_report": "Root cause in helper_mul: returned x + 1 instead of x * 3.",
        },
    )
    env_cf = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/node/conflict_caller",
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    res_cf = m4.verify_node_bottom_up(env_cf, bridge=bridge)
    assert_reference_only_envelope(res_cf, bridge=bridge, verify_registered=True)
    assert any(r.startswith("@rcg/lab/blame/") for r in res_cf.ref_ids)
    assert any(r.startswith("@rcg/lab/conflict/") for r in res_cf.ref_ids)
    assert any(b.connector_id.endswith("/blames_sub_node") for b in bridge.connector_registry.bindings)

    # 5. verify_assembled_module
    bridge.register_node(
        "@rcg/code/assembled/mod",
        {
            "kind": "assembled_code",
            "root_name": "mod",
            "assembled_code": "def double_val(x: int) -> int:\n    return x * 2\n",
            "nodes": [{"node_id": "n_beh", "name": "double_val", "kind": "function", "level": 1}],
            "worked_examples": [{"fn": "double_val", "args": [5], "kwargs": {}, "expected": 10}],
        },
    )
    env_asm = build_reference_envelope(
        sender_module="code_builder",
        receiver_module="laboratory",
        target_ref="@rcg/code/assembled/mod",
        relation="submits_for_verification",
        intent="verify_node",
        bridge=bridge,
    )
    res_asm = m4.verify_assembled_module(env_asm, bridge=bridge)
    assert_reference_only_envelope(res_asm, bridge=bridge, verify_registered=True)
    obs_asm = bridge.dereference_rcg_refs([res_asm.target_ref])[res_asm.target_ref]
    assert obs_asm["passed"] is True and obs_asm["m4_llm_calls"] == 0


# ===========================================================================
# 8. M5 Final Delivery (`mind.m5_final_delivery`)
# ===========================================================================


def test_m5_rcg1_compiler_boundary_audit_and_mindseye_telemetry(tmp_path: Path) -> None:
    from mind.m1_input_analysis import PlanPlanNodeSpec as FallbackSpec

    bridge = StubHubBridge(archive_root=tmp_path / "archive")
    specs = [
        FallbackSpec(
            node_id="mod.root",
            name="mod_root",
            level=0,
            designation="grouping",
            super_node_id=None,
            sub_node_ids=["mod.leaf"],
            definition="Root grouping for sample module.",
            certainty_u=0.95,
            verified_rung0=True,
        ),
        FallbackSpec(
            node_id="mod.leaf",
            name="compute_item",
            level=1,
            designation="code (function)",
            super_node_id="mod.root",
            definition="Compute single verified item.",
            contract_signature="def compute_item(x: int) -> int:",
            certainty_u=0.96,
            verified_rung0=True,
        ),
    ]
    comp = compile_rcg1_planplan_tree(specs, bridge=bridge, plan_subdir="Planning", run_strict_gate=False)
    assert comp["core_count"] == 2 and comp["check_count"] == 2 and comp["progress_count"] == 2

    plan_dir = comp["plan_dir"]
    md_files = list(plan_dir.rglob("*.md"))
    assert len(md_files) >= 6
    for mf in md_files:
        txt = mf.read_text(encoding="utf-8")
        assert "has_core: false" not in txt
        assert "has_core: true" not in txt
        assert "\ninline:" not in txt
        assert not re.search(r"\b(parent|child|sibling|family|ancestor|descendant|orphan|dead|kill)\b", txt, re.I)
        assert not re.search(r"Relational Context Graph|Recursive Call Graph", txt, re.I)

    # Boundary audit over stage_messages.json
    bus = MindLogisticsBus()
    bridge.register_node("@rcg/node/a", {"kind": "code"})
    bridge.register_node("@rcg/ops/wave_queue", {"kind": "ops"})
    env1 = build_reference_envelope(
        sender_module="operations_coordinating",
        receiver_module="code_builder",
        target_ref="@rcg/node/a",
        relation="requests_build",
        intent="implement_node",
        control_ref="@rcg/ops/wave_queue",
        liaison="implementation_liaison",
        bridge=bridge,
    )
    bus.route_logistics_envelope(env1, bridge=bridge)
    bus.record_outer_door_event("m1_entry", "@rcg/node/a")
    bus.record_outer_door_event("m5_exit", "@rcg/node/a")
    msg_json = tmp_path / "stage_messages.json"
    msg_md = tmp_path / "stage_messages_transcript.md"
    bus.export_messages(msg_json)
    bus.export_transcript(msg_md)

    audit_ok = audit_delivery_boundaries(
        bus, m4_llm_calls=0, m5_llm_calls=0, stage_messages_path=msg_json, md_path=msg_md, bridge=bridge
    )
    assert audit_ok.all_boundaries_held is True and audit_ok.m4_llm_calls == 0 and audit_ok.m5_llm_calls == 0

    audit_bad_llm = audit_delivery_boundaries(bus, m4_llm_calls=1, m5_llm_calls=0, bridge=bridge)
    assert audit_bad_llm.all_boundaries_held is False

    # MindsEye telemetry writes @rcg/self/mind/* + .mindseye/meta_runs.jsonl and returns RCGReferenceEnvelope
    m5 = M5FinalDeliveryModule(archive_root=bridge.archive_root)
    tel_env = m5.record_mindseye_telemetry(
        bridge=bridge,
        run_id="run_test_001",
        projected_ledger={"eta_build": 4.0, "eta_debug": 2.0, "buffer": 0.9},
        actual_nodes_built=2,
        actual_repair_rounds=0,
        pass_rate=1.0,
        repair_efficiency=1.0,
    )
    assert_reference_only_envelope(tel_env, bridge=bridge, verify_registered=True)
    assert bridge.has_rcg_ref("@rcg/self/mind")
    assert bridge.has_rcg_ref("@rcg/self/mind/m5_final_delivery")
    ledger_path = bridge.archive_root / ".mindseye" / "meta_runs.jsonl"
    assert ledger_path.is_file() and "run_test_001" in ledger_path.read_text(encoding="utf-8")


# ===========================================================================
# 9. Orchestrator (`mind.orchestrator`)
# ===========================================================================


def test_orchestrator_end_to_end_pipeline_checkpoint_and_post_hoc_grading(tmp_path: Path) -> None:
    archive_dir = tmp_path / "archive"
    run_dir = tmp_path / "run"
    stages_dir = run_dir / "stages"

    bridge = StubHubBridge(archive_root=archive_dir)

    def _pipeline_gen(system: str, prompt: str, _lids: Sequence[str]) -> str:
        # M3A Pass 1 boundary: decompose root package into square_num; leaf square_num has needs_subparts: false
        if "Emit ONLY compact YAML" in system and "module: square_mod" in prompt:
            return """
needs_subparts: true
description: Square utility module exposing square_num.
parts:
  - name: square_num
    kind: function
    needs_subparts: false
    estimated_lines: 6
    description: Compute square of input integer deterministically.
    signature: "def square_num(x: int) -> int:"
    inputs:
      - name: x
        type: int
        description: integer input
    outputs:
      - name: sq
        type: int
        description: squared value
"""
        if "Emit ONLY compact YAML" in system and "parts" in prompt:
            return """
needs_subparts: false
description: Compute square of input integer deterministically.
signature: "def square_num(x: int) -> int:"
inputs:
  - name: x
    type: int
    description: integer input
outputs:
  - name: sq
    type: int
    description: squared value
"""
        # M3A Pass 2 settle
        if "planned_functions:" in prompt:
            return "merge_groups: []\nshared_interfaces: []\n"
        # M3C test authoring
        if "Define IO_CASES" in system:
            return (
                "```python\n"
                "IO_CASES = [\n"
                "    {'fn': 'square_num', 'args': [3], 'kwargs': {}, 'expected': 9},\n"
                "    {'fn': 'square_num', 'args': [-4], 'kwargs': {}, 'expected': 16},\n"
                "]\n"
                "```"
            )
        # M3B synthesis
        return "```python\ndef square_num(x: int) -> int:\n    return x * x\n```"

    backend = StubLatentBackend(_pipeline_gen)
    orchestrator = FiveModulePyramidMind(backend=backend, bridge=bridge)

    spec = """# Square Utility
DEFINE square_num: square_num(x: int) -> int
Rule: square_num must return x * x for any integer x.

```json
[{"fn": "square_num", "args": [2], "expected": 4}]
```
"""
    res = orchestrator.run_five_module_pipeline(
        spec,
        root_name="square_mod",
        required_symbols=["square_num"],
        stage_checkpoint_dir=stages_dir,
        run_dir=run_dir,
    )
    assert res.m5_delivered is True
    assert res.root_verified is True
    assert res.m5_delivery_status == STATUS_VERIFIED_DELIVERED
    assert res.stage_audit["passed"] is True
    assert res.m5_boundary_audit["all_boundaries_held"] is True
    assert res.messages_count >= 6
    assert "def square_num" in res.assembled_code

    # Checkpoint save/restore + spec_sha256 mismatch rejection
    spec_sha = hashlib.sha256(spec.encode("utf-8")).hexdigest()
    orchestrator.checkpoint_and_resume_stage(
        stages_dir=stages_dir,
        stage_name="stage_01_m1",
        spec_sha256=spec_sha,
        mode="save",
        payload={"apex_latent_id": "lat_ckpt_01", "handle_sigs": {"lat_ckpt_01": [0.25] * 64}},
        latent_ids=[],
    )
    resumed = orchestrator.checkpoint_and_resume_stage(
        stages_dir=stages_dir,
        stage_name="stage_01_m1",
        spec_sha256=spec_sha,
        mode="resume",
    )
    assert resumed is not None and resumed["apex_latent_id"] == "lat_ckpt_01"
    assert (
        orchestrator.checkpoint_and_resume_stage(
            stages_dir=stages_dir,
            stage_name="stage_01_m1",
            spec_sha256="wrong_sha",
            mode="resume",
        )
        is None
    )

    # Post-hoc grading refuses m5_delivered=False
    suite_file = tmp_path / "held_out_suite.py"
    suite_file.write_text(
        "def test_sq(mod):\n    assert mod.square_num(5) == 25\n    assert mod.square_num(-2) == 4\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="m5_delivered is False"):
        grade_post_hoc_held_out(
            [{"task_id": "t1", "m5_delivered": False, "assembled_code": res.assembled_code}],
            held_out_suite_ref=str(suite_file),
            run_label="blocked",
            gpu_model="A100-40GB",
            precision_mode="BF16",
        )

    # Post-hoc grading succeeds when m5_delivered=True and emits locked 6-column scoreboard
    grade = grade_post_hoc_held_out(
        [{"task_id": "t1", "m5_delivered": True, "assembled_code": res.assembled_code}],
        held_out_suite_ref=str(suite_file),
        run_label="pillar4-verify",
        gpu_model="A100-40GB",
        precision_mode="BF16",
    )
    assert (grade["passed"], grade["total"], grade["pass_rate"], grade["full"], grade["part"], grade["zero"]) == (
        1,
        1,
        1.0,
        1,
        0,
        0,
    )
    assert "| Run | N | Pass % | Full | Part | Zero |" in grade["markdown_table"]


def test_orchestrator_conflict_and_overrun_escalation_path(tmp_path: Path) -> None:
    archive_dir = tmp_path / "archive_fail"
    run_dir = tmp_path / "run_fail"
    bridge = StubHubBridge(archive_root=archive_dir)

    def _failing_gen(system: str, prompt: str, _lids: Sequence[str]) -> str:
        if "Emit ONLY compact YAML" in system and "module: fail_mod" in prompt:
            return """
needs_subparts: true
description: Failing module exposing wrong_fn.
parts:
  - name: wrong_fn
    kind: function
    needs_subparts: false
    estimated_lines: 6
    description: Compute adjusted integer output from input x.
    signature: "def wrong_fn(x: int) -> int:"
    inputs:
      - name: x
        type: int
        description: integer input
    outputs:
      - name: out
        type: int
        description: adjusted output
"""
        if "Emit ONLY compact YAML" in system and "parts" in prompt:
            return """
needs_subparts: false
description: Compute adjusted integer output from input x.
signature: "def wrong_fn(x: int) -> int:"
inputs:
  - name: x
    type: int
    description: integer input
outputs:
  - name: out
    type: int
    description: adjusted output
"""
        if "planned_functions:" in prompt:
            return "merge_groups: []\nshared_interfaces: []\n"
        if "You are diagnosing" in system:
            return "(1) Root cause: wrong offset.\n(2) Coordinated code changes: return x + 99."
        return "```python\ndef wrong_fn(x: int) -> int:\n    return x + 1\n```"

    backend = StubLatentBackend(_failing_gen)
    m2 = M2OperationsCoordinatingModule()
    m2.update_hidden_eta(base_build=1.0, base_debug=1.0)
    orchestrator = FiveModulePyramidMind(backend=backend, bridge=bridge, m2=m2)

    spec = """# Failing Spec
DEFINE wrong_fn: wrong_fn(x: int) -> int
Rule: wrong_fn must return x * 10.
```json
[{"fn": "wrong_fn", "args": [2], "expected": 20}]
```
"""
    res = orchestrator.run_five_module_pipeline(
        spec,
        root_name="fail_mod",
        required_symbols=["wrong_fn"],
        run_dir=run_dir,
    )
    assert res.m5_delivered is True
    assert res.root_verified is False
    assert res.m5_delivery_status == STATUS_ESCALATED_SOLVED_VS_OPEN
    assert res.delivery_mode == "solved_vs_open_escalation"
    assert res.m5_boundary_audit["all_boundaries_held"] is True
    assert len(res.node_outcomes) >= 1
    assert any(not o.passed for o in res.node_outcomes.values())
