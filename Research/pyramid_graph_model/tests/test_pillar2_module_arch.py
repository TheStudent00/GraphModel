"""Self-contained pytest suite for Pillar 2 (`module_arch`).

Verifies all 33 Pillar 2 PlanPlan CHECK gates using isolated in-memory mocks
(`StubKVBackend`, `StubTwoRCGBridge`, `StubActiveRCGCircuit`) and imports
strictly from `Research.pyramid_graph_model.module_arch` and
`Research.pyramid_graph_model.protocol`.
"""

from __future__ import annotations

import io
import os
import re
import sys
import time
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

_PKG_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_RESEARCH_DIR = Path(os.path.dirname(str(_PKG_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Research.pyramid_graph_model.module_arch import (  # noqa: E402
    CANONICAL_MODULE_IDENTITIES,
    ContextCore,
    CoreFrontDoorBundle,
    LosslessCore,
    LosslessMultiBasisPyramid,
    LosslessPyramidResult,
    LosslessTrinity,
    ServiceCore,
    StateCore,
    format_templated_leaf_section,
    resolve_module_identity,
    slice_half_lapped_sections,
    unified_down_instruction,
    unified_up_instruction,
)
from Research.pyramid_graph_model.module_arch.pyramid import (  # noqa: E402
    _merge_front_door_prior,
)
from Research.pyramid_graph_model.protocol import (  # noqa: E402
    RCGReferenceEnvelope,
    ReferenceOnlyViolationError,
    assert_reference_only_envelope,
    build_reference_envelope,
)


# ---------------------------------------------------------------------------
# In-Memory Pillar 2 Mocks (Zero Legacy / Pillar 0/3/4 Imports)
# ---------------------------------------------------------------------------


@dataclass
class StubKVHandle:
    """In-memory 48-layer KV handle stand-in."""

    latent_id: str
    source_text: str = ""
    tag: str = ""
    sig64: List[float] = field(default_factory=lambda: [0.1] * 64)


class StubKVBackend:
    """In-memory mock KV backend tracking encode/mix batches with error injection."""

    def __init__(self) -> None:
        self._counter = 0
        self.local_handles: Dict[str, StubKVHandle] = {}
        self.encode_calls: List[List[Dict[str, Any]]] = []
        self.mix_calls: List[List[Dict[str, Any]]] = []
        self.encode_batches: int = 0
        self.mix_batches: int = 0
        self.injected_mix_errors: List[Exception] = []
        self.injected_encode_errors: List[Exception] = []

    def register_live_handle(self, latent_id: str, text: str = "live") -> StubKVHandle:
        handle = StubKVHandle(latent_id=latent_id, source_text=text, tag="preloaded")
        self.local_handles[latent_id] = handle
        return handle

    def encode_batch(
        self,
        items: Sequence[Dict[str, Any]],
        max_vecs: int = 0,
    ) -> List[StubKVHandle]:
        del max_vecs
        if self.injected_encode_errors:
            raise self.injected_encode_errors.pop(0)
        batch = [dict(it) for it in items]
        self.encode_batches += 1
        self.encode_calls.append(batch)
        out: List[StubKVHandle] = []
        for it in batch:
            self._counter += 1
            lid = f"enc_{self._counter}"
            h = StubKVHandle(
                latent_id=lid,
                source_text=str(it.get("text", "")),
                tag=str(it.get("tag", "")),
            )
            self.local_handles[lid] = h
            out.append(h)
        return out

    def mix_batch(self, ops: Sequence[Dict[str, Any]]) -> List[StubKVHandle]:
        if self.injected_mix_errors:
            raise self.injected_mix_errors.pop(0)
        batch = [dict(op) for op in ops]
        self.mix_batches += 1
        self.mix_calls.append(batch)
        out: List[StubKVHandle] = []
        for op in batch:
            self._counter += 1
            lid = f"mix_{self._counter}"
            h = StubKVHandle(
                latent_id=lid,
                source_text=str(op.get("role", "")),
                tag=str(op.get("anchor_id", "")),
            )
            self.local_handles[lid] = h
            out.append(h)
        return out


@dataclass
class StubCircuitEdge:
    """In-memory typed RCG edge supporting both attribute and dict-style inspection."""

    src_id: str
    dst_id: str
    edge_type: str
    weight: float = 1.0

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)


class StubActiveRCGCircuit:
    """In-memory ActiveRCGCircuit test double supporting edges and `received_context`."""

    def __init__(self) -> None:
        self.received_context: Dict[str, Any] = {}
        self.edges: List[StubCircuitEdge] = []
        self.headers: Dict[str, Any] = {}
        self.propagate_calls: int = 0

    def register_edge(
        self,
        src_id: str,
        dst_id: str,
        edge_type: str,
        weight: float = 1.0,
    ) -> None:
        for existing in self.edges:
            if (
                existing.src_id == src_id
                and existing.dst_id == dst_id
                and existing.edge_type == edge_type
            ):
                existing.weight = max(float(existing.weight), float(weight))
                return
        self.edges.append(
            StubCircuitEdge(
                src_id=src_id,
                dst_id=dst_id,
                edge_type=edge_type,
                weight=float(weight),
            )
        )

    def get_incident_edges(self, target_ref: str) -> List[StubCircuitEdge]:
        return [
            e
            for e in self.edges
            if e.src_id == target_ref or e.dst_id == target_ref
        ]

    def propagate_messages(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        del args, kwargs
        self.propagate_calls += 1
        delivered = 0
        for edge in self.edges:
            dst = edge.dst_id
            src = edge.src_id
            bucket = self.received_context.setdefault(dst, [])
            if isinstance(bucket, list) and src not in bucket:
                bucket.append(src)
                delivered += 1
        return {"messages_delivered": delivered}


class StubTwoRCGBridge:
    """In-memory TwoRCGBridge test double supporting O(1) deref and `<1 ms` front-door scan."""

    def __init__(self, circuit: Optional[StubActiveRCGCircuit] = None) -> None:
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.circuit = circuit if circuit is not None else StubActiveRCGCircuit()
        self.connector_registry = self.circuit
        self.glossary: List[Dict[str, Any]] = []
        self.front_door_calls: int = 0

    def register_rcg_node(self, node_id: str, record: Dict[str, Any]) -> None:
        self.nodes[node_id] = dict(record)

    def register_node(self, node_id: str, record: Dict[str, Any]) -> None:
        self.nodes[node_id] = dict(record)

    def has_rcg_ref(self, uri: str) -> bool:
        return uri in self.nodes

    def dereference_rcg_refs(self, uris: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return {uri: dict(self.nodes[uri]) for uri in uris if uri in self.nodes}

    def register_glossary_entry(
        self,
        term: str,
        definition: str,
        *,
        latent_id: str = "",
        scope_node_id: str = "@rcg/global",
        certainty_u: float = 0.95,
    ) -> None:
        self.glossary.append(
            {
                "term": term,
                "definition": definition,
                "latent_id": latent_id,
                "scope_node_id": scope_node_id,
                "certainty_u": certainty_u,
            }
        )

    def attach_core_front_door_context(
        self,
        prompt_text: str,
        backend: Any = None,
        *,
        exclude_node_ids: Sequence[str] = (),
        scope_node_id: str = "@rcg/global",
        source_node_id: str = "@rcg/scanner",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del backend, source_node_id, kwargs
        self.front_door_calls += 1
        text = str(prompt_text or "")
        excluded = set(exclude_node_ids or ())
        matched_terms: List[str] = []
        matched_node_ids: List[str] = []
        latent_ids: List[str] = []
        lines: List[str] = []

        for entry in self.glossary:
            term = entry["term"]
            entry_scope = entry.get("scope_node_id", "@rcg/global")
            if entry_scope != "@rcg/global" and entry_scope != scope_node_id:
                continue
            if term in text:
                matched_terms.append(term)
                lines.append(f"- {term}: {entry['definition']}")
                if entry.get("latent_id"):
                    latent_ids.append(entry["latent_id"])

        for nid, rec in self.nodes.items():
            if nid in excluded or bool(rec.get("falsified")):
                continue
            if nid in text:
                matched_node_ids.append(nid)
                note = rec.get("rcg1_spec") or rec.get("summary") or rec.get("definition")
                if note:
                    lines.append(f"- {nid}: {note}")
                lid = rec.get("kv_handle_id") or rec.get("latent_id")
                if lid:
                    latent_ids.append(str(lid))

        prior_block = ""
        if lines:
            prior_block = "--- PRIOR NOTES & DEFINITIONS ---\n" + "\n".join(lines)

        return {
            "matched_glossary_terms": matched_terms,
            "matched_concepts": list(matched_node_ids),
            "matched_node_ids": matched_node_ids,
            "ingested_definitions": [],
            "prior_notes_block": prior_block,
            "latent_ids": latent_ids,
            "elapsed_ms": 0.15,
        }


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="http://stub-colab/mix_batch",
        code=code,
        msg=f"HTTP {code}",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b""),
    )


# ---------------------------------------------------------------------------
# 1. slice_half_lapped_sections (0_5_2_0_0)
# ---------------------------------------------------------------------------


def test_slice_half_lapped_sections_contracts() -> None:
    assert slice_half_lapped_sections("", section_size=480) == [""]
    short = "RULE_1: alpha = 10\n"
    assert slice_half_lapped_sections(short, section_size=480) == [short]

    # Exact half-blocks and 100% character coverage at overlap_ratio=0.5.
    lines = [f"LINE_{i:02d}: payload_value = {1000 + i}\n" for i in range(16)]
    full_text = "".join(lines)
    secs = slice_half_lapped_sections(full_text, section_size=120, overlap_ratio=0.5)
    assert len(secs) >= 3
    for i in range(len(secs) - 1):
        # Second half of secs[i] matches first half of secs[i + 1]
        assert any(
            secs[i].endswith(secs[i + 1][:k]) and k >= 20
            for k in range(1, min(len(secs[i]), len(secs[i + 1])) + 1)
        )
    for line in lines:
        assert any(line in sec for sec in secs)

    # Monster line > section_size splits cleanly without exceeding section_size.
    monster = "X" * 310
    monster_secs = slice_half_lapped_sections(monster, section_size=100, overlap_ratio=0.0)
    assert all(len(s) <= 100 for s in monster_secs)
    assert "".join(monster_secs) == monster

    # High overlap >= 0.99 terminates deterministically and covers 100% of text.
    high_overlap_secs = slice_half_lapped_sections(full_text, section_size=120, overlap_ratio=0.99)
    assert len(high_overlap_secs) >= 2
    for line in lines:
        assert any(line in sec for sec in high_overlap_secs)


# ---------------------------------------------------------------------------
# 2. resolve_module_identity & CANONICAL_MODULE_IDENTITIES (0_5_2_0_1)
# ---------------------------------------------------------------------------


def test_resolve_module_identity_and_purity() -> None:
    expected_keys = (
        "input_analysis",
        "operations_coordinating",
        "code_implementation",
        "laboratory",
        "final_delivery",
        "code_implementation_liaison",
        "laboratory_liaison",
        "final_delivery_liaison",
        "coder_liaison",
        "lab_liaison",
        "output_liaison",
        "node_design",
        "node_implementation",
        "verification",
    )
    for key in expected_keys:
        resolved = resolve_module_identity(key)
        assert resolved.startswith("You are "), f"{key} did not resolve to 'You are ...'"
        assert resolved == CANONICAL_MODULE_IDENTITIES[key]

    assert resolve_module_identity("coder_liaison") == resolve_module_identity("code_implementation_liaison")
    assert resolve_module_identity("lab_liaison") == resolve_module_identity("laboratory_liaison")
    assert resolve_module_identity("output_liaison") == resolve_module_identity("final_delivery_liaison")

    # Dotted tags and passthrough
    assert resolve_module_identity("input_analysis.service") == CANONICAL_MODULE_IDENTITIES["input_analysis"]
    assert resolve_module_identity("code_implementation.node_design") == CANONICAL_MODULE_IDENTITIES["node_design"]
    custom = "You are a specialized verification analyst."
    assert resolve_module_identity(custom) == custom
    assert resolve_module_identity("nonexistent_module_xyz") == ""
    assert resolve_module_identity("") == ""

    # Lexical purity across all registered identities
    banned_re = re.compile(
        r"\b(par" + r"ent|chi" + r"ld|sib" + r"ling|anc" + r"estor|des" + r"cendant|fam" + r"ily|orp" + r"han|ki" + r"ll|de" + r"ad)\b",
        re.IGNORECASE,
    )
    for key, val in CANONICAL_MODULE_IDENTITIES.items():
        assert not banned_re.search(val), f"Banned term in CANONICAL_MODULE_IDENTITIES[{key}]"


# ---------------------------------------------------------------------------
# 3. unified_up_instruction & unified_down_instruction (0_5_2_0_2 & 0_5_2_0_3)
# ---------------------------------------------------------------------------


def test_unified_up_and_down_instructions_canon() -> None:
    up = unified_up_instruction("input_analysis", "local_up_internal")
    assert "local_up_internal" not in up
    for clause in (
        "abstract the provided sections into one dense higher-level technical brief",
        "State exact rules, cross-section couplings, constants, operators, and signatures directly",
        "PRIOR NOTES & DEFINITIONS",
        "Relation to Prior Notes: agrees | conditional special case | contradiction",
        "Needs Verification: none | <note_id> — <short reason>",
    ):
        assert clause in up
    for forbidden_verb in ("summary", "summarize", "summaries"):
        assert forbidden_verb not in up.lower()

    down = unified_down_instruction("code_implementation", "local_down_internal")
    assert "local_down_internal" not in down
    for clause in (
        "update the technical brief for SECTION TO UPDATE using BROADER CONTEXT",
        "apply to, clarify, connect to, reprioritize, or conflict with SECTION TO UPDATE",
        "Conflict:",
        "PRIOR NOTES & DEFINITIONS",
        "Relation to Prior Notes: agrees | conditional special case | contradiction",
        "Needs Verification: none | <note_id> — <short reason>",
    ):
        assert clause in down
    for forbidden_verb in ("summary", "summarize", "summaries"):
        assert forbidden_verb not in down.lower()

    banned_focus = "Check " + "par" + "ent" + " scope"
    with pytest.raises(ValueError):
        unified_up_instruction("input_analysis", focus_note=banned_focus)
    with pytest.raises(ValueError):
        unified_down_instruction("code_implementation", focus_note=banned_focus)


# ---------------------------------------------------------------------------
# 4. format_templated_leaf_section & _merge_front_door_prior (0_5_2_0_4)
# ---------------------------------------------------------------------------


def test_format_templated_leaf_section_and_idempotent_merge() -> None:
    raw_sec = "RULE_A: threshold = 42"
    no_prior = format_templated_leaf_section(raw_sec, 0, 2, "input_analysis", "")
    assert "Section 1 of 2" in no_prior
    assert "PRIOR NOTES & DEFINITIONS" not in no_prior
    assert "--- Section Text ---\nRULE_A: threshold = 42" in no_prior

    pre_hdr = "--- PRIOR NOTES & DEFINITIONS ---\n- TermA: exact rule"
    framed_once = format_templated_leaf_section(raw_sec, 0, 1, "input_analysis", pre_hdr)
    assert framed_once.count("--- PRIOR NOTES & DEFINITIONS ---") == 1
    assert framed_once.count("never silently overwrite") == 1

    # Repeated front-door merges deduplicate lines, headers, and latent_ids in order.
    scan1 = {
        "prior_notes_block": "--- PRIOR NOTES & DEFINITIONS ---\n- TermA: exact rule\n- TermB: second rule",
        "latent_ids": ["lid_2", "lid_1", "lid_2"],
    }
    merged_txt_1, merged_lids_1 = _merge_front_door_prior(pre_hdr, ["lid_0", "lid_1"], scan1)
    assert merged_lids_1 == ["lid_0", "lid_1", "lid_2"]
    assert merged_txt_1.count("--- PRIOR NOTES & DEFINITIONS ---") == 1
    assert merged_txt_1.count("- TermA: exact rule") == 1
    assert "- TermB: second rule" in merged_txt_1

    merged_txt_2, merged_lids_2 = _merge_front_door_prior(merged_txt_1, merged_lids_1, scan1)
    assert merged_txt_2 == merged_txt_1
    assert merged_lids_2 == merged_lids_1
    framed_twice = format_templated_leaf_section(raw_sec, 0, 1, "input_analysis", merged_txt_2)
    assert framed_twice.count("--- PRIOR NOTES & DEFINITIONS ---") == 1
    assert framed_twice.count("never silently overwrite") == 1


# ---------------------------------------------------------------------------
# 5. LosslessPyramidResult (0_5_2_0_5)
# ---------------------------------------------------------------------------


def test_lossless_pyramid_result_isolated_defaults() -> None:
    r1 = LosslessPyramidResult(
        sections=["a"],
        templated_sections=["t_a"],
        basis="2d",
        local_depth_used=0,
        global_depth_used=0,
        section_handles=["h0"],
        local_up_layers=[["h0"]],
        global_up_layers=[["h0"]],
        global_down_layers=[["h0"]],
        local_down_layers=[["h0"]],
        apex_handle="h0",
        leaf_handles=["h0"],
    )
    r2 = LosslessPyramidResult(
        sections=["b"],
        templated_sections=["t_b"],
        basis="2d",
        local_depth_used=0,
        global_depth_used=0,
        section_handles=["h1"],
        local_up_layers=[["h1"]],
        global_up_layers=[["h1"]],
        global_down_layers=[["h1"]],
        local_down_layers=[["h1"]],
        apex_handle="h1",
        leaf_handles=["h1"],
    )
    r1.pairwise_grid_handles[(0, 0)] = "x"
    r1.relevance_gains["0<-0"] = 1.5
    r1.call_counts["encode_raw"] = 1
    assert r2.pairwise_grid_handles == {}
    assert r2.relevance_gains == {}
    assert r2.call_counts == {}
    assert len(r1.leaf_handles) == len(r1.sections)


# ---------------------------------------------------------------------------
# 6. LosslessMultiBasisPyramid (0_5_2_0_6)
# ---------------------------------------------------------------------------


def test_pyramid_invalid_basis_and_build_mix_op() -> None:
    with pytest.raises(ValueError):
        LosslessMultiBasisPyramid(pyramid_basis="invalid_4d_basis")

    pyr = LosslessMultiBasisPyramid(pyramid_basis="2d", recurrent_steps=3)
    h0 = StubKVHandle(latent_id="h_0")
    h1 = StubKVHandle(latent_id="h_1")
    build_op = getattr(pyr, "build_mix_op", None) or pyr._mix_op

    op = build_op("local_up", "instr", [h0, h1], h0, attention_gains=[1, 2.0])
    assert op["max_vecs"] == 0
    assert op["anchor_id"] == "h_0"
    assert op["inputs"] == ["h_0", "h_1"]
    assert op["attention_gains"] == [1.0, 2.0]
    assert all(isinstance(g, float) for g in op["attention_gains"])

    with pytest.raises(ValueError):
        build_op("local_up", "instr", [], h0)
    with pytest.raises(ValueError):
        build_op("local_up", "instr", [h0, h1], h0, attention_gains=[1.0])


def test_chunked_encode_and_mix_524_split_and_400_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    backend = StubKVBackend()
    items = [{"text": f"item_{i}", "tag": f"t_{i}"} for i in range(25)]
    enc_handles = LosslessMultiBasisPyramid._chunked_encode_batch(backend, items, max_chunk_items=12)
    assert len(enc_handles) == 25
    assert [len(c) for c in backend.encode_calls] == [12, 12, 1]

    # HTTP 524 on 2-op mix_batch cleanly binary-splits into two 1-op calls in order.
    backend.injected_mix_errors.append(_http_error(524))
    ops = [
        {"role": "local_up", "instruction": "u", "inputs": [enc_handles[0].latent_id], "anchor_id": enc_handles[0].latent_id, "max_vecs": 0, "recurrent_steps": 1},
        {"role": "local_up", "instruction": "u", "inputs": [enc_handles[1].latent_id], "anchor_id": enc_handles[1].latent_id, "max_vecs": 0, "recurrent_steps": 1},
    ]
    mixed = LosslessMultiBasisPyramid._chunked_mix_batch(backend, ops, max_chunk_ops=2)
    assert len(mixed) == 2
    assert [len(c) for c in backend.mix_calls] == [1, 1]
    assert backend.mix_calls[0][0]["anchor_id"] == enc_handles[0].latent_id
    assert backend.mix_calls[1][0]["anchor_id"] == enc_handles[1].latent_id

    # HTTP 400 fails immediately without splitting or sleeping.
    slept: List[float] = []
    monkeypatch.setattr(time, "sleep", lambda secs: slept.append(secs))
    backend.injected_mix_errors.append(_http_error(400))
    with pytest.raises(urllib.error.HTTPError) as exc_400:
        LosslessMultiBasisPyramid._chunked_mix_batch(backend, ops, max_chunk_ops=2)
    assert exc_400.value.code == 400
    assert slept == []


def test_run_2d_stages_depths_and_l0_anchoring() -> None:
    for n_sec in (1, 2, 3, 4, 5, 8):
        for local_depth in (0, 1, 2):
            backend = StubKVBackend()
            pyr = LosslessMultiBasisPyramid(
                section_size=120,
                local_depth=local_depth,
                overlap_ratio=0.5,
                pyramid_basis="2d",
                module_identity="input_analysis",
                recurrent_steps=2,
            )
            l0_handles = backend.encode_batch([{"text": f"sec_{i}", "tag": f"L0[{i}]"} for i in range(n_sec)])
            counts = {"encode_raw": n_sec, "pairwise_3d": 0, "local_up": 0, "global_up": 0, "global_down": 0, "local_down": 0}
            run_2d = getattr(pyr, "run_2d_stages", None) or pyr._run_2d_stages
            local_up, global_up, global_down, local_down, apex = run_2d(l0_handles, backend, counts)
            assert len(local_down[-1]) == n_sec
            assert apex is not None
            if local_depth == 0:
                assert counts["local_up"] == 0
                assert counts["local_down"] == 0
            if n_sec >= 2 and local_depth >= 1:
                # Every lvl==1 Local Down op anchors directly onto l0_handles[idx].
                last_down_ops = backend.mix_calls[-1] if n_sec == len(backend.mix_calls[-1]) else [
                    op for call in backend.mix_calls for op in call if op["role"] == "local_down"
                ][-n_sec:]
                assert [op["anchor_id"] for op in last_down_ops] == [h.latent_id for h in l0_handles]


def test_run_3d_pairwise_and_forward_paths() -> None:
    sec0 = "RULE_ALPHA: calculate_total returns subtotal plus tax_rate."
    sec1 = "TAX_INFO: calculate_total uses tax_rate = 0.08 on subtotal."
    sec2 = "UNRELATED_NOTE: ocean waves crash gently against coastal cliffs."
    full_text = f"{sec0}\n{sec1}\n{sec2}"

    # anchor_3d
    be_anchor = StubKVBackend()
    pyr_anchor = LosslessMultiBasisPyramid(
        section_size=80,
        local_depth=1,
        overlap_ratio=0.0,
        pyramid_basis="anchor_3d",
        module_identity="code_implementation",
        recurrent_steps=2,
        distractor_sim_threshold=0.18,
    )
    res_anchor = pyr_anchor.forward(full_text, be_anchor)
    assert res_anchor.basis == "anchor_3d"
    assert len(res_anchor.leaf_handles) == len(res_anchor.sections)
    assert res_anchor.elapsed_ms > 0.0
    assert all(k[0] == 0 for k in res_anchor.pairwise_grid_handles)
    assert "0<-1" in res_anchor.relevance_gains
    assert "sec_1" in res_anchor.relevance_gains
    assert res_anchor.relevance_gains["0<-2"] == pytest.approx(0.02)

    # block_3d & directed_3d with distractor damping + final ResNet z=0 anchor skip + stale prior_latent_ids
    for basis in ("block_3d", "directed_3d"):
        be = StubKVBackend()
        live_lid = be.register_live_handle("live_prior_1").latent_id
        bridge = StubTwoRCGBridge()
        bridge.register_glossary_entry("calculate_total", "Computes taxed total", latent_id=live_lid)
        pyr = LosslessMultiBasisPyramid(
            section_size=80,
            local_depth=0,
            overlap_ratio=0.0,
            pyramid_basis=basis,
            module_identity="code_implementation",
            recurrent_steps=2,
            distractor_sim_threshold=0.18,
        )
        res = pyr.forward(
            sec0,
            be,
            prior_latent_ids=[live_lid, "stale_evicted_handle_999"],
            evidence_sections=[sec1, sec2],
            bridge=bridge,
        )
        assert res.basis == basis
        assert res.relevance_gains["0<-0"] >= 1.0
        assert res.relevance_gains["0<-1"] == pytest.approx(0.02)
        assert len(res.leaf_handles) == len(res.sections)
        assert res.elapsed_ms > 0.0
        assert res.call_counts["encode_raw"] == len(res.sections) + 2
        # Final ResNet z=0 anchor skip anchors onto L0[0]
        final_op = be.mix_calls[-1][-1]
        assert final_op["role"] == "local_down"
        assert final_op["anchor_id"] == res.section_handles[0].latent_id
        assert res.section_handles[0].latent_id in final_op["inputs"]


# ---------------------------------------------------------------------------
# 7. CoreFrontDoorBundle & LosslessCore (0_5_2_1)
# ---------------------------------------------------------------------------


def test_core_front_door_bundle_and_lossless_core() -> None:
    b1 = CoreFrontDoorBundle()
    b2 = CoreFrontDoorBundle()
    b1.latent_ids.append("x")
    b1.attention_gains["@rcg/a"] = 1.2
    assert b2.latent_ids == []
    assert b2.attention_gains == {}

    with pytest.raises(ValueError):
        LosslessCore("input_analysis", "invalid_role")

    circuit = StubActiveRCGCircuit()
    bridge = StubTwoRCGBridge(circuit=circuit)
    backend = StubKVBackend()
    backend.register_live_handle("kv_rung0")
    backend.register_live_handle("kv_stale")

    bridge.register_rcg_node(
        "@rcg/evidence/rung0_witness",
        {
            "kind": "witness",
            "source_kind": "lab_counterexample",
            "verified_rung0": True,
            "certainty_u": 1.0,
            "rcg1_spec": "Empirical Rung 0 witness",
            "kv_handle_id": "kv_rung0",
        },
    )
    bridge.register_rcg_node(
        "@rcg/prior/stale_note",
        {
            "kind": "prior",
            "source_kind": "unverified_context",
            "stale": True,
            "upstream_contract_changed": True,
            "disputed": True,
            "certainty_u": 0.28,
            "rcg1_spec": "Stale prior note",
            "kv_handle_id": "kv_stale",
        },
    )

    core = LosslessCore("input_analysis", "context", bridge=bridge, circuit=circuit)

    # Raw payload dict rejected before dereferencing
    with pytest.raises((ValueError, ReferenceOnlyViolationError)):
        core.attach_front_door_and_gains("focus", backend, envelope={"payload": "raw leak"})

    # Unregistered URI raises KeyError when strict_refs=True
    unreg_env = build_reference_envelope(
        "m1",
        "m2",
        "@rcg/evidence/missing_node",
        relation="dispatches",
        intent="ingest_complete",
        verify_registered=False,
    )
    with pytest.raises(KeyError):
        core.attach_front_door_and_gains("focus", backend, envelope=unreg_env, strict_refs=True)

    # Valid envelope resolves in O(1), assigns higher gain to Rung 0 than stale prior
    valid_env = build_reference_envelope(
        "m1",
        "m2",
        "@rcg/evidence/rung0_witness",
        ["@rcg/prior/stale_note"],
        relation="dispatches",
        intent="ingest_complete",
        bridge=bridge,
    )
    bundle = core.attach_front_door_and_gains("Verify witness", backend, envelope=valid_env)
    assert "@rcg/evidence/rung0_witness" in bundle.resolved_refs
    assert "@rcg/prior/stale_note" in bundle.resolved_refs
    assert all(g > 0.0 for g in bundle.attention_gains.values())
    assert (
        bundle.attention_gains["@rcg/evidence/rung0_witness"]
        > bundle.attention_gains["@rcg/prior/stale_note"]
    )

    # commit_and_emit_refs enforces Write-Before-Send (nodes + edges persisted before returning envelope)
    out_env = core.commit_and_emit_refs(
        "code_builder",
        "@rcg/code/module_alpha",
        "requests_build",
        node_writes=[
            {
                "node_id": "@rcg/code/module_alpha",
                "kind": "code",
                "rcg1_spec": "def alpha() -> int: return 1",
                "kv_handle_id": "kv_rung0",
            }
        ],
        connector_edges=[
            ("@rcg/evidence/rung0_witness", "@rcg/code/module_alpha", "specifies", 1.0)
        ],
        propagate=True,
    )
    assert isinstance(out_env, RCGReferenceEnvelope)
    assert bridge.has_rcg_ref("@rcg/code/module_alpha")
    assert any(
        e["src_id"] == "@rcg/evidence/rung0_witness" and e["dst_id"] == "@rcg/code/module_alpha"
        for e in circuit.edges
    )

    # Non-@rcg/ URI fails loudly
    with pytest.raises((ValueError, ReferenceOnlyViolationError)):
        core.commit_and_emit_refs("code_builder", "bad_non_rcg_ref", "requests_build")


# ---------------------------------------------------------------------------
# 8. StateCore (0_5_2_2_0)
# ---------------------------------------------------------------------------


def test_state_core_invariants_transactions_and_digestion() -> None:
    circuit = StubActiveRCGCircuit()
    bridge = StubTwoRCGBridge(circuit=circuit)
    backend = StubKVBackend()

    st = StateCore("operations_coordinating", section_size=200, bridge=bridge, circuit=circuit)
    assert st.pyramid.local_depth == 0
    assert st.pyramid.pyramid_basis == "2d"
    assert st.pyramid.section_size >= 320
    assert st.state_node_id == "@rcg/ops/operations_coordinating/state"

    # Valid update
    ctrl_ref = st.update_working_state(
        add_active_refs=["@rcg/plan/node_a"],
        add_open_work_refs=["@rcg/work/item_1", "@rcg/work/item_2"],
        add_conflict_refs=["@rcg/conflict/c_1"],
        budget_deltas={"step_count": 1},
        status_note="wave 1 active",
    )
    assert ctrl_ref == "@rcg/ops/operations_coordinating/state"
    persisted = bridge.dereference_rcg_refs([ctrl_ref])[ctrl_ref]
    assert persisted["active_node_refs"] == ["@rcg/plan/node_a"]
    assert persisted["budget_counters"]["step_count"] == 1
    assert any(
        e["src_id"] == ctrl_ref and e["dst_id"] == "@rcg/plan/node_a" and e["edge_type"] == "tracks_state"
        for e in circuit.edges
    )

    # Transactional rollback on invalid non-@rcg/ ref or negative monotonic counter
    with pytest.raises(ValueError):
        st.update_working_state(
            add_active_refs=["@rcg/plan/node_b", "not_an_rcg_ref"],
            budget_deltas={"step_count": 1},
        )
    assert st.active_node_refs == ["@rcg/plan/node_a"]
    assert st.budget_counters["step_count"] == 1

    with pytest.raises(ValueError):
        st.update_working_state(
            add_active_refs=["@rcg/plan/node_b"],
            budget_deltas={"gpu_calls_used": -1},
        )
    assert st.active_node_refs == ["@rcg/plan/node_a"]

    # Idempotent close / resolve
    st.update_working_state(
        close_work_refs=["@rcg/work/item_1", "@rcg/work/nonexistent"],
        resolve_conflict_refs=["@rcg/conflict/c_1"],
    )
    assert st.open_work_refs == ["@rcg/work/item_2"]
    assert st.open_conflict_refs == []

    # allow_llm=False -> None with 0 backend calls
    zero_st = StateCore("laboratory", bridge=bridge, circuit=circuit, allow_llm=False)
    assert zero_st.digest_state_handles(backend) is None
    assert backend.encode_batches == 0
    assert backend.mix_batches == 0

    # allow_llm=True -> local_depth_used == 0 and gpu_calls_used increments
    res = st.digest_state_handles(backend)
    assert res is not None
    assert res.local_depth_used == 0
    assert st.budget_counters["gpu_calls_used"] == sum(res.call_counts.values())
    assert st.budget_counters["gpu_calls_used"] > 0


# ---------------------------------------------------------------------------
# 9. ContextCore (0_5_2_2_1)
# ---------------------------------------------------------------------------


def test_context_core_dormancy_received_context_and_fanin_capping() -> None:
    circuit = StubActiveRCGCircuit()
    bridge = StubTwoRCGBridge(circuit=circuit)
    backend = StubKVBackend()

    ctx = ContextCore("code_implementation", bridge=bridge, circuit=circuit, max_active_neighbors=16)
    assert ctx.is_dormant is True
    assert ctx.pyramid.local_depth == 0
    assert ctx.pyramid.pyramid_basis == "2d"

    # Dormant gate keeps 0 GPU calls on idle sentinel
    assert ctx.should_activate(context_text="Context: active.") is False
    dormant_out = ctx.activate_rcg_context(backend, context_text="Context: active.")
    assert dormant_out["dormant"] is True
    assert dormant_out["pyramid_result"] is None
    assert backend.encode_batches == 0
    assert backend.mix_batches == 0
    assert ctx.dormant_steps == 1

    # Wakes on prior_rcg_summary / prior_latent_ids / context_refs / received_context
    assert ctx.should_activate(prior_rcg_summary="Prior note") is True
    assert ctx.should_activate(prior_latent_ids=["l1"]) is True
    assert ctx.should_activate(context_refs=["@rcg/plan/n1"]) is True

    target = "@rcg/code/fn_target"
    bridge.register_rcg_node(target, {"kind": "code", "rcg1_spec": "Target function", "certainty_u": 0.7})
    backend.register_live_handle("kv_rcvd")
    bridge.register_rcg_node(
        "@rcg/evidence/rcvd_witness",
        {
            "kind": "witness",
            "source_kind": "lab_counterexample",
            "verified_rung0": True,
            "certainty_u": 1.0,
            "rcg1_spec": "Witness from upstream",
            "kv_handle_id": "kv_rcvd",
        },
    )
    circuit.received_context[target] = ["@rcg/evidence/rcvd_witness"]
    assert ctx.should_activate(target_ref=target) is True

    awake_out = ctx.activate_rcg_context(backend, target_ref=target)
    assert awake_out["dormant"] is False
    assert awake_out["pyramid_result"].local_depth_used == 0
    assert awake_out["received_context_count"] == 1
    assert "kv_rcvd" in awake_out["latent_ids"]
    assert ctx.is_dormant is False
    assert ctx.awake_steps == 1

    # High fan-in (> 16 neighbors) preserves all Rung 0 witnesses & active conflicts
    fanin_target = "@rcg/code/high_fanin"
    bridge.register_rcg_node(fanin_target, {"kind": "code", "rcg1_spec": "Fan-in target", "certainty_u": 0.6})
    rung0_refs = [f"@rcg/evidence/rung0_{i}" for i in range(4)]
    conflict_refs = [f"@rcg/conflict/c_{i}" for i in range(2)]
    normal_refs = [f"@rcg/note/normal_{i:02d}" for i in range(20)]

    for r in rung0_refs:
        bridge.register_rcg_node(
            r,
            {
                "kind": "witness",
                "source_kind": "lab_counterexample",
                "verified_rung0": True,
                "rung_band": 0,
                "certainty_u": 1.0,
                "rcg1_spec": f"Witness {r}",
            },
        )
        circuit.register_edge(fanin_target, r, "depends_on", 1.0)
    for r in conflict_refs:
        bridge.register_rcg_node(
            r,
            {
                "kind": "conflict",
                "is_conflict": True,
                "certainty_u": 0.5,
                "rcg1_spec": f"Conflict {r}",
            },
        )
        circuit.register_edge(fanin_target, r, "conflicts_with", 1.0)
    for idx, r in enumerate(normal_refs):
        bridge.register_rcg_node(
            r,
            {
                "kind": "prior",
                "certainty_u": 0.25 + 0.02 * idx,
                "rcg1_spec": f"Normal note {idx}",
            },
        )
        circuit.register_edge(fanin_target, r, "co_node_of", 0.5)

    fanin_ctx = ContextCore("code_implementation", bridge=bridge, circuit=circuit, max_active_neighbors=16)
    fanin_ctx.activate_rcg_context(backend, target_ref=fanin_target, context_refs=[fanin_target])
    assert len(fanin_ctx.last_activated_refs) <= 16
    for r in rung0_refs:
        assert r in fanin_ctx.last_activated_refs
    for r in conflict_refs:
        assert r in fanin_ctx.last_activated_refs


# ---------------------------------------------------------------------------
# 10. ServiceCore & LosslessTrinity (0_5_2_2_2)
# ---------------------------------------------------------------------------


def test_service_core_and_lossless_trinity_orchestration() -> None:
    backend = StubKVBackend()
    circuit = StubActiveRCGCircuit()
    bridge = StubTwoRCGBridge(circuit=circuit)

    # allow_llm=False blocks neural ServiceCore and LosslessTrinity.step with 0 GPU calls
    zero_svc = ServiceCore("laboratory", allow_llm=False)
    with pytest.raises(RuntimeError):
        zero_svc.execute_service_step("Verify x", backend)
    zero_trinity = LosslessTrinity("final_delivery", allow_llm=False)
    with pytest.raises(RuntimeError):
        zero_trinity.step("Assemble delivery", backend)
    assert backend.encode_batches == 0
    assert backend.mix_batches == 0

    # Liaison local_depth=0
    liaison = ServiceCore("code_implementation_liaison", local_depth=0, bridge=bridge, circuit=circuit)
    assert liaison.pyramid.local_depth == 0

    # Priority merge of prior/context/state latent IDs and commit_node_id persistence
    for lid in ("p1", "c1", "s1"):
        backend.register_live_handle(lid)
    svc = ServiceCore("code_implementation", local_depth=1, bridge=bridge, circuit=circuit)
    svc_res = svc.execute_service_step(
        "def impl() -> int:\n    return 1\n",
        backend,
        prior_latent_ids=["p1", "c1"],
        context_latent_ids=["c1", "s1"],
        state_latent_ids=["s1"],
        commit_node_id="@rcg/code/impl_committed",
    )
    assert svc_res.apex_handle is not None
    deref = bridge.dereference_rcg_refs(["@rcg/code/impl_committed"])
    assert deref["@rcg/code/impl_committed"]["apex_handle"].latent_id == svc_res.apex_handle.latent_id

    # LosslessTrinity lexical purity check at init
    with pytest.raises(ValueError):
        LosslessTrinity("bad " + "par" + "ent" + " module")

    # LosslessTrinity.step idle -> context_dormant=True, core_results['context'] is None
    trinity = LosslessTrinity(
        "code_implementation",
        section_size=360,
        local_depth=1,
        pyramid_basis="2d",
        bridge=bridge,
        circuit=circuit,
    )
    assert trinity.state.pyramid.local_depth == 0
    assert trinity.context.pyramid.local_depth == 0
    assert trinity.service.pyramid.local_depth == 1

    idle_out = trinity.step("Plain local service specification without glossary hits.", backend)
    assert idle_out["module_name"] == "code_implementation"
    assert idle_out["context_dormant"] is True
    assert idle_out["core_results"]["context"] is None
    assert idle_out["core_results"]["state"] is not None
    assert idle_out["core_results"]["service"] is not None

    # Raw-payload envelope raises ValueError with 0 backend calls
    enc_before = backend.encode_batches
    mix_before = backend.mix_batches
    with pytest.raises((ValueError, ReferenceOnlyViolationError)):
        trinity.step("Service text", backend, envelope={"code": "raw leak"})
    assert backend.encode_batches == enc_before
    assert backend.mix_batches == mix_before

    # Matched glossary / received_context wakes ContextCore (context_dormant=False)
    backend.register_live_handle("kv_gloss_1")
    bridge.register_glossary_entry(
        "CanonTermAlpha",
        "Must stay strictly monotonic.",
        latent_id="kv_gloss_1",
    )
    target_uri = "@rcg/plan/target_awake"
    bridge.register_rcg_node(target_uri, {"kind": "plan", "rcg1_spec": "Target plan", "certainty_u": 0.9})
    env_awake = build_reference_envelope(
        "m2",
        "m3",
        target_uri,
        relation="requests_build",
        intent="implement_node",
        bridge=bridge,
    )
    awake_out = trinity.step(
        "Implement CanonTermAlpha safely.",
        backend,
        envelope=env_awake,
    )
    assert awake_out["context_dormant"] is False
    assert awake_out["core_results"]["context"] is not None
    assert "service" in awake_out["front_door_scans"]


# ---------------------------------------------------------------------------
# 11. Static Lexical & Zero-Drift Audit Across All 7 Files in module_arch/
# ---------------------------------------------------------------------------


def test_static_lexical_purity_and_zero_rcg_drift_audit() -> None:
    module_arch_dir = _PKG_DIR / "module_arch"
    expected_files = [
        module_arch_dir / "__init__.py",
        module_arch_dir / "pyramid.py",
        module_arch_dir / "core.py",
        module_arch_dir / "trinity" / "__init__.py",
        module_arch_dir / "trinity" / "state_core.py",
        module_arch_dir / "trinity" / "context_core.py",
        module_arch_dir / "trinity" / "service_core.py",
    ]
    drifted_expansions = (
        "Relational " + "Context Graph",
        "Relational " + "Concept Graph",
        "Research " + "Context Graph",
        "Recursive " + "Call Graph",
    )
    banned_words_re = re.compile(
        r"\b("
        + "|".join(
            [
                "par" + "ent",
                "par" + "ents",
                "chi" + "ld",
                "chi" + "ldren",
                "sib" + "ling",
                "sib" + "lings",
                "anc" + "estor",
                "anc" + "estors",
                "des" + "cendant",
                "des" + "cendants",
                "cou" + "sin",
                "cou" + "sins",
                "fam" + "ily",
                "fam" + "ilies",
                "orp" + "han",
                "orp" + "hans",
                "de" + "ad",
                "di" + "e",
                "di" + "es",
                "di" + "ed",
                "ki" + "ll",
                "ki" + "lls",
                "ki" + "lled",
            ]
        )
        + r")\b",
        re.IGNORECASE,
    )

    _lexical_guard_def_re = re.compile(
        r"_FORBIDDEN_LEXICAL_RE\s*=\s*re\.compile\([\s\S]*?re\.IGNORECASE,?\s*\)"
    )

    for path in expected_files:
        assert path.is_file(), f"Missing expected Pillar 2 file: {path}"
        content = path.read_text(encoding="utf-8")
        for drifted in drifted_expansions:
            assert drifted.lower() not in content.lower(), (
                f"Drifted RCG expansion {drifted!r} found in {path.name}"
            )
        scrubbed = _lexical_guard_def_re.sub("", content)
        match = banned_words_re.search(scrubbed)
        assert match is None, (
            f"Banned socio-familial/mortal term {match.group(0)!r} found in {path}"
        )
