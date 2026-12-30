"""Dedicated M3C Test Authoring Sub-Module inside M3 (Coder).

Authors behavioral Python test suites (`IO_CASES` and/or `def test_*():`) from
live 48-layer latent section handles (zero raw re-projection in live pipeline)
or raw specification sections in standalone mode, using a plain-English
Service Core Pyramid paired with `LosslessTrinity` State and Context cores.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_THIS_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rcg_epistemic_engine as rcg_ee  # noqa: E402
from Research.pyramid_graph_model.general_lab_verifier import (  # noqa: E402
    _clean_synthesized_test_code, _deduplicate_io_cases_code, _extract_fenced_python,
    _io_cases_diversity_stats, _is_valid_test_suite_ast, _salvage_truncated_test_suite,
    _spec_attr, _worked_examples_to_io_cases, is_component_class_node,
    is_exception_node, is_internal_helper_node,
)
from Research.pyramid_graph_model.lossless_trinity_pyramid import (  # noqa: E402
    LosslessMultiBasisPyramid, LosslessTrinity,
)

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
    "'fn', 'args', 'kwargs', and 'expected' or string 'expected_exc' (such as 'ValueError'), "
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
for _tpl_name, _tpl_text in (
    ("m3c_up_instruction", _UP_INSTRUCTION), ("m3c_down_instruction", _DOWN_INSTRUCTION),
    ("m3c_emit_system", _EMIT_SYSTEM), ("m3c_retry_duplicate", _RETRY_DUPLICATE_NOTE),
    ("m3c_retry_syntax", _RETRY_SYNTAX_NOTE),
):
    rcg_ee.assert_lexical_purity(_tpl_text, context_label=_tpl_name)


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

    def to_dict(self) -> Dict[str, Any]:
        """Serialize test suite artifact into a JSON-friendly dictionary."""
        return asdict(self)


def _handle_id(handle: Any) -> str:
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
    parts = [p for p in (
        "\n".join(imports) if imports else "",
        ("IO_CASES = [\n    " + ",\n    ".join(io_elts) + ",\n]") if io_elts else "",
        "\n\n".join(body_blocks) if body_blocks else "",
    ) if p.strip()]
    combined = "\n\n".join(parts).strip()
    return (combined + "\n") if (combined and _is_valid_test_suite_ast(combined)) else (max(valid_slices, key=len) + "\n")


class M3CTestAuthorPyramid:
    """Dedicated M3C test authoring engine reusing LosslessTrinity State & Context cores."""

    def __init__(self, *, max_retries: int = 1, recurrent_steps: int = 2, section_size: int = 480) -> None:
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
    def _filter_live_handles(candidate_ids: Sequence[str], backend: Any, *, has_raw_fallback: bool = False) -> List[str]:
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
    def _apply_front_door(prompt_text: str, bridge: Any, backend: Any) -> Tuple[str, List[str], List[str]]:
        """Invoke universal <1 ms front-door glossary/note scanner if available on bridge."""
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
                hits = list(dict.fromkeys(
                    (str(x.get("term") or x.get("name") or "") if isinstance(x, dict) else str(x)).strip()
                    for x in raw_hits
                    if (str(x.get("term") or x.get("name") or "") if isinstance(x, dict) else str(x)).strip()
                ))
                out_prompt = enriched or (f"{prior}\n\n{prompt_text}" if prior else prompt_text)
                return out_prompt, lids, hits
        scan_fn = getattr(bridge, "scan_input_glossary_and_rcg_matches", None)
        if callable(scan_fn):
            scan = scan_fn(prompt_text, backend=backend)
            if isinstance(scan, dict):
                matches = [m for m in (scan.get("glossary_matches") or ()) if isinstance(m, dict) and m.get("term")]
                hits = [str(m["term"]).strip() for m in matches]
                prior = ("Key definitions:\n" + "\n".join(f"- {m['term']}: {m.get('definition', '')}" for m in matches)) if matches else ""
                lids = _dedup_ids([str(x) for x in (scan.get("latent_ids") or ())])
                return (f"{prior}\n\n{prompt_text}" if prior else prompt_text), lids, hits
        return prompt_text, [], []

    @staticmethod
    def _build_emit_prompt(
        task_spec: str, target_node: Any, co_node_specs: Sequence[Any], *,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        forbidden_symbols: Sequence[str] = (), section_focus: str = "",
        slice_index: Optional[int] = None, total_slices: Optional[int] = None,
    ) -> str:
        t_info = {
            "name": _spec_attr(target_node, "name", ""), "kind": _spec_attr(target_node, "kind", ""),
            "signature": _spec_attr(target_node, "signature", "") or _spec_attr(target_node, "contract_signature", ""),
            "inputs": _spec_attr(target_node, "inputs", []), "outputs": _spec_attr(target_node, "outputs", []),
            "dependencies": _spec_attr(target_node, "dependencies", []),
            "description": _spec_attr(target_node, "summary", "") or _spec_attr(target_node, "definition", ""),
        }
        related = [
            {
                "name": _spec_attr(c, "name", ""), "kind": _spec_attr(c, "kind", ""),
                "signature": _spec_attr(c, "signature", "") or _spec_attr(c, "contract_signature", ""),
                "description": _spec_attr(c, "summary", "") or _spec_attr(c, "definition", ""),
            }
            for c in co_node_specs if str(_spec_attr(c, "name", "") or "").strip()
        ]
        forb = [str(s).strip() for s in forbidden_symbols if str(s).strip()]
        parts: List[str] = []
        if not is_internal_helper_node(target_node) and str(task_spec or "").strip():
            parts.append(f"SPECIFICATION:\n{str(task_spec).strip()}")
        if section_focus.strip():
            lbl = f"SECTION FOCUS ({slice_index + 1}/{total_slices})" if slice_index is not None and total_slices else "SECTION FOCUS"
            parts.append(f"{lbl}:\n{section_focus.strip()}")
        parts.append(f"TARGET:\n{json.dumps(t_info, indent=2, default=str)}")
        if related:
            parts.append(f"RELATED ITEMS:\n{json.dumps(related, indent=2, default=str)}")
        if worked_examples:
            parts.append(f"PROVIDED EXAMPLES:\n{json.dumps(list(worked_examples), indent=2, default=str)}")
        if forb:
            parts.append(f"Do not call or reference these later-stage functions yet: {', '.join(forb)}.")
        target_name = str(t_info["name"] or "").strip() or "target"
        target_sig = str(t_info["signature"] or target_name).strip()
        parts.append(
            f"Write Python unit tests ONLY for {target_name} ({target_sig}); "
            f"every test must target {target_name} directly and never test a different function name."
        )
        parts.append("Emit only a concise ```python ... ``` block containing 5 to 8 short IO_CASES dicts and 1 to 2 compact def test_*(): functions.")
        return "\n\n".join(parts)

    def _emit_single_slice(self, prompt_text: str, latent_ids: Sequence[str], backend: Any, bridge: Any) -> Tuple[str, List[str], List[str]]:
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
            cand = _clean_synthesized_test_code(_extract_fenced_python(txt))
            valid = cand if _is_valid_test_suite_ast(cand) else ""
            if not valid:
                salvaged = _salvage_truncated_test_suite(cand)
                if salvaged and _is_valid_test_suite_ast(salvaged):
                    valid = salvaged
            if valid:
                raw_n, uniq_n, has_other = _io_cases_diversity_stats(valid)
                if raw_n >= 4 and not has_other and (uniq_n < 3 or (uniq_n / raw_n) < 0.6) and attempt < self.max_retries:
                    retry_note = _RETRY_DUPLICATE_NOTE
                    continue
                return (_deduplicate_io_cases_code(valid) if raw_n > uniq_n else valid), lids, fd_hits
            retry_note = _RETRY_SYNTAX_NOTE
        return "", lids, fd_hits

    def _run_service_core_pyramid(self, section_ids: Sequence[str], backend: Any) -> Tuple[List[str], int]:
        """Fold >1 section handles upward in O(log N) rounds, then push apex down to leaves."""
        cur, upward_levels = list(section_ids), 0
        while len(cur) > 1:
            ops = [
                {"role": "up", "instruction": _UP_INSTRUCTION, "inputs": [cur[i], cur[i + 1]],
                 "anchor_id": cur[i], "max_vecs": 0, "recurrent_steps": self.recurrent_steps}
                for i in range(0, len(cur) - 1, 2)
            ]
            carry = [cur[-1]] if len(cur) % 2 == 1 else []
            cur = [_handle_id(h) for h in LosslessMultiBasisPyramid._chunked_mix_batch(backend, ops, max_chunk_ops=2)] + carry
            upward_levels += 1
        global_apex_id = cur[0]
        down_ops = [
            {"role": "down", "instruction": _DOWN_INSTRUCTION, "inputs": [global_apex_id, sec_id],
             "anchor_id": sec_id, "max_vecs": 0, "recurrent_steps": self.recurrent_steps}
            for sec_id in section_ids
        ]
        down_handles = LosslessMultiBasisPyramid._chunked_mix_batch(backend, down_ops, max_chunk_ops=2)
        return [_handle_id(h) or sec_id for h, sec_id in zip(down_handles, section_ids)], upward_levels

    def author_tests_for_node(
        self, task_spec: str, target_node: Any, *, backend: Any = None, bridge: Any = None,
        co_node_specs: Sequence[Any] = (), worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
        section_latent_ids: Sequence[str] = (), spec_sections: Sequence[str] = (),
        grounding_latent_ids: Sequence[str] = (), forbidden_symbols: Sequence[str] = (),
        allow_helper_synthesis: bool = False, force_regenerate: bool = False,
    ) -> M3CTestSuiteArtifact:
        """Author behavioral unit tests for a single target node using M3C."""
        node_id = str(_spec_attr(target_node, "node_id", "") or "")
        node_name = str(_spec_attr(target_node, "name", "") or "").strip() or "node"
        if is_exception_node(target_node) or is_component_class_node(target_node):
            return M3CTestSuiteArtifact(node_id=node_id, node_name=node_name, test_code="", source="skipped_structural_node")
        if is_internal_helper_node(target_node) and not worked_examples and not allow_helper_synthesis:
            return M3CTestSuiteArtifact(node_id=node_id, node_name=node_name, test_code="", source="skipped_internal_helper")

        key_blob = json.dumps({
            "spec": str(task_spec or ""), "name": node_name,
            "sig": str(_spec_attr(target_node, "signature", "") or _spec_attr(target_node, "contract_signature", "") or ""),
            "co": [str(_spec_attr(c, "name", "") or "") for c in co_node_specs], "wx": list(worked_examples or ()),
            "sec_ids": list(section_latent_ids), "secs": list(spec_sections),
            "forb": sorted(str(x) for x in forbidden_symbols), "helper": bool(allow_helper_synthesis),
        }, sort_keys=True, default=repr)
        cache_key = hashlib.sha256(key_blob.encode("utf-8")).hexdigest()[:24]
        if not force_regenerate and cache_key in self._test_cache:
            return self._test_cache[cache_key]

        if backend is None or not callable(getattr(backend, "generate", None)):
            wx_code = _worked_examples_to_io_cases(node_name, worked_examples or ()) if worked_examples else ""
            art = M3CTestSuiteArtifact(node_id=node_id, node_name=node_name, test_code=wx_code, source="worked_examples" if wx_code else "no_backend")
            if wx_code:
                self._test_cache[cache_key] = art
            return art

        raw_secs = [str(s) for s in spec_sections if str(s or "").strip()]
        live_sec_ids = self._filter_live_handles(section_latent_ids, backend, has_raw_fallback=bool(raw_secs))
        live_grounding_ids = self._filter_live_handles(grounding_latent_ids, backend)
        reprojected = 0
        if not live_sec_ids:
            encode_texts = raw_secs or ([str(task_spec).strip()] if str(task_spec or "").strip() else [node_name])
            enc_fn = getattr(backend, "encode_batch", None)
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
        used_pyramid = len(live_sec_ids) > 1 and callable(getattr(backend, "mix_batch", None))
        leaf_ids, upward_levels = self._run_service_core_pyramid(live_sec_ids, backend) if used_pyramid else (list(live_sec_ids), 0)

        slice_codes, all_lids, all_hits = [], [], []
        total_slices = len(leaf_ids)
        for idx, (leaf_id, sec_hint) in enumerate(zip(leaf_ids, slice_texts)):
            prompt_txt = self._build_emit_prompt(
                task_spec, target_node, co_node_specs, worked_examples=worked_examples,
                forbidden_symbols=forbidden_symbols, section_focus=sec_hint,
                slice_index=idx if total_slices > 1 else None, total_slices=total_slices if total_slices > 1 else None,
            )
            code, used_lids, hits = self._emit_single_slice(prompt_txt, [leaf_id, *live_grounding_ids], backend, bridge)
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
            node_id=node_id, node_name=node_name, test_code=combined_code, source=source,
            used_pyramid=used_pyramid, upward_levels=upward_levels, slice_count=total_slices,
            reprojected_raw_sections=reprojected, front_door_glossary_hits=list(dict.fromkeys(all_hits)),
            latent_ids_used=_dedup_ids(all_lids),
        )
        if combined_code:
            self._test_cache[cache_key] = artifact
            spec_digest = hashlib.sha256(str(task_spec or "").encode("utf-8")).hexdigest()[:16]
            self._node_suite_cache[f"{spec_digest}::{node_name}"] = artifact
        return artifact

    def author_tests_for_module(
        self, task_spec: str, target_nodes: Sequence[Any], *, backend: Any = None, bridge: Any = None,
        worked_examples: Optional[Sequence[Dict[str, Any]]] = None, section_latent_ids: Sequence[str] = (),
        spec_sections: Sequence[str] = (), grounding_latent_ids: Sequence[str] = (),
        force_regenerate: bool = False,
    ) -> M3CTestSuiteArtifact:
        """Author module-level integration tests across all target nodes."""
        nodes_list = list(target_nodes or ())
        non_root = [
            n for n in nodes_list
            if str(_spec_attr(n, "kind", "") or "").lower() != "package" and int(_spec_attr(n, "level", 1) or 0) > 0
        ]
        eff_nodes = non_root or nodes_list
        testable = [
            n for n in eff_nodes
            if not is_exception_node(n)
            and not is_component_class_node(n)
            and (not is_internal_helper_node(n) or worked_examples)
        ]
        if not testable:
            primary_node = next(
                (n for n in eff_nodes if not is_exception_node(n) and not is_component_class_node(n)),
                eff_nodes[0] if eff_nodes else {"node_id": "module::root", "name": "module"},
            )
            testable = [primary_node]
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
                        task_spec, tn, backend=backend, bridge=bridge, co_node_specs=eff_nodes,
                        worked_examples=worked_examples, section_latent_ids=tn_sec_ids,
                        spec_sections=tn_spec_secs, grounding_latent_ids=grounding_latent_ids,
                        allow_helper_synthesis=(len(testable) == 1), force_regenerate=force_regenerate,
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
