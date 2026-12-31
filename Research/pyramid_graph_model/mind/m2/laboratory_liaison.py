"""M2 Laboratory Liaison (`local_depth=0`, `[0_5_4_1_2]`).

Bridges `M2` wave scheduling with strictly zero-LLM `M4` (`laboratory`) using
only validated `RCGReferenceEnvelope` packets pointing to candidate code,
`M3C` test suites, and `M1`-isolated `@rcg/input_analysis/data/*` fixtures.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_FILE = os.path.abspath(__file__)
_M2_DIR = Path(os.path.dirname(_THIS_FILE))
_MIND_DIR = Path(os.path.dirname(str(_M2_DIR)))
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
    from ...protocol import (  # noqa: E402
        INVALID_RCG_URI,
        RCGReferenceEnvelope,
        ReferenceOnlyViolationError,
        UNREGISTERED_RCG_REF,
        assert_reference_only_envelope,
        build_reference_envelope,
    )
else:
    try:
        from protocol import (  # type: ignore[no-redef] # noqa: E402
            INVALID_RCG_URI,
            RCGReferenceEnvelope,
            ReferenceOnlyViolationError,
            UNREGISTERED_RCG_REF,
            assert_reference_only_envelope,
            build_reference_envelope,
        )
    except ImportError:
        from ...protocol import (  # noqa: E402
            INVALID_RCG_URI,
            RCGReferenceEnvelope,
            ReferenceOnlyViolationError,
            UNREGISTERED_RCG_REF,
            assert_reference_only_envelope,
            build_reference_envelope,
        )

try:  # noqa: E402
    import rcg_epistemic_engine as rcg_ee
except ImportError:  # pragma: no cover - standalone stub fallback
    rcg_ee = None  # type: ignore[assignment]

try:  # noqa: E402
    from ...module_arch import LosslessMultiBasisPyramid
except ImportError:
    try:
        from Research.pyramid_graph_model.module_arch import LosslessMultiBasisPyramid  # type: ignore[no-redef]
    except ImportError:
        try:
            from module_arch import LosslessMultiBasisPyramid  # type: ignore[import-not-found,no-redef]
        except ImportError:
            try:
                from Research.pyramid_graph_model.lossless_trinity_pyramid import (  # type: ignore[no-redef]
                    LosslessMultiBasisPyramid,
                )
            except ImportError:
                try:
                    from lossless_trinity_pyramid import LosslessMultiBasisPyramid  # type: ignore[no-redef]
                except ImportError:  # pragma: no cover - standalone stub fallback
                    LosslessMultiBasisPyramid = None  # type: ignore[assignment,misc]

_FALLBACK_FORBIDDEN_LEXICAL_RE = re.compile(
    r"\b(parent|parents|child|children|sibling|siblings|ancestor|ancestors|"
    r"descendant|descendants|cousin|cousins|family|families|orphan|orphans|"
    r"dead|die|dies|died|kill|kills|killed)\b",
    re.IGNORECASE,
)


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


def _ensure_refs_registered(bridge: Any, uris: Sequence[str], *, field_map: Dict[str, str]) -> None:
    if bridge is None:
        return
    if hasattr(bridge, "dereference_rcg_refs") and callable(bridge.dereference_rcg_refs):
        resolved = bridge.dereference_rcg_refs(tuple(uris))
        for uri in uris:
            if uri not in resolved or resolved[uri] is None:
                raise ReferenceOnlyViolationError(
                    f"Unregistered RCG URI in Hub: {uri}",
                    violation_code=UNREGISTERED_RCG_REF,
                    offending_field=field_map.get(uri, "ref_ids"),
                    offending_value_preview=uri,
                    sender_module="operations_coordinating",
                    receiver_module="laboratory",
                )
        return
    if hasattr(bridge, "has_rcg_ref") and callable(bridge.has_rcg_ref):
        for uri in uris:
            if not bridge.has_rcg_ref(uri):
                raise ReferenceOnlyViolationError(
                    f"Unregistered RCG URI in Hub: {uri}",
                    violation_code=UNREGISTERED_RCG_REF,
                    offending_field=field_map.get(uri, "ref_ids"),
                    offending_value_preview=uri,
                    sender_module="operations_coordinating",
                    receiver_module="laboratory",
                )
        return
    circuit = getattr(bridge, "circuit", None)
    headers = getattr(circuit, "headers", None)
    vault = getattr(bridge, "vault", None)
    v_headers = getattr(vault, "headers", None)
    nodes = getattr(bridge, "nodes", None)
    for uri in uris:
        found = (
            (isinstance(headers, dict) and uri in headers)
            or (isinstance(v_headers, dict) and uri in v_headers)
            or (isinstance(nodes, dict) and uri in nodes)
        )
        if not found:
            raise ReferenceOnlyViolationError(
                f"Unregistered RCG URI in Hub: {uri}",
                violation_code=UNREGISTERED_RCG_REF,
                offending_field=field_map.get(uri, "ref_ids"),
                offending_value_preview=uri,
                sender_module="operations_coordinating",
                receiver_module="laboratory",
            )


class _FallbackZeroDepthPyramid:
    """Minimal local_depth=0 Global-Up/Down fallback when Pillar 2 is absent."""

    def __init__(self, *, module_identity: str = "operations_coordinating.lab_liaison") -> None:
        self.local_depth = 0
        self.module_identity = module_identity

    def forward(self, text: str, backend: Any, **kwargs: Any) -> Any:
        del kwargs
        if hasattr(backend, "encode_batch"):
            encoded = backend.encode_batch(
                [{"text": text, "tag": f"{self.module_identity}.L0[0]"}],
                max_vecs=0,
            )
            h0 = encoded[0]
            lid = str(getattr(h0, "latent_id", None) if not isinstance(h0, dict) else h0.get("latent_id"))
            handle = SimpleNamespace(latent_id=lid)
        else:
            lid = f"liaison_m4_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:10]}"
            handle = SimpleNamespace(latent_id=lid)
        return SimpleNamespace(
            local_depth_used=0,
            apex_handle=handle,
            leaf_handles=[handle],
        )


def _project_local_depth_zero(pyramid: Any, brief: str, backend: Any, bridge: Any) -> str:
    if hasattr(backend, "encode_batch") and hasattr(backend, "mix_batch"):
        l_res = pyramid.forward(brief, backend, bridge=bridge)
    elif isinstance(pyramid, _FallbackZeroDepthPyramid):
        l_res = pyramid.forward(brief, backend, bridge=bridge)
    else:
        l_res = _FallbackZeroDepthPyramid(
            module_identity=getattr(pyramid, "module_identity", "operations_coordinating.lab_liaison")
        ).forward(brief, backend, bridge=bridge)
    if int(getattr(l_res, "local_depth_used", 0)) != 0:
        raise ValueError(
            f"LaboratoryLiaison violated local_depth==0 invariant: {l_res.local_depth_used}"
        )
    return str(l_res.apex_handle.latent_id)


def _extract_blame_refs(resp_env: RCGReferenceEnvelope, bridge: Any) -> List[str]:
    blames: List[str] = []
    seen = set()
    for ref in resp_env.ref_ids:
        if ref.startswith("@rcg/lab/blame/") or "blame" in ref.lower():
            if ref not in seen:
                seen.add(ref)
                blames.append(ref)
    if resp_env.relation == "routes_blame":
        for ref in resp_env.ref_ids:
            if ref not in seen:
                seen.add(ref)
                blames.append(ref)

    reg = getattr(bridge, "connector_registry", None)
    if reg is not None:
        bindings = getattr(reg, "bindings", None)
        if isinstance(bindings, list):
            for b in bindings:
                cid = str(getattr(b, "connector_id", ""))
                if cid.endswith("/blames_sub_node") or cid == "blames_sub_node":
                    dst = str(getattr(b, "dst_node_id", ""))
                    if dst and dst not in seen:
                        seen.add(dst)
                        blames.append(dst)
        elif isinstance(reg, dict):
            for edges in reg.values():
                if not isinstance(edges, (list, tuple)):
                    continue
                for e in edges:
                    if isinstance(e, dict) and e.get("relation") == "blames_sub_node":
                        dst = str(e.get("target") or e.get("dst_node_id") or "")
                        if dst and dst not in seen:
                            seen.add(dst)
                            blames.append(dst)
    return blames


class LaboratoryLiaison:
    """Dedicated `local_depth=0` M2 -> M4 (`laboratory`) reference-only liaison."""

    def __init__(
        self,
        *,
        section_size: int = 480,
        local_depth: int = 0,
        pyramid_basis: str = "2d",
        module_identity: str = "operations_coordinating.lab_liaison",
        recurrent_steps: int = 2,
    ) -> None:
        if int(local_depth) != 0:
            raise ValueError(
                f"LaboratoryLiaison requires local_depth == 0, got {local_depth}"
            )
        self.local_depth = 0
        self.pyramid_basis = str(pyramid_basis)
        self.module_identity = str(module_identity)
        self.recurrent_steps = max(1, int(recurrent_steps))
        if LosslessMultiBasisPyramid is not None:
            self.pyramid = LosslessMultiBasisPyramid(
                section_size=int(section_size),
                local_depth=0,
                pyramid_basis=self.pyramid_basis,
                module_identity=self.module_identity,
                recurrent_steps=self.recurrent_steps,
                tag_prefix="operations_coordinating.lab_liaison",
            )
        else:  # pragma: no cover - standalone fallback
            self.pyramid = _FallbackZeroDepthPyramid(module_identity=self.module_identity)

    def dispatch_m4_reference_envelope(
        self,
        *,
        bridge: Any,
        backend: Any,
        candidate_ref: str,
        test_refs: Sequence[str] = (),
        data_refs: Sequence[str] = (),
        control_ref: Optional[str] = "@rcg/ops/wave_queue",
        logistics_bus: Any = None,
        lab_executor: Optional[Callable[[RCGReferenceEnvelope], Any]] = None,
    ) -> Dict[str, Any]:
        """Assemble reference-only M4 verification envelope, dispatch, and validate response."""
        for d_ref in data_refs:
            if not isinstance(d_ref, str) or not d_ref.startswith("@rcg/input_analysis/data/"):
                raise ReferenceOnlyViolationError(
                    "data_refs must use canonical @rcg/input_analysis/data/* prefix",
                    violation_code=INVALID_RCG_URI,
                    offending_field="data_refs",
                    offending_value_preview=repr(d_ref),
                    sender_module="operations_coordinating",
                    receiver_module="laboratory",
                )

        merged_refs = tuple(dict.fromkeys((*test_refs, *data_refs)))

        field_map: Dict[str, str] = {str(candidate_ref): "target_ref"}
        for r in merged_refs:
            field_map.setdefault(str(r), "ref_ids")
        check_uris = [str(candidate_ref), *(str(r) for r in merged_refs)]
        if control_ref is not None:
            field_map.setdefault(str(control_ref), "control_ref")
            check_uris.append(str(control_ref))
        _ensure_refs_registered(bridge, check_uris, field_map=field_map)

        req_env: RCGReferenceEnvelope = build_reference_envelope(
            sender_module="operations_coordinating",
            receiver_module="laboratory",
            sender_ref="@rcg/liaison/laboratory_liaison",
            receiver_ref="@rcg/module/laboratory",
            target_ref=candidate_ref,
            ref_ids=merged_refs,
            relation="submits_for_verification",
            intent="verify_node",
            control_ref=control_ref,
            liaison="laboratory_liaison",
            bridge=bridge,
            verify_registered=True,
        )
        req_env = assert_reference_only_envelope(
            req_env,
            bridge=bridge,
            verify_registered=True,
        )

        brief = (
            f"Verification directive for {candidate_ref}: "
            f"tests={len(test_refs)}, data={len(data_refs)}."
        )
        _assert_lexical_purity(brief, context_label="LaboratoryLiaison.brief")
        apex_latent_id = _project_local_depth_zero(self.pyramid, brief, backend, bridge)

        if logistics_bus is not None and hasattr(logistics_bus, "route_logistics_envelope"):
            req_env = logistics_bus.route_logistics_envelope(
                req_env,
                bridge=bridge,
                urgency_llm=0.90,
            )

        verdict_ref: Optional[str] = None
        blame_refs: List[str] = []
        resp_env: Optional[RCGReferenceEnvelope] = None
        if lab_executor is not None:
            raw_resp = lab_executor(req_env)
            resp_env = assert_reference_only_envelope(
                raw_resp,
                bridge=bridge,
                verify_registered=True,
            )
            verdict_ref = resp_env.target_ref
            blame_refs = _extract_blame_refs(resp_env, bridge)

        return {
            "liaison": "laboratory_liaison",
            "woken": True,
            "local_depth_used": 0,
            "apex_latent_id": apex_latent_id,
            "request_envelope": req_env,
            "verdict_ref": verdict_ref,
            "blame_refs": blame_refs,
            "response_envelope": resp_env,
        }


__all__ = ["LaboratoryLiaison"]
