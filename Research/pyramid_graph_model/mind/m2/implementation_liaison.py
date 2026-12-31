"""M2 Code Implementation Liaison (`local_depth=0`, `[0_5_4_1_1]`).

Performs single-step selective Global-Up / Global-Down projections between `M2`
and `M3A`/`M3B`/`M3C` (`code_builder`), transmitting strictly validated
`RCGReferenceEnvelope` packets with hard `M3` ETA firewall enforcement.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
        ETA_FIREWALL_VIOLATION,
        RCGReferenceEnvelope,
        ReferenceOnlyViolationError,
        UNREGISTERED_RCG_REF,
        assert_reference_only_envelope,
        build_reference_envelope,
        strip_eta_from_text,
    )
    from ...protocol.reference_envelope import _ETA_REF_SEGMENT_RE  # noqa: E402
else:
    try:
        from protocol import (  # type: ignore[no-redef] # noqa: E402
            ETA_FIREWALL_VIOLATION,
            RCGReferenceEnvelope,
            ReferenceOnlyViolationError,
            UNREGISTERED_RCG_REF,
            assert_reference_only_envelope,
            build_reference_envelope,
            strip_eta_from_text,
        )
        from protocol.reference_envelope import _ETA_REF_SEGMENT_RE  # type: ignore[no-redef] # noqa: E402
    except ImportError:
        from ...protocol import (  # noqa: E402
            ETA_FIREWALL_VIOLATION,
            RCGReferenceEnvelope,
            ReferenceOnlyViolationError,
            UNREGISTERED_RCG_REF,
            assert_reference_only_envelope,
            build_reference_envelope,
            strip_eta_from_text,
        )
        from ...protocol.reference_envelope import _ETA_REF_SEGMENT_RE  # noqa: E402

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

_M3_CHRONOLOGY_SEGMENT_RE = re.compile(
    r"(?:^|[/_-])chronology(?:$|[/_-])",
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


def _is_eta_ref(uri: str) -> bool:
    return bool(_ETA_REF_SEGMENT_RE.search(uri) or _M3_CHRONOLOGY_SEGMENT_RE.search(uri))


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
                    receiver_module="code_builder",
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
                    receiver_module="code_builder",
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
                receiver_module="code_builder",
            )


class _FallbackZeroDepthPyramid:
    """Minimal local_depth=0 Global-Up/Down fallback when Pillar 2 is absent."""

    def __init__(self, *, module_identity: str = "operations_coordinating.coder_liaison") -> None:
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
            lid = f"liaison_m3_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:10]}"
            handle = SimpleNamespace(latent_id=lid)
        return SimpleNamespace(
            local_depth_used=0,
            apex_handle=handle,
            leaf_handles=[handle],
        )


def _project_local_depth_zero(pyramid: Any, brief: str, backend: Any, bridge: Any) -> Tuple[str, List[str]]:
    if hasattr(backend, "encode_batch") and hasattr(backend, "mix_batch"):
        l_res = pyramid.forward(brief, backend, bridge=bridge)
    elif isinstance(pyramid, _FallbackZeroDepthPyramid):
        l_res = pyramid.forward(brief, backend, bridge=bridge)
    else:
        l_res = _FallbackZeroDepthPyramid(
            module_identity=getattr(pyramid, "module_identity", "operations_coordinating.coder_liaison")
        ).forward(brief, backend, bridge=bridge)
    if int(getattr(l_res, "local_depth_used", 0)) != 0:
        raise ValueError(
            f"ImplementationLiaison violated local_depth==0 invariant: {l_res.local_depth_used}"
        )
    apex_id = str(l_res.apex_handle.latent_id)
    leaf_ids = [str(h.latent_id) for h in l_res.leaf_handles]
    return apex_id, leaf_ids


class ImplementationLiaison:
    """Dedicated `local_depth=0` M2 -> M3 (`code_builder`) reference-only liaison."""

    def __init__(
        self,
        *,
        section_size: int = 480,
        local_depth: int = 0,
        pyramid_basis: str = "2d",
        module_identity: str = "operations_coordinating.coder_liaison",
        recurrent_steps: int = 2,
    ) -> None:
        if int(local_depth) != 0:
            raise ValueError(
                f"ImplementationLiaison requires local_depth == 0, got {local_depth}"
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
                tag_prefix="operations_coordinating.coder_liaison",
            )
        else:  # pragma: no cover - standalone fallback
            self.pyramid = _FallbackZeroDepthPyramid(module_identity=self.module_identity)

    def dispatch_m3_reference_envelope(
        self,
        *,
        bridge: Any,
        backend: Any,
        sub_module: str,
        target_ref: str,
        ref_ids: Sequence[str] = (),
        control_ref: Optional[str] = "@rcg/ops/wave_queue",
        logistics_bus: Any = None,
        is_repair: bool = False,
        scrub_eta_control_for_m3: bool = False,
    ) -> Dict[str, Any]:
        """Validate Hub refs, enforce M3 ETA firewall, project at local_depth=0, and emit envelope."""
        sub_low = str(sub_module or "").strip().lower()
        if sub_low == "m3a":
            relation, intent = "dispatches", "plan_architecture"
        elif sub_low == "m3b":
            relation, intent = (
                ("requests_repair", "repair_node")
                if is_repair
                else ("requests_build", "implement_node")
            )
        elif sub_low == "m3c":
            relation, intent = "requests_test_authoring", "author_tests"
        else:
            raise ValueError(f"Unsupported M3 sub_module: {sub_module!r}")

        # ETA Firewall enforcement (reject ETA target/ref_ids unconditionally;
        # reject ETA control_ref unless explicit scrubbing is requested)
        if _is_eta_ref(str(target_ref)):
            raise ReferenceOnlyViolationError(
                "ETA/budget reference forbidden in target_ref for code_builder",
                violation_code=ETA_FIREWALL_VIOLATION,
                offending_field="target_ref",
                offending_value_preview=str(target_ref),
                sender_module="operations_coordinating",
                receiver_module="code_builder",
            )
        for ref in ref_ids:
            if _is_eta_ref(str(ref)):
                raise ReferenceOnlyViolationError(
                    "ETA/budget reference forbidden in ref_ids for code_builder",
                    violation_code=ETA_FIREWALL_VIOLATION,
                    offending_field="ref_ids",
                    offending_value_preview=str(ref),
                    sender_module="operations_coordinating",
                    receiver_module="code_builder",
                )

        effective_control_ref = control_ref
        if effective_control_ref is not None and _is_eta_ref(str(effective_control_ref)):
            if scrub_eta_control_for_m3:
                effective_control_ref = None
            else:
                raise ReferenceOnlyViolationError(
                    "ETA/budget reference forbidden in control_ref for code_builder",
                    violation_code=ETA_FIREWALL_VIOLATION,
                    offending_field="control_ref",
                    offending_value_preview=str(effective_control_ref),
                    sender_module="operations_coordinating",
                    receiver_module="code_builder",
                )

        # Verify Write-Before-Send Hub registration
        field_map: Dict[str, str] = {str(target_ref): "target_ref"}
        for r in ref_ids:
            field_map.setdefault(str(r), "ref_ids")
        check_uris = [str(target_ref), *(str(r) for r in ref_ids)]
        if effective_control_ref is not None:
            field_map.setdefault(str(effective_control_ref), "control_ref")
            check_uris.append(str(effective_control_ref))
        _ensure_refs_registered(bridge, check_uris, field_map=field_map)

        # Single-step local_depth=0 Global-Up/Down projection over pure URI tokens
        brief = strip_eta_from_text(
            f"Dispatch directive for {sub_low}: target={target_ref}, intent={intent}, refs={len(ref_ids)}."
        )
        _assert_lexical_purity(brief, context_label=f"ImplementationLiaison.{sub_low}.brief")
        apex_latent_id, leaf_latent_ids = _project_local_depth_zero(
            self.pyramid, brief, backend, bridge
        )

        env: RCGReferenceEnvelope = build_reference_envelope(
            sender_module="operations_coordinating",
            receiver_module="code_builder",
            sender_ref="@rcg/liaison/implementation_liaison",
            receiver_ref=f"@rcg/module/{sub_low}",
            target_ref=target_ref,
            ref_ids=tuple(ref_ids),
            relation=relation,
            intent=intent,
            control_ref=effective_control_ref,
            liaison="implementation_liaison",
            bridge=bridge,
            verify_registered=True,
            scrub_eta_control_for_m3=True,
        )
        env = assert_reference_only_envelope(
            env,
            bridge=bridge,
            verify_registered=True,
        )

        routed: Optional[Dict[str, Any]] = None
        if logistics_bus is not None and hasattr(logistics_bus, "route_logistics_envelope"):
            routed_env = logistics_bus.route_logistics_envelope(
                env,
                bridge=bridge,
                urgency_llm=0.90,
            )
            env = routed_env
            routed = routed_env.to_audit_dict()

        return {
            "liaison": "implementation_liaison",
            "sub_module": sub_low,
            "woken": True,
            "local_depth_used": 0,
            "apex_latent_id": apex_latent_id,
            "leaf_latent_ids": leaf_latent_ids,
            "envelope": env,
            "routed": routed,
        }


__all__ = ["ImplementationLiaison"]
