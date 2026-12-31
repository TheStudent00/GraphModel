"""Service Trinity core (`ServiceCore`) and composite `LosslessTrinity` execution wrapper."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

try:
    from Research.pyramid_graph_model.protocol.dereference_and_validation import (
        assert_reference_only_envelope,
    )
    from Research.pyramid_graph_model.protocol.reference_envelope import normalize_rcg_uri
except ImportError:  # pragma: no cover - local package root fallback
    from protocol.dereference_and_validation import (  # type: ignore[import-not-found]
        assert_reference_only_envelope,
    )
    from protocol.reference_envelope import normalize_rcg_uri  # type: ignore[import-not-found]

from ..core import LosslessCore
from ..pyramid import LosslessPyramidResult, _merge_front_door_prior, assert_lexical_purity
from .context_core import ContextCore
from .state_core import StateCore, _append_unique_ordered, _persist_bridge_node


class ServiceCore(LosslessCore):
    """Active neural-transformation subclass of `LosslessCore` with strict zero-LLM enforcement."""

    def __init__(
        self,
        module_name: str,
        section_size: int = 480,
        local_depth: int = 1,
        overlap_ratio: float = 0.5,
        pyramid_basis: str = "2d",
        recurrent_steps: int = 4,
        bridge: Any = None,
        circuit: Any = None,
        allow_llm: bool = True,
    ) -> None:
        super().__init__(
            module_name=module_name,
            core_role="service",
            section_size=section_size,
            local_depth=local_depth,
            overlap_ratio=overlap_ratio,
            pyramid_basis=pyramid_basis,
            recurrent_steps=recurrent_steps,
            bridge=bridge,
            circuit=circuit,
            allow_llm=allow_llm,
        )

    def execute_service_step(
        self,
        service_text: str,
        backend: Any,
        *,
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
        context_latent_ids: Sequence[str] = (),
        state_latent_ids: Sequence[str] = (),
        evidence_sections: Optional[Sequence[str]] = None,
        relevance_scorer: Optional[Callable[[str, str, Any, Any], float]] = None,
        commit_node_id: str = "",
    ) -> LosslessPyramidResult:
        """Run multi-basis KV Pyramid pass conditioned on `StateCore` and `ContextCore` handles."""
        if not self.allow_llm:
            raise RuntimeError("Zero-LLM module cannot invoke neural ServiceCore")

        merged_lids = _append_unique_ordered(
            (),
            (*prior_latent_ids, *context_latent_ids, *state_latent_ids),
        )
        res = self.pyramid.forward(
            service_text,
            backend,
            prior_rcg_summary=prior_rcg_summary,
            prior_latent_ids=merged_lids,
            evidence_sections=evidence_sections,
            relevance_scorer=relevance_scorer,
            bridge=None,
        )

        if commit_node_id and self.bridge is not None:
            norm_commit_id = normalize_rcg_uri(commit_node_id, field_name="commit_node_id")
            apex_lid = str(getattr(res.apex_handle, "latent_id", "") or "")
            leaf_lids = [
                str(getattr(h, "latent_id", "") or "")
                for h in res.leaf_handles
                if getattr(h, "latent_id", "")
            ]
            all_lids = _append_unique_ordered((), ([apex_lid] if apex_lid else []) + leaf_lids)
            record: Dict[str, Any] = {
                "node_id": norm_commit_id,
                "kind": "service_output",
                "module_name": self.module_name,
                "apex_handle": res.apex_handle,
                "leaf_handles": list(res.leaf_handles),
                "latent_id": apex_lid,
                "kv_handle_id": apex_lid,
                "latent_ids": all_lids,
                "basis": res.basis,
            }
            _persist_bridge_node(self.bridge, norm_commit_id, record)
            node_lids_map = getattr(self.bridge, "_node_latent_ids", None)
            if isinstance(node_lids_map, dict):
                node_lids_map[norm_commit_id] = list(all_lids)

        return res


class LosslessTrinity:
    """Standardized 3-Core (`state`, `context`, `service`) module execution wrapper."""

    def __init__(
        self,
        module_name: str,
        section_size: int = 480,
        local_depth: int = 1,
        overlap_ratio: float = 0.5,
        pyramid_basis: str = "2d",
        recurrent_steps: int = 4,
        *,
        bridge: Any = None,
        circuit: Any = None,
        allow_llm: bool = True,
    ) -> None:
        self.module_name: str = str(module_name)
        assert_lexical_purity(self.module_name, context_label="LosslessTrinity.module_name")

        self.state = StateCore(
            module_name=self.module_name,
            section_size=max(320, int(section_size)),
            overlap_ratio=overlap_ratio,
            recurrent_steps=recurrent_steps,
            bridge=bridge,
            circuit=circuit,
            allow_llm=allow_llm,
        )
        self.context = ContextCore(
            module_name=self.module_name,
            section_size=max(320, int(section_size)),
            overlap_ratio=overlap_ratio,
            recurrent_steps=recurrent_steps,
            bridge=bridge,
            circuit=circuit,
            allow_llm=allow_llm,
        )
        self.service = ServiceCore(
            module_name=self.module_name,
            section_size=section_size,
            local_depth=local_depth,
            overlap_ratio=overlap_ratio,
            pyramid_basis=pyramid_basis,
            recurrent_steps=recurrent_steps,
            bridge=bridge,
            circuit=circuit,
            allow_llm=allow_llm,
        )

    def _scan_front_door(
        self,
        eff_bridge: Any,
        text: str,
        backend: Any,
        *,
        exclude_node_ids: Sequence[str],
        scope_node_id: str,
        source_node_id: str,
    ) -> Dict[str, Any]:
        """Run `<1 ms` front-door scan with compatibility fallback for keyword/positional bridges."""
        try:
            return eff_bridge.attach_core_front_door_context(
                text,
                backend=backend,
                exclude_node_ids=exclude_node_ids,
                scope_node_id=scope_node_id,
                source_node_id=source_node_id,
            )
        except TypeError:
            try:
                return eff_bridge.attach_core_front_door_context(text, backend=backend)
            except TypeError:
                return eff_bridge.attach_core_front_door_context(text, backend)

    def step(
        self,
        service_text: str,
        backend: Any,
        *,
        state_text: str = "State: ready.",
        context_text: str = "Context: active.",
        prior_rcg_summary: str = "",
        prior_latent_ids: Sequence[str] = (),
        evidence_sections: Optional[Sequence[str]] = None,
        bridge: Any = None,
        exclude_node_ids: Sequence[str] = (),
        scope_node_id: str = "@rcg/global",
        source_node_id: str = "",
        envelope: Optional[Any] = None,
        commit_node_id: str = "",
        force_context_activate: bool = False,
    ) -> Dict[str, Any]:
        """Orchestrate one `StateCore -> ContextCore (on-demand) -> ServiceCore` cycle."""
        # Step 1: Validate incoming envelope BEFORE any GPU calls.
        target_ref = ""
        context_refs: Sequence[str] = ()
        if envelope is not None:
            validated_env = assert_reference_only_envelope(
                envelope, bridge=None, verify_registered=False
            )
            target_ref = validated_env.target_ref
            context_refs = validated_env.ref_ids

        # Step 2: Zero-LLM guard.
        if not self.service.allow_llm:
            raise RuntimeError("Zero-LLM module cannot invoke LosslessTrinity.step")

        # Step 3: Per-core <1 ms front-door scan (avoiding duplicate inner forward scans).
        eff_bridge = bridge or self.service.bridge
        eff_scope = (scope_node_id or "@rcg/global").strip() or "@rcg/global"
        eff_source = (
            source_node_id.strip()
            if source_node_id and source_node_id.strip()
            else f"@rcg/{self.module_name}"
        )

        front_door_scans: Dict[str, Dict[str, Any]] = {}
        eff_summaries: Dict[str, str] = {
            "state": prior_rcg_summary,
            "context": prior_rcg_summary,
            "service": prior_rcg_summary,
        }
        eff_latents: Dict[str, List[str]] = {
            "state": list(prior_latent_ids),
            "context": list(prior_latent_ids),
            "service": list(prior_latent_ids),
        }

        has_front_door = eff_bridge is not None and callable(
            getattr(eff_bridge, "attach_core_front_door_context", None)
        )
        if has_front_door:
            for core_name, core_text in (("state", state_text), ("service", service_text)):
                scan = self._scan_front_door(
                    eff_bridge,
                    core_text,
                    backend,
                    exclude_node_ids=exclude_node_ids,
                    scope_node_id=eff_scope,
                    source_node_id=eff_source,
                )
                front_door_scans[core_name] = scan
                eff_summaries[core_name], eff_latents[core_name] = _merge_front_door_prior(
                    prior_rcg_summary, prior_latent_ids, scan
                )

            # Propagate matched service glossary/prior hits so ContextCore wakes when priors hit.
            svc_scan = front_door_scans.get("service", {})
            if svc_scan.get("prior_notes_block") or svc_scan.get("latent_ids"):
                eff_summaries["context"], eff_latents["context"] = _merge_front_door_prior(
                    eff_summaries["context"], eff_latents["context"], svc_scan
                )

            # Scan context_text if substantive or ContextCore is waking.
            ctx_waking = self.context.should_activate(
                target_ref=target_ref,
                context_text=context_text,
                prior_rcg_summary=eff_summaries["context"],
                prior_latent_ids=eff_latents["context"],
                context_refs=context_refs,
                force_activate=force_context_activate,
            )
            if ctx_waking:
                ctx_scan = self._scan_front_door(
                    eff_bridge,
                    context_text,
                    backend,
                    exclude_node_ids=exclude_node_ids,
                    scope_node_id=eff_scope,
                    source_node_id=eff_source,
                )
                front_door_scans["context"] = ctx_scan
                eff_summaries["context"], eff_latents["context"] = _merge_front_door_prior(
                    eff_summaries["context"], eff_latents["context"], ctx_scan
                )

        # Temporarily bind override bridge cleanly for inner cores without mutating caller state permanently.
        prev_bridges = (self.state.bridge, self.context.bridge, self.service.bridge)
        if bridge is not None:
            self.state.bridge = bridge
            self.context.bridge = bridge
            self.service.bridge = bridge

        try:
            # Step 4: Digest StateCore.
            st_res = self.state.digest_state_handles(
                backend,
                state_text=state_text,
                prior_rcg_summary=eff_summaries["state"],
                prior_latent_ids=eff_latents["state"],
            )

            # Step 5: Conditionally activate ContextCore.
            ctx_out = self.context.activate_rcg_context(
                backend,
                target_ref=target_ref,
                context_text=context_text,
                envelope=envelope,
                prior_rcg_summary=eff_summaries["context"],
                prior_latent_ids=eff_latents["context"],
                context_refs=context_refs,
                scope_node_id=eff_scope,
                force_activate=force_context_activate,
                _skip_front_door_scan=has_front_door,
            )
            ctx_res = ctx_out["pyramid_result"]

            # Step 6: Execute ServiceCore conditioned on StateCore + ContextCore handles.
            st_lids: List[str] = []
            if st_res is not None and getattr(st_res, "apex_handle", None) is not None:
                st_apex_id = str(getattr(st_res.apex_handle, "latent_id", "") or "")
                if st_apex_id:
                    st_lids.append(st_apex_id)

            ctx_lids: List[str] = list(ctx_out.get("latent_ids") or ())
            if ctx_res is not None and getattr(ctx_res, "apex_handle", None) is not None:
                ctx_apex_id = str(getattr(ctx_res.apex_handle, "latent_id", "") or "")
                if ctx_apex_id and ctx_apex_id not in ctx_lids:
                    ctx_lids.append(ctx_apex_id)

            svc_res = self.service.execute_service_step(
                service_text,
                backend,
                prior_rcg_summary=eff_summaries["service"],
                prior_latent_ids=eff_latents["service"],
                context_latent_ids=ctx_lids,
                state_latent_ids=st_lids,
                evidence_sections=evidence_sections,
                commit_node_id=commit_node_id,
            )
        finally:
            if bridge is not None:
                self.state.bridge, self.context.bridge, self.service.bridge = prev_bridges

        # Step 7: Return structured Trinity output dictionary.
        return {
            "module_name": self.module_name,
            "apex_handle": svc_res.apex_handle,
            "leaf_handles": svc_res.leaf_handles,
            "core_results": {
                "state": st_res,
                "context": ctx_res,
                "service": svc_res,
            },
            "front_door_scans": front_door_scans,
            "context_dormant": bool(ctx_out["dormant"]),
            "attention_gains": dict(ctx_out.get("attention_gains") or {}),
        }


__all__ = ["LosslessTrinity", "ServiceCore"]
