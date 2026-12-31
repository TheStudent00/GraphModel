---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.verify_assembled_module
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: verify_assembled_module
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_3_m4_laboratory_verification/node_0_5_4_3_0_M4LaboratoryVerificationModule/node_0_5_4_3_0_1_verify_assembled_module/CORE_0_5_4_3_0_1_verify_assembled_module.md
super_node:
    name: M4LaboratoryVerificationModule
    path: ../CORE_0_5_4_3_0_M4LaboratoryVerificationModule.md
sub_nodes: []
---

# CORE 0_5_4_3_0_1 — verify_assembled_module

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.verify_assembled_module
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M4LaboratoryVerificationModule](../CORE_0_5_4_3_0_M4LaboratoryVerificationModule.md)

## sub_nodes

*(none — leaf node)*

## definition

Strictly zero-LLM (`m4_llm_calls == 0`) integration verification across assembled bottom-up verified nodes: validates cross-node delegation contracts and required entrypoint symbols, records module-level `Rung 0` observations, blame edges, and `CONFLICT_FLAGGED_M3B_VS_M3C` artifacts in `[0_5_0]`, and returns a validated `RCGReferenceEnvelope` to `M2` (`operations_coordinating`).

## signature_and_data_shapes

```python
def verify_assembled_module(
    self,
    envelope: RCGReferenceEnvelope,
    *,
    bridge: TwoRCGBridge,
    m4_lab_toolset: Optional[Any] = None,
    leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
) -> RCGReferenceEnvelope: ...
```

- **Inbound `envelope`:** Validated `RCGReferenceEnvelope` (`relation="submits_for_verification"`, `intent="verify_node"`) referencing the assembled module artifact `@rcg/code/assembled/<root_name>`, constituent node URIs, and pre-authored `M3C` module suite `@rcg/tests/<root_name>_module` (or `@rcg/input_analysis/data/*` examples).
- **Module-Level `LabVerdict` Metadata:** Stamps `certainty_u = 0.96` on full behavioral pass (or `0.30` on integration failure), `pool_passed` / `pool_total`, `conflict_reports`, `callable_profiles`, `negative_constraints`, and `m4_llm_calls = 0`.
- **Outbound `RCGReferenceEnvelope`:** Targets `operations_coordinating` (`M2`) with `@rcg/lab/module_verdict/<root_name>` and any implicated `@rcg/lab/blame/*` or `@rcg/lab/conflict/*` refs.

## rcg_reads_and_writes

- **Reads:** Dereferences assembled module code, non-root node specs, `M3C` module `IO_CASES` (authored earlier by `M3C` in `[0_5_4_2_2]`), and `@rcg/input_analysis/data/*` worked examples via `TwoRCGBridge.dereference_rcg_refs`. Never triggers `M3C` generation inside `M4` when strict zero-LLM isolation is active.
- **Writes:** Commits module-level `Rung 0` observation (`@rcg/lab/module_verdict/<root_name>`), `ProposeGlobalUpdate` (`target_aor="rcg_global"`), any cross-node `blames_sub_node` connector edges (`[0_5_0_1]`), and `CONFLICT_FLAGGED_M3B_VS_M3C` nodes/edges into `[0_5_0]` prior to envelope dispatch.

## algorithm_and_branching

1. Validate inbound `envelope` via `assert_reference_only_envelope` and dereference assembled source, constituent node specs, `M3C` module suite ref, and worked examples via `bridge.dereference_rcg_refs`.
2. Identify `root_node` (`kind == "package"` or `level == 0`, falling back to `module::root`) and collect `target_syms` excluding container packages.
3. Run `self.general_verifier.verify_module(...)` (`[0_5_3_0]`) against the assembled module using dereferenced `M3C` tests or worked examples inside an isolated probe (`leaf_probe_runner` when provided).
4. If `m4_lab_toolset` is supplied, invoke `m4_lab_toolset.evaluate_and_enrich` with a deterministic base hook returning `(beh.passed, beh.report)` to harvest `callable_profiles` and `negative_constraints`.
5. Compute `failure_witnesses` (up to 6 failing cases), `ce_trace`, and `conflict_dicts` (`is_non_crashing_value_mismatch` preserved with `CONFLICT_FLAGGED_M3B_VS_M3C` tag).
6. Localize any implicated `sub_node`s via `localize_failing_symbols` (`[0_5_3_2_3]`), emit `blames_sub_node` edges and `ProposeGlobalUpdate` into `[0_5_0]`, and return the validated `RCGReferenceEnvelope` (`receiver_module="operations_coordinating"`).

## edge_cases_and_invariants

- **Zero-LLM Module Gate:** `verify_assembled_module` NEVER invokes `backend.generate` or `m3c_author` inline; `M3C` module suites must already exist in `[0_5_0]` via `M3C` (`[0_5_4_2_2]`), enforcing strict separation (`m4_llm_calls == 0`).
- **Conflict Blocks Clean Root Pass:** Whenever `conflict_dicts` is non-empty, the module verdict MUST remain `passed=False` and surface `CONFLICT_FLAGGED_M3B_VS_M3C` so `M5` never delivers a falsely green module.
- **Implicated Blame Routing:** Cross-node traceback frames pointing into a constituent `sub_node` emit typed `blames_sub_node` edges so `M2` prioritizes repairing the culprit `sub_node` before re-verifying the caller.

## design

```yaml
inputs:
  - name: self
    type: M4LaboratoryVerificationModule
    description: "Zero-LLM M4 verification module instance."
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Inbound reference-only packet pointing to assembled code and constituent node refs."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Central Active RCG hub bridge for O(1) dereference and Write-Before-Send commits."
  - name: m4_lab_toolset
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional M4LabToolset for profile and negative-constraint enrichment."
  - name: leaf_probe_runner
    type: Optional[Callable[[str, str], Tuple[int, str, str]]]
    default: "None"
    kw_only: true
    description: "Optional isolated subprocess/Cloud Tower probe runner."
outputs:
  name: module_verdict_envelope
  type: RCGReferenceEnvelope
  description: "Validated reference-only envelope carrying module Rung 0, blame, and conflict refs to M2."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if inbound or outbound envelopes violate strict @rcg/... rules."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
    name: code_runner
    contract: "GeneralLabVerifier.verify_module"
    description: "Executes cross-node integration suite against assembled code."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "localize_failing_symbols / VerdictAndBlameRouter"
    description: "Routes module-level failure traces back to implicated sub_nodes via blames_sub_node."
```

Phase B target: `Research/pyramid_graph_model/mind/m4_laboratory_verification.py` (`M4LaboratoryVerificationModule.verify_assembled_module`; compat `PerNodeLabVerifier.verify_assembled_module`).
