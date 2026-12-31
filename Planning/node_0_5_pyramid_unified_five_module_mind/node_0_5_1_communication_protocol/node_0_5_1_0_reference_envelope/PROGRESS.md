---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.progress
status: living
---

# PROGRESS — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope

- 2026-12-31: Placed under `[0_5_1_0]` (`communication_protocol.reference_envelope`) in the 5-pillar PlanPlan refactor.
- 2026-12-31: Eliminated all `has_core: false` / `inline:` entries; promoted all 4 top-level components and 4 nested class methods into full folder-backed `CORE`/`CHECK`/`PROGRESS` nodes.
- 2026-12-31: Added folder-backed helper function nodes `normalize_module_id`, `strip_eta_from_text`, and `strip_eta_from_payload` (`7` level-4 sub-nodes total), documented non-circular lazy-import strategy, updated `to_audit_dict` `<= 512`-byte cap spec, and locked exact `RAW_PAYLOAD_IN_URI` vs `INVALID_RCG_URI` boundary.
