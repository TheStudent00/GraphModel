---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.M5FinalDeliveryModule.assemble_delivery_report.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.M5FinalDeliveryModule.assemble_delivery_report

1. Verify `assemble_delivery_report` runs with `m5_llm_calls == 0`, validates `envelope` via `assert_reference_only_envelope`, and dereferences settled nodes via `TwoRCGBridge.dereference_rcg_refs`.
2. Verify `structural-only` nodes, missing required symbols, or `CONFLICT_FLAGGED_M3B_VS_M3C` records force `ESCALATED_SOLVED_VS_OPEN` and render explicitly in `stage_05_m5_report.md`.
3. Verify atomic export writes `stage_05_m5_report.json` and `stage_05_m5_report.md` cleanly with zero partial files on simulated error.
