---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.grade_post_hoc_held_out
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: grade_post_hoc_held_out
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_5_orchestrator/node_0_5_4_5_1_grade_post_hoc_held_out/CORE_0_5_4_5_1_grade_post_hoc_held_out.md
super_node:
    name: orchestrator
    path: ../CORE_0_5_4_5_orchestrator.md
sub_nodes: []
---

# CORE 0_5_4_5_1 — grade_post_hoc_held_out

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.grade_post_hoc_held_out
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [orchestrator](../CORE_0_5_4_5_orchestrator.md)

## sub_nodes

*(none — leaf node)*

## definition

Strictly post-hoc Cloud Tower (`tower-submit`) held-out grading bridge invoked ONLY after `M5` exit-door delivery finishes, grading delivered code against held-out benchmarks with zero task leakage into the mind and formatting the locked 6-column Markdown scoreboard (`Run | N | Pass % | Full | Part | Zero`) alongside exact GPU hardware and quantization precision metadata.

## signature_and_data_shapes

```python
def grade_post_hoc_held_out(
    delivery_results: Sequence[Dict[str, Any]],
    *,
    held_out_suite_ref: str,
    run_label: str,
    gpu_model: str,
    precision_mode: str,
    tower_submit_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]: ...
```

- **Input `delivery_results`:** Sequence of finalized `M5` exit-door artifacts (`{"task_id": str, "assembled_code": str, "m5_delivered": bool, "m5_delivery_status": str}`) — accepted ONLY after `M5` delivery completes.
- **Locked 6-Column Markdown Scoreboard:**
  `| Run | N | Pass % | Full | Part | Zero |`
- **Return Dict Schema:** `{"run_label": str, "n": int, "pass_pct": float, "full": int, "part": int, "zero": int, "gpu_model": str, "precision_mode": str, "markdown_table": str, "per_task": List[Dict[str, Any]]}`.

## rcg_reads_and_writes

- **Reads:** Consumes solely finalized `M5` exit-door deliverables (`assembled_code` emitted past the `m5_exit` outer door) and external held-out test suite paths mounted strictly on Cloud Tower (`tower-submit`). Never reads from or writes into `[0_5_0]` during mind execution.
- **Writes:** Never injects held-out pass/fail assertions, hints, or tracebacks back into `M1`..`M4` or `ActiveRCGCircuit`; writes only the post-hoc grading report JSON and locked 6-column Markdown table to the benchmark output directory.

## algorithm_and_branching

1. **Post-Hoc Precondition Guard:** Verify every entry in `delivery_results` carries `m5_delivered == True` (raising `RuntimeError` if called mid-pipeline prior to `M5` exit-door completion).
2. Assert `gpu_model` and `precision_mode` (e.g., `bfloat16` vs. `4bit-nf4-bfloat16`) are non-empty strings so hardware telemetry is always reported honestly alongside scores.
3. For each delivered task artifact, submit `assembled_code` and `held_out_suite_ref` to Cloud Tower (`tower_submit_fn`, or local `tower-submit` subprocess bridge), collecting `(tests_passed, tests_total)` without mutating the delivered code.
4. Bucket each task deterministically:
   - `Full`: `tests_total > 0 and tests_passed == tests_total`
   - `Part`: `0 < tests_passed < tests_total`
   - `Zero`: `tests_passed == 0`
5. Compute `pass_pct = round(100.0 * full / max(1, n), 2)`, render the exact locked 6-column Markdown table `| Run | N | Pass % | Full | Part | Zero |`, and return the structured grading dict.

## edge_cases_and_invariants

- **Strict Zero-Leak Firewall:** `grade_post_hoc_held_out` MUST NEVER be imported or invoked by `M1`, `M2`, `M3A`, `M3B`, `M3C`, `M4`, or `M5` compilation; it executes strictly after `M5` exits.
- **Honest Zero Handling:** Empty or syntax-invalid `assembled_code` is graded deterministically as `Zero` (`0 / tests_total`) rather than being skipped from `N`, ensuring `Full + Part + Zero == N` always holds.
- **Locked Table Header:** The rendered Markdown scoreboard MUST preserve the exact 6-column header `| Run | N | Pass % | Full | Part | Zero |` with exact precision/GPU attribution.

## design

```yaml
inputs:
  - name: delivery_results
    type: Sequence[Dict[str, Any]]
    description: "Finalized M5 exit-door artifacts produced with node_checks_map={} and root_checks_fn=None."
  - name: held_out_suite_ref
    type: str
    kw_only: true
    description: "External held-out benchmark suite identifier executed strictly on Cloud Tower."
  - name: run_label
    type: str
    kw_only: true
    description: "Human-readable run identifier placed in the Run column."
  - name: gpu_model
    type: str
    kw_only: true
    description: "Exact Colab GPU model used during synthesis (e.g., A100-40GB, L4)."
  - name: precision_mode
    type: str
    kw_only: true
    description: "Exact model precision mode (e.g., bfloat16, 4bit-nf4-bfloat16)."
  - name: tower_submit_fn
    type: Optional[Callable[[str, str], Dict[str, Any]]]
    default: "None"
    kw_only: true
    description: "Optional Cloud Tower submission callable (defaults to tower-submit runner)."
outputs:
  name: scoreboard_report
  type: Dict[str, Any]
  description: "Honest held-out counts (Full + Part + Zero == N) and locked 6-column Markdown table."
raises:
  - type: RuntimeError
    description: "Raised if invoked before M5 exit-door delivery is marked complete."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.run_five_module_pipeline
    name: run_five_module_pipeline
    contract: "Supplies finalized M5 exit-door artifacts strictly with node_checks_map={} and root_checks_fn=None."
    description: "Upstream pipeline whose completion unlocks post-hoc grading."
```

Phase B target: `Research/pyramid_graph_model/mind/orchestrator.py` (`grade_post_hoc_held_out`).
