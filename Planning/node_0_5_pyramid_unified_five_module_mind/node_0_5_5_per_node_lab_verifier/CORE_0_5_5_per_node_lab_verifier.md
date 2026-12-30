---
id: graph_model.pyramid_unified_five_module_mind.per_node_lab_verifier
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: per_node_lab_verifier
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_5_per_node_lab_verifier/CORE_0_5_5_per_node_lab_verifier.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: verify_node_bottom_up
      designation: code (method)
      in_file: true
    - name: execute_behavioral_cases
      designation: code (method)
      in_file: true
    - name: run_structural_gates
      designation: code (function)
      in_file: true
    - name: route_implicated_subnode_blame
      designation: code (method)
      in_file: true
    - name: revise_stratified_beliefs
      designation: code (method)
      in_file: true
---

# CORE 0_5_5 — per_node_lab_verifier

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.per_node_lab_verifier
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- verify_node_bottom_up — code (method) *(has_core: false)*
- execute_behavioral_cases — code (method) *(has_core: false)*
- run_structural_gates — code (function) *(has_core: false)*
- route_implicated_subnode_blame — code (method) *(has_core: false)*
- revise_stratified_beliefs — code (method) *(has_core: false)*

## definition

Strictly zero-LLM `M4` Laboratory verification engine (`Research/pyramid_graph_model/per_node_lab_verifier.py` paired with `general_lab_verifier.py`). Executes bottom-up per-`node` deterministic behavioral and structural verification across every tree level, couples `M3C` `IO_CASES` and `M1` verbatim worked examples with `AutoDataSynthesizer`, `SharedSolverBoard`, and `StratifiedMaxSAT` belief revision, enforces honest structural-vs-behavioral certainty separation, and routes `sub_node`-implicated failures directly to repair the blamed `sub_node`.

## contracts_and_invariants

1. **Strictly Zero-LLM Execution (`m4_llm_calls == 0`):** Neither `per_node_lab_verifier.py` nor `general_lab_verifier.py` may issue any LLM `generate()` or `mix_batch()` calls; all test authoring belongs exclusively to `M3C` and all diagnosis/rewriting belongs exclusively to `M3A`/`M3B`.
2. **Anti-Rubber-Stamp Certainty Separation:** Never award high behavioral certainty (`~0.92`) to a behavioral helper `sub_node` that only ran syntax/AST/arity structural checks (`STRUCTURAL_OOP_PASS`). Either execute real `M3C` `IO_CASES` / `M1` worked examples against the helper, OR label syntax-only passes explicitly as `structural_only=True` in a lower structural certainty band (`<0.70`) with behavioral verification explicitly marked pending at `super_node` integration.
3. **Sacred `Rung 0` Observation Separation:** Keep deterministic Laboratory `(input -> output / exception)` counterexamples strictly sacred (`Rung 0`, `DIRECT=1.00`) and separate from advisory `M3A` structural diagnoses (`DIRECT=0.30`) during `StratifiedMaxSAT` belief revision.
4. **Direct `sub_node`-Implicated Blame Routing:** When an integrating `super_node` fails because an invoked `sub_node` helper returned malformed data or raised an unexpected error (confirmed by traceback, execution witness, or Repair Report diagnosis), route the counterexample and blame envelope directly to repair and re-verify that implicated `sub_node` before re-testing the `super_node`.
5. **Conflict Integrity:** Preserve unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` verdicts transparently in outbound `M4` envelopes rather than downgrading or discarding failing checks.

## design

```yaml
inline:
  verify_node_bottom_up:
    description: verify_node_bottom_up (code (method)) defined inside per_node_lab_verifier.
  execute_behavioral_cases:
    description: execute_behavioral_cases (code (method)) defined inside per_node_lab_verifier.
  run_structural_gates:
    description: run_structural_gates (code (function)) defined inside per_node_lab_verifier.
  route_implicated_subnode_blame:
    description: route_implicated_subnode_blame (code (method)) defined inside per_node_lab_verifier.
  revise_stratified_beliefs:
    description: revise_stratified_beliefs (code (method)) defined inside per_node_lab_verifier.
```
