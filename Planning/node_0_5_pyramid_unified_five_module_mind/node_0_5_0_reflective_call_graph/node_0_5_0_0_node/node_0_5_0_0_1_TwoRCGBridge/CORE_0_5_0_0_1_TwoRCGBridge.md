---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: TwoRCGBridge
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/CORE_0_5_0_0_1_TwoRCGBridge.md
super_node:
    name: node
    path: ../CORE_0_5_0_0_node.md
sub_nodes:
    - name: write_rcg1_planplan_tree
      path: node_0_5_0_0_1_0_write_rcg1_planplan_tree/CORE_0_5_0_0_1_0_write_rcg1_planplan_tree.md
    - name: load_rcg1_planplan_tree
      path: node_0_5_0_0_1_1_load_rcg1_planplan_tree/CORE_0_5_0_0_1_1_load_rcg1_planplan_tree.md
    - name: rcg2_project
      path: node_0_5_0_0_1_2_rcg2_project/CORE_0_5_0_0_1_2_rcg2_project.md
    - name: register_glossary_term
      path: node_0_5_0_0_1_3_register_glossary_term/CORE_0_5_0_0_1_3_register_glossary_term.md
    - name: extract_and_register_glossary_definitions
      path: node_0_5_0_0_1_4_extract_and_register_glossary_definitions/CORE_0_5_0_0_1_4_extract_and_register_glossary_definitions.md
    - name: register_data_artifact
      path: node_0_5_0_0_1_5_register_data_artifact/CORE_0_5_0_0_1_5_register_data_artifact.md
    - name: scan_input_glossary_and_rcg_matches
      path: node_0_5_0_0_1_6_scan_input_glossary_and_rcg_matches/CORE_0_5_0_0_1_6_scan_input_glossary_and_rcg_matches.md
    - name: attach_core_front_door_context
      path: node_0_5_0_0_1_7_attach_core_front_door_context/CORE_0_5_0_0_1_7_attach_core_front_door_context.md
    - name: dereference_rcg_refs
      path: node_0_5_0_0_1_8_dereference_rcg_refs/CORE_0_5_0_0_1_8_dereference_rcg_refs.md
    - name: record_mindseye_run_telemetry
      path: node_0_5_0_0_1_9_record_mindseye_run_telemetry/CORE_0_5_0_0_1_9_record_mindseye_run_telemetry.md
---

# CORE 0_5_0_0_1 — TwoRCGBridge

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [node](../CORE_0_5_0_0_node.md)

## sub_nodes

- [write_rcg1_planplan_tree](node_0_5_0_0_1_0_write_rcg1_planplan_tree/CORE_0_5_0_0_1_0_write_rcg1_planplan_tree.md) — Persists `PlanPlanNodeSpec` sequence into strict folder-backed `RCG 1` `CORE`/`CHECK`/`PROGRESS` tree plus epistemic sidecar and git commit.
- [load_rcg1_planplan_tree](node_0_5_0_0_1_1_load_rcg1_planplan_tree/CORE_0_5_0_0_1_1_load_rcg1_planplan_tree.md) — Reloads `RCG 1` `PlanPlanNodeSpec` map via dependency-free `_parse_simple_frontmatter` and `.rcg1_<plan_subdir>_sidecar.json` hydration.
- [rcg2_project](node_0_5_0_0_1_2_rcg2_project/CORE_0_5_0_0_1_2_rcg2_project.md) — Projects `RCG 1` `PlanPlanNodeSpec` into live 48-layer `RCG 2` KV handles (`translate_node_to_rcg2` + `_is_handle_live`) using canonical `V6` technical-brief wording.
- [register_glossary_term](node_0_5_0_0_1_3_register_glossary_term/CORE_0_5_0_0_1_3_register_glossary_term.md) — Registers definitions under `@rcg/global` or `G3`-isolated `scope_node_id` in `_scoped_glossary` with deduplicated live `RCG 2` latent handles.
- [extract_and_register_glossary_definitions](node_0_5_0_0_1_4_extract_and_register_glossary_definitions/CORE_0_5_0_0_1_4_extract_and_register_glossary_definitions.md) — Deterministically extracts and registers explicit, scoped, natural-language, and Python signature definitions in `<1 ms` with zero LLM calls.
- [register_data_artifact](node_0_5_0_0_1_5_register_data_artifact/CORE_0_5_0_0_1_5_register_data_artifact.md) — Persists isolated `M1` verbatim examples/tables/file pointers into `RCG 1` (`data_artifacts/<slug>.json`), indexes symbols, binds `data_for` connectors, and projects to `RCG 2`.
- [scan_input_glossary_and_rcg_matches](node_0_5_0_0_1_6_scan_input_glossary_and_rcg_matches/CORE_0_5_0_0_1_6_scan_input_glossary_and_rcg_matches.md) — `<1 ms` read-only scoped lookup matching `G3`-isolated glossary terms, data artifacts, and top-`k` prior `RCG` notes with live `RCG 2` handles.
- [attach_core_front_door_context](node_0_5_0_0_1_7_attach_core_front_door_context/CORE_0_5_0_0_1_7_attach_core_front_door_context.md) — Idempotent universal front-door enrichment for `M1`..`M5` with optional auto-ingestion, focal `circuit.received_context` attachment, and canonical `E4b` prior notes.
- [dereference_rcg_refs](node_0_5_0_0_1_8_dereference_rcg_refs/CORE_0_5_0_0_1_8_dereference_rcg_refs.md) — `O(1)` in-memory Reference-Only Dereference-on-Read resolver (`0` GPU encode calls) returning live 48-layer `RCG 2` KV handles, `1`-hop neighborhoods, `4D` `attention_gain_v1`, and `circuit.received_context`.
- [record_mindseye_run_telemetry](node_0_5_0_0_1_9_record_mindseye_run_telemetry/CORE_0_5_0_0_1_9_record_mindseye_run_telemetry.md) — Writes `MindsEye` run telemetry and self-model deltas into `@rcg/self/mind/*` (with `register_self_mind_subgraph`) and `.mindseye/meta_runs.jsonl`.

## definition

Central bridge class synchronizing permanent git-backed `RCG 1` `PlanPlan` archives and live 48-layer `RCG 2` `TwoTierLatentVault` KV graphs. Owns `ActiveRCGCircuit`, `RCGEpistemicEngine`, `EpistemicRCGAdapter`, `RCGConnectorRegistry`, `RCGGitTimeAxis`, `MindsEyeMetaLedger`, `G3`-isolated `_scoped_glossary`, deduplicated `_glossary_latent_cache`, `O(1)` `dereference_rcg_refs`, `<1 ms` front-door context enrichment, and `build_active_rcg2_context`.

## rcg_reads_and_writes

- **Reads:** Existing `.rcg_connectors.json` under `archive_root`, `TwoTierLatentVault` persisted indices (`headers.json`, `content_cache.json`, `stack_entries.jsonl`), `RCG 1` trees, and incoming `RCGReferenceEnvelope` packets.
- **Writes:** Initializes `archive_root` and `vault_dir`; initializes `self.git_axis = RCGGitTimeAxis(self.archive_root)` and `self.current_commit_sha = self.git_axis.ensure_git_repo()`; loads or creates `RCGConnectorRegistry.with_default_archetypes()`; exposes helper bindings `persist_connector_registry` / `save_connectors_to_rcg1`, `ingest_line_graph_connectors`, `project_connectors_to_circuit`, `register_self_mind_subgraph`, `annotate_rcg_statement`, and `build_active_rcg2_context`.

## algorithm_and_branching

1. **Constructor (`__init__`):** Store `archive_root = Path(archive_root)`, `vault_dir = Path(vault_dir)`, `model_id`, `session_epoch`, `alpha`, `num_rungs`, `remote_url`. Ensure `archive_root` exists. Instantiate `self.vault = TwoTierLatentVault(self.vault_dir, model_id=self.model_id)`, `self.adapter = EpistemicRCGAdapter(alpha=self.alpha, num_rungs=self.num_rungs)`, `self.circuit = ActiveRCGCircuit(alpha=self.alpha, num_rungs=self.num_rungs)`, `self.epistemic = rcg_ee.RCGEpistemicEngine()`, caches (`_rcg2_cache`, `_scoped_glossary`, `_glossary_latent_cache`, `_glossary_latents`, `_node_latent_ids`, `_data_artifact_symbols`), `self.git_axis`, `self.current_commit_sha`, `self.meta_ledger = MindsEyeMetaLedger(self.archive_root)`, `_self_mind_registry`, and `self.connector_registry`.
2. **Connector & Active Context Helpers:** `persist_connector_registry` / `save_connectors_to_rcg1` saves `.rcg_connectors.json`; `ingest_line_graph_connectors` imports line-level edges; `project_connectors_to_circuit` syncs connectors to `self.circuit`; `annotate_rcg_statement` delegates to `infer_and_annotate_context_item` (`[0_5_0_3]`); `build_active_rcg2_context` runs 2-round `self.circuit.propagate_messages`, builds certainty-gated KV plan + query cosine boost (`1.0 + 0.35 * sim`), and returns `{'latent_ids', 'latent_gains', 'headers', 'prose_leaked': False}`.

## edge_cases_and_invariants

- **Strict Latent-Only `build_active_rcg2_context`:** Emits `prose_leaked: False` and latent-only `latent_ids`/`latent_gains`/`headers` metadata.
- **Connector Persistence Continuity:** Loads `archive_root / '.rcg_connectors.json'` automatically on restart so learned operator hooks and bindings survive across runs.
- **Single Hub Ownership:** All 10 folder-backed `sub_nodes` operate against `self.vault`, `self.circuit`, `self.epistemic`, and `self.connector_registry` without duplicating state.

## design

```yaml
inputs:
  - name: archive_root
    type: Path | str
    kind: positional_or_keyword
    description: "Directory holding RCG 1 PlanPlan trees, .rcg_connectors.json, data_artifacts/, and .mindseye/."
  - name: vault_dir
    type: Path | str
    kind: positional_or_keyword
    description: "Directory holding TwoTierLatentVault warm headers and deep KV stack."
  - name: model_id
    type: str
    default: "Qwen/Qwen2.5-Coder-14B-Instruct"
    kind: positional_or_keyword
    description: "Model identifier scoping RCG 2 cache keys and vault entries."
  - name: session_epoch
    type: str
    default: "s1"
    kind: positional_or_keyword
    description: "Session epoch tag partitioning _rcg2_cache keys."
  - name: alpha
    type: float
    default: 0.65
    kind: positional_or_keyword
    description: "Stepping-sine continuum amplitude in [0, 0.99]."
  - name: num_rungs
    type: int
    default: 4
    kind: positional_or_keyword
    description: "Number of discrete priority rungs over the certainty continuum."
  - name: remote_url
    type: str
    default: ""
    kind: positional_or_keyword
    description: "Optional explicit git remote URL recorded on level-0 RCG 1 roots."
sub_nodes:
  - write_rcg1_planplan_tree
  - load_rcg1_planplan_tree
  - rcg2_project
  - register_glossary_term
  - extract_and_register_glossary_definitions
  - register_data_artifact
  - scan_input_glossary_and_rcg_matches
  - attach_core_front_door_context
  - dereference_rcg_refs
  - record_mindseye_run_telemetry
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.PlanPlanNodeSpec
    name: PlanPlanNodeSpec
    contract: "Canonical RCG 1 node record consumed and emitted by TwoRCGBridge."
```

```python
class TwoRCGBridge:
    def __init__(
        self,
        archive_root: Path | str,
        vault_dir: Path | str,
        model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct",
        session_epoch: str = "s1",
        alpha: float = 0.65,
        num_rungs: int = 4,
        remote_url: str = "",
    ) -> None: ...

    @property
    def plan_root(self) -> Path: ...
    def persist_connector_registry(self) -> Path: ...
    def save_connectors_to_rcg1(self) -> Path: ...
    def ingest_line_graph_connectors(self, line_graph: Any) -> int: ...
    def project_connectors_to_circuit(self) -> int: ...
    def annotate_rcg_statement(self, raw_item: str, focal_node_id: str, *, active_contract_text: str = "") -> Tuple[str, MultiAxisInputCertainty]: ...
    def build_active_rcg2_context(self, focal_node_ids: Sequence[str], backend: Any, query_sig64: Optional[Sequence[float]] = None) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
