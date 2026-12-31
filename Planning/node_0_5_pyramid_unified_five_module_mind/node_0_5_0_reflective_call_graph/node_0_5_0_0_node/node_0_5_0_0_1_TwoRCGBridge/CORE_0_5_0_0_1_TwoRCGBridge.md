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

- [write_rcg1_planplan_tree](node_0_5_0_0_1_0_write_rcg1_planplan_tree/CORE_0_5_0_0_1_0_write_rcg1_planplan_tree.md) — Persists a sequence of `PlanPlanNodeSpec` records into a strict folder-backed `RCG 1` `PlanPlan` directory tree (`CORE`/`CHECK`/`PROGRESS`/`DASHBOARD.md`), writes `.rcg1_<plan_subdir>_sidecar.json` with full epistemic metadata, enforces `_check_spec_purity`, resolves git root/remote via `_find_git_repo_info`, and commits a `rcg1_planplan_write` transition via `RCGGitTimeAxis`.
- [load_rcg1_planplan_tree](node_0_5_0_0_1_1_load_rcg1_planplan_tree/CORE_0_5_0_0_1_1_load_rcg1_planplan_tree.md) — Reconstructs a `Dict[str, PlanPlanNodeSpec]` map from an on-disk `RCG 1` `PlanPlan` archive under `self.archive_root / plan_subdir` by parsing every `CORE_*.md` via `_parse_simple_frontmatter` (zero PyYAML dependency) and hydrating structured epistemic fields from `.rcg1_<plan_subdir>_sidecar.json`.
- [rcg2_project](node_0_5_0_0_1_2_rcg2_project/CORE_0_5_0_0_1_2_rcg2_project.md) — Projects an `RCG 1` `PlanPlanNodeSpec` into a live 48-layer `RCG 2` KV latent handle and tri-coupled gain packet (canonical Phase B `rcg2_project`, compat `translate_node_to_rcg2` + `_is_handle_live`), encoding or mixing through canonical `V6` technical-brief abstraction wording (NEVER `'Summarize'`/`'Summary'`), registering `WarmHeader`, `ActiveRCGCircuit` edges, `RCGConnectorRegistry` bindings, and negative-constraint co-nodes.
- [register_glossary_term](node_0_5_0_0_1_3_register_glossary_term/CORE_0_5_0_0_1_3_register_glossary_term.md) — Registers a glossary term and definition under `@rcg/global` or a `G3`-isolated `scope_node_id` inside `self._scoped_glossary`, upserts global entries into `self.epistemic.glossary_terms` without allowing narrower scoped overrides to overwrite global truth, and encodes/caches deduplicated live `RCG 2` latent handles in `self._glossary_latent_cache` keyed by `(term_lower, scope_node_id, definition)`.
- [extract_and_register_glossary_definitions](node_0_5_0_0_1_4_extract_and_register_glossary_definitions/CORE_0_5_0_0_1_4_extract_and_register_glossary_definitions.md) — Zero-LLM `<1 ms` deterministic glossary extractor that invokes `_strip_prior_notes_header(raw_text)` first to prevent self-ingestion, matches 8 prioritized regex definition patterns (`_PAT_SCOPED_OVERRIDE`, `_PAT_DEFINE_EXPLICIT`, `_PAT_WALRUS_DEF`, `_PAT_BOLD_COLON`, `_PAT_BACKTICK_DEF`, `_PAT_NL_DEF`, `_PAT_IDENT_COLON`, `_PAT_PY_SIG`), filters structural headings/harness metadata/truncated trailing colons via `_SCANNER_STOP_LABELS`, preserves richer existing definitions over shorter signatures, and delegates new entries to `register_glossary_term`.
- [register_data_artifact](node_0_5_0_0_1_5_register_data_artifact/CORE_0_5_0_0_1_5_register_data_artifact.md) — Registers an isolated `M1` verbatim data/example/table/file-pointer artifact into the `Reflective Call Graph`: creates a `co_node` `WarmHeader` under `@rcg/input_analysis/overview` with `certainty_u=0.95`, computes `key_sig64`, encodes a canonical `'rcg2_data_artifact'` handle in `RCG 2` when `backend` is present, registers a companion glossary term, indexes `_data_artifact_symbols` for scanner retrieval bonuses, binds `data_for` connectors in `ActiveRCGCircuit` / `RCGConnectorRegistry`, and persists full verbatim JSON under `archive_root / 'data_artifacts' / '<slug>.json'`.
- [scan_input_glossary_and_rcg_matches](node_0_5_0_0_1_6_scan_input_glossary_and_rcg_matches/CORE_0_5_0_0_1_6_scan_input_glossary_and_rcg_matches.md) — Read-only `<1 ms` scope-aware scanner that extracts explicit `@rcg/...` references via `_RCG_REF_RE`, resolves `G3`-isolated glossary definitions (overlaying matching narrower scopes over `@rcg/global` without cross-scope leaks), scores non-falsified `vault.headers` by `key_sig64` cosine similarity + identifier overlap + ref/symbol bonuses up to `top_k`, and collects live `RCG 2` latent handles and gains.
- [attach_core_front_door_context](node_0_5_0_0_1_7_attach_core_front_door_context/CORE_0_5_0_0_1_7_attach_core_front_door_context.md) — Universal `<1 ms` front-door context enrichment entrypoint wired at `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M5`.
- [dereference_rcg_refs](node_0_5_0_0_1_8_dereference_rcg_refs/CORE_0_5_0_0_1_8_dereference_rcg_refs.md) — Horizon-2 Phase B `O(1)` in-memory Reference-Only Dereference-on-Read resolver paired with `dereference_and_validation` (`[0_5_1_1]`).
- [record_mindseye_run_telemetry](node_0_5_0_0_1_9_record_mindseye_run_telemetry/CORE_0_5_0_0_1_9_record_mindseye_run_telemetry.md) — Evaluates projected vs.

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
