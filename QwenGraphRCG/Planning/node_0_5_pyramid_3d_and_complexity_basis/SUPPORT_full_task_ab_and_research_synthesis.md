---
id: qwen_graph_rcg.pyramid_3d_and_complexity_basis.support.full_task_ab_and_research_synthesis
---

# SUPPORT — full_task_ab_and_research_synthesis

Comprehensive empirical findings and architectural synthesis combining:
1. Live full-task 5-Module Mind A/B/C benchmark (`ab_full_task_3d_basis.py`, `K = 6` sections, `max_ticks = 4`) on `Qwen/Qwen2.5-Coder-7B-Instruct` via `https://unnecessary-acknowledge-cholesterol-requesting.trycloudflare.com`.
2. Forensic trace analysis of the prior `K = 19` deep-2D stress trace (`live_flow_2d.json`).
3. Cross-benchmark synthesis with single-Core Benchmark A (`factoid_xray_3d.py`) and the next-generation **Hybrid Symmetric-3D + Subject-Relative Collapse & `RCG` Seam Rotation** proposal.

---

## Finding 1 — Live Full-Task 5-Module Mind A/B/C Results (`2d` vs `block_3d` vs `directed_3d`, `K = 6`)

Task: `SCATTERED_LEDGER_SPEC` (`6` sections `S1..S6` encoding coupled constants `BASE_UNIT_CENTS=250`, `TIER_STEP_UNITS=20`, `MAX_RECORD_UNITS=100`, `AUDIT_FLAG_CENTS=9000`, `PRIORITY_FEE_CENTS=750` pre-flag ordering, and `ValueError` guardrails), evaluated end-to-end through `FiveModuleMind` (`input_section_size=1050`, `coder_section_size=1050`, `logistics_section_size=1050`, `input_local_depth=1`, `block_count=3`, `max_ticks=4`) with an 8-test sealed `lab_tool_hook` (`validate_and_price_batch`). Total benchmark wall time: `9033.91s`.

| Arm (`pyramid_basis`) | Status | `input_module` `[INTSUM]` | `9000` Exact | `5000` Drift | `first_shot` (Tick 1) | `best_score` | `ticks_run` | `ticks_to_pass` | `total_llm_calls` | `wall_time_s` | `lab` Hook Progression |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| `2d` | ok | 8/8 | True | False | 7/8 | 7/8 | 10 | None | 1139 | 4178.18 | T1:7/8 -> T2:7/8 -> T3:7/8 -> T4:7/8 |
| `block_3d` | ok | 8/8 | True | False | 8/8 | 8/8 | 5 | 1 | 111 | 761.08 | T1:8/8 |
| `directed_3d` | ok | 8/8 | True | False | 4/8 | 4/8 | 10 | None | 1355 | 4094.61 | T1:4/8 -> T2:1/8 -> T3:1/8 -> T4:1/8 |

### Key Empirical Takeaways (Live A100)
- **`block_3d` Won Decisively on Accuracy, Speed, and Efficiency:** `block_3d` achieved **`8/8` `[INTSUM]` preservation**, **`8/8` first-shot pass on Tick 1** (`ticks_to_pass = 1`), **`111` total LLM calls**, and **`761.08s`** wall time—terminating immediately after Tick 1's `lab_module -> output_module` `VERDICT: PASS`.
- **`2d` Preserved `8/8` `[INTSUM]` After Marker Sanitization, Yet Stalled at `7/8` Downstream:** With `K = 6` (`input_local_depth=1`) and `_format_leaves_block` sanitization, `2d` no longer truncated `[Leaf 1..N]` or suffered `9000 -> 5000` drift (`8/8` `[INTSUM]`). However, `2d` failed `t5_max_units_rejection` on Tick 1 (`7/8`), and on repair ticks `T2..T4` `coder_module` emitted `"**SITREP:** coder_module is operational..."` boilerplate instead of updated code, remaining stuck at `7/8` across `4` repair cycles (`1,139` LLM calls, `4,178.18s`).
- **`directed_3d` Regressed Downstream (`4/8 -> 1/8`) Despite `8/8` `[INTSUM]`:** `directed_3d` preserved `8/8` in `input_module` (`5,028` chars), yet downstream `coder_module` fragmented across `K = 14..27` sections on repair prompts and emitted identity/SITREP boilerplate, degrading from `4/8` on Tick 1 to `1/8` on `T2..T4` (`1,355` LLM calls, `4,094.61s`—`12.2x` more calls than `block_3d`).

### Arm `2d`
- **Status:** `ok`
- **Intsum Preservation:** `8/8` (preserved: `['f1_base_unit_250', 'f2_tier_step_20', 'f3_discount_200_at_40', 'f4_max_units_100_reject', 'f5_audit_flag_9000', 'f6_priority_fee_750', 'f7_pre_flag_order', 'f8_value_error_guardrails']`; missed: `[]`; `has_9000_exact=True`, `corrupted_5000=False`, `input->logistics` chars: `3823`)
- **Downstream Test Scores:** `first_shot=7/8`, `best=7/8`, `final=7/8`, `ticks_run=10`, `ticks_to_pass=None`
- **Compute:** `1139` LLM calls (`168` batch calls), `4178.18s` wall time
- **`Core` Pyramid Geometry Observed (`live_flow_2d.json`):**
  - `input_module.service`: `K=7`, `local_depth=1`, `global_depth=3`, `global_up=[6, 3, 2, 1]`
  - `coder_module.service`: `K=2`, `local_depth=1`, `global_depth=0`, `global_up=[1]`
- **`lab_module` Hook Progression:**
  - Hook #1: `7/8 FAIL`
  - Hook #2: `7/8 FAIL`
  - Hook #3: `7/8 FAIL`
  - Hook #4: `7/8 FAIL`
- **Representative Downstream Pathways:**
  - `t1 coder_module -> lab_module`: ````python def validate_and_price_batch(records: list[dict]) -> dict:     result = {         "accepted": 0,         "rejected": 0,         "total_cents": 0,         "flagged_ids": []     }          for record in records: `
  - `t1 lab_module -> coder_module`: `VERDICT: FAIL 7/8 FAIL t5_max_units_rejection: AssertionError: expected {'accepted': 1, 'rejected': 1, 'total_cents': 20000, 'flagged_ids': ['ok']}, got {'accepted': 0, 'rejected': 2, 'total_cents': 0, 'flagged_ids': []}`
  - `t2 coder_module -> lab_module`: `**SITREP:** coder_module is operational and ready to process incoming [OPORD]/[FRAGO] and [TESTREP] messages for synthesizing or repairing pure-stdlib Python code.  ```python def validate_and_price_batch(records: list[di`
  - `t2 lab_module -> coder_module`: `VERDICT: FAIL 7/8 FAIL t5_max_units_rejection: AssertionError: expected {'accepted': 1, 'rejected': 1, 'total_cents': 20000, 'flagged_ids': ['ok']}, got {'accepted': 0, 'rejected': 2, 'total_cents': 0, 'flagged_ids': []}`
- **`input_module` Outbound Excerpt (first 1,200 chars):**
```text
'''plaintext
[INTSUM] validate_and_price_batch

=== PROJECTED_FACTOID_LEAVES ===
[Leaf 0]
[INTSUM] 
[PROJECTED_FACTOID_LEAVES]
- BASE_UNIT_CENTS = 250
- TIER_STEP_UNITS = 20
[ANSWER_CANVAS]
Function to validate and price batch records:
- Return {"accepted": 0, "rejected": 0, "total_cents": 0, "flagged_ids": []} if records are empty.
- Each record must have "id" and "units" (positive int).
- Raise ValueError for invalid records.
- Apply priority surcharge if record has "priority" == True.
- Append flagged IDs to "flagged_ids" if line_cents > 9000 cents.

[Leaf 1]
[INTSUM] 
[PROJECTED_FACTOID_LEAVES]
- BASE_UNIT_CENTS = 250
- TIER_STEP_UNITS = 20
- validate_and_price_batch(records: list[dict]) -> dict
[ANSWER_CANVAS]
Function to validate and price batch records:
- Return {"accepted": 0, "rejected": 0, "total_cents": 0, "flagged_ids": []} if records are empty.
- Each record must have "id" and "units" (positive int).
- Raise ValueError for invalid records.
- Apply priority surcharge if record has "priority" == True.
- Append flagged IDs to "flagged_ids" if line_cents > 9000 cents.

[Leaf 2]
[INTSUM] Telemetry Architecture Context and Audit Tag Ordering

For any accepted record, if `rec
```

### Arm `block_3d`
- **Status:** `ok`
- **Intsum Preservation:** `8/8` (preserved: `['f1_base_unit_250', 'f2_tier_step_20', 'f3_discount_200_at_40', 'f4_max_units_100_reject', 'f5_audit_flag_9000', 'f6_priority_fee_750', 'f7_pre_flag_order', 'f8_value_error_guardrails']`; missed: `[]`; `has_9000_exact=True`, `corrupted_5000=False`, `input->logistics` chars: `7111`)
- **Downstream Test Scores:** `first_shot=8/8`, `best=8/8`, `final=8/8`, `ticks_run=5`, `ticks_to_pass=1`
- **Compute:** `111` LLM calls (`26` batch calls), `761.08s` wall time
- **`Core` Pyramid Geometry Observed (`live_flow_block_3d.json`):**
  - `input_module.service`: `K=7`, `local_depth=1`, `global_depth=2`, `global_up=[3, 2, 1]`
  - `coder_module.service`: `K=3`, `local_depth=0`, `global_depth=2`, `global_up=[3, 2, 1]`
- **`lab_module` Hook Progression:**
  - Hook #1: `8/8 PASS`
- **Representative Downstream Pathways:**
  - `t1 coder_module -> lab_module`: ````python def validate_and_price_batch(records: list[dict]) -> dict:     BASE_UNIT_CENTS = 250     TIER_STEP_UNITS = 20     MAX_RECORD_UNITS = 100     AUDIT_FLAG_CENTS = 9000     PRIORITY_FEE_CENTS = 3 * BASE_UNIT_CENTS `
  - `t1 lab_module -> output_module`: `VERDICT: PASS 8/8 PASS All 8 scattered-ledger verification tests passed.  ```python def validate_and_price_batch(records: list[dict]) -> dict:     BASE_UNIT_CENTS = 250     TIER_STEP_UNITS = 20     MAX_RECORD_UNITS = 100`
- **`input_module` Outbound Excerpt (first 1,200 chars):**
```text
'''plaintext
[INTSUM]
1. Objective & Scope:
   - The objective is to validate and price a batch of records based on tiered discounts, max-unit rejections, and priority surcharges.
   - The scope includes handling multiple records efficiently and ensuring compliance with financial constraints and auditing requirements.

2. Hard Invariants & Constants:
   - BASE_UNIT_CENTS = 250
   - TIER_STEP_UNITS = 20
   - MAX_RECORD_UNITS = 100
   - AUDIT_FLAG_CENTS = 9000
   - PRIORITY_FEE_CENTS = 750

3. Key Structures & APIs:
   - Function Signature: `def validate_and_price_batch(records: list[dict]) -> dict`
   - Return Keys: `accepted`, `rejected`, `total_cents`, `flagged_ids`

4. Answer Canvas Notes:
   - The function must handle tiered volume discounts, reject records exceeding max units, apply priority surcharges, and flag potentially suspicious transactions for auditing.
   - Data integrity must be ensured, and appropriate surcharges must be applied before evaluating the audit condition.

5. NEXT_RECEIVER & SUGGESTED_CONTACTS:
   - NEXT_RECEIVER: logistics_module
   - SUGGESTED_CONTACTS: logistics_module

=== PROJECTED_FACTOID_LEAVES ===
[Leaf 0]
[INTSUM] 
[PROJECTED_FACTOID_LEAVES]
- Sh
```

### Arm `directed_3d`
- **Status:** `ok`
- **Intsum Preservation:** `8/8` (preserved: `['f1_base_unit_250', 'f2_tier_step_20', 'f3_discount_200_at_40', 'f4_max_units_100_reject', 'f5_audit_flag_9000', 'f6_priority_fee_750', 'f7_pre_flag_order', 'f8_value_error_guardrails']`; missed: `[]`; `has_9000_exact=True`, `corrupted_5000=False`, `input->logistics` chars: `5028`)
- **Downstream Test Scores:** `first_shot=4/8`, `best=4/8`, `final=1/8`, `ticks_run=10`, `ticks_to_pass=None`
- **Compute:** `1355` LLM calls (`162` batch calls), `4094.61s` wall time
- **`Core` Pyramid Geometry Observed (`live_flow_directed_3d.json`):**
  - `input_module.service`: `K=7`, `local_depth=1`, `global_depth=3`, `global_up=[7, 4, 2, 1]`
  - `coder_module.service`: `K=6`, `local_depth=1`, `global_depth=3`, `global_up=[6, 3, 2, 1]`
- **`lab_module` Hook Progression:**
  - Hook #1: `4/8 FAIL`
  - Hook #2: `1/8 FAIL`
  - Hook #3: `1/8 FAIL`
  - Hook #4: `1/8 FAIL`
- **Representative Downstream Pathways:**
  - `t1 coder_module -> lab_module`: `**SITREP:** coder_module is operational and ready to receive and process incoming [OPORD]/[FRAGO] and [TESTREP] messages for synthesizing or repairing pure-stdlib Python code.  ```python def validate_and_price_batch(reco`
  - `t1 lab_module -> coder_module`: `VERDICT: FAIL 4/8 FAIL t2_invalid_records_raise: AssertionError: expected ValueError for [{'id': 'a', 'units': 0}] t4_volume_discount_threshold: AssertionError: expected {'accepted': 2, 'rejected': 0, 'total_cents': 1775`
  - `t2 coder_module -> lab_module`: `**SITREP:** coder_module is operational and ready to receive and process incoming [OPORD]/[FRAGO] and [TESTREP] messages for synthesizing or repairing pure-stdlib Python code. Current module RCG summary indicates no issu`
  - `t2 lab_module -> coder_module`: `VERDICT: FAIL 1/8 FAIL t2_invalid_records_raise: AssertionError: expected ValueError for [{'id': 'a', 'units': 0}] t3_base_pricing: AssertionError: expected {'accepted': 1, 'rejected': 0, 'total_cents': 2500, 'flagged_id`
- **`input_module` Outbound Excerpt (first 1,200 chars):**
```text
'''plaintext
[INTSUM] 
1. Objective & Scope: The input_module receives raw task specifications from the Pyramid system, processes them to generate an `[INTSUM]`, followed by `PROJECTED_FACTOID_LEAVES`, and finally `ANSWER_CANVAS`. The output must strictly adhere to the specified format.

2. Hard Invariants & Constants: 
   - BASE_UNIT_CENTS = 250 (cents)
   - TIER_STEP_UNITS = 20
   - PRIORITY_FEE_CENTS = 750 (cents)
   - AUDIT_FLAG_CENTS = 9000 (cents)

3. Key Structures & APIs: 
   - validate_and_price_batch(records: list[dict]) -> dict

4. Answer Canvas Notes: 
   - The system processes records emitted by billing workers, summarizing them into structured totals. If a record has a priority flag set to True, it applies a priority surcharge as defined in Section S6. After calculating the final line amount in cents (`line_cents`), if this value exceeds the audit flag threshold (`AUDIT_FLAG_CENTS`), the record's ID is added to the list of flagged IDs in the order they were received. This ensures that downstream observability consumers handle data appropriately.

5. NEXT_RECEIVER & SUGGESTED_CONTACTS: 
   - NEXT_RECEIVER: logistics_module
   - SUGGESTED_CONTACTS: logistics_module

===
```


---

## Finding 2 — Forensic Discovery from the `K = 19` Deep-2D Stress Trace (`live_flow_2d.json`)

Forensic X-Ray of the pre-fix `K = 19` deep-2D stress run (`input_section_size=380`, `input_local_depth=2`) uncovered two distinct failure mechanisms that govern multi-module `Pyramid` pipelines:

### 2.1 Multi-Hop Numeric Drift & Top-Down Amplification

In the pre-fix `K = 19` `live_flow_2d.json` trace:
- `local_mixer` (`seq=15..34`) extracted `AUDIT_FLAG_CENTS = 36 * BASE_UNIT_CENTS = 9000` accurately from the local slice.
- `global_mixer` L1 (`seq=44`) still preserved `9000`.
- **At `global_mixer` L3 (`seq=51`)** — `4` abstraction hops removed from raw `S1` (`250`) and `S5` (`36 * BASE_UNIT_CENTS`) — the 7B mixer hallucinated **`AUDIT_FLAG_CENTS = 5000`**.
- `global_infuser` (`seq=54..64`) then **broadcast `5000` downward into 14 of 19 leaves**, overwriting the locally accurate `9000` truth held in `STORED_LOCAL_UP`!

Why 3D pairwise bases (`block_3d` and `directed_3d`) structurally mitigate this failure:
1. **1-Hop `z = 0` Coupling:** Instead of merging `S1` (`250`) and `S5` (`36 * BASE_UNIT_CENTS`) across `O(log K)` lossy abstraction hops where intermediate arithmetic drifts, `3D` pairs `(S_i, S_j)` directly at `z = 0` (`1` hop).
2. **Anchored Row Collapse:** Upward row collapse over `T[i <- j]` keeps `STORED_LOCAL_UP` anchored to subject `S_i` rather than letting a corrupted global apex overwrite local invariants across all `K` leaves.

### 2.2 Envelope Marker Spoofing Bug (`_format_leaves_block`) & Tunnel Robustness

1. **Envelope Marker Truncation:** In `live_flow_2d.json`, `input_module`'s `local_infuser` echoed `=== PROJECTED_FACTOID_LEAVES ===` and `=== ANSWER_CANVAS ===` inside `[Leaf 0]`. Downstream `_extract_marked_block` (`after.split(marker, 1)[1]` up to `\n=== [A-Z0-9_]+ ===`) truncated the `15,266`-char `PROJECTED_FACTOID_LEAVES` envelope after 10 lines (`coder_module` never received `[Leaf 1..N]`) and replaced the real `ANSWER_CANVAS` with `[Leaf 0]`'s partial `Constants:` list.
   - **Fix (`graph_model_v2.py`, `_format_leaves_block`):** Sanitize nested `=== SOME_MARKER ===` header lines inside every individual `leaf` (`re.sub(r"(?m)^\s*===\s*([A-Z0-9_ ]+?)\s*===\s*$", r"[\1]", leaf.strip())`) before joining under the top-level envelope marker.
2. **Cloudflare Tunnel Timeout Resilience:** Raised `QwenBackend.complete` and `QwenBackend._post_http_batch` HTTP timeouts from `90s` to `240s` with `3` attempts (`for attempt in range(3):`) retrying transient `502, 503, 504, 520, 522, 524` and socket timeouts so long multi-tick Mind runs survive transient tunnel pauses (`0` failed arms across `2.5h` live execution).

---

## Finding 3 — Cross-Benchmark Synthesis & Next-Generation Architecture

### 3.1 Continuous Complexity Basis under `Complexity Fund`

Across both single-Core Benchmark A (`factoid_xray_3d.py`, `N = 8`) and full-task `FiveModuleMind` (`ab_full_task_3d_basis.py`, `K = 6`), the Pyramid `Complexity Basis` forms a continuous compute-vs-coupling spectrum governed by `Request.fund`:
- **`2D` (`O(K)`):** Cheapest per single Pyramid, but cross-section coupling requires `O(log K)` abstraction hops, inviting numeric drift (`9000 -> 5000` at `K = 19`) and missed cross-section invariants (`t5_max_units_rejection` at `K = 6`, stalling at `7/8` for `1,139` calls).
- **`Block-3D` (`O(K^2 / B)`):** Partitions `K` sections into `B` super-sections (`M = K / B` each) and applies pairwise 3D interaction within super-sections plus an optional `B x B` apex pyramid—capturing cross-section coupling cleanly without quadratic explosion (`111` calls, `8/8 PASS` on Tick 1).
- **`Directed-3D` (`O(K^2)`):** Evaluates all `K^2` perspective-biased cells `T[i <- j]` and runs `K` error-quarantined upward row-collapse pyramids. On untuned 7B weights inside multi-tick `coder_module`, quadratic expansion (`1,355` calls) coupled with abstain/boilerplate collapse degraded code output (`4/8 -> 1/8`).

### 3.2 Untuned-7B Abstain-Shortcut Phenomenon & The Raw-Leaf Grounding Gap

1. **Untuned-7B Abstain-Shortcut Bias:** On untuned `Qwen2.5-Coder-7B-Instruct`, open-ended abstain gates (`NO_COUPLING` / `FACTOID: NONE`) inside off-diagonal `T[i <- j]` cells exhibit an **abstain-shortcut bias**: in Benchmark A (`N = 8`), `56/56` off-diagonal cells emitted `NO_COUPLING` (`0` row-collapse calls triggered), and a strict post-check variant (`Directed-3D v2`) dropped recall from `11/14` to `9/14`. Conversely, `Block-3D` super-section pooling forces co-located sections through joint synthesis without offering a one-token `NO_COUPLING` escape hatch—explaining why `Block-3D` achieved both `10/14` (at `22` calls) in Benchmark A and `8/8` first-shot pass (at `111` calls) in the full 5-Module Mind!
2. **The Raw-Leaf Grounding Gap (`_forward_block_3d` vs `_forward_directed_3d`):** Comparing `graph_model_v2.py` lines `1273–1286` vs `1368` explains why `Block-3D` achieved `8/8` first-shot `PASS` while `Directed-3D` dropped to `4/8 -> 1/8` downstream despite `8/8` `[INTSUM]` constants:
   - `_forward_block_3d` concludes with a downward **`local_infuser` re-grounding pass directly over verbatim `z = 0` `sections[idx]`** (`self._local_infuser_item(top_seed, collapsed_blocks[sec_to_block[idx]], sections[idx], ...)`), anchoring every 3D cross-block coupling onto uncorrupted raw base text (preserving strict operators like `units > MAX_RECORD_UNITS` vs `>=`, exact `ValueError` contracts, and the `20%` discount formula).
   - `_forward_directed_3d` set `local_down[0] = infused_rows` directly from `collapsed_rows` (built from `160`-token `diag_outs[i]` summaries without a downward `local_infuser` pass against raw `sections[idx]`), causing `[Leaf 0]` to hallucinate pseudocode (`try/except Exception: rejected += 1`) and drop the `20%` volume discount rule (`t4`), while also incurring `O(K^2)` call expansion (`K = 14..27`, `1,355` calls) across `coder_module` repair prompts.
   - **Architectural Law:** *Every* 3D Pyramid basis (`Block-3D`, `Symmetric-3D`, `Directed-3D`) MUST terminate with a downward `local_infuser` re-grounding pass against verbatim `z = 0` `sections[idx]`, AND `O(K^2)` 3D bases should run selectively on spec-digestion Pyramids (`input_module`) or `Block-3D` (`O(K^2 / B)`) rather than un-capped repair transcripts.

### 3.3 Next-Gen Architecture Proposal — Hybrid Symmetric-3D + Subject-Relative Collapse, Raw-Leaf Re-Grounding & `RCG` Seam Rotation

To combine `Directed-3D`'s subject-anchored quarantine with `Block-3D`'s compute efficiency and eliminate multi-hop drift, `NO_COUPLING` abstain shortcuts, and the Raw-Leaf Grounding Gap:
1. **Symmetric Upper-Triangle Extraction (`K(K-1)/2` cells):** Compute each unordered pair `{i, j}` **once** (`50%` fewer pair calls than `Directed-3D`'s `K(K-1)` off-diagonals) using an affirmative fact/coupling schema (no single-token `NO_COUPLING` shortcut; emit explicit `COUPLED_FACTS` or `INDEPENDENT_FACTS` summary).
2. **Subject-Relative Anchor Projection (`K` Upward Collapse Pyramids) + Mandatory `z = 0` Raw-Leaf Re-Grounding:** During row `i`'s collapse, project each incident cell `{min(i, j), max(i, j)}` onto anchor `S_i` alongside `T[i, i]`, and **always terminate with a downward `local_infuser` pass against verbatim `sections[i]`** so local boundary operators (`>` vs `>=`) and exception contracts are never lost.
3. **`RCG` Seam Rotation on `VERDICT: FAIL`:** When `lab_module` returns `VERDICT: FAIL` under `Block-3D`, use `RCG` coupling-distance residuals between failed test assertions and section signatures to **rotate super-section boundaries** on the next repair tick, bringing previously separated cross-block dependencies into the same `3D` block at `O(K^2 / B)` cost.

---

## Addendum — Default `Block-3D` Paradigm Adoption & `z = 0` Re-Grounding Validation

Following `@dee`'s sign-off, `FiveModuleMind` now defaults `input_module` to `pyramid_basis="block_3d"` (`input_block_count=4`, while keeping `coder_module` and downstream modules on `"2d"`), and `_forward_directed_3d` now executes the same downward `z = 0` `local_infuser` raw-leaf re-grounding pass as `_forward_block_3d`.

### Live Colab A100 Verification (`SCATTERED_LEDGER_SPEC`, `Qwen/Qwen2.5-Coder-7B-Instruct`)

| Arm | Input Basis | Coder Basis | INTSUM | First-Shot Test | Best Test | Ticks Run / To Pass | Total LLM Calls | Wall Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Out-of-the-box `FiveModuleMind()` | `block_3d` -> `block_3d` | `2d` -> `2d` | 8/8 | 7/8 | 7/8 | 6 / None | 200 | 1175.35 |
| Re-grounded `directed_3d` | `directed_3d` -> `directed_3d` | `2d` -> `2d` | 8/8 | 4/8 | 4/8 | 4 / None | 149 | 709.78 |

- Results artifact: `Projects/graph_model_v2/live_default_block3d_and_regrounded_directed3d.json`
- `directed_3d` `z = 0` re-grounding telemetry: `call_counts={'local_up': 7, 'global_up': 48, 'global_down': 0, 'local_down': 7}`, `local_infusion_calls_per_layer=[7]`.

---

## Addendum 2 — True Block-Diagonal `B × (M × M)` 3D Multi-Pyramid (`block_diag_3d`) Live Validation (`N = 12, B = 3, M = 4`)

- **Implementation (`graph_model_v2.py`)**: Added `"block_diag_3d"` as a first-class Pyramid basis across `Pyramid`, `Core`, `Trinity` (`BASIS: BLOCK_DIAG_3D`, `marginal_basis_cost = B * (K/B)^2 * 1.5`), and `MockDeterministicBackend` (`bdiag_z0_diag`, `bdiag_z0_pair`, `bdiag_local_quad`, `bdiag_global_quad`, `bdiag_down_infuse`).
- **Geometry (`Pyramid._forward_block_diag_3d`)**: Partitions `K` sections into `B` super-sections of size `M_b`:
  1. `z = 0` upper-triangle pairwise base (`0 <= r <= c < M_b`, mirrored to `M_b × M_b`, no `NO_COUPLING` abstain);
  2. Local 3D `2×2 → 1` stride-1 sliding quadruple mixing (`M_b × M_b → (M_b-1) × (M_b-1)`, upper-triangle mirrored);
  3. Global 3D `2×2 → 1` stride-2 disjoint quadruple halving to per-block `1×1` `Apex_b`, plus `B → 1` top tree;
  4. Way-down global infusion (`bdiag_down_infuse`) into each super-section;
  5. `O(M_b^2) → O(M_b)` row-wise upward collapse + mandatory `z = 0` `local_infuser` raw-leaf re-grounding `S'[0..K-1]`.
- **Benchmark (`Projects/graph_model_v2/xray_block_diag_n12.py`)**: `N = 12` (`B = 3, M = 4, d_local = 1`) with `F* = 18` deterministic factoids (`12` Tier-1 atomic constants `S0..S11` + `6` intra-super-section `|i - j| = 3` couplings pairing `(S0, S3)`, `(S4, S7)`, `(S8, S11)`), executed live on `tlp1` dual-port `llama-server` (`127.0.0.1:8082` + `127.0.0.1:8084`, `Qwen/Qwen2.5-Coder-7B-Instruct`, `total_wall_time_s = 3512.96s`).

### Live `tlp1` Dual-Port 3-Arm Comparison (`live_block_diag_n12_results.json`)

| Arm | Call Breakdown (`local_up / global_up / global_down / local_down` + `distill`) | Total Calls | Wall Time (s) | Total Recall | T1 (12) | T2 `|i-j|=3` (6) | Missed Factoids |
|---|---|---:|---:|---:|---:|---:|---|
| `2d` (`d_local = 1`) | `11 / 10 / 22 / 12 + 1` | 56 | 1117.50 | **15/18 (83.3%)** | 11/12 | 4/6 | `T1_7`, `T2_B1_ARITH`, `T2_B1_TYPE` |
| `block_3d` (Coarse `K→B`, `B=3`) | `9 / 8 / 0 / 12 + 1` | 30 | 652.64 | **17/18 (94.4%)** | 12/12 | 5/6 | `T2_B0_ARITH` (`2070` vs `270`) |
| `block_diag_3d` (`B=3, M=4, d=1`) | `48 / 47 / 3 / 12 + 1` | 111 | 1742.83 | **15/18 (83.3%)** | 12/12 | 3/6 | `T2_B1_ARITH`, `T2_B1_TYPE`, `T2_B2_ARITH` |

### Empirical Diagnosis
- **`block_diag_3d` zero-hallucination & exact `T1` + `(S0,S3)` coupling**: Achieved `12/12` Tier-1 recall and exact `TOTAL_SHARDS = 45 * 6 = 270` + `180s/240s` + `65ms/40ms` without hallucinating extra constants (whereas `2d` hallucinated `Endianness = BIG_ENDIAN` and `block_3d` hallucinated `TOTAL_SHARDS = 2070`).
- **Multi-hop rewrite attrition in `block_diag_3d` at 7B**: Passing findings through 4 sequential `160`-token 7B summarizations (`z=0 pair -> 3×3 -> 2×2 -> 1×1 -> 3→1 -> down_infuse -> row_collapse -> local_infuser`) caused symbol/value attrition (`StreamCap.MAX_QUANTS = 8` typo, `RawLedgerFrame` dropped leaving only `VerifiedLedgerFrame`, and `TOTAL_FEE = BillingMeter.UNIT_TARIFF * TierPolicy.SURCHARGE_MULT` left un-evaluated symbolically instead of `600`).
- **Coarse `block_3d` efficiency advantage at `N = 12, B = 3`**: With only `30` calls (`652.64s`, `2.67×` faster than `block_diag_3d`), `block_3d` hit `17/18` (`94.4%`), missing only `T2_B0_ARITH` (`2070` arithmetic slip). Offline deterministic `--mock` check verified structural correctness (`block_diag_3d`: `18/18` vs `block_3d`: `17/18` vs `2d`: `15/18`).

---

## Addendum 3: ResNet `z = 0` Pairwise Skip + Zero-LLM-Call RCG Affinity Clustering (`live_rcg_and_resnet_bdiag_results.json`)

Implemented three lessons-learned upgrades in `graph_model_v2.py` (synced to `five_module_mind_runs/graph_model_v2.py`):
1. **ResNet-Style `z = 0` Pairwise Skip in `_forward_block_diag_3d`**: Preserved un-rewritten `grid0[b][local_i]` row bullets directly into `_collapse_rows_upward` + `_local_infuser_item` (paired with `top_seed + Apex_b + block_down_ctx` and verbatim raw section), plus explicit exact-arithmetic & dual-type-name rules in `sys_z0` / `bdiag_z0_pair`.
2. **Deterministic Zero-LLM-Call RCG Affinity Re-Partitioning (`rcg_repartition: bool = False`)**: `_rcg_affinity_permutation(sections, super_section_size)` computes IDF-weighted domain identifier/symbol/unit overlap to cluster coupled cross-block sections into shared `B × B` diagonal pyramids before `z = 0` pairing, then un-permutes `local_down[0]` back to canonical order via `inv_perm`.
3. **Default `coder_pyramid_basis: str = "block_3d"` in `FiveModuleMind.__init__`**: Aligns both `input_module` and `coder_module` on `block_3d` by default.

### Controlled Live `tlp1` 3-Port (`:8082` + `:8083` + `:8084`, 6 slots) Adversarial Cross-Block Validation (`total_wall_time_s = 4319.44s`)

| Arm | Order & Config | Co-Located Pairs | Total Calls | Wall Time (s) | Recall | T1 (12) | T2 (6) | Missed Factoids |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Arm A (`arm_a_intra_resnet`) | Intra-Block `|i-j|=3`, ResNet Skip, `rcg=False` | 3/3 | 111 | 1488.78 | **17/18 (94.4%)** | 12/12 | 5/6 | `T2_B1_TYPE` |
| Arm B (`arm_b_adv_unclustered`) | Adversarial Cross-Block `|i-j|=9`, ResNet Skip, `rcg=False` | 0/3 | 111 | 1379.71 | **17/18 (94.4%)** | 12/12 | 5/6 | `T2_B0_ARITH` |
| Arm C (`arm_c_adv_rcg`) | Adversarial Cross-Block `|i-j|=9`, ResNet Skip + **RCG (`rcg=True`)** | 3/3 | 111 | 1450.95 | **16/18 (88.9%)** | 11/12 | 5/6 | `T1_5, T2_B2_ARITH` |

- **RCG Recovered Permutation (`Arm C`)**: `perm = [0, 9, 1, 10, 2, 11, 6, 3, 4, 5, 7, 8]` -> reordered original section IDs `[0, 3, 4, 7, 8, 11, 2, 1, 5, 9, 6, 10]`, co-locating `3/3` planted pairs (`{'B0:(S0,S3)': True, 'B1:(S4,S7)': True, 'B2:(S8,S11)': True}`) into shared `4×4` diagonal pyramids with **0 extra LLM calls**.
