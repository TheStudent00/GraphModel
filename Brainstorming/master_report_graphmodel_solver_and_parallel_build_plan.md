# Master Report: `GraphModel` Coder Ergonomics, Pure Deductive/SMT Frame Solver, `PseudoCoup` Lowerer Probing, and Parallel Build Plan

**Date:** 2026-12-25 (`@dee` `seq 8607`–`8722` in `#virtual-containers` `[admin/GraphModel/brainstorm]`)
**Core Rule for Execution:** Build and prove the **pure mechanical solver 100% without LLMs first** on Tower (`z3` + deductive synthesis + `CEGIS` + Version Space $V$), then wire it into `GraphModel` alongside parallel clone tracks for small-node planning splits, real CPython C-lowerer `words`/`context`/`infra` probing, and a statistically powered open-source `ToDo` benchmark.

---

## Part I — What We Discovered Empirically & Where `GraphModel` Stands Today

### 1. Deterministic `placeholder_<Type>()` Build Scaffolding Works End-to-End
- **What physically happened:** During the `ToDo` build phase (`NODE_IMPL_2A -> 2B`), telling the `14B` coder model never to write dummy `return []` or `return False` lines while `ToDo` slots remain — and instead having our AST pass synthesize plain source-level `class placeholder_<Type>(<Type>):` subclasses (`def placeholder_bool() -> bool: return False` for Python's non-subclassable `bool`) plus `return_placeholder = placeholder_<Type>()` tails — eliminated fragile post-hoc AST stub-guessing completely.
- **Verified edge behaviors:** Guard-only skeleton drafts (`if not isinstance(...): raise ...` with no body yet) are deterministically promoted from `M3a`'s planned `sub_nodes` manifest, nested closures (`def dfs(...) -> bool:`) are scoped independently without leaking dead lines onto outer methods, and every `return_placeholder` line and `placeholder_*` definition is stripped cleanly once open `ToDo` count reaches `0`.

### 2. Coder Ergonomics (`Study A` on Open-Source Code + Live `TaskScheduler` `9 of 10` Lift)
- **Three clear behaviors observed on real open-source functions (`12` slots across `8` packages on Tower + Colab A100 `Qwen2.5-Coder-14B-Instruct`) and confirmed in `GraphModel`:**
  1. **Warm momentum matters most:** Having a finished sibling `if` branch or helper method in real code right above the `ToDo` consistently sharpened the model's structural token decisions across every context radius. Expanding easy leaf helpers first (`rank_todo_slots_easy_first`) gives harder `ToDo`s below them a concrete rail to ride.
  2. **One degree of separation (`1`-hop `co-node`s) is the sweet spot:** Showing full code only for immediate `1`-hop neighbors (direct callees, callers, and methods touching the same `self.*` state) matched full-file pass rate (`11 of 12` vs. `9 of 12` at `0`-hop) at a fraction of the prompt size, whereas stretching stubs out to `2+` hops added distraction.
  3. **Live `GraphModel` confirmation — and the monolith boundary:** Putting `1`-hop foveated views + easy-first `ToDo` ordering into `M3b` (`NODE_IMPL_2B` / `2C`) lifted `TaskScheduler` smoothly to **`9 of 10`** (`3 -> 4 -> 7 -> 8 -> 9`, where methods are `~15–25` lines; the single miss was a variable-shadowing slip reusing `task_id` in an inner loop). By contrast, `QueryDSL` stayed at **`3 of 10`** because `evaluate_query` remained a `~90`-line nested-closure monolith — proving large functions must be split into small `sub_nodes` *before* coding or solving.
- **Honest statistical catch:** `12` open-source slots (`9/12` vs `10/12` vs `11/12`) is directional, not statistically definitive. We need `~250` real `pytest`-backed slots on Tower before claiming tight confidence intervals.

### 3. Leaf Horizon Study (`Study B`) — Why Token-Probability Forks Failed and Structure Extraction Worked
- **What failed (`3 of 10`, zero gain over baseline):** Swapping tokens where the `14B` model's top-2 token probabilities were close (`p_1 - p_2 < 0.35`) failed completely because small models are *uncertain* on harmless formatting/variable names and *confidently wrong* once autoregressive momentum locks in a backwards loop (`in_degree[dep] += 1`), while real polarity flips require changing coupled lines together.
- **What worked — and its catch (`10 of 10` in `1.94 ms`):** Asking the `14B` model to extract high-level decision rules and handing them to `4` small Python/Z3 solvers passed all `10 of 10` leaf traps — proving the *division of labor* works, while exposing that hand-writing a separate solver per domain family does not scale without a general formal solver.

### 4. Perpetual `RCG` Accumulation Already Live on Disk
- **Persistent Laboratory Tool Registry (`@rcg/lab_tools/*`):** `saved_module_flows/rcg_lab_tools_registry.json` persists reusable `M4` Laboratory tools across runs as first-class `RCG` `sub_nodes` (`owner="laboratory"`), hydrated into planning and synthesis automatically.
- **Append-Only Compressed Falsified-Node Archive:** `saved_module_flows/rcg_falsified_archive/falsified_rcg_nodes.jsonl.gz` preserves 100% of wrong/superseded `RCG` attempts, counterexample witnesses, and diffs against verified winners (`archived_falsified` steps out of active prompts while keeping every contrastive failure on disk for future learning).

### 5. Honest Audit of the Two Gaps Not Solved Yet
1. **No real general solver is in `GraphModel` yet:** What was put into `m3c_synthesis_probing.py` was only an coding-time LLM multiple-choice guesser (`14B` writing 2–3 Python method guesses + `assert` snippets run via `exec()`, which even threw out valid candidates when `14B`'s own test setup forgot `scheduler = TaskScheduler()`). Hypotheses belong in **high-level planning** as a justified blueprint, solved by a **true deterministic deductive / SMT solver** (not LLM code-guessing).
2. **Real `PseudoCoup-LLM_Deslop` CPython C source has not been run yet:** `run_pseudocoup_lang_parts_graphmodel.py` only proved our tracing + detector-injection plumbing on an embedded `205`-line, `9`-function toy Python lowerer — **not** the real CPython 3.13.15 C compiler files (`Python/compile.c`, `symtable.c`, `ceval.c`, etc.) sitting in `pseudocoup_sandbox/Projects/extract_lang_parts/lang_sources/cpython/`.

---

## Part II — Complete Architecture: High-Level Blueprint -> Deductive / SMT Solver & Codebase Probing

### 1. High-Level Plan & Control-Flow Factoring (Level-Invariant Across Pyramid Altitudes)
- **Control-flow factoring in planning (`M3a`):** Every `if / elif / else` branch is factored into a routing predicate plus separate branch `sub_nodes`, and every loop (`for` / `while`) is factored into a single-step transition `step(accumulator_state, item, frame_vars) -> next_accumulator_state` plus a standard fold/traversal wrapper.
- **Unified leaf and middle levels:** Once control flow is factored out, every target `node` reduces to a **straight-line mapping** `(inputs + accessible frame objects -> output)`:
  - At a **bottom leaf**, frame objects are primitive values and built-in operators (`+`, `<=`, `dict[k]`, `set.add`).
  - At a **middle `node`**, frame objects are its immediate `sub_nodes` and `co-nodes` treated as typed black-box operations (`f: A -> B`, `g: (B, C) -> D`).
  - Therefore, **one exact frame-wiring solver works at every level of the PlanPlan tree**.

### 2. Iterative `LLM <-> Lab` Data Synthesis & Sub-Part Seam Splitting
- **Lab as exact calculator/tracer:** Because LLMs are unreliable mental calculators, planning iteratively proposes concrete and contrastive inputs while `M4` (the Laboratory) executes calculations and traces so every intermediate value is exact.
- **Scaling examples naturally:** Contrastive example generation continues until surviving ambiguity stops shrinking (never capped at a fixed `2–3` quota).
- **Intermediate expectations as design-splitting seams:** Whenever a step-by-step trace reveals multiple sequential intermediate values (`input -> mid_1 -> mid_2 -> output`), each intermediate seam breaks the `node` into smaller sub-parts (`input -> mid_1`, `mid_1 -> mid_2`, `mid_2 -> output`) with a tiny operation bound (`<= k` ops, typically `1–3` ops per sub-part) requiring far less intelligence.

### 3. The High-Level Trimmed Blueprint (What Planning Supplies — Zero LLM Code Guessing)
Before any code is synthesized for a tricky `node`, planning produces a formal **Frame Blueprint**:
1. **Typed Signature & Frame Inventory:** `inputs`, `output_type`, and accessible `frame_objects` (variables + typed `sub_node` / `co-node` callables).
2. **Operation Bound & Interaction Graph:** Maximum operation count `k`, allowed operator kinds, and sparse interaction edges (*which frame variables are allowed to combine with which*).
3. **Explicit Negative Axioms (*"What It Knowably Isn't"*):** Structural exclusions (`!mutates(x)`, `!ignores(arg_i)`, forbidden operator pairs, and archived falsified `RCG` signatures).
4. **Lab-Verified Worked Traces With `[LITERAL]` vs. `[ABSTRACT]` Intent Tags:** Concrete `(input -> step values -> output)` tuples where constants/tags meant to stay fixed (`'OP'`, `'FAILED'`, `0`) are tagged `[LITERAL]` and values meant to generalize into variables/parameters are tagged `[ABSTRACT]` (`GuiGui` marked-referent style).

### 4. The Pure Mechanical Solver (Built & Verified 100% Without LLMs First on Tower)
Given a formal **Frame Blueprint**, the mechanical solver constructs the exact set of valid AST wirings using three non-brute-force proof/SMT engines working together:

1. **Component-Based Symbolic Wiring in Z3 / SMT (`CDCL` + `UNSAT`-Core Pruning):**
   - Represents an unknown `<= k`-operation straight-line program symbolically via line/slot location variables (`op_choice[i]`, `arg_wire[i, j]`, `const_val[i]`) inside `z3` (`Brahma` / component-based synthesis encoding).
   - Encodes type compatibility (Curry-Howard proposition matching), interaction-graph edges, *"knowably isn't"* exclusions, `[LITERAL]`/`[ABSTRACT]` binding rules, and Lab-computed trace equations as logical constraints.
   - Whenever a partial wire assignment conflicts, Z3's `CDCL` / theory propagation extracts the **minimal conflicting wire clause (`UNSAT` core)**, eliminating entire exponential families of invalid ASTs in one deduction step.
2. **Backward Goal-Directed Sub-Goal Refutation (Bidirectional Meet-in-the-Middle):**
   - Applies operator inverse specifications backward from the target output / intermediate values (`F^{-1}(target_out)`): if no valid input sub-goal can produce `target_out` under `F` (e.g. length, monotonicity, key-set, or type-tag mismatch), `F` and its entire argument subtree are refuted in `O(1)` before wiring expansion.
3. **Universal Counterexample Proving (`CEGIS` `∀ inputs`) & Version-Space Output ($V$):**
   - After finding a candidate wiring satisfying the finite traces, Z3 runs an **adversary query** (`∃ valid_input` satisfying preconditions where postconditions/invariants fail, or where two surviving wirings `h_1(x) != h_2(x)` disagree).
   - Returns the exact **Version Space $V$** of surviving verified ASTs:
     - **$|V| = 1$:** Uniquely proved AST -> compile directly to clean Python source.
     - **$|V| = 0$:** Contradiction -> return the minimal `UNSAT` core pinpointing which trace step or *"knowably isn't"* axiom conflicted.
     - **$|V| > 1$:** Genuine under-specification -> return the surviving equivalence classes **plus one concrete distinguishing witness input $x^*$** where $h_1(x^*) \neq h_2(x^*)$ so the Lab / planner / `@dee` can bisect $V$ in `1` query.

### 5. Active Existing-Codebase Probing & Future Bootstrapping (`PseudoCoup` + `GuiGui` Loop)
- **Orthogonal `PseudoCoup-LLM_Deslop` lowerer isolation (`words`, `context`, `infra`):**
  1. Small LLM labels contrastive seed Python programs along the three orthogonal axes: **`words`** (user-written vocabulary collapsing `HiHo` + `HiOp`), **`context`** (compile-time scope/symbol/jump-target resolution emitting `0` runtime opcodes), and **`infra`** (hidden `lowering_time` layout/CFG facts + `runtime` frames, closure cells, refcounting, unwinding, and dynamic type-slot dispatch).
  2. Persistent Lab C-tracer compiles/runs those contrastive snippets through real CPython 3.13.15 C lowerer files (`Python/compile.c`, `symtable.c`, `ceval.c`, etc.) under `gcov` / function+branch coverage, computing differential sets (`visited(I^+) - visited(I^-)`) to narrow mixed C files down to exact C functions/branches.
  3. Boundary-flag detectors (`flag(unit_id, part, phase)`) are inserted at those narrowed C sites and verified on **known labeled snippets** (`context` emits `0` opcodes) AND **unseen Python modules** (incidental firing proves true abstraction).
- **Future `100 -> Millions` Bootstrapping (`NN/GAT` as Hypothesis Proponent, Never Ground-Truth Worker):**
  - Once the mechanical Version-Space solver and C-lowerer tracer act as airtight deterministic falsifiers, `~100` verified seeds bootstrap a `GAT/NN + Solver` loop proposing counterfactuals and learning to trim dead branches from the growing `falsified_rcg_nodes.jsonl.gz` archive without ever risking model collapse.

---

## Part III — Parallel Build Plan (Pure Zero-LLM Mechanical Solver First + Parallel Clone Tracks)

Per `@dee` (`seq 8722`), we separate the **pure mechanical solver** from LLM prompting completely at first, while parallel clone tracks prepare the surrounding benchmarks and real CPython C-lowerer harness on Tower:

| Track | Scope & Execution Mode | Concrete Deliverables & Verification Gate (All Compute on Tower `tlp1`) |
| :--- | :--- | :--- |
| **Track 1 (Priority #1 — Zero-LLM Standalone First)** | **Pure Mechanical Deductive / Z3 Frame Solver (`mechanical_frame_solver.py`)** — `0` LLM calls, pure deterministic Python + `z3` on Tower | 1. Formal `FrameBlueprint` schema (`inputs`, `output_type`, typed `frame_ops` supporting both primitive leaf ops and black-box middle-level `sub_node` callables, `op_bound_k`, `interaction_edges`, `knowably_isnt` axioms, `[LITERAL]`/`[ABSTRACT]` trace tuples, pre/post invariants).<br>2. Backward inverse-spec refutation + Z3 symbolic line-wiring solver (`UNSAT`-core extraction) + `∀`-input `CEGIS` verifier + Version-Space enumerator returning `(V, unsat_core, distinguishing_witness_x)` and compiling surviving wirings to clean Python ASTs.<br>3. Standalone zero-LLM test suite (`test_mechanical_frame_solver.py`) proving `|V|=1` unique synthesis, `|V|=0` `UNSAT`-core pinpointing, `|V|>1` distinguishing-input generation, leaf-level traps (DAG edge step, boundary `<` vs `<=`, state guard, slice math), AND middle-level black-box `sub_node` composition. |
| **Track 2 (Parallel Clone)** | **PlanPlan Control-Flow & Intermediate-Seam Splitter (`planplan_seam_splitter.py`)** | 1. Enforce branch factoring (`if/elif/else` -> routing node + branch `sub_nodes`), loop step factoring (`step(state, item)`), and `>25–30` line monolith splitting along intermediate trace seams in `M3a` (fixing `QueryDSL`'s 90-line `evaluate_query` monolith structurally).<br>2. Clean hook interface ready to hand formal `FrameBlueprint` specs to Track 1's `mechanical_frame_solver.py` (retiring ad-hoc LLM multi-function guessing in `m3c_synthesis_probing.py`) once Track 1 passes standalone review. |
| **Track 3 (Parallel Clone)** | **Real `PseudoCoup-LLM_Deslop` CPython C-Lowerer Tracing & Flagging Workbench (`cpython_c_lowerer_tracer.py`)** | 1. Retire the toy 205-line Python reference lowerer; build persistent `@rcg/lab_tools/cpython_c_differential_tracer` on Tower compiling/instrumenting real CPython C lowerer sources (`pseudocoup_sandbox/Projects/extract_lang_parts/lang_sources/cpython/` / CPython `compile.c`, `symtable.c`, `ceval.c`) with `gcc`/`gcov` function+branch probes.<br>2. Verify contrastive Python snippet tracing (`local` vs `closure cell`, `loop break/continue` vs `linear`, `dynamic slot` vs `const`), C boundary-flag detector insertion, `0`-opcode `context` invariant checks, and incidental flagging across unseen PyPI files. |
| **Track 4 (Parallel Clone)** | **Statistically Powered `~250`-Slot Open-Source `ToDo` Inpainting Benchmark (`oss_250_todo_benchmark.py`)** | 1. Automated AST + `pytest` slot extractor on Tower across our verified PyPI corpus (`200–300` real whole-function, co-depth branch, and loop-step `ToDo` slots with passing `pytest` harnesses).<br>2. Gives tight confidence intervals on `1`-hop foveated + warm-momentum context views and serves as the large-scale real-world testbed once Track 1 + Track 2 integrate into `GraphModel`. |

### Integration Sequence
1. **Wave 1 (Immediate Parallel Launch, `0` LLM Coupling on Track 1):** Run **Track 1** (pure zero-LLM mechanical Z3/deductive solver on Tower) in parallel with **Track 2** (small-node / intermediate-seam splitter), **Track 3** (real CPython C-lowerer `gcov` tracer + boundary-flag harness on Tower), and **Track 4** (`~250`-slot open-source `ToDo` extractor on Tower).
2. **Wave 2 (Review & Wire-In):** Once Track 1's pure mechanical solver is verified standalone (`|V|=0, 1, >1`, `UNSAT` cores, `CEGIS`, leaf + middle-level `sub_node` composition) and reviewed with `@dee`, wire `M3a` + `M4` Lab calculator -> `FrameBlueprint` -> `mechanical_frame_solver.py` into `GraphModel` (`M3c`) and evaluate across the 3-task Gradual-Depth suite, the `~250`-slot open-source benchmark, and the real CPython `words`/`context`/`infra` task.

---

## Part IV (§11) — Empirical Operating Envelope & Failure Bounds of the Zero-LLM Mechanical Solver (`seq 8743`, Cloud Tower `Z3 5.1.0`)

Executed `111` isolated `5,000 ms`-capped zero-LLM stress cells (`stress_study_mechanical_frame_solver.py` -> `mechanical_solver_stress_bounds.json`) across `4` Cloud Tower workers in `87.99s` to map where `Z3_BRAHMA_CEGIS` and `OBSERVATIONAL_MITM` fly vs. hit real computational or semantic cliffs:

### 1. Six Empirical Cliffs & Knees

| Stress Axis | Where It Flies (`< 1s`) | Exact Knee / Failure Cliff (`>= 5,000 ms` or Semantic Hazard) | Why It Struggles & Rescue Mechanism |
| :--- | :--- | :--- | :--- |
| **1. Operation Chain Length (`k = 1..8`, `4` inputs, `8` ops)** | `k = 1`: `Z3` `108 ms`, `MITM` `9.1 ms`<br>`k = 2`: `Z3` `527 ms`, `MITM` `850 ms` | **`k >= 3` (`k = 3..8`) monolithically hits `5,000 ms` timeout in BOTH engines** | Monolithic `k`-step SSA wire multiplexing (`Z3`) and equivalence classes (`MITM` `eq > 17,000`) explode exponentially past `k = 2`. **Rescue (`planplan_seam_splitter`):** Splitting into `2`-op intermediate trace seams solved **`k = 6` (`3` seams) in `1,091 ms` (`Z3`) / `1,216 ms` (`MITM`)** and **`k = 8` (`4` seams) in `1,411 ms` (`Z3`) / `1,616 ms` (`MITM`)**. |
| **2. Frame Clutter (`|Frame| = 4..128` vars, `12` ops)** | `k <= 2` with `<= 5` pre-sliced inputs & `<= 8` ops | At `k = 3`, untrimmed hits `5,000 ms` at `|Frame| >= 8` (`Z3` at `|Frame| = 4`); trimmed rescues `|Frame| = 8` (`MITM` `3,859 ms`), then **`|Frame| >= 16` hits `5,000 ms`** | `Z3` builds `N = |inputs| + |literals| + k` SSA lines with `O(N)` nested `z3.If` muxes even for non-interacting inputs unless non-interacting variables and forbidden ops are **physically sliced out** of `FrameBlueprint.inputs` and `frame_ops` before circuit construction. |
| **3. Z3 Theory & Partial-Op Boundaries** | Bounded linear `LIA` (`-100 <= x <= 100`) `∀`-CEGIS: `57.8 ms` (`UNIQUE`) | 1. **Unbounded degree-3 `NIA` `(x*y)*(x+z)`:** `5,000 ms` timeout.<br>2. **Partial ops (`%`, `//`) missing `b != 0`:** Z3 picks `b = 0` (`44.1 ms`) -> false `UNSAT` vs Python `ZeroDivisionError`.<br>3. **Containers (`dict`/`set`):** No `∀`-CEGIS (`MITM` overfits `len(d) == 2` when `m = 2`). | 1. Require bounded domains on `NIA` `∀` checks.<br>2. Auto-inject partial-operator domain preconditions (`divisor != 0`).<br>3. Perturb container lengths/keys in `_build_probe_envs` and require size-diverse worked traces on container frames. |
| **4. Under-Spec (`m = 1..10`) & Untagged Literals** | Clean `[LITERAL]` pool (`2` constants) + `MITM` active bisection: **`3` witness rounds -> `UNIQUE` in `629.6 ms`** | 1. **Untagged literal dump (`8` constants):** `11.5x` slower at `m = 3` (`1,119 ms`), **`5,000 ms` timeout at `m = 10`**.<br>2. **`Z3` enumerating `max_survivors = 32`:** `5,000 ms` timeout. | Every untagged trace number added to `literals` inflates base arity combinations; and each `Z3` semantic-blocking step adds a fresh circuit copy. Keep `literals` strictly `[LITERAL]`-only (`<= 3`) and cap `Z3` at `max_survivors = 2` (using `MITM` for multi-survivor bisection). |
| **5. Bad Trace / Rule `UNSAT`-Core Scaling (`10..100` tracked)** | Both engines pinpoint `1` off-by-one trace or bad `forbid_op` `100%` of the time (`10..100` assertions) | At `100` assertions: `MITM` `O(M)` deletion MUS takes `2,756 ms` (core size `6`) vs `Z3` `909 ms` (unminimized core size `40`) | `Z3` CDCL `unsat_core` scales `3x` faster at high assertion counts, while deletion MUS yields `6.7x` smaller cores (run fast `Z3` `unsat_core` first, then run deletion minimization only over the `<= 40` core labels!). |
| **6. Real Hard Sub-Parts (`QueryDSL`, `Kahn`, `bidict` 4-Dict Rollback)** | `QueryDSL` op guard: `2.28 ms`<br>`TaskScheduler` Kahn step: `1.64 ms` | **`bidict` 4-dict rollback monolith (`k = 5`):** `5,000 ms` timeout | Splitting `bidict` along `1` intermediate trace seam (`staged = (set_fwd, check_conflict)` -> `commit_or_rb`) solved **both** `2`-op steps `UNIQUE` in **`627.5 ms` total** (`622.3 ms + 5.2 ms`). |

### 2. Hard Engineering Rules When Wiring Into `GraphModel`
1. **Never send `k >= 3` to the mechanical solver:** `M3a` + `planplan_seam_splitter` must split every multi-step task along Lab-computed intermediate values so every `FrameBlueprint` has **`max_ops <= 2`** (at most `3` when `|ops| <= 5` and `|inputs| <= 3`).
2. **Physically pre-slice the frame before calling the solver:** Drop non-interacting variables from `inputs` (`<= 4..5` active vars), drop `forbid_op` entries from `frame_ops` (`<= 8` active ops), and put **only** `[LITERAL]`-marked constants (`<= 3`) into `literals`.
3. **Auto-guard partial operators & diversify container probes:** Automatically attach `divisor != 0` / index bounds to `z3_precondition`, bound `∀`-CEGIS integer ranges on non-linear ops, cap `Z3` enumeration at `max_survivors = 2` (just enough to prove uniqueness or return `1` distinguishing witness $x^*$), and vary container sizes (`len = 0, 1, 2, 3`) on `MITM` container traces.

