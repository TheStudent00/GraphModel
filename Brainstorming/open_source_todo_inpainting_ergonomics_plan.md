# Plan A — Open-Source `ToDo` Inpainting & Coder Ergonomics Study (`Resolution × Field-of-View × Momentum`)

- **Date:** 2026-12-24
- **Origin:** `@dee` & `@host-vc` discussion in `#virtual-containers` `[admin/GraphModel]` & `[admin/GraphModel/brainstorm]` (`seq 8607`–`8618`)
- **Status:** Experimental Design Blueprint
- **Compute Targets:** Tower (`<tower-node>`, `tower-submit` + `localhost/sandbox-runner:latest`) + Colab A100 (`Qwen/Qwen2.5-Coder-14B-Instruct` & `DeepSeek-Coder-V2-Lite-Instruct`)

---

## 1. Core Premise: Vision Inpainting Analogy Without Information Starvation

In generative vision research, you mask a designated region of a real image and vary the resolution, field of view, and surrounding structure of nearby objects to see what representation the generative model uses best — including cases where high-resolution background clutter **distracts** the model compared to cleaner structural contours.

**Crucial invariant (`@dee` `seq 8612`):**  
Unlike an ablation study designed to break a coder by hiding load-bearing facts, **the `ToDo` specification itself is always held self-sufficient**. A master programmer could implement the `ToDo` reliably from the enclosing signature and the `ToDo` docstring alone.

Because the `ToDo` is always information-complete, any performance swing across context views isolates **smaller-LLM cognitive/attention ergonomics** — what visual-structural framing a `2.4B`–`14B` coder model actually *prefers* around its cursor.

---

## 2. Ground-Truth Open-Source Corpus & `ToDo` Target Selection

Rather than inventing synthetic toy tasks, we build directly on our existing Tower open-source infrastructure (`empirical_repo_node_ontology_and_eta_priors.md` 27-repo PyPI corpus + `numpy_single_depth_local_completion_proof.md` harness):

1. **Selected Repositories with Fast, Deterministic `pytest` Suites on Tower (`5` Archetypes, `~60` Masked `ToDo` Slots Total):**
   - **Parsers & Lexers:** `tomli`, `jmespath`, `packaging`
   - **Data Structures & Scheduling:** `bidict`, `cachetools`, `tenacity`
   - **State Machines & Protocols:** `h11` (HTTP/1.1 state transitions), `itsdangerous`
   - **Numerical / Array Manipulation:** `numpy.lib` (`15` already-verified pure-Python functions)
2. **Three Granularities of Masked `ToDo` Region (`20` Slots Each):**
   - **G1 — Whole-Body `sub_node` Slot:** Full function or method body replaced by `"""ToDo: <self-sufficient contract>"""` + auto-generated `return_placeholder = placeholder_<Type>()`.
   - **G2 — Co-Depth Branch Slot (`elif` / `else` / `case`):** One branch of a multi-branch dispatch replaced by a `ToDo` slot inside an otherwise intact function.
   - **G3 — Inner Algorithmic Loop/Block (`d = 2..3`):** The core loop or state-update block inside a function replaced by a `ToDo` slot while input guards and return shaping remain intact.

---

## 3. Three Controlled Experimental Axes (`3 × 3 × 2` Factorial Sweep)

For every masked `ToDo` target, the prompt holds the target `ToDo` text identical and varies three orthogonal axes:

### Axis 1: Neighbor Resolution (`R`) — How `co-node` Neighbors Are Rendered
- **`R_full` (Raw Pixel Resolution):** Neighboring functions, methods, and classes within the field of view are shown with their complete raw Python bodies.
- **`R_stub` (Typed Interface + `placeholder_<Type>` Resolution):** Neighboring functions and methods are collapsed to their exact Python `def` signatures (argument + return types), level-proportional `pydoc` docstrings, and `return_placeholder = placeholder_<Type>()` stubs — zero internal loop/variable clutter.
- **`R_coarse` (Summary-Only Resolution):** Neighboring symbols are listed only as compact 1-line `(symbol_name, role_summary)` directory headers above the active function.

### Axis 2: Field of View / Graph Separation Radius (`F`) — How Far Out the Coder Sees
Measured by call-graph / class-membership hops (`super_node` / `co-node` distance) rather than arbitrary line windows:
- **`F_0` (`0`-Hop Keyhole):** Strictly the target function (or enclosing class `def` header + `__init__` field types + target method) and imports.
- **`F_1` (`1`-Hop Foveated Neighborhood):** Target + direct `1`-hop `co-node`s (callees invoked by the target's ground-truth dependencies, sibling methods touching shared `self.<attr>` state, and types referenced in the target's signature).
- **`F_2` (`2+`-Hop Full Module):** Entire enclosing `.py` module (plus `1`-hop cross-module type definitions).

### Axis 3: Autoregressive Momentum (`M`) — Causal Prefix Rhythm Above the Cursor
Tests whether left-to-right decoder models perform better when riding an established local code rhythm right above the `ToDo`:
- **`M_cold` (No Sibling Momentum):** Preceding sibling branches (`if` before `elif`/`else`) or preceding co-depth helper methods in the same class are also collapsed to `ToDo` + `placeholder_<Type>()` stubs (simulating parallel or cold-start expansion).
- **`M_warm` (Active Prefix Momentum):** The immediately preceding sibling `if` branch or preceding `co-node` method above the cursor is shown fully implemented in raw code (simulating top-down / anchor-first sequential `ToDo` expansion).

*(Optional Foveated Hybrid Condition `R_foveated`: `0`-hop enclosing frame in raw code + `M_warm` preceding sibling in raw code + `1`-hop `co-node`s at `R_stub` + `2`-hop module map at `R_coarse` — testing whether human-IDE foveated vision beats uniform `R_full` and uniform `R_stub`.)*

---

## 4. Primary Measurements (Both Behavioral & Internal Token Dynamics)

Because Colab A100 runs `latent_engine_lossless.py` with direct forward-pass log-probabilities and Tower runs isolated `pytest` verification containers, we measure two complementary signals on every `(slot, R, F, M)` cell:

1. **Zero-Debug Behavioral Equivalence (`Pass@1` on Real Repo `pytest` Suite):**
   - Splice ONLY the model's emitted `ToDo` replacement into the real repository AST (`splice_todo_slot_completions`) and run the repository's own unit tests on Tower (`tower-submit`).
2. **Teacher-Forced Ground-Truth NLL & Decision-Token Entropy Margin (Zero-Decoding Fast Probe):**
   - In a single forward pass (`~0.15s` per cell, zero generation cost, reusing our `differentiable_prompt_landscape_judge_vs_author.md` NLL harness), measure the model's negative log-likelihood and top-1 vs. top-2 logit margin on the **original open-source author's ground-truth AST tokens**, split into:
     - *Boilerplate syntax tokens* (indentation, keywords, colons) vs.
     - *Structural decision tokens* (identifiers, comparison operators `<` vs `<=`, dict/attribute lookups, callee arguments).

---

## 5. Actionable Payoff for `GraphModel` (`M3a -> M3b`)

The sweep directly determines `M3b` (`node_implementation` Beat `2B`)'s empirical context window law:
- **Optimal Resolution Curve `R*(hop)`:** Whether `1`-hop `co-node`s should be rendered at `R_stub` (`placeholder_<Type>` + docstring) rather than raw code (`R_full`) to prevent variable-name bleed.
- **Optimal Field-of-View Cutoff `F*`:** The exact hop radius beyond which extra module context degrades `14B` coder accuracy.
- **Anchor-First Expansion Ordering (`M*`):** Quantifies how much accuracy we gain by expanding simple anchor `if` branches / foundational helpers first so harder downstream `ToDo`s inherit `M_warm` autoregressive momentum.

---

## 6. Executed Live Empirical Results (`Qwen/Qwen2.5-Coder-14B-Instruct` on Colab A100 + Tower `sandbox-runner`, 2026-12-24)

- **Artifacts:** `five_module_mind_runs/study_plan_a_todo_inpainting.py` & `plan_a_todo_inpainting_results.json`
- **Real Open-Source Corpus Verified (`12/12` Gold Unit Equivalence on Tower):** `12` genuine slots (`4` `G1_whole_sub_node`, `4` `G2_codepth_branch`, `4` `G3_inner_loop_block`) across `8` production Python packages (`tomli`, `itsdangerous`, `h11`, `tenacity`, `packaging`, `jmespath`, `bidict`, `cachetools`), holding every target `ToDo` docstring self-sufficient.

### Result A1 — Teacher-Forced Ground-Truth Decision-Token NLL (`15` Views × `12` Slots = `180` Cells, `20.8s` Zero-Decoding)

| Context View | Overall NLL | **Decision-Token NLL** | Decision Top1-Top2 Margin | Boilerplate NLL |
| :--- | ---: | ---: | ---: | ---: |
| `Rfull_F2_Mwarm` (`2+`-hop raw + warm prefix) | **0.8556** | **0.6944** | 0.9366 | **0.8317** |
| `Rfull_F1_Mwarm` (`1`-hop raw + warm prefix) | 0.8884 | **0.7141** | **0.9390** | 0.8706 |
| `Vfoveated` (`0`-hop/warm raw + `1`-hop `R_stub` + `2`-hop `R_coarse`) | 0.9643 | **0.8093** | 0.9365 | 0.8896 |
| `Rstub_F1_Mwarm` (`1`-hop `placeholder_<Type>` stubs + warm prefix) | 0.9628 | 0.8250 | 0.9295 | 0.8757 |
| `F0_Mwarm` (`0`-hop only + warm prefix) | 0.9821 | 0.8539 | 0.9131 | 0.8753 |
| `Rcoarse_F1_Mwarm` (`1`-hop 1-line summaries + warm prefix) | 0.9993 | 0.8585 | 0.9218 | 0.9095 |
| `Rstub_F2_Mwarm` (`2+`-hop stubs + warm prefix) | 1.0223 | 0.8946 | 0.9259 | 0.8898 |
| `Rfull_F1_Mcold` (`1`-hop raw, cold prefix) | 1.1894 | 0.9848 | 0.9144 | 1.0737 |
| `Rstub_F1_Mcold` (`1`-hop stubs, cold prefix) | 1.2486 | 1.0622 | 0.9034 | 1.0536 |
| `F0_Mcold` (`0`-hop only, cold prefix) | 1.2537 | 1.0901 | 0.8832 | 1.0430 |
| `Rstub_F2_Mcold` (`2+`-hop stubs, cold prefix — worst) | 1.3532 | **1.1667** | 0.8879 | 1.1078 |

### Result A2 — Live Autoregressive `Pass@1` on Tower Unit Verification (`7` Views × `12` Slots = `84` Generations)

- **`F0_Mcold` / `F0_Mwarm` (`0`-Hop Keyhole):** **`9 / 12` (`75.0%`)** — even with self-sufficient `ToDo` prose, `0`-hop missed repo-local helper conventions (`itsdangerous` `want_bytes` / `derive_key` in `A02`, `A08`, and `bidict._dedup` multi-tuple unpacking in `A13`).
- **`Rstub_F1_Mcold` / `Rstub_F1_Mwarm` / `Vfoveated` (`1`-Hop Typed `placeholder_<Type>` Stubs):** **`10 / 12` (`83.3%`)** — exposing `1`-hop `co-node` signatures + `pydoc` + `placeholder_<Type>()` unlocked `A02_itsdangerous_b64encode` without needing raw bodies, while expanding stubs out to `F_2` (`Rstub_F2`) actually **hurt** decision-token NLL (`0.8250 -> 0.8946` warm, `1.0622 -> 1.1667` cold) due to distant stub clutter!
- **`Rfull_F1_Mwarm` & `Rfull_F2_Mwarm` (`1`-Hop Raw Code + Warm Momentum):** **`11 / 12` (`91.7%`)** — `1`-hop raw `co-node`s + warm prefix matched the full `2+`-hop module (`11/12`, unlocking `A08_itsdangerous_verify` where `Signer.get_signature`'s internal HMAC call pattern disambiguated `derive_key` usage) at peak decision-token margin (`0.9390`), proving **`1`-hop (`F_1`) captures 100% of the behavioral lift of full-file context** while **autoregressive momentum (`M_warm` vs `M_cold`) is the single strongest continuous driver of decision-token certainty (`-0.24` to `-0.29` nats across every view)**. Only `A13_bidict_update_loop` (a dense rollback-journal + 4-field `_dedup` transaction invariant) failed across all `7` views — directly motivating Plan B's leaf micro-solvers.
