# Empirical Repository Node-Ontology, Logical-Depth Branching & `ETA` Priors (Small-to-Medium Python Corpus)

**Date:** 2026-12-23  
**Compute Execution:** Tower (`<tower-node>`) via `/data/tower_queue/bin/tower-submit` (`repo-ontology-ast-study-v2`)  
**Dataset JSON:** [`repo_ontology_eta_study.json`](repo_ontology_eta_study.json)  
**Interactive Viewer:** [`repo_ontology_eta_study.html`](repo_ontology_eta_study.html)  

---

## 1. Executive Summary & Online Corpus Answer

When calibrating PlanPlan / `ToBe` node-expansion horizons and future `ETA` predictors (`g = 0 -> g > 0`), local scratch repositories are often incomplete or unrepresentative, while random GitHub dumps skew heavily toward abandoned templates or homework scripts.

**Empirical answer on what online source best represents finished small-to-medium projects:**  
Curated **PyPI production source distributions (`sdist` / pure-Python `wheel` archives)**, filtered strictly to production modules (excluding `tests/`, `docs/`, `docs_src/`, `examples/`, `vendor/`, `_vendor/`, `tasks/`, and build scripts), form an ideal ground-truth benchmark. Every package is versioned, battle-tested, architecturally complete, and cleanly spans distinct software archetypes.

Across **27 finished open-source Python repositories** (**106,473 SLOC**, **468 production modules**, **1,181 classes**, **7,097 functions/methods**, **14,338 nontrivial `ToBe` nodes**, and **22,878 total branch/definition nodes**):

1. **Exponential Fan-Out Stops Early at Turnover Depth `d* = 3`:**  
   In every size tier (`Small`, `Lower-Medium`, `Upper-Medium`) and every archetype (`A`–`E`), the effective branching ratio `b(d) = N_{d+1} / N_d` peaks across the structural scaffolding layers `d = 0 -> 1 -> 2 -> 3` (`b(0) = 17.33`, `b(1) = 6.27`, `b(2) = 2.15`) and **crosses below `1.0` cleanly at `d* = 3`** (`b(3) = 0.437`), then tapers monotonically toward zero (`b(5) = 0.356 -> b(6) = 0.226 -> b(7) = 0.214 -> b(8) = 0.091`).
2. **Maximum Repo Logical Depth is Tightly Bounded (`D_max <= 9`):**  
   Across all 27 repos (`718` to `13,235` SLOC), nontrivial logical tree depth has `min = 4`, **`median = 7.0`**, `mean = 6.93`, **`P90 = 8.0`**, and **`max = 9`**. Repo size scales *horizontally* (`N_1`, `N_2`, `N_3` width), not vertically in infinite nesting.
3. **Per-Function `ToBe` Depth is Shallow (`87.91%` at `D_fn <= 1`):**  
   Across all `7,097` functions and methods, **`67.54%`** (`4,793`) have `D_fn = 0` (zero nontrivial nested `ToBe` control-flow sub-nodes), **`20.37%`** have `D_fn = 1`, **`7.83%`** have `D_fn = 2`, and only **`4.26%`** reach `D_fn >= 3` (`0.24%` at `D_fn >= 5`).
4. **Tight Linear Scaling of `ToBe` Work (`S_tobe`) vs. `N_funcs` and `SLOC`:**  
   - `S_tobe_nontrivial = 2.1596 * N_funcs - 36.616` (**`R^2 = 0.9652`**), or `2.071` nontrivial `ToBe` nodes per function/method (`R^2 = 0.9626`).
   - `S_tobe_nontrivial = 0.1241 * SLOC + 41.618` (**`R^2 = 0.8923`**), or **`13.03` nontrivial `ToBe` nodes per 100 SLOC** (`21.22` all-branch nodes per 100 SLOC, `R^2 = 0.9116`).
   - Power-law exponent vs. `SLOC` is slightly sub-linear (`gamma = 0.9692`, `R^2_log = 0.8947`), confirming no combinatorial depth explosion as repositories grow.

---

## 2. Stratified 27-Repo Corpus Design

To ensure breadth without bias toward one coding style, we stratified **27 PyPI packages** (`9` per size tier) across **5 ecosystem archetypes**:

| Archetype | Focus | Selected Corpus Packages (`27` total) | Repos | Total SLOC | Median `D_max` | Turnover `d*` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **A: System & CLI** | Linux platform, FS locking, GPU/process telemetry, CLIs | `distro`, `gpustat`, `tabulate`, `watchdog`, `typer`, `filelock` | 6 | 35,370 | 7.5 | 3 |
| **B: Plugin & Extensibility** | Hook dispatch, entrypoints, dynamic plugin loaders | `stevedore`, `pluggy`, `importlib_metadata` | 3 | 5,262 | 7.0 | 3 |
| **C: Parsers & Serializers** | TOML, JSON query AST, SQL lexer, YAML, Markdown, PEP specs | `tomli`, `jmespath`, `sqlparse`, `pyyaml`, `mistune`, `packaging` | 6 | 25,210 | 6.5 | 3 |
| **D: Algorithmic, Retry & Sched** | Bijective maps, LRU caches, retry/backoff, disk/sorted stores | `bidict`, `cachetools`, `tenacity`, `diskcache`, `more-itertools` | 5 | 13,701 | 6.0 | 3 |
| **E: Web, Protocol & Security** | Token signing, HTTP/1.1 & WS state machines, ASGI/HTTP clients | `itsdangerous`, `h11`, `wsproto`, `bottle`, `starlette`, `httpx`, `uvicorn` | 7 | 26,930 | 7.0 | 3 |

### Tier Stratification (`9` Repos per Tier)

| Tier | SLOC Range | Repos | Total SLOC | Median SLOC | Modules (`N_1`) | Funcs & Methods | `S_tobe` (Nontrivial) | `S_tobe` (All) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Small** | `718 – 1,497` | 9 | 10,403 | 1,130 | 73 | 849 | 1,529 | 2,371 |
| **Lower-Medium** | `1,696 – 4,507` | 9 | 25,390 | 2,482 | 101 | 1,858 | 3,699 | 5,754 |
| **Upper-Medium** | `5,031 – 13,235` | 9 | 70,680 | 6,803 | 294 | 4,390 | 9,110 | 14,753 |
| **All Corpus** | `718 – 13,235` | **27** | **106,473** | **2,482** | **468** | **7,097** | **14,338** | **22,878** |

---

## 3. Empirical Node-Ontology Tree (`N_d`) & Branching Taper `b(d)`

### View 1: Unified Repo `RCG` + `ToBe` Logical-Depth Tree

Each repository is decomposed strictly top-down using PlanPlan node roles (`super_node` -> `node` -> `sub_node`, with `elif`/`except`/`case` flattened as `co_node` alternatives at the same logical depth):

- **`d = 0` (`super_node`):** Repository root (`N_0 = 1`).
- **`d = 1` (`node`):** Production `.py` modules (`N_1 = num_modules`).
- **`d = 2` (`node`):** Module-scope `ClassDef`, top-level `FunctionDef`/`AsyncFunctionDef`, and module-level dispatch blocks (`>= 5` lines).
- **`d = 3` (`sub_node`):** Class methods plus depth-1 control-flow `ToBe` slots inside top-level functions/dispatch blocks.
- **`d = 4..D` (`sub_node`):** Nested control-flow `ToBe` slots (`if`/`elif`/`else`, `for`/`while`, `try`/`except`/`finally`, `with`, `match`/`case`) and inner closure defs (`nontrivial` requires `>= 2` AST statements or nested compound structure; `all_branches` includes single-statement guards).

#### Pooled `N_d` & Branching Ratio `b(d) = N_{d+1} / N_d` Across Tiers (Nontrivial `ToBe` Slots)

| Depth `d` | Small `mean N_d` | Small `b(d)` | Lower-Med `mean N_d` | Lower-Med `b(d)` | Upper-Med `mean N_d` | Upper-Med `b(d)` | All `sum N_d` | All `mean N_d` | All `b(d)` | All `b(d)` (All Branches) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | 1.00 | 8.111 | 1.00 | 11.222 | 1.00 | 32.667 | 27 | 1.00 | **17.333** | 17.333 |
| **1** | 8.11 | 4.411 | 11.22 | 6.555 | 32.67 | 6.629 | 468 | 17.33 | **6.267** | 6.267 |
| **2** | 35.78 | 2.286 | 73.56 | 2.527 | 216.56 | 2.004 | 2,933 | 108.63 | **2.153** | 2.728 |
| **3** | 81.78 | **0.379** | 185.89 | **0.419** | 434.00 | **0.455** | 6,315 | 233.89 | **0.437** | **0.837** |
| **4** | 31.00 | 0.358 | 77.89 | 0.552 | 197.56 | 0.447 | 2,758 | 102.15 | **0.465** | 0.472 |
| **5** | 11.11 | 0.180 | 43.00 | 0.349 | 88.22 | 0.382 | 1,281 | 47.44 | **0.356** | 0.371 |
| **6** | 2.00 | 0.056 | 15.00 | 0.237 | 33.67 | 0.231 | 456 | 16.89 | **0.226** | 0.312 |
| **7** | 0.11 | — | 3.56 | 0.219 | 7.78 | 0.214 | 103 | 3.82 | **0.214** | 0.208 |
| **8** | 0.00 | — | 0.78 | 0.143 | 1.67 | 0.067 | 22 | 0.82 | **0.091** | 0.132 |
| **9** | 0.00 | — | 0.11 | — | 0.11 | — | 2 | 0.07 | — | — |

**Key Structural Law:** Every tier reaches peak node count at **`d = 3`** (methods + first-order function control-flow slots) and turns over (`b(d) < 1.0`) immediately at **`d* = 3`**. Depth `d >= 7` accounts for only **`127 / 14,338` (`0.89%`)** of all nontrivial `ToBe` nodes across the entire corpus.

### View 2: Per-Function / Per-Method `ToBe` Depth (`D_fn`)

| Tier | Total Funcs | `D_fn = 0` | `D_fn = 1` | `D_fn = 2` | `D_fn = 3` | `D_fn = 4` | `D_fn >= 5` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Small** | 849 | 75.50% | 17.20% | 5.77% | 1.53% | 0.00% | 0.00% |
| **Lower-Medium** | 1,858 | 70.45% | 17.92% | 6.67% | 3.61% | 1.02% | 0.32% |
| **Upper-Medium** | 4,390 | 64.76% | 22.03% | 8.72% | 3.35% | 0.89% | 0.25% |
| **All Corpus (Nontrivial)** | **7,097** | **67.54%** | **20.37%** | **7.83%** | **3.20%** | **0.82%** | **0.24%** |
| **All Corpus (All Branches)** | **7,097** | **47.40%** | **29.72%** | **15.09%** | **5.28%** | **1.90%** | **0.61%** |

Even under the strict `all_branches` definition (counting every 1-line guard `return` / `raise`), **`77.12%`** of functions have depth `<= 1` and **`92.21%`** have depth `<= 2`.

---

## 4. Scaling Laws & Normalized `N_d` Density

Ordinary least-squares and log-log power-law regressions across the 27 repositories:

| Relationship | Linear OLS (`y = m*x + b`) | Zero-Intercept (`y = alpha*x`) | Power Law (`y = c * x^gamma`) |
| :--- | :--- | :--- | :--- |
| **`S_tobe_nontrivial` vs. `SLOC`** | `0.12411 * SLOC + 41.618` (`R^2 = 0.8923`) | `0.13030 * SLOC` (`13.03 / 100 SLOC`, `R^2 = 0.8885`) | `0.17210 * SLOC^0.9692` (`R^2_log = 0.8947`) |
| **`S_tobe_all` vs. `SLOC`** | `0.20849 * SLOC + 25.148` (`R^2 = 0.9121`) | `0.21224 * SLOC` (`21.22 / 100 SLOC`, `R^2 = 0.9116`) | `0.24484 * SLOC^0.9819` (`R^2_orig = 0.9109`) |
| **`S_tobe_nontrivial` vs. `N_funcs`** | `2.15959 * N_funcs - 36.616` (`R^2 = 0.9652`) | `2.07062 * N_funcs` (`R^2 = 0.9626`) | `1.96588 * N_funcs^1.0006` (`R^2_log = 0.9612`) |
| **`S_tobe_all` vs. `N_funcs`** | `3.55681 * N_funcs - 87.580` (`R^2 = 0.9482`) | `3.34399 * N_funcs` (`R^2 = 0.9429`) | `3.43780 * N_funcs^0.9805` (`R^2_orig = 0.9214`) |
| **`N_funcs` vs. `SLOC`** | `0.05612 * SLOC + 41.539` (`R^2 = 0.8817`) | `0.06231 * SLOC` (`6.23 / 100 SLOC`, `R^2 = 0.8635`) | `0.12900 * SLOC^0.9200` (`R^2_orig = 0.8800`) |

---

## 5. Two-Regime `ETA_build` Calibration & `ETA_debug` Priors

Using the empirical `N_d` profiles, we calibrate `ETA_build` under two concrete execution regimes:

- **Regime A (Layer-Parallel Depth Cycles):** Each cycle expands all active `ToBe` nodes at depth `d` in parallel (e.g., subagent fan-out across modules/classes). Cycle count scales **linearly with active tree depth `D`**, NOT with total node count:
  $$\mathrm{ETA}_{\text{build},A} = D + 1, \qquad \mathrm{ETA}_{\text{build},A}^{\text{generous}} = \lceil 1.5(D + 1) + 2 \rceil$$
- **Regime B (Bounded-Width Depth Cycles):** Each LLM pass expands at most `K` `ToBe` sub-nodes (`K = 5` conservative or `K = 8` standard) to prevent output token truncation and attention drift:
  $$\mathrm{ETA}_{\text{build},B}(K) = \sum_{d=0}^{D} \left\lceil \frac{N_d}{K} \right\rceil, \qquad \mathrm{ETA}_{\text{build},B}^{\text{generous}}(K) = \lceil 1.35 \cdot \mathrm{ETA}_{\text{build},B}(K) + 2 \rceil$$

### Calibrated Benchmark Table (`N_d` Derived from Matching Tier Density)

| Benchmark Target | SLOC | Expected `N_d` (`d = 0..D`) | `S_tobe` | Regime A (Exact / Generous) | Regime B `K=5` (Exact / Generous) | Regime B `K=8` (Exact / Generous) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Single-Module Tiny** | 100 | `[1, 1, 3, 7, 3, 1]` | 15 | **6** / **11** | **7** / **12** | **6** / **11** |
| **Single-Module Standard** | 400 | `[1, 1, 12, 28, 11, 4, 1]` | 57 | **7** / **13** | **16** / **24** | **12** / **19** |
| **Single-Module Large** | 800 | `[1, 1, 25, 57, 21, 8, 1]` | 113 | **7** / **13** | **27** / **39** | **19** / **28** |
| **Small Repo** | 1,000 | `[1, 7, 31, 71, 27, 10, 2]` | 148 | **7** / **13** | **34** / **48** | **22** / **32** |
| **Lower-Medium Repo** | 3,000 | `[1, 12, 78, 198, 83, 46, 16, 4, 1]` | 438 | **9** / **16** | **93** / **128** | **59** / **82** |
| **Medium Repo** | 5,000 | `[1, 20, 130, 329, 138, 76, 27, 6, 1]` | 727 | **9** / **16** | **150** / **205** | **97** / **133** |
| **Upper-Medium Repo** | 15,000 | `[1, 62, 414, 829, 377, 169, 64, 15, 3]` | 1,933 | **9** / **16** | **390** / **529** | **246** / **335** |

### Empirical Corpus Tier Summaries for `ETA_build`

- **Small (`9` repos):** Regime A median `7.0` (`P90 = 7.2`, generous prior `13`); Regime B `K=5` median `32.0` (`P90 = 62.6`); `K=8` median `23.0` (`P90 = 40.2`).
- **Lower-Medium (`9` repos):** Regime A median `8.0` (`P90 = 9.2`, generous prior `16`); Regime B `K=5` median `64.0` (`P90 = 144.4`); `K=8` median `41.0` (`P90 = 93.2`).
- **Upper-Medium (`9` repos):** Regime A median `9.0` (`P90 = 9.2`, generous prior `16`); Regime B `K=5` median `189.0` (`P90 = 263.0`); `K=8` median `120.0` (`P90 = 168.2`).

### `ETA_debug` Generous Baseline & Features for Future `g = 0 -> g > 0` Neural Predictor

Unlike `ETA_build` (governed by tree width/depth), `ETA_debug` scales with **cross-module coupling, cyclomatic branch density, and failed-test/import surface**:

- **Generous `ETA_debug` Baseline Heuristic (Cold-Start `g = 0`):**
  $$\mathrm{ETA}_{\text{debug}} = \left\lceil 2 + 0.015 \cdot S_{\text{tobe}} + 0.25 \cdot E_{\text{import}} + 1.5 \cdot N_{\text{scc\_cycles}} \right\rceil$$
  *(Giving ~`4–6` debug passes for single-module tasks, ~`8–12` for Small repos, and ~`15–35` for Medium repos before any runtime error signal arrives.)*
- **Recommended Feature Vector for `g = 0 -> g > 0` Learned `ETA` Predictor:**
  1. Static structural invariants (`log(SLOC)`, `N_1..N_4`, `D_max`, `S_tobe / N_funcs`, `b(2)`, `b(3)`).
  2. Call/import coupling invariants (`internal_import_edges`, `import_density`, `max_fan_in`, `scc_cycle_count`, `import_dag_depth`, `cross_module_calls`).
  3. Dynamic runtime telemetry at step `g > 0`: remaining unexpanded `ToBe` frontier `|F_g|` by depth `d`, cumulative pass failure rate, mean tokens/pass, and stack-trace distance across `import_dag` modules.
