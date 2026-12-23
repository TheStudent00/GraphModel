# Proto-GraphModel Synthesis: Two-Timescale Learning, Inert Identity Structures, Contact-Urgency Routing & Universal ETA

**Date:** 2026-12-22  
**Context:** Consolidated architectural synthesis bridging the original `GraphModel` design (`GraphModel_temp/Planning/`, `SUPPORT_ideas_over_time.html` `#1–#209`, `ModelModel_Documentation/.../node_0_0_4_minds/`, `Archive/GraphModel.md`) with our live `proto-GraphModel` bootstrapping work (`FiveModuleMind`).

---

## 0. Purpose: Bootstrapping into `GraphModel` via `proto-GraphModel`

- The near-term goal of our current 5-module implementation is **bootstrapping into full `GraphModel` research using a working `proto-GraphModel`**.
- Advanced macro-learning machinery (`ReflectiveMind`, `MindsEye` structural promotion, `Chronology`-gated learned adapters/thresholds, nascent sub-modules) does **not** need to be prematurely active on Day 1: by entering as **inert identity structures** (`g = 0`, exact pass-through `f(x) = x`), those slots exist cleanly in the architecture at zero shock and zero runtime bloat until enough `Chronology` history exists to open them.

---

## 1. Variable Glossary

Let:
- `ActiveMind`, `ReflectiveMind`, `MindsEye` = the 3 `Mind` instances (all instances of one `Mind` class: `modules`, `logistics` transport/commons substrate, `learning_regime`).
- `Chronology` = version, structural/RCG-edit, and `Laboratory.fixed_test` grade history (`#4, #5, #74`) paired with `Memory`'s shared Dynamic Call Graph (`#68`).
- `I(x) = x + g * delta(x)` at `g = 0` = **inert / nascent identity structure** (*"growth by identity, never by alpha-blend"*, `#90, #100, #143, #149, #159, #209`).
- `N_min` = minimum `Chronology` history required before `g` may open (`#39` learning cascade, `#157` empirical dampening without ad-hoc penalties).
- `S` = current sending module; `S.contacts` = modules `S` can message (`operations_planning` always included).
- `sec` = a section inside `S`'s Pyramid; `r in S.contacts` = candidate recipient.
- `owner_score(r, sec)` = activation weight of global `RCG` nodes lit up by `sec` whose `owner == r`.
- `U(r)` = aggregated contact urgency at the bottom of `DOWN`; `tau(S, r) = tau_0(S, r) + g * delta_tau(S, r)` = send threshold.
- `M(r)` = recipient-tailored outbound message sent to `r`.
- `ETA + buffer` = hidden turn budget held by `operations_planning` (unseen by `implementation`).

---

## 2. Two-Timescale Learning Infrastructure

1. **Continuous Micro-Learning (`ActiveMind`, Ideas `#23, #66`):**
   - Operates online during live runs without destabilizing structure:
     - `ETA - ATA` temporal prediction-error updates (`#23`, `Internal Rhythm`).
     - Non-LLM statistical `RCG` `Node SNR` certainty × structural `Blast Radius` updates (`rcg_epistemic_engine.py`).
     - High-confidence on-the-fly local self-corrections (`#66`, *"as an expert in the field corrects themselves"*).
2. **History-Gated Macro Learning (`ReflectiveMind` + `MindsEye` + `Chronology`, Ideas `#1–#8, #39, #74, #149, #157, #159`):**
   - Every new structural or learned component enters as an **inert identity** (`g = 0`), preserving exact pre-change behavior and a monotonic learning landscape (`#149`), never `(1 - alpha) C_0 + alpha C_1` alpha-blending (`#143`).
   - `g` stays `0` throughout `proto-GraphModel` bootstrapping while `Chronology < N_min` (`#39`).
   - Once `Chronology >= N_min`, `ReflectiveMind` tests opening `g` against `Laboratory.fixed_test` (`+ data_synthesizer` `#48`); `MindsEye` promotes positive-SNR gains to `ActiveMind` and contracts low-SNR additions cleanly back to `g = 0` (`#159`).
   - **Fractal corollary (`#69`):** Each `Module` is itself a mini-`Mind` whose `Trinity` (`State`, `Context`, `Service`) acts as local `MindsEye` over its own `sub_modules` (which likewise start as inert nascent identities until needed!).

---

## 3. Seven Locked-In High-Level Architecture Invariants (`proto-GraphModel`)

1. **Self-Explanatory Module Names (`Mind.logistics` vs. `operations_coordinating`):**
   - `input_analysis` -> `operations_coordinating` -> `code_implementation` -> `laboratory` (`verification`) -> `final_delivery`.
   - Cleanly separates **`Mind.logistics`** (the underlying message-transport, address-registry, and shared-reference substrate, `#26, #35, #63`) from **Module 2 (`operations_coordinating`, renamed from `operations_planning` per `@dee` `seq 8458`–`8468`)**, which assesses target-module responsibility ownership, projects high-level resources + two-phase hidden `(ETA_build, ETA_debug) + buffer`, and delivers work orders without planning code architecture.
2. **Single-Pass Input Pyramid -> Shared `RCG`:**
   - Only `input_analysis` slices and pyramids the user's raw input document into the shared `RCG` (`super_node -> node -> sub_node` + `co-node` links + Semi-Permanent Global `RCG` Glossary).
   - `PROJECTED_FACTOID_LEAVES` are **never** stapled onto downstream messages.
   - Downstream modules (`2–5`) read `RCG` nodes directly at their active `ZOOM` depth, running their own `Service` Pyramid **only** when brand-new incoming mail to *that* module exceeds `1` section.
3. **Contact-List + `RCG`-Ownership + Bottom-of-`DOWN` Urgency Routing:**
   - `S.contacts` (`operations_coordinating` always included) and `owner_score(r, sec)` from lit-up `RCG` nodes are injected mechanically (`<1 ms`, like the Glossary).
   - Contact urgency `U(r)` accumulates to the bottom of `DOWN`; for every `r` with `U(r) >= tau(S, r)`, `S` sends a recipient-tailored `M(r)`. If `max_r U(r) < tau`, `S` routes to `operations_coordinating`.
4. **Universal Two-Phase Hidden `(ETA_build, ETA_debug) + buffer` Governor:**
   - `operations_coordinating` holds `(ETA_build, ETA_debug) + buffer` hidden from `code_implementation` (avoiding deadline-induced shortcuts).
   - Universal across both coding and open-ended/non-coding workflows: if `turns > ETA_build + ETA_debug + buffer`, `operations_coordinating` requests a structured **solved-vs-open delivery report** (`solved_sub_nodes`, `open_sub_nodes`, blockers) for delivery or re-coordination, complete or not.
5. **Inert-by-Default Bootstrapping Realization:**
   - Learned routing offsets (`delta_tau`), learned ownership weights, learned neural `ETA` predictors, `Context Core` on nominal ticks, and nascent representative `sub_modules` inside `operations_coordinating` sit behind inert identity gates (`g = 0`) during `proto-GraphModel` bootstrapping, while continuous micro-learning (`ETA - ATA` + `RCG` `Node SNR`) runs live from Day 1.
6. **Space Is Cheaper Than Time — Deterministic Upstream Module Flow & `RCG` Packfile Persistence (`@dee` `seq 8502`–`8505`):**
   - Unchanged upstream modules must **never** be re-computed when iterating on downstream modules (such as `code_implementation`'s PlanPlan + `ToDo` sub-modules).
   - Every `GraphModel` runner persists `mind_flow_live.json`, `rcg_packfile/`, and content-addressed upstream module state snapshots (`saved_module_flows/<model_slug>/<task_branch>/stage1_input_analysis_<hash>.json` and `stage2_operations_coordinating_<hash>.json`, backed by `/v1/latent/export_handles` + `/v1/latent/import_handles`) keyed by `(model_id, module_config_hash, input_hash)`, replaying unchanged upstream modules deterministically in **`0` LLM calls**.
7. **Level-Proportional (`pydoc`-Style) Abstraction & Local Single-Depth Completion Framing (`@dee` `seq 8495`–`8505`):**
   - **Zero Arbitrary Sentence-Count Quotas:** Prompt templates inside `code_implementation`'s two sub-modules (PlanPlan Node Design -> Iterative `ToDo` Node Coding) never prescribe arbitrary sentence counts (`"3 to 5 sentences"`, `"1-2 sentences"`), which create brittle length-budget attractors; instead they request **commentary proportional to that node's own abstraction level**, matching how a Python `pydoc` triple-quoted module, class, or function docstring describes strictly its own level without spilling into lower-level implementation details.
   - **Local Single-Depth Completion Hypothesis (`@dee` `seq 8505`):** Small `2B`–`7B` code models (even local IDE completion models) can reliably fill in one logical depth of real technical libraries (`numpy`, `tensorflow`, etc.) within seconds when presented with a well-scoped isolated component whose deeper logic is stripped away. Performance bottlenecks on small models arise from monolithic full-file / 40-rule prompt overload rather than raw model capacity — directly testable via isolated technical-API next-level strip-and-refill benchmarks.
