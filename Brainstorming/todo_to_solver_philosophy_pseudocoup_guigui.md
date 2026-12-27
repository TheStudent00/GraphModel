# Philosophical Foundations of `ToDo -> Solver` Synthesis: Version Spaces, Trace Localization (`PseudoCoup`), and Hypothesis-Tree Bootstrapping (`GuiGui`)

**Recorded:** 2026-12-24 (`@dee` `seq 8607`–`8645` in `#virtual-containers` `[admin/GraphModel/brainstorm]`)
**Scope:** Complete durable log of `@dee`'s `ToDo -> Solver` design philosophy, paired with concrete architectural connections to `<private-workspace>/GuiGui` (`CHRONOS-BUILDER` absorption, `log_7_chronos_absorption.md`, `operation_capture_design.md`), the live **`PseudoCoup-LLM_Deslop` (`extract_lang_parts`: orthogonal `words`, `context`, and `infra` decomposition across real compiler lowerers in `pseudocoup_sandbox/Planning/node_0_1_extract_lang_parts/`)**, and `PseudoCoup` (`AutoPoly` Z3 equivalence oracle) plus deep technical reflections on each point.

---

## 0. Why Pause Before Coding Another Ad-Hoc Solver

In `study_plan_b_leaf_solvers.py` (`seq 8621`), a `14B` coder model failed `7 of 10` small leaf `ToDo` tasks when writing Python directly (`3/10`), and succeeded on `10 of 10` (`1.94 ms` average solver time) when trimming each task into parameters for `4` hand-written domain solvers (`DAG`, `Grammar`, `Z3 Guard Table`, `Array-Slice CEGIS`).

The honest catch was immediate: **hand-writing a custom solver per problem family does not scale to arbitrary code.** Jumping straight into coding more domain templates would bypass the actual scientific question:

> *What is the universal mathematical object that lets ANY `ToDo` node (at a leaf OR at a middle level of logic) be trimmed by an LLM/NN into a tractable, deterministic solver problem?*

Below is the complete log of the `7` core ideas `@dee` laid out across `seq 8607`–`8636`, followed by how `GuiGui` and `PseudoCoup` already contain half of this machinery and what each piece implies.

---

## 1. Complete Log of `@dee`'s Ideas & Reflections (`seq 8607`–`8636`)

### Idea 1 — Factoring Control Flow So Individual Nodes Become Straight-Line Mappings

- **`@dee`'s Formulation (`seq 8633`):**
  - At first glance, mapping a `ToDo` to a solver seems to need: `(1) expected input`, `(2) expected output`, and `(3) control-flow branching conditions (and potentially their inputs and outputs)`.
  - **Self-correction:** If there are control-flow branches (`if / elif / else`), **each branch can be viewed as its own separate function (`sub_node`)**. Once control flow is factored out into separate nodes, a single leaf node has **no internal branching control flow** — it reduces purely to:
    1. **Input**
    2. **Output**
    3. **Variables accessible in the frame**
- **Reflection & Connection to `GuiGui` / `PseudoCoup`:**
  - In `GuiGui` (`docs/operation_capture_design.md` §8), each macro is explicitly bounded to **at most one level of branching** so its hypothesis space stays trimmable, with deeper complexity composed from `sub-macros`, and *"parameters = boundary-crossing refs"* (any reference pointing outside the span becomes a formal input parameter; anything minted inside is a local).
  - In `PseudoCoup` (`log_003_pseudocoup_for_vms_and_cross_architecture.md` §4), `AutoPoly` + `hub_compiler` already proves source-level equivalence over **straight-line sequences** with `Z3` as the exact equivalence oracle, while noting `"frontier = memory and loops"`.
  - **How loops fit cleanly without breaking control-flow-free leaves:** A loop (`for` / `while`) does not have to re-introduce arbitrary branching inside a leaf if the loop is factored into two straight-line pieces:
    1. A pure single-step transition function `step(accumulator_state, current_item, frame_vars) -> next_accumulator_state`, and
    2. A termination or collection wrapper (`fold` / `map` / `filter` / `fixpoint`).
    Factoring both branches *and* loop bodies this way means **every** target node handed to the solver is a straight-line dataflow wiring problem over `(inputs, frame_vars) -> output`.

---

### Idea 2 — Level-Invariance: Middle Levels Can Use Abstract Objects to Solve Their Own Level

- **`@dee`'s Formulation (`seq 8633`):**
  - Is it strictly necessary that a solver target be a bottom leaf? **No** — a middle level of logic can operate over **abstract objects** and solve its own level directly.
- **Reflection (Why This Unifies the Pyramid and the Solver):**
  - Earlier (`seq 8615`), we worried that *"pyramid power"* works at high levels while *"solvers"* only rescue bottom leaves. Idea 2 erases that boundary:
    - At a **bottom leaf**, the accessible frame contains primitive types (`int`, `str`, `list`, `dict`) and primitive operators (`+`, `==`, `in`, subscripting).
    - At a **middle `node`**, its `sub_nodes` and `co-nodes` already exist as typed callable interfaces (backed by `placeholder_<Type>` contracts and pre/post invariants). Treated as black-box typed morphisms `f: A -> B`, `g: (B, C) -> D`, **solving the middle node's `ToDo` is just straight-line composition over abstract objects in its frame!**
  - Notice `GuiGui`'s exact parallel (`operation_capture_design.md` §8 & `log_6_three_layer_understanding.md`): in Layer 2 (the logic-wiring graph), a sub-macro invocation is **one atomic node (`run_macro`)** whose internals are hidden inside its Layer 3 definition. Wiring `Button.on_click -> toggle -> Panel.visible` at Layer 2 is a small finite wiring problem over abstract ports.
  - Consequence: **one universal frame-wiring solver can run at every altitude of the PlanPlan tree**, provided each level's `sub_nodes` expose clean typed signatures and invariants.

---

### Idea 3 — Positive Interaction Graphs + Explicit Negative Constraints (*"What It Knowably Isn't"*)

- **`@dee`'s Formulation (`seq 8633`):**
  - Alongside `(input, output, accessible frame variables)`, tree-trimming should supply:
    - **What interacts with what** (the sparse interaction graph among frame variables/calls),
    - **Candidate AST configurations**, and
    - **What it knowably isn't** (explicit negative structural constraints).
- **Reflection:**
  - Classical program synthesis drowns because `N` variables in scope with `M` operators yield `O(M^d * N^{2d})` expressions at AST depth `d`.
  - Telling the solver *"variable `priority` only interacts with tie-breaking, never with `in_degree` edge counting"* cuts cross-terms multiplicatively.
  - Even stronger is **negative knowledge (*what it knowably isn't*)**:
    - Small LLMs often struggle to name the one exact right index expression on the first shot, **yet they are remarkably accurate at ruling out whole classes of nonsense** (*"knowably does NOT mutate `self.tasks`"*, *"knowably does NOT allocate new `TaskNode`s"*, *"knowably is NOT constant-time — must touch every element of `node.deps`"*, *"knowably is NOT that previously falsified `RCG` AST hash"*).
    - Every negative constraint chops away an entire subtree of the AST grammar before enumeration or SMT solving even starts — and unlike positive guesses, a verified negative constraint (`!mutates(x)`, `!calls(f)`, `!ignores(arg_i)`) **never over-constrains the true solution**.

---

### Idea 4 — Concrete `(Input, Output)` Tuples + Step-by-Step Hand Computations + Explicit *"Abstract vs. Literal"* Marking

- **`@dee`'s Formulation (`seq 8633`, `8636`):**
  - Supply sets of actual `(input, output)` tuples **AND literal step-by-step computations that are meant to be abstracted**.
  - Crucially (`seq 8636`): **ask the LLM to identify which parts of the concrete worked examples are meant to be abstracted (turned into variables/parameters) and which parts are literal constants/operators!**
- **Reflection & Connection to `GuiGui` (`ctrl+click` Intent-Marking & Partial-Order Induction):**
  - Look at `GuiGui/DevComms/log_7_chronos_absorption.md` (§"Owner refinements", lines 80–117) and `operation_capture_design.md` (§8, lines 161–174):
    1. In `GuiGui`, a single recorded click at `(400, 300)` or clicking the number `5` before spawning `5` cards is ambiguous on a single trace: is `5` a **literal constant** or a **semantic referent / parameter** meant to be abstracted (`num_A`-many spawns)? `GuiGui` solves that by letting an oracle mark **`ctrl+click` (`Operation.marked = True`)** — explicitly tagging *"this concrete value in the trace is a parameter referent, not a literal!"*
    2. Asking the LLM to annotate its own step-by-step scratchpad trace with **`[ABSTRACT -> param/var]` vs. `[LITERAL -> constant/tag]`** is the exact `ToDo` equivalent of `GuiGui`'s `ctrl+click` intent flag!
       - Example on `T2` (`mini_query_dsl`): in a concrete hand trace `query = "age >= 21" -> step 1: slice "age" -> ('IDENT', 'age'); step 2: slice ">=" -> ('OP', '>=')`, marking `'age'` and `'>='` as `[ABSTRACT: lexeme_slice]` while marking `'IDENT'` and `'OP'` as `[LITERAL: token_tag_constant]` prevents the solver from either hardcoding `'>='` OR turning `'OP'` into `lexeme.upper()` (which was the exact bug that turned `'IN'` into `('IN', 'IN')` instead of `('OP', 'IN')`!).
    3. Furthermore, step-by-step intermediate values give us `GuiGui`'s **partial-order / dependency induction** (`operation_capture_design.md` line 169): across 2–3 worked traces, steps whose intermediate outputs feed later steps reveal the exact dataflow DAG (`A -> C -> D` order-locked vs `B, E` order-free), turning flat arithmetic scratchwork directly into an AST skeleton.

---

### Idea 5 — What a Solver Actually Does With Ambiguity: Returning the Surviving Solution Set (Version Space)

- **`@dee`'s Formulation (`seq 8636`):**
  - *"In theory, the solver CANNOT resolve ambiguity, but if it works properly, it can find a set of solutions."*
- **Reflection & Connection to `GuiGui` (`HypothesisSpace` Version Space Learning):**
  - That single sentence resolves the entire philosophical worry about *"what if 2–3 concrete examples don't pin down a unique function?"*
  - A greedy LLM forced to emit code **hides ambiguity** by picking one arbitrary completion (silent bug).
  - A sound solver over a trimmed grammar + concrete traces computes the **Version Space** $V = \{h \in \mathcal{H}_{\text{trimmed}} \mid h \text{ satisfies all traces & invariants}\}$ (`GuiGui/DevComms/log_7_chronos_absorption.md` lines 34–40, `HypothesisSpace` Candidate Elimination!).
  - Look at the three possible sizes of $V$:
    1. **$|V| = 1$ (Unique survival):** The specification + traces completely determined the program. Emit it with mathematical certainty.
    2. **$|V| = 0$ (Empty set / Unsat):** Either one of the LLM's worked step-by-step examples had an arithmetic mistake, OR the trimmed grammar was too narrow (*"what it knowably isn't"* excluded something required). Notice how valuable $|V| = 0$ is: **it catches hallucinated examples or bad tree-trimming immediately before any broken code is committed!**
    3. **$|V| > 1$ (Explicit surviving set / Equivalence classes):** The solver has isolated the **exact ambiguity**! Just like `GuiGui`'s *"Active condition refinement"* (`log_7` lines 71–78: proactively synthesizing a distinguishing condition $x^*$ where $h_1(x^*) \neq h_2(x^*)$ and querying the oracle *"on input $x^*$, should the result be $y_1$ or $y_2$?"*), when $|V| > 1$ the solver can automatically construct **one distinguishing input $x^*$** where two surviving programs disagree, and ask either the higher-level contract (`M3a` / `RCG`) or `@dee` that single sharp binary question — bisecting $|V|$ in $O(\log_2 |V|)$ queries (`20_questions_logical_tree_trimming.md`)!

---

### Idea 6 — Orthogonal Language Parts (`words`, `context`, `infra`), Lowerer Execution-Trace Narrowing, & Programmatic Detector Insertion (`PseudoCoup-LLM_Deslop` Alignment, `seq 8636`–`8645`)

- **`@dee`'s Formulation (`seq 8636`, `8642`, `8645`):**
  - *"A great example would actually be the PseudoCoup problem. I could easily create 100s, even 1000s, of examples where I identify parts of a language from actual code. That data could be used to highlight the places visited in the lowerer source code and reduce the solution space to a very small number of possible solutions."*
  - *"For a task like PseudoCoup, I could imagine how a small LLM could identify parts of a language manually and use tracing to isolate those parts in the lowerer or at least greatly narrow things down in order to insert detectors in the lowerer. Those detectors could be used to identify parts in known data AND incidentally identify those parts in new data to demonstrate how well that automation has abstracted those parts."*
  - **Correction (`seq 8645`):** Do **not** conflate `"parts of a language"` with ad-hoc surface AST construct labels (*"list comprehension with a filter"*). In `PseudoCoup-LLM_Deslop` (`pseudocoup_sandbox/Planning/node_0_1_extract_lang_parts/node_0_1_1_parts/SUPPORT_lang_parts.md`, `SUPPORT_0_1_lowerer_modularity_and_flagging_architecture.md`, `SUPPORT_0_1_lowerer_separation_and_flagging_tasks.md`), **language parts are the three logically orthogonal categories of compiler/runtime machinery (`words`, `context`, `infra`)**:
    1. **`words` (User-Facing Language Vocabulary — collapsing `HiHo` and `HiOp`):** What the programmer explicitly writes or references — values, data holders/types, literals, operators, expressions, structured/non-local control flow, built-in operations, and predeclared / implicitly imported vocabulary available without an explicit import (e.g. CPython `Grammar/Tokens`, `Grammar/python.gram`, `Python/bltinmodule.c`, `Objects/*object.c`, `Parser/Python.asdl`, `Python/bytecodes.c`). `words` collapses `HiHo` and `HiOp` because real upstream compilers and runtimes fuse data holder layouts with their operations.
    2. **`context` (Zero-Runtime Lowering-Time Rules & State):** Declarations and compile-time state that determine *what a word means at a given site* without ever emitting opcodes or executing at runtime — lexical scopes, symbol and type tables, `__future__` / import bindings, mutability/visibility rules, and active jump-target stacks (`fblock` loop exits / function returns that `break`, `continue`, and `return` query, e.g. `Python/symtable.c`, `Python/future.c`, scope/fblock state in `Python/compile.c`).
    3. **`infra` (Hidden Compiler & Runtime Machinery):** Everything the lowerer computes or emits behind the scenes that the programmer did **not** write as a user-facing vocabulary word — struct/object byte-offset layout calculations, pointer offset math, stack-frame setup/teardown, code-object & CFG assembly, closure cell capture, generator/coroutine state machines, reference counting/GC, exception stack-unwinding tables, and dynamic dispatch plumbing (`vtables`, type-slot switches like `Objects/abstract.c`, `typeobject.c`, `Python/ceval.c`, `Objects/cellobject.c`, `Objects/frameobject.c`, `Python/flowgraph.c`, `Python/assemble.c`), split between `lowering_time` (computes static facts, emits `0` opcodes) and `runtime` (emits opcodes or runtime tables).
  - **Why `words`, `context`, and `infra` Are Logically Orthogonal (and Why Mixed Lowerer Files Need Trace Isolation!):**
    - A single line of user Python code simultaneously exercises **orthogonal axes**: its tokens/AST operators and built-in calls are **`words`**, resolving whether `x` is a fast local vs. free closure variable or where `break` jumps is **`context`** (`0` runtime emission), and allocating a closure `cellobject` or dispatching `a + b` through `PyNumber_Add` type slots / setting up a frame is **`infra`**.
    - Inside real upstream lowerers (like CPython's `Python/compile.c`, `Python/ceval.c`, `Objects/typeobject.c`, or `clang`/`rustc`/`kotlinc`), upstream authors did **not** cleanly separate `words`, `context`, and `infra` into separate files — `compile.c` mixes `words` (statement/expression bytecode emission), `context` (scope & `fblock` jump-target queries), and `infra` (closure cell/freevar wiring & frame plumbing) inside the same C translation unit!
- **How the End-to-End LLM -> Lowerer Trace -> Detector Loop Actually Works Over `words`, `context`, and `infra`:**
  1. **Manual Orthogonal Part Identification on Seed Code (`LLM`):** Given the clean, logically orthogonal definitions of `words`, `context`, and `infra` and a section of source code (e.g. Python snippets), even a small LLM can manually annotate each piece of the snippet along the three orthogonal axes:
     - *Which tokens/constructs here are `words`?* (`def`, `+`, `len`, integer literals, `return`)
     - *Which rules acting here are `context`?* (`x` bound as local in outer scope and captured as a non-local free variable in inner scope; `break` resolving to the enclosing `while` exit; zero runtime code emitted for the scope rule itself)
     - *What hidden `infra` is triggered here?* (closure cell allocation `PyCell`, frame setup/teardown, `PyNumber_Add` dynamic slot dispatch, scope/exception cleanup)
  2. **Differential Execution-Trace Isolation Inside the Real Lowerer (`Tool / Probe`):** Compile/lower pairs of minimally contrasted seed snippets through an instrumented build of the real lowerer (`clang`/`cpython` under `gcov` / `llvm-cov` / DWARF function+branch probes) — e.g. a function returning `a + 1` with **only local scope** (`words` + local `context`, zero closure `infra`) vs. the identical expression where `a` is **captured from an enclosing function** (activating closure-variable `context` in `symtable.c`/`compile.c` + cell/freevar `infra` in `compile.c`/`cellobject.c`). Taking trace intersections and set differences isolates the exact C functions and basic blocks inside mixed files like `Python/compile.c` that belong to `context` vs. `infra` vs. `words`!
  3. **Inserting Programmatic Detectors (`Boundary Flags`) in the Lowerer:** Once those exact internal lowerer entry points/branches are narrowed down (`SUPPORT_0_1_lowerer_modularity_and_flagging_architecture.md` §2 & `SUPPORT_0_1_lowerer_separation_and_flagging_tasks.md` §5), insert programmatic boundary-flag detectors right at those lowerer sites (`flag(unit_id, "words")`, `flag(unit_id, "context", "lowering_time")`, `flag(unit_id, "infra", "lowering_time" | "runtime")`).
  4. **Verification on Known Data + Incidental Discovery on Brand-New Data:**
     - **Known seed data:** Run the detector-instrumented lowerer over the labeled seed corpus and check that every known `words`, `context`, and `infra` label is recovered accurately with zero `Context` opcode-emission violations and zero inline `Infra` bypasses.
     - **Unseen real-world code (`Incidental Abstraction Proof`):** Run the detector-instrumented lowerer on arbitrary **new** Python files the LLM never annotated! When those lowerer detectors fire incidentally on brand-new code — automatically decomposing unseen programs into exact `words`, `context`, and `infra` (`lowering_time` vs. `runtime`) footprints — and every newly flagged site genuinely matches the orthogonal definition, it proves the inserted detectors abstracted the **true compiler machinery** of `words`, `context`, and `infra` rather than memorizing surface examples.

---

### Idea 7 — Iterative Bootstrapping (`100 -> Millions`) Where NN/GAT Proposes & Trims Hypotheses While Deterministic Solvers Falsify

- **`@dee`'s Formulation (`seq 8636`):**
  - *"And better yet, I could work iteratively to have a solver (and/or even a graph attention NN or some kinda NN system) to create more examples. So bootstrapping 100 to millions and then identifying what is incorrect. But not where the NN is doing the work directly. It would be generating hypotheses and trimming the hypothesis tree kinda thing."*
- **Reflection (The Strict Epistemic Division of Labor):**
  - Why does standard LLM synthetic-data self-training collapse ("model collapse")? Because when an NN generates *answers* directly and trains on its own answers, its confident errors (`in_degree[dep] += 1`!) get amplified.
  - `@dee`'s loop avoids model collapse completely because **the NN/GAT is never trusted as an oracle of truth — it is strictly a generator of testable conjectures and a learned heuristic for tree-trimming**:
    1. **Seed (`~100` human-verified examples):** Ground-truth examples mapping constructs / `ToDo` frames -> traced lowerer paths or worked `(input, trace, abstract/literal mask, output)` specs.
    2. **Expansion (`100 -> 10^6` via Solver + GAT/NN):**
       - A **solver / grammar mutator** generates counterfactual variations and minimal contrastive pairs around the 100 seeds (e.g., mutating one AST child, swapping types, nesting two constructs together).
       - A lightweight **Graph Attention Network (GAT) / NN over AST + Execution-Trace graphs** learns which structural combinations and hypothesis-tree branches have high information gain (predicting which untried construct combinations will hit `dropped`/`unvisited` lowerer gaps, split a Version Space $|V| > 1$, or violate roundtrip `Python -> Target -> Python` / unit equivalence).
    3. **Deterministic Falsification Gate (Zero Hallucination Leakage):**
       - Every single one of the millions of proposed hypotheses/examples is judged **exclusively** by hard deterministic oracles on Tower: `PseudoCoup` roundtrip + target compiler/runtime equivalence, `Z3` equivalence (`AutoPoly`), or Version-Space trace consistency.
       - Falsified hypotheses don't get thrown away silently — they become **explicit negative constraints (*"what it knowably isn't"*)** that train the GAT/NN trimmer to prune those dead branches immediately on future problems!

---

## 2. Unified Synthesis: How All 7 Ideas Fit Into One Coherent `ToDo -> Solver` Architecture

Putting `@dee`'s 7 pieces together reveals a clean, level-invariant pipeline where **neither** the LLM/NN **nor** the solver is asked to do what it is bad at:

| Stage | Actor | What It Produces | What It Is Forbidden From Doing |
| :--- | :--- | :--- | :--- |
| **1. Branch & Loop Factoring** | Structural / `PlanPlan` Splitter | Splits `if/elif/else` branches and loop step-bodies into control-flow-free nodes with `(inputs, accessible_frame_vars, output_type)` (working identically over primitives at bottom leaves AND over abstract `sub_node` objects at middle levels). | Never packs multi-branch control flow + subtle state loops into one monolith node. |
| **2. Positive & Negative Frame Trimming** | LLM + Learned GAT/NN Trimmer | Selects the sparse interacting subset of frame variables/functions + explicit negative rules (*what the AST knowably isn't*, plus differential execution-trace highlights on existing code). | Never commits directly to a single greedy code implementation when discrete wiring choices exist. |
| **3. Iterative `LLM <-> Lab` Data & Intermediate-Trace Synthesis** | LLM + `M4` Lab Calculator/Tracer | Iteratively synthesizes concrete inputs and computes exact step-by-step intermediate expectations via the Lab (since LLMs are poor mental calculators), uses intermediate seams to split multi-step nodes into smaller lower-intelligence sub-parts, AND marks each piece `[ABSTRACT]` (variable/parameter) vs. `[LITERAL]` (invariant constant/tag), `GuiGui` `ctrl+click` style. | Never relies on LLM mental arithmetic for calculated intermediate values, and never skips intermediate step seams that can split a task further. |
| **4. Version-Space / Constraint Solving** | Deterministic Tower Solver (`AST Version Space` / `Z3` / `CEGIS`) | Computes the **surviving solution set $V$** consistent with all frame types, negative constraints, and abstract/literal worked traces. | Never guesses to break ties when $|V| > 1$. |
| **5. Disambiguation or Bootstrapping** | Active Bisection / Falsification Loop | If $|V| = 1$: emit proved code. If $|V| = 0$: pinpoint the inconsistent trace step or over-tight trim. If $|V| > 1$: synthesize 1 distinguishing input $x^*$ where $h_1(x^*) \neq h_2(x^*)$ to bisect $V$ (and log falsified branches to sharpen the GAT/NN trimmer from `100 -> millions`). | Never lets unverified NN guesses enter the ground-truth library. |

---

## 3. Open Philosophical & Practical Questions Worth Exploring Next (Without Rushing to Build)

1. **Representing `[ABSTRACT]` vs. `[LITERAL]` cleanly on step-by-step traces:**
   - What is the simplest notation for an LLM to write a worked step-by-step example and tag which tokens/values generalize vs. stay literal (so a deterministic anti-unification / Version-Space engine can read two worked traces and intersect them mechanically)?
2. **Defining the Universal Straight-Line Frame Algebra (Leaf + Middle Level Unified):**
   - If every node (after branch/loop factoring) is just straight-line composition of *typed frame callables/operators* (`let v1 = op_a(in1, frame_x); let v2 = op_b(v1); return v2`), how small is the actual Version Space once types + *"what interacts with what"* + *"what it knowably isn't"* are applied?
3. **`PseudoCoup-LLM_Deslop` Orthogonal Part Separation (`words`, `context`, `infra`) as a First-Class `M3c` Probing & Detector Testbed:**
   - Because `pseudocoup_sandbox` already has the real CPython 3.13.15 lowerer C files partitioned into pure and mixed files (`Python/compile.c`, `symtable.c`, `ceval.c`, `bltinmodule.c`, etc.) alongside the strict orthogonal definitions of `words`, `context`, and `infra`, it gives `M3c` an authentic compiler-lowerer workbench where manual orthogonal part tagging + lowerer execution tracing + programmatic detector insertion can be tested both on labeled seed programs and incidentally on unseen Python code.
