# Optimal Language Landscape & Semantic Attractor Basins in LLM Communication

## 1. Core Observation: Word-Level Attractor Traps, Not Lack of Intelligence

Across multiple empirical `GraphModel` benchmarks on frozen `7B–16B` models (`DeepSeek-Coder-V2-Lite-Instruct` and `Qwen2.5-Coder-14B-Instruct`), large performance swings (`+12.5%` to `+40%+`) repeatedly traced back not to reasoning capacity, but to **single words sitting inside unintended pretraining attractor basins**:

1. **`"summary"` vs. `"abstract ... inside {X} characters"` (`48% -> 80%+` fact retention):** In pretraining corpora, *"summary"* is overwhelmingly paired with short, lossy executive overviews that drop constants, bitmasks, and exact operators (`> vs >=`). Framing the task as density-bounded abstraction shifts the model out of the TL;DR basin into lossless technical synthesis.
2. **`"local exception"` vs. `"conditional special case"` (`62.5% -> 100%` flag accuracy):** In technical and code corpora, *"exception"* has two rival basins: *(a)* a legitimate scoped rule carve-out, and *(b)* an error or violation (*"raises an exception"*, *"this text is an exception to the prior note"*). Replacing the polysemous word *"exception"* with *"conditional special case"* collapses the ambiguity into a single basin.
3. **`"logistics / Sustainment / PARCEL SLIP"` vs. `"operations planner"`:** Supply-chain nouns pull small models strongly toward physical warehouses, shipping, and inventory — and fighting a bad metaphor with negative disclaimers (*"NEVER invent physical inventory, warehouses, shipping, reagents..."*) backfires by placing those exact words directly into the model's active attention window.
4. **Unexplained internal acronyms (`[INTSUM]`, `RCG_STATUS`, `FLAG_RCG`):** Out-of-distribution schema tokens have zero grounded meaning in pretraining, forcing smaller models (`2.4B` active MoE) to guess or leak final output tags prematurely mid-tree (`62.5% -> 75.0%` relation accuracy and `2.1x` lower certainty error once replaced with everyday language).

---

## 2. Measuring the Language Attractor Landscape Mechanically

From our earlier **Landscape as Judge vs. Landscape as Author** study (`differentiable_prompt_landscape_judge_vs_author.md`), we know that while raw discrete gradient descent cheats when *authoring* prompts directly, **a single zero-decoding forward pass (`~3 seconds`) is an accurate judge** (`r = -0.88` with live generation accuracy).

To map word-level attractor traps directly, we evaluate **Contrastive Basin Margin** across candidate phrasings $w$:

$$\Delta_{\text{basin}}(w) \;=\; \frac{1}{|Y^+|} \log P(Y^+ \mid \text{prompt}(w), X) \;-\; \frac{1}{|Y^-|} \log P(Y^- \mid \text{prompt}(w), X)$$

where:
- $Y^+$ is a set of known-good target continuations exhibiting the intended behavior (e.g., preserving exact constants or classifying a scoped carve-out cleanly), and
- $Y^-$ is a set of known failure-mode continuations (e.g., vague executive paraphrasing, treating an error as a `"local exception"`, or drifting into warehouse metaphors).

### Three Landscape Diagnostics per Word or Phrase
1. **Basin Margin ($\Delta_{\text{basin}}(w)$):** How strongly the phrasing favors the intended behavior over the rival failure mode across diverse inputs $X$.
2. **Context Fragility / Ridge Sharpness ($\text{Var}_X[\Delta_{\text{basin}}(w)]$):** Words sitting near a saddle ridge between two pretraining meanings exhibit high variance across contexts — working on clean examples while flipping unpredictably into the failure basin when surface topic words shift.
3. **Cross-Model Stability (Small-Model vs. Large-Model Gap):** Comparing $\Delta_{\text{basin}}(w)$ on a smaller active-parameter model (`2.4B` active MoE) against a larger dense model (`14B+`) immediately highlights phrasings that only large models rescue via broad context while small models fall into the lexical trap.

---

## 3. Dual Payoff: Human-to-LLM Communication & Self-Guarding LLM Architectures

Studying this landscape systematically serves two complementary goals:

1. **Human-to-LLM Communication Map (Upstream Clarity):**
   - Identifies high-risk polysemous "ridge words" (*summary*, *exception*, *model*, *state*, *logistics*, negative *"do not think of X"* disclaimers) and pairs them with wide-basin, single-sense replacements (*density-bounded brief*, *conditional special case*, *operations planner*).
   - Gives a concrete, testable handbook for phrasing instructions to both chat agents and smaller local models with minimal trial-and-error.

2. **Mechanical LLM Pitfall Avoidance via the `RCG` & Input-Side Glossary (Downstream Guardrails):**
   - Even when incoming user text or external documents inevitably contain polysemous jargon or overloaded terms (`F`, `Window`, `exception`), the shared `Core` front-door (`Prior Notes & Definitions`) can flag high-ambiguity terms mechanically (`<1 ms`) and attach their exact scoped operational definition (`super_node` scope + conditional carve-outs) on the **input side** before the model processes the section — bending attention away from the pretraining trap basin without forcing the user to rewrite raw source documents.
