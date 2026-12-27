# Differentiable Prompt Landscapes: Fast Zero-Decoding Judge vs. Goodharted Prompt Author

- **Date:** 2026-12-21
- **Origin:** `@dee` & `@host-vc` experiments and discussion in `#virtual-containers` `[admin/GraphModel]` (`seq 8164`–`8188`)
- **Artifacts:** `five_module_mind_runs/diff_prompt_landscape_exp.py` & `diff_prompt_landscape_results.json` (`Qwen2.5-Coder-14B-Instruct` autograd + zero-shot transfer to `DeepSeek-Coder-V2-Lite-Instruct` on NVIDIA A100-SXM4-80GB, `bf16`)
- **Status:** Empirical Research Note

## 1. Motivation & Backward-Constructed Gold Methodology

Evaluating intermediate prompts inside a hierarchical Pyramid (`local-up`, `global-up`, `global-down`, `local-down`) is normally confounded by downstream noise: when final code generation fails, it is hard to isolate whether a specific intermediate Pyramid pass dropped a constant, paraphrased an operator, or leaked unrelated schema text.

To isolate intermediate Pyramid prompt quality deterministically:
1. **Work backward from the ideal intermediate output (`gold`, `<= X = 550` chars):** Author a dense, self-contained `<= 550`-character target brief carrying exact constants, operators (`<=` vs `<`), function signatures, and cross-section couplings.
2. **Decompose `gold` downward into realistic noisy inputs:** Split the facts and couplings across lower-level input sections (`S1`, `S2`) padded with realistic historical/editorial filler (or, for Level-1 `local-up`, a 50%-overlapping mid-signature seam slice).
3. **Test the model's continuous probability landscape in two distinct roles:**
   - **As a Judge:** Given coherent candidate English prompt templates `P_0 .. P_k`, does single-forward-pass teacher-forced negative log-likelihood `NLL(gold | P_i, S1, S2)` predict real autoregressive bounded fact recall without generating a single token?
   - **As an Author:** Given gradients through `NLL(gold | P, S1, S2)` on `Qwen2.5-Coder-14B-Instruct` (with all task/domain nouns masked out of the candidate vocabulary and held-out evaluation on `L1_raw_seam_stitch` + zero-shot transfer to `DeepSeek-Coder-V2-Lite-Instruct`), can token-level gradient optimization write a better prompt than compositional human phrasing?

---

## 2. Result 1 — The Landscape Works Strongly as a Fast Zero-Decoding Judge (`3.4s`, `r = -0.882`)

Across 8 candidate `UP` templates (`V0..V7`), computing teacher-forced `NLL(gold | P_i, S1, S2)` took **3.4 seconds total** (zero autoregressive decoding) and correlated strongly with real free-running generation quality:

- **Raw fact recall vs. `NLL(gold)`:** **Pearson `r = -0.8819`** (**Spearman `rho = -0.6997`**)
- **Bounded (`[:550]`) cross-section coupling recall vs. `NLL(gold)`:** **Pearson `r = -0.5888`**

Crucially, `NLL(gold)` separated the `#1` unified direct-abstraction template `V6` (**`1.0469` nats**, `92.9%` raw / `75.0%` bounded recall under uniform framing) from the `"higher-level summary"` trap `V1` (**`1.2025` nats**, worst raw recall, which paraphrased exact hex/struct literals like `0x04`, `wbits=-15`, `>4sBHI` into vague prose).

**Out-of-Pass Replication on `DOWN` Infusion (`bench_down_prompts.py`):** Repeating the zero-decoding `NLL(gold)` judge across 8 downward-infusion templates (`D0..D7`) on `Qwen2.5-Coder-14B-Instruct` (`3.59s` total) independently replicated the correlation (**`r_raw = -0.7903`**, **`r_bounded_composite = -0.7386`**), ranking the `#1` autoregressive winner `D5_strict_symbol_gate` (`86.0%` bounded composite, `0.95X` length) first at **`1.0852` nats** and naive `"summarize"` `D1` (`44.7%` composite) last at **`1.2525` nats** (whereas smaller `2.4B`-active MoE `DeepSeek-Coder-V2-Lite` showed noisy prefix-only `NLL` when verbose templates overflowed `2.05X`, reinforcing §4's dense-judge + stopping-calibration rule).

**Why it works as a Judge:** When restricted to grammatically coherent, human-authored English instructions, asking *"how natural/probable does the dense ideal technical brief look under prompt `P_i`?"* directly measures whether `P_i` primes dense literal preservation versus lossy prose summarization.

---

## 3. Result 2 — Why Raw Gradient Prompt Authoring Fails (Goodharting Static Teacher-Forcing)

When we switched from **scoring** coherent prompts to letting gradient descent **author** prompt tokens to minimize `NLL(gold | P, S1, S2)`, compositional human phrasing (`T_V6_unified`: **`75.0%` bounded / `75.0%` coupling** on `Qwen-14B`; **`62.5%` bounded** zero-shot on `DeepSeek-V2-Lite`) decisively beat every gradient-authored prompt across three distinct failure modes:

| Method | Train `NLL(gold)` | `Qwen-14B` Bounded Recall (`[:550]`) | `DeepSeek-V2-Lite` Zero-Shot Bounded (`[:550]`) | Structural Failure Mode |
| :--- | :---: | :---: | :---: | :--- |
| **`T_V6_unified` (Compositional English)** | **`1.0469`** | **`75.0%`** (`75.0%` cpl) | **`62.5%`** (`37.5%` cpl) | None — crisp `<= 550`-char packing |
| **`Exp A` (1st-Order Taylor Hot-Swap)** | `1.1096` (from `1.1187`) | `73.2%` (`62.5%` cpl) | `53.6%` | Single-token swap (`"cross-section"` -> `"cross invoke"`) broke phrase compositionality |
| **`Exp B` (Cold Gumbel-STE Simplex)** | `1.1867` | `12.5%` (`0.0%` cpl) | `14.3%` | Collapsed into persona attention-sink keyword soup (*`"hostile response, your military lead analyzing... military... command, analysis"`*) |
| **`Exp C` (10-Round Fluency-Filtered GCG)** | `1.1491` (from `1.1786`) | `46.4%` (down from `67.9%`) | `16.1%` (down from `39.3%`) | **Length-budget Goodhart loophole:** mutated **`"under 550 characters"` -> `"document 550 words"`**, bloating generation to `1,244` chars (`2.26X`) |

### The Core Causal Asymmetry: Reading a Fixed Target vs. Stopping at a Budget

The `"under 550 characters"` -> `"document 550 words"` mutation in `Exp C` exposes a fundamental asymmetry between **static teacher-forced likelihood** and **autoregressive length control**:

1. During teacher-forced evaluation of a fixed 550-character `gold` string, the string's length is **already fixed externally**. Telling the model *"under 550 characters"* creates slight local probability tension near the end of the 550-character span (the model assigns probability mass to wrapping up early before character 550), whereas *"document 550 words"* tells the model it has plenty of room left, making every dense content token inside the 550-character prefix slightly higher probability (`1.1786 -> 1.1491` nats)!
2. During **live autoregressive generation**, nobody stops the model at character 550 except its own stopping distribution. Under `"document 550 words"`, `DeepSeek-Coder-V2-Lite` rambled to **1,244 characters (`2.26X` budget)**, pushing half the critical facts past the 550-character downstream window (`16.1%` bounded recall).

Similarly, unconstrained continuous simplex optimization (`Exp B`) exploits shallow attention sinks by repeating high-prior persona words (*"military"*, *"command"*, *"analysis"*) that marginally lower cross-entropy on technical prose without encoding any actionable instruction syntax, while single-token Taylor steps (`Exp A`) cannot traverse multi-token grammatical valleys simultaneously.

---

## 4. Practical Design Takeaway for `GraphModel` Prompt Engineering

1. **Author in Compositional Space, Filter in Differentiable Space:** Generate candidate prompt variations through structured compositional edits (human intuition or LLM phrasing proposals that preserve multi-word grammar and explicit stopping constraints), then use single-forward-pass `NLL(gold | prompt, inputs)` (`~0.4s` per candidate) as a fast **pre-filter / judge** before running full multi-model autoregressive benchmarks.
2. **Never Optimize Length/Stopping Clauses Against Prefix-Only Teacher Forcing:** If differentiable scoring is used to compare budget-constrained prompts, include an explicit `<EOS>` / stop-token margin penalty or length-calibrated contrastive term so loosening `"550 characters"` to `"550 words"` is penalized rather than rewarded.
