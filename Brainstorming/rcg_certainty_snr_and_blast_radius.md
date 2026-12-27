# Statistical `Certainty` (Node SNR) vs. Structural `Blast Radius` in the `GraphModel` RCG

- **Date:** 2026-12-22
- **Origin:** `@dee` & `@host-vc` architectural design in `#virtual-containers` `[admin/GraphModel]` (`seq 8336`–`8347`)
- **Artifacts:** `five_module_mind_runs/rcg_epistemic_engine.py`, `test_rcg_epistemic_engine.py`, `bench_rcg_certainty.py`, and live interactive viewer `rcg_certainty_viewer.html`
- **Status:** Verified Architecture & Reference Engine (`8/8` lifecycle tests passing + 2-model Colab A100 benchmark)

---

## 1. Core Principle: Zero LLM Certainty Guessing & Two Orthogonal Epistemic Coordinates

An LLM must **never** invent, estimate, or emit numerical certainty floats. Our 2-model Colab A100 benchmark (`bench_rcg_certainty.py`, `DeepSeek-Coder-V2-Lite-Instruct` and `Qwen2.5-Coder-14B-Instruct`) confirmed directly why: when asked to emit `OUTPUT_CERTAINTY` in prose (`E2`), models panicked whenever the string `RCG_CONFLICT` appeared—dropping confidence to `0.35` even when an explicit specification cleanly overrode a stale `0.28` hunch, while burning output budget and losing `12.7%` fact retention (`MAE 0.144` vs. `0.063` under mechanical Python propagation `E3`).

Furthermore, knowing *how likely a node is to be true* is not enough on its own. Every node $i$ in the Reflective Call Graph (`RCG`) carries **two orthogonal, deterministically computed coordinates**:

1. **Statistical `Certainty` $C_i \in [0.02, 0.99]$ (*"How strong is our empirical evidence that node $i$ is true?"*):**
   Computed strictly outside the LLM from verifiable run outcomes (`lab_module` unit-test pass rates, bystander-protected failure attribution, cross-task independent corroborations, and shrinkage-regularized **Node SNR**). Strictly bounded away from `1.00` so no `RCG` node ever hardens into un-correctable dogma.
2. **Structural `Blast Radius / Foundationality` $B_i \in [0.00, 1.00]$ (*"If node $i$ turned out to be false, how catastrophic would the collapse be across the rest of the graph?"*):**
   Computed mechanically via cycle-safe damped reverse-PageRank over directed epistemic provenance links (`A -> B`, meaning *"node or deliverable `B` was constructed or verified while relying on `A`"*).

Separating $(C_i, B_i)$ divides every `RCG` into four operational regimes:

| Epistemic Quadrant | `Certainty` $C_i$ | `Blast Radius` $B_i$ | System Behavior in `GraphModel` |
| :--- | :---: | :---: | :--- |
| **Load-Bearing Pillar** | High ($\ge 0.70$) | High ($\ge 0.35$) | Maximum revision inertia; unverified prose differences route to `@task` `SCOPE_OVERRIDE` or require hard `lab_module` proof. |
| **Shaky Foundation** | Low ($< 0.70$) | High ($\ge 0.35$) | **#1 Verification Target:** highest epistemic risk $(1 - C_{\text{eff},i}) \cdot B_i$; prioritized first by `lab_module` / `MindsEye`. |
| **Verified Narrow Fact** | High ($\ge 0.70$) | Low ($< 0.35$) | Trusted locally (e.g., a single CLI exit code), zero systemic blast radius if later superseded. |
| **Low-Impact Hypothesis** | Low ($< 0.70$) | Low ($< 0.35$) | Low revision inertia; yields immediately when an explicit incoming specification contradicts it. |

---

## 2. Non-LLM Statistical `Certainty`: Bystander-Protected Posteriors & Node SNR

### 2.1 Entry-Source Beta Priors
When node $i$ first enters the `RCG`, its prior $(\alpha_{0,i}, \beta_{0,i})$ depends solely on its observable provenance:
- **Unverified hypothesis / inferred bridge:** $(\alpha_0, \beta_0) = (0.70, 1.30) \implies C_0 = 0.35$
- **Explicit incoming task specification:** $(\alpha_0, \beta_0) = (1.95, 1.05) \implies C_0 = 0.65$
- **Deterministically tool/test-verified fact (`lab_module`):** $(\alpha_0, \beta_0) = (5.40, 0.60) \implies C_0 = 0.90$

### 2.2 Bystander-Protected Credit Assignment
On each verified run or cycle $t$ with objective `lab_module` accuracy $y_t \in [0, 1]$ and active retrieved node set $A_t$:
- **Naive trap:** If 8 nodes are retrieved on a failing `2/10` run caused by one bad regex rule, punishing all 8 nodes equally would degrade innocent foundational pillars.
- **Localized failure attribution:** When `lab_module` tracebacks or failing assertions implicate a subset $F_t \subseteq A_t$, failure weight $1.35 (1 - y_t)$ routes to $i \in F_t$, while non-implicated active nodes receive full pass credit $y_t$ and only minimal ambient exposure $0.05 (1 - y_t)$.

### 2.3 Shrinkage-Regularized Node SNR
To measure whether retrieving node $i$ actually **helps** downstream accuracy above baseline (signal vs. inert noise or poison), Python tracks node $i$'s unconfounded active run scores $\{y_t : i \in A_t\}$ ($n_i$ runs, sample mean $\mu_i$, variance $s_i^2$) against the complement baseline mean $\mu_{\neg i}$:

$$\text{SNR}_i = \frac{n_i}{n_i + \kappa} \cdot \frac{\mu_i - \mu_{\neg i}}{\sqrt{\frac{s_i^2 + \sigma_0^2}{n_i} + \epsilon}}$$

- Small-sample shrinkage $\frac{n_i}{n_i + \kappa}$ ($\kappa = 2$) keeps $\text{SNR}_i \approx 0$ on 1 noisy observation while growing sharp as runs accumulate.
- Posterior Beta evidence $p_{\beta,i} = \frac{\alpha_{0,i} + S_{\text{pass},i}}{\alpha_{0,i} + \beta_{0,i} + S_{\text{pass},i} + S_{\text{fail},i}}$ (plus a small cross-task independent corroboration bonus) combines smoothly with $\text{SNR}_i$ in log-odds space:
  $$C_i = \text{clamp}\!\left(\sigma\!\left(\text{logit}(p_{\beta,i} + \Delta_{\text{corrob}}) + 0.35 \tanh\!\left(\frac{\text{SNR}_i}{2}\right)\right),\; 0.02,\; 0.99\right)$$
- **Automatic Statistical Flagging:** If $n_i \ge 3$ and $\text{SNR}_i \le -1.15$ (or repeated implicated failures push $C_i < 0.55$), Python automatically raises `FLAG: needs_reevaluation (negative_snr_drift)` without requiring any LLM prompt.

---

## 3. Structural `Blast Radius`: Directed Provenance & Cycle-Safe Reverse-PageRank

The `RCG` maintains **three distinct edge categories** (strictly honoring PlanPlan lexical purity):
1. **Ontology containment (`super_node <-> node <-> sub_node`):** taxonomic abstraction hierarchy.
2. **Associative bridges (`co-node <-> co-node`):** symmetric cross-branch retrieval shortcuts.
3. **Directed epistemic provenance (`upstream_premise -> downstream_dependent`):** logged mechanically whenever node or module output $B$ is synthesized or grounded while node $A$ was matched in its active input context.

Each node $B$ has an operational activity weight $u_B = 1 + \ln(1 + \text{runs}_B) + 0.5\,\text{corroborations}_B$. Downstream value-at-risk $V_{\text{down}}(A)$ propagates **backward** from dependents to their supporting premises with damping $\gamma = 0.85$ and normalized incoming premise shares $\tilde{w}_{A \to B} = \frac{w_{A \to B}}{\max(1, \sum_{P} w_{P \to B})}$:

$$V_{\text{down}}(A) = \sum_{B \in \text{dependents}(A)} \tilde{w}_{A \to B} \Big(u_B + \gamma \, V_{\text{down}}(B)\Big), \qquad B_A = \frac{V_{\text{down}}(A)}{\max_j V_{\text{down}}(j)}$$

Because $\gamma = 0.85 < 1$ and incoming premise shares sum to $\le 1$, the operator is a strict contraction mapping:
- It converges to $< 10^{-9}$ in ~25 iterations even if cross-run refinements create cyclic provenance loops (`A -> B -> C -> A`).
- An isolated leaf fact with zero dependents always has $B_A = 0.00$ even when $C_A = 0.96$, cleanly separating *certainty* from *foundationality*.

---

## 4. Four Governance Laws: Inertia, Verification Radar, Domino Cascades & Output Certainty

1. **Revision Inertia ($\text{Inertia}_i = C_i \cdot (0.50 + 0.50\,B_i)$):**
   - Scoped task/clause exceptions route cleanly to `SCOPE_OVERRIDE` without disturbing global pillars.
   - Unscoped contradictions against weak low-blast hunches ($\text{Inertia}_i < 0.35$) allow provisional working updates, whereas contradictions against high-inertia pillars refuse silent prose overwrite and demand `lab_module` verification.
2. **Shaky-Foundation Verification Radar ($\text{Risk}_i = (1 - C_{\text{eff},i}) \cdot B_i \cdot \eta_{\text{flag}}$):**
   - Ranks load-bearing uncertain nodes (`high B_i, low C_i`) `#1` for targeted `lab_module` / `MindsEye` diagnostic tests—ignoring both settled pillars and inconsequential leaf noise.
3. **Wikipedia-Style `[needs_reevaluation]` Flags & Build-System Domino Cascades:**
   - Active `[needs_reevaluation]` discounts a node's downstream effective certainty ($C_{\text{eff},i} = 0.58\,C_i$) without deleting the node.
   - If `lab_module` or `MindsEye` disproves or materially revises a foundational premise $A$, `invalidate_and_cascade(A)` walks $A \to B \to C$ along directed provenance edges (with attenuation $\gamma^d \tilde{w} \ge \theta$) and automatically flags downstream dependents `needs_reevaluation (upstream @A revised)`.
   - **Asymmetric Authority Rule:** Any `Core` or statistical SNR monitor may *raise* `[needs_reevaluation]`, **but only deterministic `lab_module` verification or `MindsEye` audit may clear it** (`PermissionError` on prose self-clearance).
4. **End-to-End Module & `GraphModel` Output Certainty:**
   - Mechanical propagation combines supporting nodes' effective certainties (weighted by $1 + 1.5\,B_i$ blended with a weak-link floor so one broken load-bearing premise pulls certainty down honestly), propagates across `input_module -> logistics_module -> coder_module -> lab_module -> output_module`, and fuses in log-odds space with `lab_module`'s empirical test ratio $(k + 0.5)/(K + 1)$ whenever unit tests execute.
