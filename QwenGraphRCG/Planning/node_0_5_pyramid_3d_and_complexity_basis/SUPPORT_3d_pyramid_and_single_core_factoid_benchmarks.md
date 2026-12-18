---
id: qwen_graph_rcg.pyramid_3d_and_complexity_basis.support.3d_pyramid_and_single_core_factoid_benchmarks
---

# SUPPORT — 3d_pyramid_and_single_core_factoid_benchmarks

## §1. 2D Pyramid Locality Assumption vs. 3D Pairwise Pyramid (`O(N^2)` Table Base)

### 1.1 The 2D Pyramid Locality Assumption
A standard `2D` Section Pyramid (`1D` section stack + `1D` hierarchical scale) relies on a **1D locality prior**: it assumes that strongly interacting details sit near each other along the 1D sequence `S_0, S_1, ..., S_{N-1}`. When two coupled clauses sit far apart (`|i - j| >> 1`), they do not meet at `z = 0` full resolution. Instead, each clause must survive `O(log N)` successive lossy summarizations before their branches merge near the `Apex`. Any subtle numerical constraint, type signature, or negated invariant dropped during intermediate compression cannot be recovered by downward infusion if the upward `Apex` never saw the pair together.

### 1.2 Lifting the Base to a 3D Pairwise Pyramid (`O(N^2)` Base)
To remove the 1D locality assumption, lift the base (`z = 0`) from a 1D vector of `N` sections to a 2D table of section pairs `(i, j)`:
- **Base layer (`z = 0`):** Each cell `(i, j)` directly inspects `(S_i, S_j)` at full un-summarized resolution, allowing every non-adjacent coupling to surface immediately before compression.
- **Vertical 3D mixing (local & global):** Adjacent `2x2` neighborhoods in the `(i, j)` plane mix upward (`2x2 -> 1`) via local stride-1 and/or global stride-2 halving up to the 3D `Apex`.
- **Downward `1 -> 2x2` infusion:** Global context from the 3D `Apex` flows back down (`1 -> 2x2`), enriching each pairwise cell with whole-document invariants while retaining local pairwise specificity.

### 1.3 Symmetric `{i, j}` Upper-Triangle vs. Directed `N x N` `(i -> j)`
Two natural table parameterizations exist:
1. **Symmetric Unordered Upper-Triangle `{i, j}` (`0 <= i < j < N`):** `N(N - 1)/2` cells capturing mutual tension, compatibility, conflict, or parameter resolution between `S_i` and `S_j`.
2. **Directed Asymmetric `N x N` `(i -> j)`:** `N^2` cells modeling *"how `S_i` constrains or reshapes `S_j`"*, useful when directional asymmetry matters (e.g., specification `i` governing implementation `j`).

**Symmetric Washout Failure & Perspective-Biased `T[i <- j]` Theorem (`@dee` `seq: 7836`):**
In live Benchmark A (`N = 8`), symmetric `{i, j}` Full-3D + Collapse scored `11/14` (`94` calls, `559.25s`) and emitted `"Direct Conflict: None; Type Gap: None"` at the end of row collapse because `25` of the `28` unordered pairs have **no conflict**—so `None / compatible` outnumbered the `3` actual conflict pairs roughly `7-to-1` and washed them out during symmetric upward collapse.
Resolving this requires **Directed Perspective-Biased `T[i <- j]` (`section_p` vs `section_v` Error Quarantine)**:
1. **Diagonal `T[i <- i]` (`N` cells):** Extract clean canonical atomic facts for anchor subject `S_i` (`section_p`).
2. **Off-Diagonal Directed `T[i <- j]` (`N(N - 1)` cells, `i != j`):** Hold `S_i` as the fixed anchor perspective (`section_p`) and inspect external section `S_j` (`section_v`), emitting ONLY concrete `[CONFLICT]`, `[TYPE_GAP]`, or `[RESOLVED]` factoids relative to `S_i`, or exact token `NO_COUPLING` if unrelated.
3. **Error-Quarantined Row Collapse (`N` parallel streams):** Row `i` initializes with `[T[i <- i]] + [T[i <- j] != NO_COUPLING for j != i]`. Unrelated sections (`NO_COUPLING`) are quarantined out before collapse so they cannot drown `S_i` in `"Direct Conflict: None"` noise, while coupled findings collapse directly into `S'[i]` via 1D `Upward Pyramid Collapse` before final `Core` distillation.
4. **Live Empirical Result (`Qwen/Qwen2.5-Coder-7B-Instruct`):** Strategy 5 (`1-Core Directed-3D (T[i<-j])`) matched `11/14` (`8/8` Tier-1, `2/2` T2-Short, `1/4` T2-Long) while dropping duplicate penalty (`3` vs `4`), LLM calls (`65` vs `94`, `-31%`), and wall time (`311.04s` vs `559.25s`, `-44%`), and completely eliminated Strategy 4's spurious `"Direct Conflict: None; Type Gap: None"` washout. However, all `56` off-diagonal cells on 7B over-triggered `NO_COUPLING` (`0` row-collapse calls executed), showing that open-ended `NO_COUPLING` gates on 7B require stronger positive coupling cues or few-shot calibration to recover `T2_0`, `T2_1`, and `T2_3`.

---

## §2. `Upward Pyramid Collapse` (`O(N^2) -> O(N)`)

After 3D upward/downward mixing, a `Core` still operates on a linear `O(N)` section state `S'[0..N-1]`. Reducing row `i`'s `N - 1` pair cells `{min(i, j), max(i, j)}` (`j != i`) back to a single section representation `S'[i]` poses a pooling choice:
- **Why `argmax_j` fails:** Selecting only the single "most prominent pair" for section `i` acts like lossy max-pooling. When section `S_i` participates in multiple simultaneous invariants (for example, `S_6` coupling both with `S_2` on `ClusterPool.max_units` and with `S_7` on `ReplicationSLA.total_replica_mb`), `argmax_j` discards every secondary invariant.
- **Upward Pyramid Collapse:** Run **`N` parallel 1D upward-only Pyramids**, one per row `i`, whose base leaves are all `N - 1` incident pair cells touching `S_i` (plus `S_i` itself when needed). Binary upward reduction (`(N - 1) -> ceil((N - 1)/2) -> ... -> 1`) produces `Apex_i = S'[i]` in `O(log N)` parallel depth. This reuses the exact universal `Pyramid` operator with zero new arbitrary pooling heuristics while preserving multi-invariant couplings on `S_i`.

---

## §3. `Complexity Fund` & `Block-3D Pyramid Basis` (`B` Super-Sections + `RCG` Blind-Spot Rotation + Learned Complexity Intelligence)

### 3.1 Continuous Dimensional Spectrum Funded by `Request.fund`
Rather than hardcoding one fixed topology, `Request.fund` allocates compute across a continuous dimensional spectrum:
- **`0D` (`K = 1, d = 0`):** `1` direct call; zero structural decomposition.
- **`2D` (`O(N)`):** Linear (or RCG-ordered) 1D stack + hierarchical scale Pyramid.
- **`Block-3D` (`B` super-sections of size `M = N / B`, e.g., `B = 4`):** Partitions the `N` sections into `B` super-sections, runs `B` local 3D pairwise pyramids (`cost O(B * M^2) = O(N^2 / B)`), and optionally tops them with a `B x B` inter-super-section 3D apex pyramid before row-wise collapse.
- **`Full-3D` (`O(N^2)`):** Complete `N(N - 1)/2` all-pairs table + 3D mixing + `N` row-wise `Upward Pyramid Collapse` streams.

### 3.2 `RCG` Clustering Distance Re-Partitioning & Blind-Spot Rotation
Any fixed `Block-3D` partition has cross-block blind spots: pairs `(i, j)` in different super-sections only meet after intra-block summarization. Pairing `Block-3D` with **`RCG` Clustering Distance re-partitioning** resolves this in two ways:
1. **Affinity Clustering:** A lightweight `RCG` entity/domain pass places tightly coupled sections (even at maximal linear distance `|i - j| >= 4`) into the same super-section before running local 3D pyramids.
2. **Blind-Spot Rotation Across Passes:** Successive passes re-partition sections using orthogonal/residual `RCG` clustering coordinates so previously cross-block pairs rotate into shared super-sections without paying the full `O(N^2)` cost on every pass.

### 3.3 Long-Term Meta-Learning Target
Over many tasks, the `Complexity Intelligence` controller learns a policy mapping task structure and remaining `Request.fund` to `(zoom, 2D vs Block-3D(B) vs Full-3D)` to maximize expected uncertainty reduction (verified factoid/invariant recall) per unit of `Complexity Fund` spent.

---

## §4. Three Single-Core Known-Optimal Factoid Extraction Benchmark Designs

To isolate the structural effect of `2D` vs `Block-3D` vs `Block-3D + RCG` vs `Full-3D` on a **single `Core`** (removing multi-module routing noise), we define three benchmarks with mathematically known ground-truth targets `F*`:

1. **Benchmark A (Recommended Starting X-Ray — Planted Tier-1 Local + Tier-2 Cross-Section Relational Factoids):**
   - Forward-compiled prose from known formal ground truth `F*`:
     - **Tier-1 atomic factoids** (each phrased twice in different natural prose within its section to test deduplication).
     - **Tier-2 2-body non-adjacent couplings** (`[CONFLICT]`, `[TYPE_GAP]`, `[RESOLVED_PARAM]`) at controlled distances `|i - j| in {1..7}`, including adversarial section ordering where primary cross-component couplings sit maximally far apart (`|i - j| >= 4`, crossing contiguous `Block-3D` boundaries).
   - Executable implementation: `Projects/graph_model_v2/factoid_xray_3d.py` (`N = 8` sections, `8` Tier-1 + `2` short-range Tier-2 + `4` long-range Tier-2 = `14` ground-truth factoids).
2. **Benchmark B (Multi-Clue Deductive Grid):**
   - Scattered field-report clues across `N` sections resolving to a unique fixed-point entity-property table requiring `3-body+` multi-hop deduction (testing whether downward `1 -> 2x2` infusion plus collapse propagates transitive constraints beyond 2-body pairs).
3. **Benchmark C (Scrambled Settled `PlanPlan` Mini-Repo Reconstruction):**
   - Shuffles prose paragraphs from a known settled `PlanPlan` graph and scores exact reconstruction of leaf factoids plus `co-node` / dependency edges.
