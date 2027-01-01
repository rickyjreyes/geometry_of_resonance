# Frozen D4: theorem-fidelity audit and publication decision

Documentation only. It accompanies draft PR 68 ([PUBLICATION_CROSSWALK_2026-12-31.md](PUBLICATION_CROSSWALK_2026-12-31.md)) and its math counterpart, draft PR 140. It supplies the verbatim theorem comparison required by the fidelity protocol. It changes no theorem, no data and no existing file.

**Decision (A–E): E. No new manuscript.** The Lean theorem for the frozen D4 parameters is, by its proof term, an instance of the whole-space orbital-stability theorem. That theorem is stated for every mass 0 < m ≤ m_B in the existing manuscript *Orbital stability, fourth-order cubic–quintic* (aiXiv:2612.13233). A separate D4 paper would duplicate it. This confirms the decision recorded in PR 68 and PR 140. The only possible publication use is a short companion example in a future revision of that paper; that is for the author to decide.

## Sources

- math at `9a19e89c11a066ef94dc5824443ebb735413174b`: `lean/MathProofs/D4FrozenWholeSpace.lean` (imported by `lean/MathProofs.lean`, line 174) and `lean/MathProofs/OrbitalStability.lean`.
  - Verification receipt reused: [Lean supporting theorems, run 53059761202](https://github.com/rickyjreyes/math/actions/runs/53059761202), success at `9a19e89c11a066ef94dc5824443ebb735413174b`. No build was rerun.
- math manuscript `papers/orbital-stability-fourth-order-cubic-quintic/main.tex`, Theorem `thm:main`.
- This repository at `680248375e75d3bd53ec96efdbb970b164a43b60`:
  - [D4_STRICT_BINDING_DECISION.md](D4_STRICT_BINDING_DECISION.md) (2026-10-23), the paper proof of strict binding;
  - [../D4_CANONICAL_EVIDENCE_MAP.md](../D4_CANONICAL_EVIDENCE_MAP.md), the frozen numerical identity;
  - `docs/d4_frozen_review/PROOF.md`.

## Lean statements (verbatim)

**`ReyesMath.D4Frozen.coeff`** — math `lean/MathProofs/D4FrozenWholeSpace.lean`, line 45 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
noncomputable def coeff : ℝ := 4608178181141995 / 1125899906842624
```
**`ReyesMath.D4Frozen.mass`** — math `lean/MathProofs/D4FrozenWholeSpace.lean`, line 48 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
noncomputable def mass : ℝ := 1432536998431173 / 562949953421312
```
**`ReyesMath.StrictBinding.mB`** — math `lean/MathProofs/StrictBinding.lean`, line 326 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
noncomputable def mB (β γ k : ℝ) : ℝ := 3 * β / (γ * sigmaB β γ k)
```
**`ReyesMath.D4Frozen.d4_mass_lt_mB`** — math `lean/MathProofs/D4FrozenWholeSpace.lean`, line 56 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
theorem d4_mass_lt_mB : mass < StrictBinding.mB coeff coeff 1
```
**`ReyesMath.D4Frozen.d4_strict_binding`** — math `lean/MathProofs/D4FrozenWholeSpace.lean`, line 88 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
theorem d4_strict_binding {μ : ℝ} (hμ : 0 < μ) (hμm : μ < mass) :
    Imin coeff coeff 1 mass < Imin coeff coeff 1 μ + Imin coeff coeff 1 (mass - μ)
```
**`ReyesMath.D4Frozen.d4_frozen_main`** — math `lean/MathProofs/D4FrozenWholeSpace.lean`, line 63 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
theorem d4_frozen_main :
    ((-(3 * coeff ^ 2 / (16 * coeff)) * mass ≤ Imin coeff coeff 1 mass ∧
        Imin coeff coeff 1 mass < 0) ∧
      ∀ a, 0 < a → a < mass →
        Imin coeff coeff 1 mass < Imin coeff coeff 1 a + Imin coeff coeff 1 (mass - a)) ∧
    ((OrbitalStability.Gset coeff coeff 1 mass).Nonempty ∧
      ∀ u : ℕ → H2 2, (∀ n, M (u n) = mass) →
        Filter.Tendsto (fun n => energy coeff coeff 1 (u n)) Filter.atTop
          (nhds (Imin coeff coeff 1 mass)) →
        ∃ φ : ℕ → ℕ, StrictMono φ ∧ ∃ y : ℕ → EuclideanSpace ℝ (Fin 2),
          ∃ U ∈ OrbitalStability.Gset coeff coeff 1 mass,
            Filter.Tendsto (fun n => distH2 (translate (y n) (u (φ n))) U) Filter.atTop
              (nhds 0)) ∧
    ((∀ u₀ : H2 2, ∃! u : ℝ → H2 2, IsSolution coeff coeff 1 u ∧ u 0 = u₀) ∧
      ∀ u : ℝ → H2 2, IsSolution coeff coeff 1 u → ∀ t,
        M (u t) = M (u 0) ∧ energy coeff coeff 1 (u t) = energy coeff coeff 1 (u 0)) ∧
    ∀ ε > 0, ∃ δ > 0, ∀ u : ℝ → H2 2, IsSolution coeff coeff 1 u →
      OrbitalStability.distX (u 0) (OrbitalStability.Gset coeff coeff 1 mass) < δ →
      BddAbove (Set.range fun t =>
        OrbitalStability.distX (u t) (OrbitalStability.Gset coeff coeff 1 mass)) ∧
      ⨆ t, OrbitalStability.distX (u t) (OrbitalStability.Gset coeff coeff 1 mass) < ε
```
**`ReyesMath.OrbitalStability.main`** — math `lean/MathProofs/OrbitalStability.lean`, line 296 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
theorem main (hβ : 0 < β) (hγ : 0 < γ) {m : ℝ} (hm : 0 < m)
    (hmB : m ≤ StrictBinding.mB β γ k) :
    ((-(3 * β ^ 2 / (16 * γ)) * m ≤ Imin β γ k m ∧ Imin β γ k m < 0) ∧
      ∀ a, 0 < a → a < m → Imin β γ k m < Imin β γ k a + Imin β γ k (m - a)) ∧
    ((Gset β γ k m).Nonempty ∧
      ∀ u : ℕ → H2 2, (∀ n, M (u n) = m) →
        Tendsto (fun n => energy β γ k (u n)) atTop (𝓝 (Imin β γ k m)) →
        ∃ φ : ℕ → ℕ, StrictMono φ ∧ ∃ y : ℕ → R2, ∃ U ∈ Gset β γ k m,
          Tendsto (fun n => distH2 (translate (y n) (u (φ n))) U) atTop (𝓝 0)) ∧
    ((∀ u₀ : H2 2, ∃! u : ℝ → H2 2, IsSolution β γ k u ∧ u 0 = u₀) ∧
      ∀ u : ℝ → H2 2, IsSolution β γ k u → ∀ t,
        M (u t) = M (u 0) ∧ energy β γ k (u t) = energy β γ k (u 0)) ∧
    ∀ ε > 0, ∃ δ > 0, ∀ u : ℝ → H2 2, IsSolution β γ k u → distX (u 0) (Gset β γ k m) < δ →
      BddAbove (Set.range fun t => distX (u t) (Gset β γ k m)) ∧
      ⨆ t, distX (u t) (Gset β γ k m) < ε
```
**`ReyesMath.OrbitalStability.Gset`** — math `lean/MathProofs/OrbitalStability.lean`, line 67 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
def Gset (β γ k m : ℝ) : Set (H2 2) := {U | M U = m ∧ energy β γ k U = Imin β γ k m}
```
**`ReyesMath.OrbitalStability.distX`** — math `lean/MathProofs/OrbitalStability.lean`, line 70 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
noncomputable def distX (v : H2 2) (E : Set (H2 2)) : ℝ := ⨅ g : E, distH2 v g
```
**`ReyesMath.Sobolev.IsSolution`** — math `lean/MathProofs/CubicQuinticFlow.lean`, line 754 at `9a19e89c11a066ef94dc5824443ebb735413174b`:

```lean
def IsSolution (β γ k : ℝ) (u : ℝ → H2 2) : Prop :=
  (∀ t, Tendsto (fun s => H2.distH2 (u s) (u t)) (𝓝 t) (𝓝 0)) ∧
  ∀ (φ : SchwartzMap R2 ℂ) (t : ℝ),
    HasDerivAt (fun s => ∫ x, (starRingEnd ℂ) (φ x) * (u s).val x)
      (-Complex.I * ((∫ x, (starRingEnd ℂ) (AS k (AS k φ) x) * (u t).val x) +
        ∫ x, (starRingEnd ℂ) (φ x) * fnl β γ ((u t).val x))) t
```

The proof of `d4_frozen_main` is the single term

```lean
  OrbitalStability.main coeff_pos coeff_pos mass_pos d4_mass_le_mB
```

So the statement is `OrbitalStability.main` with β = γ = `coeff`, k = 1 and m = `mass`. Its four hypotheses are discharged by `coeff_pos`, `coeff_pos`, `mass_pos` and `d4_mass_le_mB` (the last is `d4_mass_lt_mB.le`). This is the equivalence demonstration that protocol item 5 requires before calling a result "previously known".

## Hypothesis-by-hypothesis comparison

| `OrbitalStability.main` | D4 instance | Manuscript `thm:main` (aiXiv:2612.13233) |
|---|---|---|
| `hβ : 0 < β` | `coeff_pos`: 4608178181141995/2⁵⁰ ≈ 4.0928844146232946 > 0 | β > 0 (standing assumption) |
| `hγ : 0 < γ` | same constant | γ > 0 |
| `hm : 0 < m` | `mass_pos`: 1432536998431173/2⁴⁹ ≈ 2.54469689485712 > 0 | 0 < m |
| `hmB : m ≤ mB β γ k` | `d4_mass_le_mB`, from the strict `d4_mass_lt_mB` (m_B ≈ 2.55034563635) | m ≤ m_B = 3β/[γ√(k⁴ + 3β²/(32γ))] |
| k (free) | k = 1 | k (free) |

The constants agree with `D4_CANONICAL_EVIDENCE_MAP.md` (β = γ = 4.0928844146232946, target mass 2.54469689485712) and with the m_B of `D4_STRICT_BINDING_DECISION.md`.

## Conclusion-by-conclusion comparison

| Lean conjunct (`main`, hence `d4_frozen_main`) | Manuscript clause | Comparison |
|---|---|---|
| `-(3β²/(16γ)) m ≤ I(m) ∧ I(m) < 0` | (i) −∞ < I(m) < 0 | Lean states the explicit lower bound; the manuscript gives it in Lemma `lem:coercivity` (C₀ = 3β²/(16γ)) |
| `∀ a, 0 < a → a < m → I(m) < I(a) + I(m − a)` | (i) strict binding | identical; at the D4 mass this is also `d4_strict_binding` and the main claim of `D4_STRICT_BINDING_DECISION.md` |
| `(Gset β γ k m).Nonempty` and compactness of minimizing sequences modulo translations in H² | (ii) | identical |
| `∀ u₀, ∃! u, IsSolution β γ k u ∧ u 0 = u₀`, conservation of M and H | (iii) unique global solution in C(ℝ; X), conserving M and H | identical (`IsSolution`: H²-continuity plus the weak form against Schwartz test functions) |
| `∀ ε > 0, ∃ δ > 0, … distX (u 0) G < δ → BddAbove … ∧ ⨆ t, distX (u t) G < ε` | (iv) orbital stability of the full set G_m, permitting M(u₀) ≠ m | identical (Lean also records boundedness, so the supremum is meaningful) |

**No mathematical consequence is lost.** Every conjunct of `d4_frozen_main` is a clause of `thm:main` at a mass inside its range.

## What the D4 records contain beyond the F01 chain (not promoted here)

- **Quantitative split deficit.** `docs/d4_frozen_review/PROOF.md` eq. (1) states I(μ) + I(m−μ) − I(m) > min(μ, m−μ)/400000. The Lean module header says this is **not formalized**; the missing step is an explicit negative trial-energy bound. It remains an open obligation. It is a paper claim, and no manuscript states it as a Lean theorem.
- **Periodic torus root and numerical rails.** The evidence map's items #21–#25 (split/Padé equivalence, refined envelope, exhaustive leading gain, continuum branch, all-time stability of the computed root) keep their recorded statuses. The whole-space theorem above does not identify any whole-space minimizer with the periodic numerical root. Those items are outside this decision.
- **Symmetry.** "D4" names the source parameters. The admissible class is the full complex H²(ℝ²) class, and no square symmetry is imposed.

## Duplication check

- aiXiv:2612.13233 (orbital stability) contains the full statement.
- The math manuscripts *Negative constrained energy*, *Strict subadditivity* and *Whole-space minimizers* contain clauses (i)–(ii).
- PR 68 and math PR 140 already record the decision not to publish separately. This document adds the verbatim comparison and nothing else.

## Provenance

- The frozen D4 problem, its strict-binding proof and the F01 papers are by Richard J. Reyes, with formalization history in the math repository.
- This audit was prepared on 1 January 2027 with Anthropic Claude, used through Claude Code. Lean statements were copied by script; the comparison tables were checked against the manuscript source.
- No new mathematics, no computation and no change to any existing file.
