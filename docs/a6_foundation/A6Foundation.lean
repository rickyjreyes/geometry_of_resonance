import Mathlib

/-! Scalar and order-theoretic steps of the A6 foundation argument.

Every hypothesis below is either a parameter range or a property of a real function that the
manuscript proves separately. The Fourier extension estimate, the Sobolev compactness lemma, the
exclusion of threshold states and the flows are NOT formalized here. -/

namespace A6Foundation
open Finset

/-! ### Bulk energy and the binding inequality -/

/-- Energy per unit norm of a uniform carrier at density `r`, minimized over its wavenumber. -/
noncomputable def bulk (A b r : ℝ) : ℝ := -((1 + r) / (1 + r + A)) + b * r / 2

theorem bulk_sub_dilute {A b r : ℝ} (hA : 0 < A) (hr : 0 ≤ r) :
    bulk A b r - bulk A b 0 = r * (b / 2 - A / ((1 + A) * (1 + A + r))) := by
  unfold bulk
  have h1 : (1 + r + A) ≠ 0 := by positivity
  have h2 : (1 + A) ≠ 0 := by positivity
  have h3 : (1 + A + r) ≠ 0 := by positivity
  have h4 : (1 + 0 + A) ≠ 0 := by positivity
  field_simp
  ring

/-- Some density beats dilution exactly when `b < 2A/(1+A)^2`. -/
theorem binding_iff {A b : ℝ} (hA : 0 < A) :
    (∃ r, 0 < r ∧ bulk A b r < bulk A b 0) ↔ b < 2 * A / (1 + A) ^ 2 := by
  have hq : (0:ℝ) < 1 + A := by linarith
  constructor
  · rintro ⟨r, hr, h⟩
    have h1 := bulk_sub_dilute (b := b) hA hr.le
    have h2 : r * (b / 2 - A / ((1 + A) * (1 + A + r))) < 0 := by linarith
    have h3 : b / 2 < A / ((1 + A) * (1 + A + r)) := by
      by_contra hc
      push_neg at hc
      have := mul_nonneg hr.le (sub_nonneg.mpr hc)
      linarith
    have h4 : A / ((1 + A) * (1 + A + r)) ≤ A / (1 + A) ^ 2 := by
      apply div_le_div_of_nonneg_left hA.le (by positivity)
      nlinarith
    have h5 : 2 * A / (1 + A) ^ 2 = 2 * (A / (1 + A) ^ 2) := by ring
    rw [h5]; linarith
  · intro hb
    by_cases hb0 : b ≤ 0
    · refine ⟨1, one_pos, ?_⟩
      have h1 := bulk_sub_dilute (b := b) hA (zero_le_one)
      have h2 : 0 < A / ((1 + A) * (1 + A + 1)) := by positivity
      nlinarith
    · push_neg at hb0
      set g := 2 * A / ((1 + A) * b) - (1 + A) with hg
      have hgpos : 0 < g := by
        have : (1 + A) < 2 * A / ((1 + A) * b) := by
          rw [lt_div_iff₀ (by positivity)]
          rw [lt_div_iff₀ (by positivity)] at hb
          nlinarith
        linarith
      refine ⟨g / 2, by linarith, ?_⟩
      have h1 := bulk_sub_dilute (b := b) hA (by linarith : 0 ≤ g / 2)
      have h3 : b / 2 < A / ((1 + A) * (1 + A + g / 2)) := by
        rw [lt_div_iff₀ (by positivity)]
        have hk : (1 + A + g) * ((1 + A) * b) = 2 * A := by
          rw [hg]; field_simp; ring
        have : 0 < (1 + A) * b * (g / 2) := by positivity
        nlinarith
      nlinarith

/-- The exact minimum: `e_s = -1 + s - b(1+A)/2` with `s^2 = 2Ab`. -/
theorem bulk_ge {A b r s : ℝ} (hA : 0 < A) (hr : 0 ≤ r) (hs : s ^ 2 = 2 * A * b) :
    -1 + s - b * (1 + A) / 2 ≤ bulk A b r := by
  unfold bulk
  have h1 : 0 < 1 + r + A := by positivity
  have h2 : -((1 + r) / (1 + r + A)) = -1 + A / (1 + r + A) := by field_simp; ring
  rw [h2]
  have h3 : A / (1 + r + A) + b * (1 + r + A) / 2 - s
      = (2 * A - 2 * s * (1 + r + A) + b * (1 + r + A) ^ 2) / (2 * (1 + r + A)) := by
    field_simp; ring
  have h4 : 0 ≤ A * (2 * A - 2 * s * (1 + r + A) + b * (1 + r + A) ^ 2) := by
    nlinarith [sq_nonneg (2 * A - s * (1 + r + A))]
  have h5 : 0 ≤ 2 * A - 2 * s * (1 + r + A) + b * (1 + r + A) ^ 2 :=
    nonneg_of_mul_nonneg_right h4 hA
  have h6 := div_nonneg h5 (by positivity : (0:ℝ) ≤ 2 * (1 + r + A))
  rw [← h3] at h6
  linarith

/-! ### Amplitude-improved residual bound -/

/-- Pointwise inequality behind the improved lower threshold. `z` and `u` are real; apply it to the
two real components after choosing the phase of `u` (only `Re (conj u z)` enters). The free
coefficient `a` interpolates between the residual weights `1` and `1+A`. -/
theorem residual_interpolated {A q a r u z : ℝ} (hr : 0 ≤ r) (hu : r = u ^ 2)
    (hd : 0 < A + 1 - a - (a - 1) * r) :
    a * z ^ 2 - A * q ^ 2 * (A + 1 - a) / (A + 1 - a - (a - 1) * r) * r ^ 2 ≤
      (1 + A / (1 + r)) * z ^ 2 + 2 * q * A * r / (1 + r) * (u * z) - A * q ^ 2 * r ^ 2 / (1 + r) := by
  set d := A + 1 - a - (a - 1) * r with hdd
  have h1 : 0 < 1 + r := by linarith
  have key : (1 + A / (1 + r)) * z ^ 2 + 2 * q * A * r / (1 + r) * (u * z)
      - A * q ^ 2 * r ^ 2 / (1 + r)
      - (a * z ^ 2 - A * q ^ 2 * (A + 1 - a) / d * r ^ 2) = (d * z + q * A * r * u) ^ 2 / ((1 + r) * d) := by
    have hd' : d ≠ 0 := ne_of_gt hd
    field_simp
    rw [hdd, hu]
    ring
  have := div_nonneg (sq_nonneg (d * z + q * A * r * u)) (by positivity : (0:ℝ) ≤ (1 + r) * d)
  linarith

/-! ### First crossings and splitting -/

/-- At the first mass where the energy per norm reaches a level, every proper split costs more.
This is the order-theoretic core of the first-crossing argument. -/
theorem first_crossing_strict {J : ℝ → ℝ} {m h : ℝ} (hJm : J m = h)
    (hbelow : ∀ t, 0 < t → t < m → h < J t) {t : ℝ} (ht : 0 < t) (htm : t < m) :
    m * J m < t * J t + (m - t) * J (m - t) := by
  have h1 := hbelow t ht htm
  have h2 := hbelow (m - t) (by linarith) (by linarith)
  have h3 : 0 < m - t := by linarith
  rw [hJm]
  nlinarith

theorem exists_first_crossing {J : ℝ → ℝ} {M h : ℝ} (hM : 0 < M)
    (hc : ContinuousOn J (Set.Icc 0 M)) (h0 : h < J 0) (h1 : J M ≤ h) :
    ∃ m, 0 < m ∧ m ≤ M ∧ J m = h ∧ ∀ t, 0 < t → t < m → h < J t := by
  set S := {x | x ∈ Set.Icc 0 M ∧ J x ≤ h} with hS
  have hSne : S.Nonempty := ⟨M, ⟨⟨hM.le, le_refl _⟩, h1⟩⟩
  have hScl : IsClosed S := by
    have : S = Set.Icc 0 M ∩ J ⁻¹' Set.Iic h := by ext x; simp [hS]
    rw [this]
    exact hc.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Iic
  have hSb : BddBelow S := ⟨0, fun x hx => hx.1.1⟩
  have hmem := hScl.csInf_mem hSne hSb
  set m := sInf S with hm
  have hbel : ∀ t, 0 ≤ t → t < m → h < J t := by
    intro t ht htm
    by_contra hcon
    push_neg at hcon
    have : t ∈ S := ⟨⟨ht, by linarith [hmem.1.2]⟩, hcon⟩
    linarith [csInf_le hSb this]
  have hmpos : 0 < m := by
    rcases lt_or_eq_of_le hmem.1.1 with h' | h'
    · exact h'
    · exfalso; have := hmem.2; rw [← h'] at this; linarith
  refine ⟨m, hmpos, hmem.1.2, le_antisymm hmem.2 ?_, fun t ht htm => hbel t ht.le htm⟩
  have hsub : Set.Ico 0 m ⊆ Set.Icc 0 M := fun x hx => ⟨hx.1, by linarith [hx.2, hmem.1.2]⟩
  have hcw : ContinuousWithinAt J (Set.Ico 0 m) m := (hc m hmem.1).mono hsub
  have hcl : m ∈ closure (Set.Ico 0 m) := by
    rw [closure_Ico hmpos.ne]; exact ⟨hmpos.le, le_refl _⟩
  have : (nhdsWithin m (Set.Ico 0 m)).NeBot := mem_closure_iff_nhdsWithin_neBot.mp hcl
  exact ge_of_tendsto hcw (Filter.eventually_of_mem self_mem_nhdsWithin
    fun t ht => (hbel t ht.1 ht.2).le)

/-- Excess over dilution `E = I + q m`: zero up to `ms`, strictly decreasing afterwards. Then no
split of a mass in `(ms, 2 ms]` ties the unsplit value. -/
theorem no_split_below_twice {E : ℝ → ℝ} {ms m t : ℝ} (hz : ∀ s, 0 < s → s ≤ ms → E s = 0)
    (hdec : StrictAntiOn E (Set.Ici ms)) (hms : 0 < ms) (h1 : ms < m) (h2 : m ≤ 2 * ms)
    (ht : 0 < t) (htm : t < m) : E m < E t + E (m - t) := by
  have hms0 : E ms = 0 := hz ms hms le_rfl
  have aux : ∀ s, 0 < s → s < m → m - s ≤ ms → E m < E s + E (m - s) := by
    intro s hs hsm hle
    rw [hz (m - s) (by linarith) hle, add_zero]
    rcases le_or_gt s ms with h | h
    · rw [hz s hs h, ← hms0]
      exact hdec (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr h1.le) h1
    · exact hdec (Set.mem_Ici.mpr h.le) (Set.mem_Ici.mpr h1.le) hsm
  rcases le_or_gt (m - t) ms with h | h
  · exact aux t ht htm h
  · have h3 : t ≤ ms := by linarith
    have := aux (m - t) (by linarith) (by linarith) (by linarith)
    have e : m - (m - t) = t := by ring
    rw [e] at this; linarith

/-- The number of attained pieces of mass above `ms` is at most `m/ms`. -/
theorem fragment_count {k : ℕ} {ms m : ℝ} (f : Fin k → ℝ) (hms : 0 < ms) (hf : ∀ i, ms < f i)
    (hsum : ∑ i, f i = m) : (k : ℝ) ≤ m / ms := by
  rw [le_div_iff₀ hms, ← hsum]
  calc (k : ℝ) * ms = ∑ _i : Fin k, ms := by simp
    _ ≤ ∑ i, f i := Finset.sum_le_sum fun i _ => (hf i).le

/-! ### The shell-weight estimate used to exclude threshold states -/

/-- With `x l` in place of the spherical Bessel value, `B l ^ 2` the angular weights, and
neighbouring weights within a factor controlled by `d`, the radial derivative of the weight is
bounded by `d` times the weight. -/
theorem shell_weight (N : ℕ) (x B : ℕ → ℝ) {d : ℝ} (hd : 0 ≤ d)
    (h : ∀ l, |B (l + 1) ^ 2 - B l ^ 2| ≤ d * (B (l + 1) * B l)) :
    |2 * ∑ l ∈ range N, ((l:ℝ) + 1) * (B (l + 1) ^ 2 - B l ^ 2) * (x (l + 1) * x l)| ≤
      d * ∑ l ∈ range (N + 1), (2 * (l:ℝ) + 1) * (B l * x l) ^ 2 := by
  have term : ∀ l ∈ range N,
      |((l:ℝ) + 1) * (B (l + 1) ^ 2 - B l ^ 2) * (x (l + 1) * x l)| ≤
        d / 2 * (((l:ℝ) + 1) * ((B (l + 1) * x (l + 1)) ^ 2 + (B l * x l) ^ 2)) := by
    intro l _
    have hl : (0:ℝ) ≤ (l:ℝ) + 1 := by positivity
    rw [abs_mul, abs_mul, abs_of_nonneg hl, abs_mul]
    have h1 : |B (l + 1) ^ 2 - B l ^ 2| * (|x (l + 1)| * |x l|) ≤
        d * (B (l + 1) * B l) * (|x (l + 1)| * |x l|) :=
      mul_le_mul_of_nonneg_right (h l) (by positivity)
    have h2 : (B (l + 1) * |x (l + 1)|) * (B l * |x l|) ≤
        ((B (l + 1) * x (l + 1)) ^ 2 + (B l * x l) ^ 2) / 2 := by
      have := sq_nonneg (B (l + 1) * |x (l + 1)| - B l * |x l|)
      have e1 : (B (l + 1) * |x (l + 1)|) ^ 2 = (B (l + 1) * x (l + 1)) ^ 2 := by
        rw [mul_pow, mul_pow, sq_abs]
      have e2 : (B l * |x l|) ^ 2 = (B l * x l) ^ 2 := by rw [mul_pow, mul_pow, sq_abs]
      nlinarith
    have h3 := mul_le_mul_of_nonneg_left h2 hd
    have h4 : |B (l + 1) ^ 2 - B l ^ 2| * (|x (l + 1)| * |x l|) ≤
        d * (((B (l + 1) * x (l + 1)) ^ 2 + (B l * x l) ^ 2) / 2) := by
      refine h1.trans (le_trans (le_of_eq ?_) h3); ring
    have h5 := mul_le_mul_of_nonneg_left h4 hl
    calc _ = ((l:ℝ) + 1) * (|B (l + 1) ^ 2 - B l ^ 2| * (|x (l + 1)| * |x l|)) := by ring
      _ ≤ _ := h5
      _ = _ := by ring
  have sumeq : ∀ n : ℕ, ∑ l ∈ range n, ((l:ℝ) + 1) * ((B (l + 1) * x (l + 1)) ^ 2 + (B l * x l) ^ 2)
      ≤ ∑ l ∈ range (n + 1), (2 * (l:ℝ) + 1) * (B l * x l) ^ 2 - (n + 1) * (B n * x n) ^ 2 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, sum_range_succ (n := n + 1)]
      push_cast
      nlinarith [ih]
  have hs := sumeq N
  have hnn : 0 ≤ ((N:ℝ) + 1) * (B N * x N) ^ 2 := by positivity
  rw [abs_mul, abs_of_pos (two_pos : (0:ℝ) < 2)]
  calc 2 * |∑ l ∈ range N, ((l:ℝ) + 1) * (B (l + 1) ^ 2 - B l ^ 2) * (x (l + 1) * x l)|
      ≤ 2 * ∑ l ∈ range N, d / 2 * (((l:ℝ) + 1) * ((B (l + 1) * x (l + 1)) ^ 2 + (B l * x l) ^ 2)) := by
        apply mul_le_mul_of_nonneg_left _ (by norm_num)
        exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum term)
    _ = d * ∑ l ∈ range N, ((l:ℝ) + 1) * ((B (l + 1) * x (l + 1)) ^ 2 + (B l * x l) ^ 2) := by
        rw [← mul_sum]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) hd

/-! ### Neutral states -/

/-- Multiplier window. `L` stands for the length of the Laplacian and `u` for that of the field;
the left side bounds the Nehari density from below. -/
theorem nehari_pointwise {A r u L : ℝ} (hA : 0 < A) (hr : 0 ≤ r) :
    -((1 + r) ^ 2 / ((1 + r) ^ 2 + A)) * u ^ 2 ≤ (1 + A / (1 + r) ^ 2) * L ^ 2 - 2 * u * L := by
  have h1 : (0:ℝ) < (1 + r) ^ 2 := by positivity
  have key : (1 + A / (1 + r) ^ 2) * L ^ 2 - 2 * u * L + (1 + r) ^ 2 / ((1 + r) ^ 2 + A) * u ^ 2
      = (((1 + r) ^ 2 + A) * L - (1 + r) ^ 2 * u) ^ 2 / ((1 + r) ^ 2 * ((1 + r) ^ 2 + A)) := by
    field_simp; ring
  have := div_nonneg (sq_nonneg (((1 + r) ^ 2 + A) * L - (1 + r) ^ 2 * u))
    (by positivity : (0:ℝ) ≤ (1 + r) ^ 2 * ((1 + r) ^ 2 + A))
  linarith

/-! ### Dynamical obstructions at symbol level -/

/-- Vacuum stiffness at squared wavenumber `s`. -/
def stiffness (A h s : ℝ) : ℝ := h - 2 * s + (1 + A) * s ^ 2

/-- A strictly positive vacuum stiffness has no factor `α + β s` with `α ≥ 0`, `β > 0`, so a
polynomial inertia cannot turn it into a Klein-Gordon dispersion law. -/
theorem no_local_inertia {A h α β : ℝ} (hA : 0 < A) (hh : 0 < h) (hα : 0 ≤ α) (hβ : 0 < β)
    (Z : ℝ → ℝ) : ¬ ∀ s, stiffness A h s = Z s * (α + β * s) := by
  intro H
  have h1 := H (-(α / β))
  have h2 : α + β * -(α / β) = 0 := by field_simp; ring
  rw [h2, mul_zero] at h1
  unfold stiffness at h1
  have h3 : 0 ≤ α / β := div_nonneg hα hβ.le
  nlinarith [sq_nonneg (α / β), mul_nonneg hA.le (sq_nonneg (α / β))]

/-- A positive vacuum gap makes the nonlocal inertia positive. This concerns the kinetic term only.
The full energy is nonnegative for every field under the stronger condition `h ≥ -e_s`. -/
theorem nonlocal_inertia_pos {A h v μ s : ℝ} (hA : 0 < A) (hgap : 1 / (1 + A) < h) (hv : 0 < v)
    (hμ : 0 < μ) (hs : 0 ≤ s) : 0 < stiffness A h s / (v * (s + μ)) := by
  apply div_pos _ (by positivity)
  have h1 : 0 < 1 + A := by linarith
  have h2 : 1 < h * (1 + A) := by rwa [div_lt_iff₀ h1] at hgap
  have : 0 < (1 + A) * stiffness A h s := by
    unfold stiffness; nlinarith [sq_nonneg ((1 + A) * s - 1)]
  exact (mul_pos_iff_of_pos_left h1).mp this

/-- Eliminating a positive auxiliary field only softens: the reduced stiffness is at most the
diagonal one. If the diagonal entry is at most `c0 + c1 s`, exact A6 stiffness fails at large `s`. -/
theorem two_derivative_obstruction {A h c0 c1 : ℝ} (hA : 0 < A) (hc1 : 0 ≤ c1)
    (R K : ℝ → ℝ) (hred : ∀ s, 0 ≤ s → R s ≤ K s) (hK : ∀ s, 0 ≤ s → K s ≤ c0 + c1 * s) :
    ¬ ∀ s, 0 ≤ s → R s = stiffness A h s := by
  intro H
  set s := 2 + c1 + |c0| + |h| + 1 with hs
  have hs0 : 0 ≤ s := by positivity
  have h1 := (H s hs0).symm.le.trans ((hred s hs0).trans (hK s hs0))
  unfold stiffness at h1
  have h2 := neg_abs_le h
  have h3 := le_abs_self c0
  have h4 : 1 ≤ s := by rw [hs]; have := abs_nonneg c0; have := abs_nonneg h; linarith
  have h5 : (2 + c1) * s + (|c0| + |h| + 1) * s = s ^ 2 := by rw [hs]; ring
  have h6 : |c0| + |h| + 1 ≤ (|c0| + |h| + 1) * s := by
    have : 0 ≤ |c0| + |h| + 1 := by positivity
    nlinarith
  nlinarith [mul_nonneg hA.le (sq_nonneg s)]

/-- A static response that is nonincreasing in `s` (every positive Lorentz-invariant spectral
representation gives one) cannot equal the reciprocal A6 stiffness. -/
theorem no_monotone_response {A h : ℝ} (hA : 0 < A) (hgap : 1 / (1 + A) < h) (ρ : ℝ → ℝ)
    (hmono : ∀ s t, 0 ≤ s → s ≤ t → ρ t ≤ ρ s) : ¬ ∀ s, 0 ≤ s → ρ s = 1 / stiffness A h s := by
  intro H
  have h1 : 0 < 1 + A := by linarith
  have hq : 0 < 1 / (1 + A) := by positivity
  have hm := hmono 0 (1 / (1 + A)) le_rfl hq.le
  rw [H 0 le_rfl, H _ hq.le] at hm
  have e0 : stiffness A h 0 = h := by unfold stiffness; ring
  have e1 : stiffness A h (1 / (1 + A)) = h - 1 / (1 + A) := by unfold stiffness; field_simp; ring
  rw [e0, e1] at hm
  have h2 : 1 / h < 1 / (h - 1 / (1 + A)) :=
    one_div_lt_one_div_of_lt (by linarith) (by linarith)
  linarith

/-! ### The reciprocal response -/

/-- An affine compliance above a floor of one, with the stated value and slope at zero, is P09's law. -/
theorem affine_compliance {A : ℝ} (hA : 0 < A) (c : ℝ → ℝ) (α β : ℝ)
    (haff : ∀ r, 0 ≤ r → (c r - 1)⁻¹ = α + β * r) (h0 : c 0 = 1 + A) (h1 : c 1 = 1 + A / 2) :
    ∀ r, 0 ≤ r → c r = 1 + A / (1 + r) := by
  intro r hr
  have e0 := haff 0 le_rfl
  have e1 := haff 1 zero_le_one
  rw [h0] at e0
  rw [h1] at e1
  have hα : α = A⁻¹ := by
    have : (1 + A - 1)⁻¹ = A⁻¹ := by congr 1; ring
    rw [this] at e0; linarith
  have hβ : β = A⁻¹ := by
    have : (1 + A / 2 - 1)⁻¹ = 2 * A⁻¹ := by
      rw [(by ring : 1 + A / 2 - 1 = A / 2), inv_div, div_eq_mul_inv]
    rw [this] at e1; linarith
  have e := haff r hr
  rw [hα, hβ] at e
  have h2 : (c r - 1) = (A⁻¹ + A⁻¹ * r)⁻¹ := by rw [← e, inv_inv]
  have h3 : (A⁻¹ + A⁻¹ * r)⁻¹ = A / (1 + r) := by
    have : (1 + r) ≠ 0 := by positivity
    field_simp
  linarith

end A6Foundation

#print axioms A6Foundation.binding_iff
#print axioms A6Foundation.bulk_ge
#print axioms A6Foundation.residual_interpolated
#print axioms A6Foundation.first_crossing_strict
#print axioms A6Foundation.exists_first_crossing
#print axioms A6Foundation.no_split_below_twice
#print axioms A6Foundation.fragment_count
#print axioms A6Foundation.shell_weight
#print axioms A6Foundation.nehari_pointwise
#print axioms A6Foundation.no_local_inertia
#print axioms A6Foundation.nonlocal_inertia_pos
#print axioms A6Foundation.two_derivative_obstruction
#print axioms A6Foundation.no_monotone_response
#print axioms A6Foundation.affine_compliance
