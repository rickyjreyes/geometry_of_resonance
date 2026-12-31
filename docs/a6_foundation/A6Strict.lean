import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-! Scalar implications in the A6 strict binding manuscript.
E is the excess over dilution. The analytic extraction, decay and Fourier
interaction estimates are hypotheses of the implication, not Lean theorems. -/

namespace A6Strict

/-- There is no positive remainder in an exact split with one attained piece.
The edge exclusion supplies a strict gain for some smaller increment. -/
theorem noRemainder (E : ℝ → ℝ) (Att : ℝ → Prop)
    (sub : ∀ a b, 0 ≤ a → 0 ≤ b → E (a+b) ≤ E a + E b)
    (dil : ∀ a, 0 ≤ a → E a ≤ 0)
    (extract : ∀ a, 0 < a → E a < 0 →
      ∃ u, 0 < u ∧ u ≤ a ∧ Att u ∧ E a = E u + E (a-u))
    (gain : ∀ a, 0 < a → Att a → ∀ r, 0 < r →
      ∃ d, 0 < d ∧ d ≤ r ∧ E (a+d) < E a)
    (pair : ∀ a b, 0 < a → 0 < b → Att a → Att b → E (a+b) < E a + E b)
    {m t : ℝ} (ht : 0 < t) (htm : t ≤ m) (ha : Att t)
    (eq : E m = E t + E (m-t)) : t = m := by
  by_contra h
  have hr : 0 < m-t := by linarith [lt_of_le_of_ne htm h]
  by_cases hb : E (m-t) < 0
  · obtain ⟨v, hv, hvb, hav, ev⟩ := extract (m-t) hr hb
    have hh := sub (t+v) (m-t-v) (by linarith) (by linarith)
    rw [show t+v+(m-t-v) = m by ring] at hh
    linarith [pair t v ht hv ha hav]
  · obtain ⟨d, hd, hdr, gd⟩ := gain t ht ha (m-t) hr
    have hh := sub (t+d) (m-t-d) (by linarith) (by linarith)
    rw [show t+d+(m-t-d) = m by ring] at hh
    linarith [dil (m-t-d) (by linarith)]

/-- Once all strict masses attain, the same hypotheses give strict splitting. -/
theorem strictSplit (E : ℝ → ℝ) (Att : ℝ → Prop)
    (sub : ∀ a b, 0 ≤ a → 0 ≤ b → E (a+b) ≤ E a + E b)
    (dil : ∀ a, 0 ≤ a → E a ≤ 0)
    (extract : ∀ a, 0 < a → E a < 0 →
      ∃ u, 0 < u ∧ u ≤ a ∧ Att u ∧ E a = E u + E (a-u))
    (gain : ∀ a, 0 < a → Att a → ∀ r, 0 < r →
      ∃ d, 0 < d ∧ d ≤ r ∧ E (a+d) < E a)
    (pair : ∀ a b, 0 < a → 0 < b → Att a → Att b → E (a+b) < E a + E b)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (h : E (a+b) < 0) :
    E (a+b) < E a + E b := by
  have attain : ∀ x, 0 < x → E x < 0 → Att x := by
    intro x hx hn
    obtain ⟨u, hu, hux, hau, he⟩ := extract x hx hn
    rwa [← noRemainder E Att sub dil extract gain pair hu hux hau he]
  by_contra hn
  have eq : E (a+b) = E a + E b := by linarith [sub a b ha.le hb.le]
  have either : E a < 0 ∨ E b < 0 := by
    by_cases neg : E a < 0
    · exact Or.inl neg
    · exact Or.inr (by linarith)
  rcases either with na|nb
  · have e : E (a+b) = E a + E (a+b-a) := by simpa using eq
    linarith [noRemainder E Att sub dil extract gain pair ha (by linarith)
      (attain a ha na) e]
  · have e : E (a+b) = E b + E (a+b-b) := by rw [eq, add_sub_cancel_right, add_comm]
    linarith [noRemainder E Att sub dil extract gain pair hb (by linarith)
      (attain b hb nb) e]

/-- Energy completion at a finite Fourier ceiling, one real component. -/
theorem cutoffIdentity (A b s t r x y : ℝ) (hr : 0 ≤ r) :
    (1 + A/(1+r))*y^2 + 2*y*x + (b/2)*r*x^2 +
      (2*s-s^2-2*A*s*t+A*t^2)*x^2 =
    (y+s*x)^2 + A*(y+t*(1+r)*x)^2/(1+r)
      + 2*(1-s-A*t)*(s*x^2+y*x) + (b/2-A*t^2)*r*x^2 := by
  have hn : 1+r ≠ 0 := by positivity
  field_simp
  ring

/-- The negative packet at density 4 works at both k=50 and k=20. -/
theorem negativePacket {k : ℝ} (hk : k ≤ 50) :
    29/80 - 2*(3/5) + k*(1/50)^2*(3/5) +
      (9/5)*(49/50)^2*(3/5)^2 + 1/5 < 0 := by
  linarith

/-- Scalar step ruling out hidden low-mass charge advantage. -/
theorem chargeFloor {H T w x : ℝ} (hT : 0 < T) (h : w^2*T ≤ H) :
    w*x ≤ H + x^2/(4*T) := by
  have h1 : w*x - H ≤ x^2/(4*T) := by
    apply (le_div_iff₀ (by positivity : 0 < 4*T)).mpr
    nlinarith [mul_le_mul_of_nonneg_right h hT.le, sq_nonneg (2*w*T-x)]
  linarith

/-- Leading cancellation in the integrated fourth-order interaction. -/
theorem interactionBound {C R D : ℝ} (h : 0 ≤ -2*C+R) (hr : R ≤ D) :
    2*C ≤ D := by linarith

#print axioms noRemainder
#print axioms strictSplit
#print axioms cutoffIdentity
#print axioms negativePacket
#print axioms chargeFloor
#print axioms interactionBound
end A6Strict
