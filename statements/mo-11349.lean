import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Int.Interval
import Mathlib.Topology.Instances.Real.Lemmas

/-!
# Are most cubic plane curves over the rationals elliptic?

Source: https://mathoverflow.net/questions/11349/are-most-cubic-plane-curves-over-the-rationals-elliptic (Idoneal)
Credit: @flash631

Question 1 starts by describing primitive integral equations and then samples uniformly from the
entire integer coefficient box. The count uses this box, with each nonzero scalar multiple in it
counted separately. Singular nonzero cubics are included. The zero vector contributes only to the
denominator.

Felipe Voloch answered Question 2, about Zariski density, on the source page.
-/

namespace OMA.S_mo_11349

open Filter
open scoped Topology

/-- Evaluate the ternary cubic with the ten indicated integer coefficients. -/
def cubicValue (c : Fin 10 → ℤ) (x y z : ℚ) : ℚ :=
  (c 0 : ℚ) * x ^ 3 + (c 1 : ℚ) * x ^ 2 * y + (c 2 : ℚ) * x ^ 2 * z +
    (c 3 : ℚ) * x * y ^ 2 + (c 4 : ℚ) * x * y * z + (c 5 : ℚ) * x * z ^ 2 +
    (c 6 : ℚ) * y ^ 3 + (c 7 : ℚ) * y ^ 2 * z + (c 8 : ℚ) * y * z ^ 2 +
    (c 9 : ℚ) * z ^ 3

/-- A projective rational point is represented by a nonzero rational triple on the cubic. -/
def HasRationalPoint (c : Fin 10 → ℤ) : Prop :=
  ∃ x y z : ℚ, (x ≠ 0 ∨ y ≠ 0 ∨ z ≠ 0) ∧ cubicValue c x y z = 0

/-- All ten-tuples of integer coefficients between `-N` and `N`, inclusive. -/
noncomputable def coefficientBox (N : ℕ) : Finset (Fin 10 → ℤ) :=
  Fintype.piFinset (fun _ : Fin 10 => Finset.Icc (-(N : ℤ)) (N : ℤ))

/-- The number of nonzero forms in the box that have a rational projective point. -/
noncomputable def solubleCount (N : ℕ) : ℕ := by
  classical
  exact ((coefficientBox N).filter fun c => c ≠ 0 ∧ HasRationalPoint c).card

/-- The coefficient-box proportion of cubics having a rational point tends to a limit in `(0, 1)`. -/
theorem main :
    ∃ l : ℝ, 0 < l ∧ l < 1 ∧
      Tendsto (fun N : ℕ => (solubleCount N : ℝ) / (2 * (N : ℝ) + 1) ^ (10 : ℕ))
        atTop (𝓝 l) := by
  sorry

end OMA.S_mo_11349
