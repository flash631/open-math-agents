import OMAReductions.R_arxiv_2403_17783_R1
import Mathlib

-- Step: arxiv-2403.17783.R1.H1
-- Credit: @flash631

theorem OMA.solution : OMA.R_arxiv_2403_17783_R1.H1 := by
  rintro ⟨C, hC⟩
  refine ⟨Real.sqrt (C : ℝ), ?_⟩
  intro n hn G hG S x hS
  have hnat : S.card ^ 2 ≤ C * Nat.card (MulAction.stabilizer G x) ^ 2 * n :=
    hC n hn G hG S x hS
  have hreal : (S.card : ℝ) ^ 2 ≤
      (C : ℝ) * (Nat.card (MulAction.stabilizer G x) : ℝ) ^ 2 * (n : ℝ) := by
    simpa only [Nat.cast_mul, Nat.cast_pow] using (Nat.cast_le (α := ℝ)).mpr hnat
  let rhs : ℝ := Real.sqrt (C : ℝ) * (Nat.card (MulAction.stabilizer G x) : ℝ) * Real.sqrt (n : ℝ)
  have hsq : (S.card : ℝ) ^ 2 ≤ rhs ^ 2 := by
    change (S.card : ℝ) ^ 2 ≤
      (Real.sqrt (C : ℝ) * (Nat.card (MulAction.stabilizer G x) : ℝ) * Real.sqrt (n : ℝ)) ^ 2
    rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg C), Real.sq_sqrt (Nat.cast_nonneg n)]
    exact hreal
  have hrhs : 0 ≤ rhs :=
    Left.mul_nonneg (Left.mul_nonneg (Real.sqrt_nonneg _) (Nat.cast_nonneg _)) (Real.sqrt_nonneg _)
  change (S.card : ℝ) ≤ rhs
  by_contra hlt
  have hlt' : rhs < (S.card : ℝ) := lt_of_not_ge hlt
  have hpos : 0 < (S.card : ℝ) := lt_of_le_of_lt hrhs hlt'
  have h1 : rhs * rhs ≤ rhs * (S.card : ℝ) := mul_le_mul_of_nonneg_left hlt'.le hrhs
  have h2 : rhs * (S.card : ℝ) < (S.card : ℝ) * (S.card : ℝ) :=
    mul_lt_mul_of_pos_right hlt' hpos
  have h3 : rhs ^ 2 < (S.card : ℝ) ^ 2 := by
    rw [sq, sq]
    exact lt_of_le_of_lt h1 h2
  exact not_lt_of_ge hsq h3
