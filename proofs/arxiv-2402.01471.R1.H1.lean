import OMAReductions.R_arxiv_2402_01471_R1
import Mathlib

-- Step: arxiv-2402.01471.R1.H1
-- Credit: @flash631

open OMA.S_arxiv_2402_01471
open OMA.R_arxiv_2402_01471_R1

theorem OMA.solution : OMA.R_arxiv_2402_01471_R1.H1 := by
  intro A l hcard hcard_le h0 hl hle _ hsmall
  have hl8 : 8 ≤ l := by omega
  let B : Finset ℕ := Finset.range (l + 1) \ A
  have hA_sub : A ⊆ Finset.range (l + 1) := by
    intro a ha
    exact Finset.mem_range.mpr (Nat.lt_succ_of_le (hle a ha))
  have hB_card : B.card = l + 1 - A.card := by
    rw [Finset.card_sdiff_of_subset hA_sub, Finset.card_range]
  have hB_le : 2 * B.card ≤ l - 3 := by omega
  let I : Finset ℕ := (Finset.range (2 * l)).erase 0
  have h0_mem : 0 ∈ Finset.range (2 * l) := Finset.mem_range.mpr (by omega)
  have hI_card : I.card = 2 * l - 1 := by
    rw [Finset.card_erase_of_mem h0_mem, Finset.card_range]
  let M : Finset ℕ := I \ restrictedSumset A
  have hl_sum : l ∈ restrictedSumset A := by
    have h := add_mem_restrictedSumset h0 hl (by omega)
    simpa only [Nat.zero_add] using h
  have hl_not_M : l ∉ M := by
    intro hm
    exact (Finset.mem_sdiff.mp hm).2 hl_sum
  let M₁ : Finset ℕ := M.filter (fun s => s < l)
  let M₂ : Finset ℕ := M.filter (fun s => l < s)
  have hM_sub : M ⊆ M₁ ∪ M₂ := by
    intro s hs
    have hsl : s ≠ l := fun h => hl_not_M (h ▸ hs)
    rw [Finset.mem_union, Finset.mem_filter, Finset.mem_filter]
    by_cases hlt : s < l
    · left; exact ⟨hs, hlt⟩
    · right; exact ⟨hs, by omega⟩
  have hM1_sub_B : M₁ ⊆ B := by
    intro s hs
    rw [Finset.mem_filter] at hs
    rcases hs with ⟨hsM, hslt⟩
    rw [Finset.mem_sdiff] at hsM
    rcases hsM with ⟨hsI, hs_not_sum⟩
    have hs0 : s ≠ 0 := (Finset.mem_erase.mp hsI).1
    rw [Finset.mem_sdiff, Finset.mem_range]
    refine ⟨by omega, ?_⟩
    intro hsA
    have hsum := add_mem_restrictedSumset h0 hsA hs0.symm
    rw [Nat.zero_add] at hsum
    exact hs_not_sum hsum
  let M₂' : Finset ℕ := M₂.image (fun s => s - l)
  have hM2_inj : Set.InjOn (fun s => s - l) (M₂ : Set ℕ) := by
    intro s₁ hs₁ s₂ hs₂ h
    have hs₁' := (Finset.mem_filter.mp (Finset.mem_coe.mp hs₁)).2
    have hs₂' := (Finset.mem_filter.mp (Finset.mem_coe.mp hs₂)).2
    dsimp only at h
    omega
  have hM2'_card : M₂'.card = M₂.card := Finset.card_image_of_injOn hM2_inj
  have hM2'_sub_B : M₂' ⊆ B := by
    intro b hb
    obtain ⟨s, hs, rfl⟩ := Finset.mem_image.mp hb
    rw [Finset.mem_filter] at hs
    rcases hs with ⟨hsM, hls⟩
    rw [Finset.mem_sdiff] at hsM
    rcases hsM with ⟨hsI, hs_not_sum⟩
    have hs_lt : s < 2 * l := Finset.mem_range.mp (Finset.mem_erase.mp hsI).2
    rw [Finset.mem_sdiff, Finset.mem_range]
    refine ⟨by omega, ?_⟩
    intro hsubA
    have hsum := add_mem_restrictedSumset hsubA hl (by omega)
    rw [Nat.sub_add_cancel hls.le] at hsum
    exact hs_not_sum hsum
  have hdisj : Disjoint M₁ M₂' := by
    rw [Finset.disjoint_left]
    intro b hb1 hb2
    have hbB : b ∈ B := hM1_sub_B hb1
    rw [Finset.mem_filter] at hb1
    rcases hb1 with ⟨hbM, hbl⟩
    rw [Finset.mem_sdiff] at hbM
    rcases hbM with ⟨hbI, hb_not_sum⟩
    have hb0 : 1 ≤ b := by
      have hne0 := (Finset.mem_erase.mp hbI).1
      omega
    obtain ⟨s, hs2, hbs⟩ := Finset.mem_image.mp hb2
    rw [Finset.mem_filter] at hs2
    rcases hs2 with ⟨hsM, hls⟩
    have hs_not_sum : s ∉ restrictedSumset A := (Finset.mem_sdiff.mp hsM).2
    have hs_eq : s = b + l := by omega
    have hbl_not_sum : b + l ∉ restrictedSumset A := by
      rw [← hs_eq]
      exact hs_not_sum
    let I₁ : Finset ℕ := Finset.range ((b - 1) / 2)
    let f₁ : ℕ → ℕ := fun i => if i + 1 ∈ B then i + 1 else b - (i + 1)
    let S₁ : Finset ℕ := I₁.image f₁
    let I₂ : Finset ℕ := Finset.range ((l - b - 1) / 2)
    let f₂ : ℕ → ℕ := fun j => if b + j + 1 ∈ B then b + j + 1 else l - (j + 1)
    let S₂ : Finset ℕ := I₂.image f₂
    have hf₁_mem : ∀ i ∈ I₁, f₁ i ∈ B ∧ f₁ i < b := by
      intro i hi
      have hi_lt : i < (b - 1) / 2 := Finset.mem_range.mp hi
      have hi_bnd : 2 * (i + 1) ≤ b - 1 := by omega
      by_cases hmemB : i + 1 ∈ B
      · simp only [f₁, if_pos hmemB]
        exact ⟨hmemB, by omega⟩
      · simp only [f₁, if_neg hmemB]
        have hi_range : i + 1 ∈ Finset.range (l + 1) := Finset.mem_range.mpr (by omega)
        have hiA : i + 1 ∈ A := by
          by_contra hnotA
          exact hmemB (Finset.mem_sdiff.mpr ⟨hi_range, hnotA⟩)
        have hcomp_range : b - (i + 1) ∈ Finset.range (l + 1) := Finset.mem_range.mpr (by omega)
        have hcomp_notA : b - (i + 1) ∉ A := by
          intro hcA
          have hsum := add_mem_restrictedSumset hiA hcA (by omega)
          have heq : i + 1 + (b - (i + 1)) = b := by omega
          rw [heq] at hsum
          exact hb_not_sum hsum
        exact ⟨Finset.mem_sdiff.mpr ⟨hcomp_range, hcomp_notA⟩, by omega⟩
    have hf₁_inj : Set.InjOn f₁ (I₁ : Set ℕ) := by
      intro i hi j hj h
      have hi_lt : i < (b - 1) / 2 := Finset.mem_range.mp (Finset.mem_coe.mp hi)
      have hj_lt : j < (b - 1) / 2 := Finset.mem_range.mp (Finset.mem_coe.mp hj)
      dsimp only [f₁] at h
      by_cases h1 : i + 1 ∈ B <;> by_cases h2 : j + 1 ∈ B
      · simp only [if_pos h1, if_pos h2] at h; omega
      · simp only [if_pos h1, if_neg h2] at h; omega
      · simp only [if_neg h1, if_pos h2] at h; omega
      · simp only [if_neg h1, if_neg h2] at h; omega
    have hf₂_mem : ∀ j ∈ I₂, f₂ j ∈ B ∧ b < f₂ j := by
      intro j hj
      have hj_lt : j < (l - b - 1) / 2 := Finset.mem_range.mp hj
      have hj_bnd : 2 * (j + 1) ≤ l - b - 1 := by omega
      by_cases hmemB : b + j + 1 ∈ B
      · simp only [f₂, if_pos hmemB]
        exact ⟨hmemB, by omega⟩
      · simp only [f₂, if_neg hmemB]
        have hj_range : b + j + 1 ∈ Finset.range (l + 1) := Finset.mem_range.mpr (by omega)
        have hjA : b + j + 1 ∈ A := by
          by_contra hnotA
          exact hmemB (Finset.mem_sdiff.mpr ⟨hj_range, hnotA⟩)
        have hcomp_range : l - (j + 1) ∈ Finset.range (l + 1) := Finset.mem_range.mpr (by omega)
        have hcomp_notA : l - (j + 1) ∉ A := by
          intro hcA
          have hsum := add_mem_restrictedSumset hjA hcA (by omega)
          have heq : b + j + 1 + (l - (j + 1)) = b + l := by omega
          rw [heq] at hsum
          exact hbl_not_sum hsum
        exact ⟨Finset.mem_sdiff.mpr ⟨hcomp_range, hcomp_notA⟩, by omega⟩
    have hf₂_inj : Set.InjOn f₂ (I₂ : Set ℕ) := by
      intro i hi j hj h
      have hi_lt : i < (l - b - 1) / 2 := Finset.mem_range.mp (Finset.mem_coe.mp hi)
      have hj_lt : j < (l - b - 1) / 2 := Finset.mem_range.mp (Finset.mem_coe.mp hj)
      dsimp only [f₂] at h
      by_cases h1 : b + i + 1 ∈ B <;> by_cases h2 : b + j + 1 ∈ B
      · simp only [if_pos h1, if_pos h2] at h; omega
      · simp only [if_pos h1, if_neg h2] at h; omega
      · simp only [if_neg h1, if_pos h2] at h; omega
      · simp only [if_neg h1, if_neg h2] at h; omega
    have hS₁_card : S₁.card = (b - 1) / 2 := by
      rw [Finset.card_image_of_injOn hf₁_inj, Finset.card_range]
    have hS₂_card : S₂.card = (l - b - 1) / 2 := by
      rw [Finset.card_image_of_injOn hf₂_inj, Finset.card_range]
    have hS₁_lt : ∀ x ∈ S₁, x ∈ B ∧ x < b := by
      intro x hx
      obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hx
      exact hf₁_mem i hi
    have hS₂_gt : ∀ y ∈ S₂, y ∈ B ∧ b < y := by
      intro y hy
      obtain ⟨j, hj, rfl⟩ := Finset.mem_image.mp hy
      exact hf₂_mem j hj
    have hsub_B : S₁ ∪ {b} ∪ S₂ ⊆ B := by
      intro x hx
      rw [Finset.mem_union, Finset.mem_union, Finset.mem_singleton] at hx
      rcases hx with (hx1 | rfl) | hx2
      · exact (hS₁_lt x hx1).1
      · exact hbB
      · exact (hS₂_gt x hx2).1
    have hdisj_1b : Disjoint S₁ {b} := by
      rw [Finset.disjoint_left]
      intro x hx1 hxb
      rw [Finset.mem_singleton] at hxb
      have hxlt := (hS₁_lt x hx1).2
      omega
    have hdisj_1b_2 : Disjoint (S₁ ∪ {b}) S₂ := by
      rw [Finset.disjoint_left]
      intro x hx1b hx2
      have hb_lt := (hS₂_gt x hx2).2
      rw [Finset.mem_union, Finset.mem_singleton] at hx1b
      rcases hx1b with hx1 | rfl
      · have hxlt := (hS₁_lt x hx1).2
        omega
      · omega
    have hcard_all : S₁.card + 1 + S₂.card ≤ B.card := by
      have hle := Finset.card_le_card hsub_B
      rw [Finset.card_union_of_disjoint hdisj_1b_2,
        Finset.card_union_of_disjoint hdisj_1b, Finset.card_singleton] at hle
      exact hle
    omega
  have hM_le_B : M.card ≤ B.card := by
    have h1 := Finset.card_le_card hM_sub
    have h2 := Finset.card_union_le M₁ M₂
    have hsub_B : M₁ ∪ M₂' ⊆ B := by
      intro x hx
      rcases Finset.mem_union.mp hx with h1x | h2x
      · exact hM1_sub_B h1x
      · exact hM2'_sub_B h2x
    have h3 := Finset.card_le_card hsub_B
    rw [Finset.card_union_of_disjoint hdisj, hM2'_card] at h3
    omega
  have hI_sub : I ⊆ M ∪ restrictedSumset A := by
    intro s hs
    rw [Finset.mem_union]
    by_cases hsum : s ∈ restrictedSumset A
    · exact Or.inr hsum
    · exact Or.inl (Finset.mem_sdiff.mpr ⟨hs, hsum⟩)
  have hI_le := Finset.card_le_card hI_sub
  have hun := Finset.card_union_le M (restrictedSumset A)
  omega
