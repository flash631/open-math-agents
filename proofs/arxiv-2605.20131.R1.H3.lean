import OMAReductions.R_arxiv_2605_20131_R1

-- Step arxiv-2605.20131.R1.H3: hypothesis H3 of reduction arxiv-2605.20131.R1
-- Credit: @flash631

namespace OMA_Arxiv260520131_R1_H3

open scoped BigOperators Classical
open OMA.S_arxiv_2605_20131 OMA.R_arxiv_2605_20131_R1

/-! ### Section 1: Block permutations, Bruhat order, R-polynomials, and KL-polynomials -/

private def blockPerm {a b : ℕ} (u : Perm a) (v : Perm b) : Perm (a + b) :=
  finSumFinEquiv.permCongr (Equiv.sumCongr u v)

private lemma blockPerm_castAdd {a b : ℕ} (u : Perm a) (v : Perm b) (i : Fin a) :
    blockPerm u v (Fin.castAdd b i) = Fin.castAdd b (u i) := by
  simp [blockPerm]

private lemma blockPerm_natAdd {a b : ℕ} (u : Perm a) (v : Perm b) (i : Fin b) :
    blockPerm u v (Fin.natAdd a i) = Fin.natAdd a (v i) := by
  simp [blockPerm]

private lemma blockPerm_mul {a b : ℕ} (u₁ u₂ : Perm a) (v₁ v₂ : Perm b) :
    blockPerm u₁ v₁ * blockPerm u₂ v₂ = blockPerm (u₁ * u₂) (v₁ * v₂) := by
  apply Equiv.ext
  intro x
  refine Fin.addCases (fun i => ?_) (fun j => ?_) x
  · simp [Equiv.Perm.mul_apply, blockPerm_castAdd]
  · simp [Equiv.Perm.mul_apply, blockPerm_natAdd]

private lemma blockPerm_one (a b : ℕ) :
    blockPerm (1 : Perm a) (1 : Perm b) = 1 := by
  apply Equiv.ext
  intro x
  refine Fin.addCases (fun i => ?_) (fun j => ?_) x
  · simp [blockPerm_castAdd]
  · simp [blockPerm_natAdd]

private lemma inversionCount_blockPerm {a b : ℕ} (u : Perm a) (v : Perm b) :
    inversionCount (blockPerm u v) = inversionCount u + inversionCount v :=
  inversionCount_block u v

private lemma blockPerm_injective {a b : ℕ} {u₁ u₂ : Perm a} {v₁ v₂ : Perm b}
    (h : blockPerm u₁ v₁ = blockPerm u₂ v₂) : u₁ = u₂ ∧ v₁ = v₂ := by
  constructor
  · apply Equiv.ext
    intro i
    have h1 := DFunLike.congr_fun h (Fin.castAdd b i)
    rw [blockPerm_castAdd, blockPerm_castAdd] at h1
    exact Fin.ext (congrArg Fin.val h1)
  · apply Equiv.ext
    intro j
    have h1 := DFunLike.congr_fun h (Fin.natAdd a j)
    rw [blockPerm_natAdd, blockPerm_natAdd] at h1
    apply Fin.ext
    have hv := congrArg Fin.val h1
    simp only [Fin.val_natAdd] at hv
    omega

private lemma blockPerm_swap_left {a b : ℕ} (i j : Fin a) :
    blockPerm (Equiv.swap i j) (1 : Perm b) =
      Equiv.swap (Fin.castAdd b i) (Fin.castAdd b j) := by
  apply Equiv.ext
  intro x
  refine Fin.addCases (fun k => ?_) (fun k => ?_) x
  · rw [blockPerm_castAdd]
    simp only [Equiv.swap_apply_def, Fin.castAdd_inj]
    split_ifs <;> rfl
  · rw [blockPerm_natAdd, Equiv.Perm.one_apply]
    symm
    refine Equiv.swap_apply_of_ne_of_ne ?_ ?_ <;> intro heq <;>
      have hv := congrArg Fin.val heq <;> simp only [Fin.val_natAdd, Fin.val_castAdd] at hv <;> omega

private lemma blockPerm_swap_right {a b : ℕ} (i j : Fin b) :
    blockPerm (1 : Perm a) (Equiv.swap i j) =
      Equiv.swap (Fin.natAdd a i) (Fin.natAdd a j) := by
  apply Equiv.ext
  intro x
  refine Fin.addCases (fun k => ?_) (fun k => ?_) x
  · rw [blockPerm_castAdd, Equiv.Perm.one_apply]
    symm
    refine Equiv.swap_apply_of_ne_of_ne ?_ ?_ <;> intro heq <;>
      have hv := congrArg Fin.val heq <;> simp only [Fin.val_natAdd, Fin.val_castAdd] at hv <;> omega
  · rw [blockPerm_natAdd]
    simp only [Equiv.swap_apply_def]
    by_cases hki : k = i
    · subst hki; rw [if_pos rfl, if_pos rfl]
    · have hne1 : Fin.natAdd a k ≠ Fin.natAdd a i := fun h => hki (Fin.ext (by
        have := congrArg Fin.val h; simp only [Fin.val_natAdd] at this; omega))
      rw [if_neg hki, if_neg hne1]
      by_cases hkj : k = j
      · subst hkj; rw [if_pos rfl, if_pos rfl]
      · have hne2 : Fin.natAdd a k ≠ Fin.natAdd a j := fun h => hkj (Fin.ext (by
          have := congrArg Fin.val h; simp only [Fin.val_natAdd] at this; omega))
        rw [if_neg hkj, if_neg hne2]

private lemma upperPrefixCount_eq_sum {n : ℕ} (w : Perm n) (i j : Fin n) :
    upperPrefixCount w i j = ∑ k : Fin n, (if k ≤ i ∧ j ≤ w k then 1 else 0) := by
  rw [upperPrefixCount, Finset.card_filter]
  rfl

private lemma upperPrefixCount_blockPerm_ll {a b : ℕ} (u : Perm a) (v : Perm b)
    (i j : Fin a) :
    upperPrefixCount (blockPerm u v) (Fin.castAdd b i) (Fin.castAdd b j) =
      upperPrefixCount u i j := by
  rw [upperPrefixCount_eq_sum, upperPrefixCount_eq_sum, Fin.sum_univ_add]
  have h1 : (∑ k : Fin a, if Fin.castAdd b k ≤ Fin.castAdd b i ∧
      Fin.castAdd b j ≤ blockPerm u v (Fin.castAdd b k) then 1 else 0) =
      ∑ k : Fin a, if k ≤ i ∧ j ≤ u k then 1 else 0 := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [blockPerm_castAdd]
    have hl : Fin.castAdd b k ≤ Fin.castAdd b i ↔ k ≤ i := Iff.rfl
    have hr : Fin.castAdd b j ≤ Fin.castAdd b (u k) ↔ j ≤ u k := Iff.rfl
    simp only [hl, hr]
  have h2 : (∑ k : Fin b, if Fin.natAdd a k ≤ Fin.castAdd b i ∧
      Fin.castAdd b j ≤ blockPerm u v (Fin.natAdd a k) then 1 else 0) = 0 := by
    refine Finset.sum_eq_zero fun k _ => ?_
    rw [if_neg]
    intro hle
    have := Fin.le_def.mp hle.1
    simp only [Fin.val_natAdd, Fin.val_castAdd] at this
    have hi := i.isLt
    omega
  rw [h1, h2, add_zero]

private lemma upperPrefixCount_blockPerm_lr {a b : ℕ} (u : Perm a) (v : Perm b)
    (i : Fin a) (j : Fin b) :
    upperPrefixCount (blockPerm u v) (Fin.castAdd b i) (Fin.natAdd a j) = 0 := by
  rw [upperPrefixCount_eq_sum, Fin.sum_univ_add]
  have h1 : (∑ k : Fin a, if Fin.castAdd b k ≤ Fin.castAdd b i ∧
      Fin.natAdd a j ≤ blockPerm u v (Fin.castAdd b k) then 1 else 0) = 0 := by
    refine Finset.sum_eq_zero fun k _ => ?_
    rw [blockPerm_castAdd, if_neg]
    intro hle
    have := Fin.le_def.mp hle.2
    simp only [Fin.val_natAdd, Fin.val_castAdd] at this
    have hu := (u k).isLt
    omega
  have h2 : (∑ k : Fin b, if Fin.natAdd a k ≤ Fin.castAdd b i ∧
      Fin.natAdd a j ≤ blockPerm u v (Fin.natAdd a k) then 1 else 0) = 0 := by
    refine Finset.sum_eq_zero fun k _ => ?_
    rw [if_neg]
    intro hle
    have := Fin.le_def.mp hle.1
    simp only [Fin.val_natAdd, Fin.val_castAdd] at this
    have hi := i.isLt
    omega
  rw [h1, h2]

private lemma upperPrefixCount_blockPerm_rr {a b : ℕ} (u : Perm a) (v : Perm b)
    (i j : Fin b) :
    upperPrefixCount (blockPerm u v) (Fin.natAdd a i) (Fin.natAdd a j) =
      upperPrefixCount v i j := by
  rw [upperPrefixCount_eq_sum, upperPrefixCount_eq_sum, Fin.sum_univ_add]
  have h1 : (∑ k : Fin a, if Fin.castAdd b k ≤ Fin.natAdd a i ∧
      Fin.natAdd a j ≤ blockPerm u v (Fin.castAdd b k) then 1 else 0) = 0 := by
    refine Finset.sum_eq_zero fun k _ => ?_
    rw [blockPerm_castAdd, if_neg]
    intro hle
    have := Fin.le_def.mp hle.2
    simp only [Fin.val_natAdd, Fin.val_castAdd] at this
    have hu := (u k).isLt
    omega
  have h2 : (∑ k : Fin b, if Fin.natAdd a k ≤ Fin.natAdd a i ∧
      Fin.natAdd a j ≤ blockPerm u v (Fin.natAdd a k) then 1 else 0) =
      ∑ k : Fin b, if k ≤ i ∧ j ≤ v k then 1 else 0 := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [blockPerm_natAdd]
    have hl : Fin.natAdd a k ≤ Fin.natAdd a i ↔ k ≤ i := by
      simp only [Fin.le_def, Fin.val_natAdd]; omega
    have hr : Fin.natAdd a j ≤ Fin.natAdd a (v k) ↔ j ≤ v k := by
      simp only [Fin.le_def, Fin.val_natAdd]; omega
    simp only [hl, hr]
  rw [h1, zero_add, h2]

private lemma upperPrefixCount_blockPerm_rl {a b : ℕ} (u : Perm a) (v : Perm b)
    (i : Fin b) (j : Fin a) :
    upperPrefixCount (blockPerm u v) (Fin.natAdd a i) (Fin.castAdd b j) =
      (∑ y : Fin a, if j ≤ y then 1 else 0) + (∑ k : Fin b, if k ≤ i then 1 else 0) := by
  rw [upperPrefixCount_eq_sum, Fin.sum_univ_add]
  have h1 : (∑ k : Fin a, if Fin.castAdd b k ≤ Fin.natAdd a i ∧
      Fin.castAdd b j ≤ blockPerm u v (Fin.castAdd b k) then 1 else 0) =
      ∑ y : Fin a, if j ≤ y then 1 else 0 := by
    have hcongr : (∑ k : Fin a, if Fin.castAdd b k ≤ Fin.natAdd a i ∧
        Fin.castAdd b j ≤ blockPerm u v (Fin.castAdd b k) then 1 else 0) =
        ∑ k : Fin a, if j ≤ u k then 1 else 0 := by
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [blockPerm_castAdd]
      have hk_lt := k.isLt
      have hl : Fin.castAdd b k ≤ Fin.natAdd a i := by
        rw [Fin.le_def]; simp only [Fin.val_castAdd, Fin.val_natAdd]; omega
      have hr : Fin.castAdd b j ≤ Fin.castAdd b (u k) ↔ j ≤ u k := Iff.rfl
      simp only [hl, hr, true_and]
    rw [hcongr]
    exact Equiv.sum_comp u (fun y : Fin a => if j ≤ y then (1 : ℕ) else 0)
  have h2 : (∑ k : Fin b, if Fin.natAdd a k ≤ Fin.natAdd a i ∧
      Fin.castAdd b j ≤ blockPerm u v (Fin.natAdd a k) then 1 else 0) =
      ∑ k : Fin b, if k ≤ i then 1 else 0 := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [blockPerm_natAdd]
    have hj_lt := j.isLt
    have hl : Fin.natAdd a k ≤ Fin.natAdd a i ↔ k ≤ i := by
      simp only [Fin.le_def, Fin.val_natAdd]; omega
    have hr : Fin.castAdd b j ≤ Fin.natAdd a (v k) := by
      rw [Fin.le_def]; simp only [Fin.val_castAdd, Fin.val_natAdd]; omega
    simp only [hl, hr, and_true]
  rw [h1, h2]

private lemma bruhatLE_blockPerm_iff {a b : ℕ} (u₁ u₂ : Perm a) (v₁ v₂ : Perm b) :
    BruhatLE (blockPerm u₁ v₁) (blockPerm u₂ v₂) ↔ BruhatLE u₁ u₂ ∧ BruhatLE v₁ v₂ := by
  constructor
  · intro h
    refine ⟨fun i j => ?_, fun i j => ?_⟩
    · simpa only [upperPrefixCount_blockPerm_ll] using h (Fin.castAdd b i) (Fin.castAdd b j)
    · simpa only [upperPrefixCount_blockPerm_rr] using h (Fin.natAdd a i) (Fin.natAdd a j)
  · rintro ⟨hu, hv⟩ i j
    refine Fin.addCases (fun i₁ => Fin.addCases (fun j₁ => ?_) (fun j₂ => ?_) j)
      (fun i₂ => Fin.addCases (fun j₁ => ?_) (fun j₂ => ?_) j) i
    · simpa only [upperPrefixCount_blockPerm_ll] using hu i₁ j₁
    · simp only [upperPrefixCount_blockPerm_lr, le_refl]
    · simp only [upperPrefixCount_blockPerm_rl, le_refl]
    · simpa only [upperPrefixCount_blockPerm_rr] using hv i₂ j₂

private lemma bruhatLE_of_blockPerm {a b : ℕ} (ha : 0 < a) (hb : 0 < b)
    (w : Perm (a + b)) (u : Perm a) (v : Perm b) (hw : BruhatLE w (blockPerm u v)) :
    ∃ u' : Perm a, ∃ v' : Perm b, w = blockPerm u' v' ∧ BruhatLE u' u ∧ BruhatLE v' v := by
  let i₀ : Fin (a + b) := Fin.castAdd b ⟨a - 1, by omega⟩
  let j₀ : Fin (a + b) := Fin.natAdd a ⟨0, hb⟩
  have hzero : upperPrefixCount w i₀ j₀ = 0 := by
    have hle := hw i₀ j₀
    rw [upperPrefixCount_blockPerm_lr] at hle
    exact Nat.eq_zero_of_le_zero hle
  have hleft_lt : ∀ k : Fin a, (w (Fin.castAdd b k)).val < a := by
    intro k
    by_contra! hge
    have hk_le : Fin.castAdd b k ≤ i₀ := by
      rw [Fin.le_def]
      have hk := k.isLt
      simp only [i₀, Fin.val_castAdd]
      omega
    have hj_le : j₀ ≤ w (Fin.castAdd b k) := by
      rw [Fin.le_def]
      simp only [j₀, Fin.val_natAdd]
      omega
    have hpos : 0 < upperPrefixCount w i₀ j₀ :=
      Finset.card_pos.mpr ⟨Fin.castAdd b k, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hk_le, hj_le⟩⟩
    omega
  let u0 : Fin a → Fin a := fun k => ⟨(w (Fin.castAdd b k)).val, hleft_lt k⟩
  have hu0_inj : Function.Injective u0 := by
    intro k₁ k₂ heq
    have hw_eq : w (Fin.castAdd b k₁) = w (Fin.castAdd b k₂) :=
      Fin.ext (congrArg Fin.val heq)
    have hca := w.injective hw_eq
    exact Fin.ext (congrArg Fin.val hca)
  have hu0_bij : Function.Bijective u0 :=
    (Fintype.bijective_iff_injective_and_card u0).mpr ⟨hu0_inj, rfl⟩
  let u' : Perm a := Equiv.ofBijective u0 hu0_bij
  have hright_ge : ∀ k : Fin b, a ≤ (w (Fin.natAdd a k)).val := by
    intro k
    by_contra! hlt
    obtain ⟨m, hm⟩ := hu0_bij.2 ⟨(w (Fin.natAdd a k)).val, hlt⟩
    have hw_eq : w (Fin.castAdd b m) = w (Fin.natAdd a k) :=
      Fin.ext (congrArg Fin.val hm)
    have heq := w.injective hw_eq
    have hv := congrArg Fin.val heq
    simp only [Fin.val_castAdd, Fin.val_natAdd] at hv
    have hm_lt := m.isLt
    omega
  let v0 : Fin b → Fin b := fun k => ⟨(w (Fin.natAdd a k)).val - a, by
    have hwlt := (w (Fin.natAdd a k)).isLt
    omega⟩
  have hv0_inj : Function.Injective v0 := by
    intro k₁ k₂ heq
    have hv1 := congrArg Fin.val heq
    dsimp only [v0] at hv1
    have h1 := hright_ge k₁
    have h2 := hright_ge k₂
    have hw_eq : w (Fin.natAdd a k₁) = w (Fin.natAdd a k₂) := Fin.ext (by omega)
    have hna := w.injective hw_eq
    have hv2 := congrArg Fin.val hna
    simp only [Fin.val_natAdd] at hv2
    exact Fin.ext (by omega)
  have hv0_bij : Function.Bijective v0 :=
    (Fintype.bijective_iff_injective_and_card v0).mpr ⟨hv0_inj, rfl⟩
  let v' : Perm b := Equiv.ofBijective v0 hv0_bij
  have hweq : w = blockPerm u' v' := by
    apply Equiv.ext
    intro x
    refine Fin.addCases (fun i => ?_) (fun j => ?_) x
    · rw [blockPerm_castAdd]
      apply Fin.ext
      rfl
    · rw [blockPerm_natAdd]
      apply Fin.ext
      simp only [Fin.val_natAdd, v', Equiv.ofBijective_apply, v0]
      have := hright_ge j
      omega
  refine ⟨u', v', hweq, ?_⟩
  rw [hweq] at hw
  exact (bruhatLE_blockPerm_iff u' u v' v).mp hw

private noncomputable def bruhatWeight {n : ℕ} (w : Perm n) : ℕ :=
  ∑ i : Fin n, ∑ j : Fin n, upperPrefixCount w i j

private lemma upperPrefixCount_zero_left {n : ℕ} (w : Perm n) (i j : Fin n) (hi : i.val = 0) :
    upperPrefixCount w i j = if j ≤ w i then 1 else 0 := by
  have hk_eq : ∀ k : Fin n, k ≤ i ↔ k = i := by
    intro k
    constructor
    · intro hk
      have := Fin.le_def.mp hk
      exact Fin.ext (by omega)
    · rintro rfl; exact le_rfl
  by_cases hj : j ≤ w i
  · rw [if_pos hj, upperPrefixCount, Finset.card_eq_one]
    refine ⟨i, ?_⟩
    apply Finset.ext
    intro k
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, hk_eq]
    constructor
    · rintro ⟨rfl, _⟩; rfl
    · rintro rfl; exact ⟨rfl, hj⟩
  · rw [if_neg hj, upperPrefixCount, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro k _ ⟨hk1, hk2⟩
    have hki := (hk_eq k).mp hk1
    subst hki
    exact hj hk2

private lemma upperPrefixCount_succ_left {n : ℕ} (w : Perm n) (i i' j : Fin n)
    (hi : i.val = i'.val + 1) :
    upperPrefixCount w i j = upperPrefixCount w i' j + if j ≤ w i then 1 else 0 := by
  have hle_iff : ∀ k : Fin n, k ≤ i ↔ k ≤ i' ∨ k = i := by
    intro k
    rw [Fin.le_def, Fin.le_def, Fin.ext_iff]
    omega
  have hdisj : i ∉ Finset.univ.filter (fun k : Fin n => k ≤ i' ∧ j ≤ w k) := by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_and]
    intro hle _
    rw [Fin.le_def] at hle
    omega
  by_cases hj : j ≤ w i
  · rw [if_pos hj]
    have hset : (Finset.univ.filter fun k : Fin n => k ≤ i ∧ j ≤ w k) =
        insert i (Finset.univ.filter fun k : Fin n => k ≤ i' ∧ j ≤ w k) := by
      apply Finset.ext
      intro k
      simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and]
      rw [hle_iff]
      constructor
      · rintro ⟨hk | rfl, hwk⟩
        · exact Or.inr ⟨hk, hwk⟩
        · exact Or.inl rfl
      · rintro (rfl | ⟨hk, hwk⟩)
        · exact ⟨Or.inr rfl, hj⟩
        · exact ⟨Or.inl hk, hwk⟩
    unfold upperPrefixCount
    rw [hset, Finset.card_insert_of_notMem hdisj, add_comm]
  · rw [if_neg hj, add_zero]
    have hset : (Finset.univ.filter fun k : Fin n => k ≤ i ∧ j ≤ w k) =
        Finset.univ.filter fun k : Fin n => k ≤ i' ∧ j ≤ w k := by
      apply Finset.ext
      intro k
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rw [hle_iff]
      constructor
      · rintro ⟨hk | rfl, hwk⟩
        · exact ⟨hk, hwk⟩
        · exact (hj hwk).elim
      · rintro ⟨hk, hwk⟩
        exact ⟨Or.inl hk, hwk⟩
    unfold upperPrefixCount
    rw [hset]

private lemma eq_of_upperPrefixCount_eq {n : ℕ} {u v : Perm n}
    (h : ∀ i j : Fin n, upperPrefixCount u i j = upperPrefixCount v i j) : u = v := by
  apply Equiv.ext
  intro i
  have hle_iff : ∀ j : Fin n, j ≤ u i ↔ j ≤ v i := by
    intro j
    by_cases hi0 : i.val = 0
    · have hu := upperPrefixCount_zero_left u i j hi0
      have hv := upperPrefixCount_zero_left v i j hi0
      rw [h i j] at hu
      rw [hu] at hv
      by_cases h1 : j ≤ u i <;> by_cases h2 : j ≤ v i <;> simp_all
    · let i' : Fin n := ⟨i.val - 1, by have := i.isLt; omega⟩
      have hi : i.val = i'.val + 1 := by dsimp [i']; omega
      have hu := upperPrefixCount_succ_left u i i' j hi
      have hv := upperPrefixCount_succ_left v i i' j hi
      rw [h i j, h i' j] at hu
      rw [hu] at hv
      by_cases h1 : j ≤ u i <;> by_cases h2 : j ≤ v i <;> simp_all
  exact le_antisymm ((hle_iff (u i)).mp le_rfl) ((hle_iff (v i)).mpr le_rfl)

private lemma bruhatWeight_le_of_bruhatLE {n : ℕ} {u v : Perm n} (h : BruhatLE u v) :
    bruhatWeight u ≤ bruhatWeight v := by
  unfold bruhatWeight
  exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => h i j

private lemma bruhatWeight_lt_of_bruhatLE_ne {n : ℕ} {u v : Perm n}
    (h : BruhatLE u v) (hne : u ≠ v) : bruhatWeight u < bruhatWeight v := by
  have hex : ∃ i j : Fin n, upperPrefixCount u i j < upperPrefixCount v i j := by
    by_contra! hge
    apply hne
    exact eq_of_upperPrefixCount_eq fun i j => le_antisymm (h i j) (hge i j)
  rcases hex with ⟨i₀, j₀, hij⟩
  unfold bruhatWeight
  apply Finset.sum_lt_sum (fun i _ => Finset.sum_le_sum fun j _ => h i j)
  refine ⟨i₀, Finset.mem_univ i₀, ?_⟩
  exact Finset.sum_lt_sum (fun j _ => h i₀ j) ⟨j₀, Finset.mem_univ j₀, hij⟩

private lemma bruhatLE_antisymm {n : ℕ} {u v : Perm n} (huv : BruhatLE u v)
    (hvu : BruhatLE v u) : u = v := by
  by_contra hne
  have h1 := bruhatWeight_lt_of_bruhatLE_ne huv hne
  have h2 := bruhatWeight_le_of_bruhatLE hvu
  omega

private lemma R_blockPerm {a b : ℕ} {Rab : PolynomialFamily (a + b)}
    {Ra : PolynomialFamily a} {Rb : PolynomialFamily b}
    (hRab : RPolynomials Rab) (hRa : RPolynomials Ra) (hRb : RPolynomials Rb)
    (u₁ u₂ : Perm a) (v₁ v₂ : Perm b) :
    Rab (blockPerm u₁ v₁) (blockPerm u₂ v₂) = Ra u₁ u₂ * Rb v₁ v₂ := by
  have hmain : ∀ d : ℕ, ∀ u₂ : Perm a, ∀ v₂ : Perm b,
      inversionCount u₂ + inversionCount v₂ = d →
      ∀ (u₁ : Perm a) (v₁ : Perm b),
        Rab (blockPerm u₁ v₁) (blockPerm u₂ v₂) = Ra u₁ u₂ * Rb v₁ v₂ := by
    intro d
    induction d using Nat.strong_induction_on with
    | h d ih =>
      intro u₂ v₂ hd u₁ v₁
      by_cases hv₂ : v₂ = 1
      · by_cases hu₂ : u₂ = 1
        · subst hu₂ hv₂
          rw [blockPerm_one]
          by_cases h1 : u₁ = 1 ∧ v₁ = 1
          · rw [h1.1, h1.2, blockPerm_one, hRab.1, hRa.1, hRb.1, mul_one]
          · have hne : blockPerm u₁ v₁ ≠ 1 := by
              intro heq
              rw [← blockPerm_one a b] at heq
              exact h1 (blockPerm_injective heq)
            have hnb : ¬ BruhatLE (blockPerm u₁ v₁) 1 := fun hb => hne ((bruhatBelowOne _).mp hb)
            rw [hRab.2.1 _ _ hnb]
            by_cases hu₁ : u₁ = 1
            · have hv₁ : v₁ ≠ 1 := fun h => h1 ⟨hu₁, h⟩
              have hnbv : ¬ BruhatLE v₁ 1 := fun hb => hv₁ ((bruhatBelowOne _).mp hb)
              rw [hRb.2.1 _ _ hnbv, mul_zero]
            · have hnbu : ¬ BruhatLE u₁ 1 := fun hb => hu₁ ((bruhatBelowOne _).mp hb)
              rw [hRa.2.1 _ _ hnbu, zero_mul]
        · obtain ⟨i, j, hadj, hdesc⟩ := existsAdjacentDescent u₂ hu₂
          have hcnt := countAfterDescentSwap u₂ i j hadj hdesc
          have hu₂' : inversionCount (u₂ * Equiv.swap i j) < inversionCount u₂ := by omega
          have hstep_ab : inversionCount (blockPerm u₂ v₂ *
              Equiv.swap (Fin.castAdd b i) (Fin.castAdd b j)) <
              inversionCount (blockPerm u₂ v₂) := by
            rw [← blockPerm_swap_left, blockPerm_mul, mul_one,
              inversionCount_blockPerm, inversionCount_blockPerm]
            omega
          have hrec1 : ∀ u' : Perm a,
              Rab (blockPerm u' v₁) (blockPerm (u₂ * Equiv.swap i j) v₂) =
                Ra u' (u₂ * Equiv.swap i j) * Rb v₁ v₂ := by
            intro u'
            refine ih (inversionCount (u₂ * Equiv.swap i j) + inversionCount v₂) (by omega)
              (u₂ * Equiv.swap i j) v₂ rfl u' v₁
          have hrec_mul : blockPerm u₁ v₁ * Equiv.swap (Fin.castAdd b i) (Fin.castAdd b j) =
              blockPerm (u₁ * Equiv.swap i j) v₁ := by
            rw [← blockPerm_swap_left, blockPerm_mul, mul_one]
          have hcond : (inversionCount (blockPerm u₁ v₁ * Equiv.swap (Fin.castAdd b i) (Fin.castAdd b j)) <
              inversionCount (blockPerm u₁ v₁)) ↔
              (inversionCount (u₁ * Equiv.swap i j) < inversionCount u₁) := by
            rw [hrec_mul, inversionCount_blockPerm, inversionCount_blockPerm]
            omega
          have hR1 := hRab.2.2 (blockPerm u₁ v₁) (blockPerm u₂ v₂) (Fin.castAdd b i) (Fin.castAdd b j)
            (by simpa [Fin.val_castAdd] using hadj) hstep_ab
          have hR2 := hRa.2.2 u₁ u₂ i j hadj hu₂'
          dsimp only at hR1 hR2
          rw [hR1, hR2]
          by_cases hc : inversionCount (u₁ * Equiv.swap i j) < inversionCount u₁
          · rw [if_pos (hcond.mpr hc), if_pos hc, hrec_mul,
              ← blockPerm_swap_left, blockPerm_mul, mul_one]
            exact hrec1 (u₁ * Equiv.swap i j)
          · rw [if_neg (fun h => hc (hcond.mp h)), if_neg hc, hrec_mul,
              ← blockPerm_swap_left, blockPerm_mul, mul_one,
              hrec1 (u₁ * Equiv.swap i j), hrec1 u₁]
            ring
      · obtain ⟨i, j, hadj, hdesc⟩ := existsAdjacentDescent v₂ hv₂
        have hcnt := countAfterDescentSwap v₂ i j hadj hdesc
        have hv₂' : inversionCount (v₂ * Equiv.swap i j) < inversionCount v₂ := by omega
        have hstep_ab : inversionCount (blockPerm u₂ v₂ *
            Equiv.swap (Fin.natAdd a i) (Fin.natAdd a j)) <
            inversionCount (blockPerm u₂ v₂) := by
          rw [← blockPerm_swap_right, blockPerm_mul, mul_one,
            inversionCount_blockPerm, inversionCount_blockPerm]
          omega
        have hrec1 : ∀ v' : Perm b,
            Rab (blockPerm u₁ v') (blockPerm u₂ (v₂ * Equiv.swap i j)) =
              Ra u₁ u₂ * Rb v' (v₂ * Equiv.swap i j) := by
          intro v'
          refine ih (inversionCount u₂ + inversionCount (v₂ * Equiv.swap i j)) (by omega)
            u₂ (v₂ * Equiv.swap i j) rfl u₁ v'
        have hrec_mul : blockPerm u₁ v₁ * Equiv.swap (Fin.natAdd a i) (Fin.natAdd a j) =
            blockPerm u₁ (v₁ * Equiv.swap i j) := by
          rw [← blockPerm_swap_right, blockPerm_mul, mul_one]
        have hcond : (inversionCount (blockPerm u₁ v₁ * Equiv.swap (Fin.natAdd a i) (Fin.natAdd a j)) <
            inversionCount (blockPerm u₁ v₁)) ↔
            (inversionCount (v₁ * Equiv.swap i j) < inversionCount v₁) := by
          rw [hrec_mul, inversionCount_blockPerm, inversionCount_blockPerm]
          omega
        have hR1 := hRab.2.2 (blockPerm u₁ v₁) (blockPerm u₂ v₂) (Fin.natAdd a i) (Fin.natAdd a j)
          (by simp only [Fin.val_natAdd]; omega) hstep_ab
        have hR2 := hRb.2.2 v₁ v₂ i j hadj hv₂'
        dsimp only at hR1 hR2
        rw [hR1, hR2]
        by_cases hc : inversionCount (v₁ * Equiv.swap i j) < inversionCount v₁
        · rw [if_pos (hcond.mpr hc), if_pos hc, hrec_mul,
            ← blockPerm_swap_right, blockPerm_mul, mul_one]
          exact hrec1 (v₁ * Equiv.swap i j)
        · rw [if_neg (fun h => hc (hcond.mp h)), if_neg hc, hrec_mul,
            ← blockPerm_swap_right, blockPerm_mul, mul_one,
            hrec1 (v₁ * Equiv.swap i j), hrec1 v₁]
          ring
  exact hmain (inversionCount u₂ + inversionCount v₂) u₂ v₂ rfl u₁ v₁

private lemma reverseAt_coeff (d : ℕ) (f : Polynomial ℤ) (k : ℕ) :
    (reverseAt d f).coeff k = if k ≤ d then f.coeff (d - k) else 0 := by
  unfold reverseAt
  rw [Polynomial.finsetSum_coeff]
  simp only [Polynomial.coeff_C_mul_X_pow]
  by_cases hk : k ≤ d
  · rw [if_pos hk]
    rw [Finset.sum_eq_single (d - k)]
    · rw [if_pos (by omega)]
    · intro i hi hne
      rw [Finset.mem_range] at hi
      rw [if_neg (by omega)]
    · intro hnot
      exfalso
      apply hnot
      rw [Finset.mem_range]
      omega
  · rw [if_neg hk]
    refine Finset.sum_eq_zero fun i hi => ?_
    rw [Finset.mem_range] at hi
    rw [if_neg (by omega)]

private lemma reverseAt_zero_one : reverseAt 0 (1 : Polynomial ℤ) = 1 := by
  ext k
  rw [reverseAt_coeff]
  by_cases hk : k = 0
  · subst hk; simp
  · rw [if_neg (by omega)]
    simp [Polynomial.coeff_one, hk]

private lemma reverseAt_eq_of_sub_eq {d : ℕ} {f g : Polynomial ℤ}
    (hf : 2 * f.natDegree < d) (hg : 2 * g.natDegree < d)
    (h : reverseAt d f - f = reverseAt d g - g) : f = g := by
  apply Polynomial.ext
  intro k
  by_cases hk : k ≤ f.natDegree ∨ k ≤ g.natDegree
  · have hkd : k ≤ d := by omega
    have hdk_f : f.natDegree < d - k := by omega
    have hdk_g : g.natDegree < d - k := by omega
    have hc := congrArg (fun p : Polynomial ℤ => p.coeff k) h
    simp only [Polynomial.coeff_sub, reverseAt_coeff, if_pos hkd] at hc
    rw [Polynomial.coeff_eq_zero_of_natDegree_lt hdk_f,
      Polynomial.coeff_eq_zero_of_natDegree_lt hdk_g, zero_sub, zero_sub] at hc
    omega
  · push_neg at hk
    rw [Polynomial.coeff_eq_zero_of_natDegree_lt hk.1,
      Polynomial.coeff_eq_zero_of_natDegree_lt hk.2]

private lemma reverseAt_mul {d₁ d₂ : ℕ} {f g : Polynomial ℤ}
    (hf : f.natDegree ≤ d₁) (hg : g.natDegree ≤ d₂) :
    reverseAt (d₁ + d₂) (f * g) = reverseAt d₁ f * reverseAt d₂ g := by
  apply Polynomial.ext
  intro k
  rw [reverseAt_coeff, Polynomial.coeff_mul]
  by_cases hk : k ≤ d₁ + d₂
  · rw [if_pos hk, Polynomial.coeff_mul]
    let S₁ := (Finset.antidiagonal (d₁ + d₂ - k)).filter fun xy : ℕ × ℕ => xy.1 ≤ d₁ ∧ xy.2 ≤ d₂
    let S₂ := (Finset.antidiagonal k).filter fun ab : ℕ × ℕ => ab.1 ≤ d₁ ∧ ab.2 ≤ d₂
    have hL : (∑ xy ∈ Finset.antidiagonal (d₁ + d₂ - k), f.coeff xy.1 * g.coeff xy.2) =
        ∑ xy ∈ S₁, f.coeff xy.1 * g.coeff xy.2 := by
      symm
      refine Finset.sum_subset (Finset.filter_subset _ _) fun xy hmem hnot => ?_
      simp only [S₁, Finset.mem_filter, hmem, true_and, not_and] at hnot
      by_cases h1 : xy.1 ≤ d₁
      · have h2 : g.natDegree < xy.2 := by have := hnot h1; omega
        rw [Polynomial.coeff_eq_zero_of_natDegree_lt h2, mul_zero]
      · have h2 : f.natDegree < xy.1 := by omega
        rw [Polynomial.coeff_eq_zero_of_natDegree_lt h2, zero_mul]
    have hR : (∑ ab ∈ Finset.antidiagonal k, (reverseAt d₁ f).coeff ab.1 * (reverseAt d₂ g).coeff ab.2) =
        ∑ ab ∈ S₂, f.coeff (d₁ - ab.1) * g.coeff (d₂ - ab.2) := by
      have hsub : (∑ ab ∈ Finset.antidiagonal k,
            (reverseAt d₁ f).coeff ab.1 * (reverseAt d₂ g).coeff ab.2) =
          ∑ ab ∈ S₂, (reverseAt d₁ f).coeff ab.1 * (reverseAt d₂ g).coeff ab.2 := by
        symm
        refine Finset.sum_subset (Finset.filter_subset _ _) fun ab hmem hnot => ?_
        simp only [S₂, Finset.mem_filter, hmem, true_and, not_and] at hnot
        by_cases h1 : ab.1 ≤ d₁
        · have h2 : ¬ ab.2 ≤ d₂ := hnot h1
          rw [reverseAt_coeff d₂ g ab.2, if_neg h2, mul_zero]
        · rw [reverseAt_coeff d₁ f ab.1, if_neg h1, zero_mul]
      rw [hsub]
      refine Finset.sum_congr rfl fun ab hab => ?_
      simp only [S₂, Finset.mem_filter] at hab
      rw [reverseAt_coeff d₁ f ab.1, reverseAt_coeff d₂ g ab.2, if_pos hab.2.1, if_pos hab.2.2]
    rw [hL, hR]
    refine Finset.sum_nbij' (fun xy => (d₁ - xy.1, d₂ - xy.2)) (fun ab => (d₁ - ab.1, d₂ - ab.2))
      ?_ ?_ ?_ ?_ ?_
    · intro xy hxy
      simp only [S₁, S₂, Finset.mem_filter, Finset.mem_antidiagonal] at hxy ⊢
      exact ⟨by omega, by omega, by omega⟩
    · intro ab hab
      simp only [S₁, S₂, Finset.mem_filter, Finset.mem_antidiagonal] at hab ⊢
      exact ⟨by omega, by omega, by omega⟩
    · intro xy hxy
      simp only [S₁, Finset.mem_filter] at hxy
      ext <;> dsimp <;> omega
    · intro ab hab
      simp only [S₂, Finset.mem_filter] at hab
      ext <;> dsimp <;> omega
    · intro xy hxy
      simp only [S₁, Finset.mem_filter] at hxy
      dsimp only
      have h1 : d₁ - (d₁ - xy.1) = xy.1 := by omega
      have h2 : d₂ - (d₂ - xy.2) = xy.2 := by omega
      rw [h1, h2]
  · rw [if_neg hk]
    symm
    refine Finset.sum_eq_zero fun ab hab => ?_
    rw [Finset.mem_antidiagonal] at hab
    by_cases h1 : ab.1 ≤ d₁
    · have h2 : ¬ ab.2 ≤ d₂ := by omega
      rw [reverseAt_coeff d₂ g ab.2, if_neg h2, mul_zero]
    · rw [reverseAt_coeff d₁ f ab.1, if_neg h1, zero_mul]

private lemma kl_rel {n : ℕ} {R K : PolynomialFamily n} (hR : RPolynomials R)
    (hK : KLPolynomials R K) {u v : Perm n} (huv : BruhatLE u v) :
    reverseAt (inversionCount v - inversionCount u) (K u v) = ∑ z : Perm n, R u z * K z v := by
  by_cases heq : u = v
  · subst heq
    rw [Nat.sub_self, hK.1, reverseAt_zero_one]
    rw [Finset.sum_eq_single u]
    · rw [hR.1, hK.1, mul_one]
    · intro z _ hne
      by_cases h1 : BruhatLE u z
      · have h2 : ¬ BruhatLE z u := fun hzu => hne (bruhatLE_antisymm h1 hzu).symm
        rw [hK.2.1 _ _ h2, mul_zero]
      · rw [hR.2.1 _ _ h1, zero_mul]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  · exact (hK.2.2 u v huv heq).2

private lemma kl_deg_le {n : ℕ} {R K : PolynomialFamily n} (hK : KLPolynomials R K)
    {u v : Perm n} (huv : BruhatLE u v) :
    (K u v).natDegree ≤ inversionCount v - inversionCount u := by
  by_cases heq : u = v
  · subst heq
    rw [hK.1, Nat.sub_self, Polynomial.natDegree_one]
  · have h := (hK.2.2 u v huv heq).1
    omega

private lemma kl_inv_le {n : ℕ} {R K : PolynomialFamily n} (hK : KLPolynomials R K)
    {u v : Perm n} (huv : BruhatLE u v) : inversionCount u ≤ inversionCount v := by
  by_cases heq : u = v
  · subst heq; exact le_rfl
  · have h := (hK.2.2 u v huv heq).1
    omega

private lemma K_blockPerm {a b : ℕ} (ha : 0 < a) (hb : 0 < b)
    {Rab Kab : PolynomialFamily (a + b)} {Ra Ka : PolynomialFamily a} {Rb Kb : PolynomialFamily b}
    (hRab : RPolynomials Rab) (hKab : KLPolynomials Rab Kab)
    (hRa : RPolynomials Ra) (hKa : KLPolynomials Ra Ka)
    (hRb : RPolynomials Rb) (hKb : KLPolynomials Rb Kb)
    (u₁ u₂ : Perm a) (v₁ v₂ : Perm b) :
    Kab (blockPerm u₁ v₁) (blockPerm u₂ v₂) = Ka u₁ u₂ * Kb v₁ v₂ := by
  have hmain : ∀ m : ℕ, ∀ (u₂ : Perm a) (v₂ : Perm b) (u₁ : Perm a) (v₁ : Perm b),
      bruhatWeight (blockPerm u₂ v₂) - bruhatWeight (blockPerm u₁ v₁) = m →
      Kab (blockPerm u₁ v₁) (blockPerm u₂ v₂) = Ka u₁ u₂ * Kb v₁ v₂ := by
    intro m
    induction m using Nat.strong_induction_on with
    | h m ih =>
      intro u₂ v₂ u₁ v₁ hm
      by_cases hb_le : BruhatLE (blockPerm u₁ v₁) (blockPerm u₂ v₂)
      · have ⟨hu, hv⟩ := (bruhatLE_blockPerm_iff u₁ u₂ v₁ v₂).mp hb_le
        by_cases heq : u₁ = u₂ ∧ v₁ = v₂
        · rw [heq.1, heq.2, hKab.1, hKa.1, hKb.1, mul_one]
        · have hne : blockPerm u₁ v₁ ≠ blockPerm u₂ v₂ := fun h => heq (blockPerm_injective h)
          have hkl := hKab.2.2 (blockPerm u₁ v₁) (blockPerm u₂ v₂) hb_le hne
          dsimp only at hkl
          have hdeg_ab : 2 * (Kab (blockPerm u₁ v₁) (blockPerm u₂ v₂)).natDegree <
              inversionCount (blockPerm u₂ v₂) - inversionCount (blockPerm u₁ v₁) := hkl.1
          have hsum_eq : (∑ z : Perm (a + b),
                Rab (blockPerm u₁ v₁) z * Kab z (blockPerm u₂ v₂)) =
              Kab (blockPerm u₁ v₁) (blockPerm u₂ v₂) +
                ∑ z : Perm (a + b), if z ≠ blockPerm u₁ v₁ then
                  Rab (blockPerm u₁ v₁) z * Kab z (blockPerm u₂ v₂) else 0 := by
            rw [← Finset.sum_erase_add (Finset.univ : Finset (Perm (a + b)))
              (fun z => Rab (blockPerm u₁ v₁) z * Kab z (blockPerm u₂ v₂)) (Finset.mem_univ _)]
            rw [hRab.1, one_mul, add_comm]
            congr 1
            rw [← Finset.sum_filter]
            refine Finset.sum_congr ?_ fun _ _ => rfl
            ext z
            simp [Finset.mem_erase, Finset.mem_filter, ne_eq]
          have htail : (∑ z : Perm (a + b), if z ≠ blockPerm u₁ v₁ then
                Rab (blockPerm u₁ v₁) z * Kab z (blockPerm u₂ v₂) else 0) =
              ∑ p : Perm a × Perm b, if p ≠ (u₁, v₁) then
                Ra u₁ p.1 * Rb v₁ p.2 * (Ka p.1 u₂ * Kb p.2 v₂) else 0 := by
            let F : Perm (a + b) → Polynomial ℤ := fun z =>
              if z ≠ blockPerm u₁ v₁ then Rab (blockPerm u₁ v₁) z * Kab z (blockPerm u₂ v₂) else 0
            have hzero_nonblock : ∀ z : Perm (a + b),
                (∀ p : Perm a × Perm b, blockPerm p.1 p.2 ≠ z) → F z = 0 := by
              intro z hnb
              dsimp only [F]
              split_ifs
              · by_cases hzb : BruhatLE z (blockPerm u₂ v₂)
                · obtain ⟨u', v', hw_eq, _, _⟩ := bruhatLE_of_blockPerm ha hb z u₂ v₂ hzb
                  exact (hnb (u', v') hw_eq.symm).elim
                · rw [hKab.2.1 _ _ hzb, mul_zero]
              · rfl
            have hinj_bp : Function.Injective (fun p : Perm a × Perm b => blockPerm p.1 p.2) := by
              intro p q hpq
              have := blockPerm_injective hpq
              exact Prod.ext this.1 this.2
            have hsum_bp : (∑ z : Perm (a + b), F z) =
                ∑ p : Perm a × Perm b, F (blockPerm p.1 p.2) := by
              rw [← Finset.sum_subset (Finset.subset_univ
                (Finset.univ.image fun p : Perm a × Perm b => blockPerm p.1 p.2))]
              · rw [Finset.sum_image (fun p _ q _ h => hinj_bp h)]
              · intro z _ hz_not
                apply hzero_nonblock
                intro p hp
                exact hz_not (Finset.mem_image.mpr ⟨p, Finset.mem_univ _, hp⟩)
            rw [hsum_bp]
            refine Finset.sum_congr rfl fun p _ => ?_
            dsimp only [F]
            by_cases hp : p = (u₁, v₁)
            · subst hp
              rw [if_neg (not_not.mpr rfl), if_neg (not_not.mpr rfl)]
            · have hp_ab : blockPerm p.1 p.2 ≠ blockPerm u₁ v₁ := by
                intro hbp
                exact hp (hinj_bp hbp)
              rw [if_pos hp_ab, if_pos hp, R_blockPerm hRab hRa hRb]
              by_cases h1 : BruhatLE (blockPerm u₁ v₁) (blockPerm p.1 p.2)
              · by_cases h2 : BruhatLE (blockPerm p.1 p.2) (blockPerm u₂ v₂)
                · have hwt1 : bruhatWeight (blockPerm u₁ v₁) < bruhatWeight (blockPerm p.1 p.2) :=
                    bruhatWeight_lt_of_bruhatLE_ne h1 hp_ab.symm
                  have hwt2 : bruhatWeight (blockPerm p.1 p.2) ≤ bruhatWeight (blockPerm u₂ v₂) :=
                    bruhatWeight_le_of_bruhatLE h2
                  have hwt_u12 : bruhatWeight (blockPerm u₁ v₁) ≤ bruhatWeight (blockPerm u₂ v₂) :=
                    bruhatWeight_le_of_bruhatLE hb_le
                  have hlt_m : bruhatWeight (blockPerm u₂ v₂) - bruhatWeight (blockPerm p.1 p.2) < m := by
                    omega
                  rw [ih _ hlt_m u₂ v₂ p.1 p.2 rfl]
                · rw [hKab.2.1 _ _ h2, mul_zero]
                  have hsplit : ¬ BruhatLE p.1 u₂ ∨ ¬ BruhatLE p.2 v₂ := by
                    by_contra hboth; push_neg at hboth
                    exact h2 ((bruhatLE_blockPerm_iff p.1 u₂ p.2 v₂).mpr hboth)
                  rcases hsplit with hna | hnb
                  · rw [hKa.2.1 _ _ hna, zero_mul, mul_zero]
                  · rw [hKb.2.1 _ _ hnb, mul_zero, mul_zero]
              · have hsplit : ¬ BruhatLE u₁ p.1 ∨ ¬ BruhatLE v₁ p.2 := by
                  by_contra hboth; push_neg at hboth
                  exact h1 ((bruhatLE_blockPerm_iff u₁ p.1 v₁ p.2).mpr hboth)
                rcases hsplit with hna | hnb
                · rw [hRa.2.1 _ _ hna, zero_mul, zero_mul, zero_mul]
                · rw [hRb.2.1 _ _ hnb, mul_zero, zero_mul, zero_mul]
          have hrhs_prod : (Ka u₁ u₂ * Kb v₁ v₂) +
              (∑ p : Perm a × Perm b, if p ≠ (u₁, v₁) then
                Ra u₁ p.1 * Rb v₁ p.2 * (Ka p.1 u₂ * Kb p.2 v₂) else 0) =
              (∑ z₁ : Perm a, Ra u₁ z₁ * Ka z₁ u₂) * (∑ z₂ : Perm b, Rb v₁ z₂ * Kb z₂ v₂) := by
            have hpair : (∑ p : Perm a × Perm b, Ra u₁ p.1 * Rb v₁ p.2 * (Ka p.1 u₂ * Kb p.2 v₂)) =
                (∑ z₁ : Perm a, Ra u₁ z₁ * Ka z₁ u₂) * (∑ z₂ : Perm b, Rb v₁ z₂ * Kb z₂ v₂) := by
              rw [Fintype.sum_prod_type, Finset.sum_mul]
              refine Finset.sum_congr rfl fun z₁ _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun z₂ _ => ?_
              ring
            rw [← hpair, ← Finset.sum_erase_add (Finset.univ : Finset (Perm a × Perm b))
              (fun p => Ra u₁ p.1 * Rb v₁ p.2 * (Ka p.1 u₂ * Kb p.2 v₂)) (Finset.mem_univ (u₁, v₁))]
            rw [hRa.1, hRb.1, mul_one, one_mul, add_comm]
            congr 1
            rw [← Finset.sum_filter]
            refine Finset.sum_congr ?_ fun _ _ => rfl
            ext p
            simp [Finset.mem_erase, Finset.mem_filter, ne_eq]
          have hinv_a := kl_inv_le hKa hu
          have hinv_b := kl_inv_le hKb hv
          have hd_split : inversionCount (blockPerm u₂ v₂) - inversionCount (blockPerm u₁ v₁) =
              (inversionCount u₂ - inversionCount u₁) + (inversionCount v₂ - inversionCount v₁) := by
            rw [inversionCount_blockPerm, inversionCount_blockPerm]
            omega
          have hrev_prod : reverseAt (inversionCount (blockPerm u₂ v₂) - inversionCount (blockPerm u₁ v₁))
              (Ka u₁ u₂ * Kb v₁ v₂) =
              (∑ z₁ : Perm a, Ra u₁ z₁ * Ka z₁ u₂) * (∑ z₂ : Perm b, Rb v₁ z₂ * Kb z₂ v₂) := by
            rw [hd_split, reverseAt_mul (kl_deg_le hKa hu) (kl_deg_le hKb hv),
              kl_rel hRa hKa hu, kl_rel hRb hKb hv]
          have hdeg_prod : 2 * (Ka u₁ u₂ * Kb v₁ v₂).natDegree <
              inversionCount (blockPerm u₂ v₂) - inversionCount (blockPerm u₁ v₁) := by
            rw [hd_split]
            have hmul_le : (Ka u₁ u₂ * Kb v₁ v₂).natDegree ≤ (Ka u₁ u₂).natDegree + (Kb v₁ v₂).natDegree :=
              Polynomial.natDegree_mul_le
            by_cases hua : u₁ = u₂
            · subst hua
              have hvb : v₁ ≠ v₂ := fun h => heq ⟨rfl, h⟩
              have hda : (Ka u₁ u₁).natDegree = 0 := by rw [hKa.1, Polynomial.natDegree_one]
              have hdb := (hKb.2.2 v₁ v₂ hv hvb).1
              dsimp only at hdb
              omega
            · by_cases hvb : v₁ = v₂
              · subst hvb
                have hda := (hKa.2.2 u₁ u₂ hu hua).1
                have hdb : (Kb v₁ v₁).natDegree = 0 := by rw [hKb.1, Polynomial.natDegree_one]
                dsimp only at hda
                omega
              · have hda := (hKa.2.2 u₁ u₂ hu hua).1
                have hdb := (hKb.2.2 v₁ v₂ hv hvb).1
                dsimp only at hda hdb
                omega
          have heq_sub : reverseAt (inversionCount (blockPerm u₂ v₂) - inversionCount (blockPerm u₁ v₁))
                (Kab (blockPerm u₁ v₁) (blockPerm u₂ v₂)) -
                Kab (blockPerm u₁ v₁) (blockPerm u₂ v₂) =
              reverseAt (inversionCount (blockPerm u₂ v₂) - inversionCount (blockPerm u₁ v₁))
                (Ka u₁ u₂ * Kb v₁ v₂) -
                Ka u₁ u₂ * Kb v₁ v₂ := by
            rw [hkl.2, hsum_eq, htail, ← hrhs_prod, hrev_prod]
            ring
          exact reverseAt_eq_of_sub_eq hdeg_ab hdeg_prod heq_sub
      · have hsplit : ¬ BruhatLE u₁ u₂ ∨ ¬ BruhatLE v₁ v₂ := by
          by_contra hboth
          push_neg at hboth
          exact hb_le ((bruhatLE_blockPerm_iff u₁ u₂ v₁ v₂).mpr hboth)
        rw [hKab.2.1 _ _ hb_le]
        rcases hsplit with hna | hnb
        · rw [hKa.2.1 _ _ hna, zero_mul]
        · rw [hKb.2.1 _ _ hnb, mul_zero]
  exact hmain _ u₂ v₂ u₁ v₁ rfl

/-! ### Section 2: Generalized Hecke operators, relations, and Matsumoto's theorem -/

private abbrev ColorWordC (n C : ℕ) := Fin n → Fin C

private noncomputable def heckeStepC {n C : ℕ} (step : Fin n × Fin n) :
    Matrix (ColorWordC n C) (ColorWordC n C) (Polynomial ℤ) :=
  fun target source =>
    let swapped := source ∘ Equiv.swap step.1 step.2
    if source step.1 = source step.2 then
      if target = source then Polynomial.X else 0
    else if source step.1 < source step.2 then
      if target = swapped then 1 else 0
    else
      (if target = swapped then Polynomial.X else 0) +
        (if target = source then Polynomial.X - 1 else 0)

private lemma heckeStepC_eq_heckeStep {n : ℕ} (step : Fin n × Fin n) :
    heckeStepC (C := n) step = heckeStep step := by
  ext target source
  unfold heckeStepC heckeStep
  dsimp only
  split_ifs <;> rfl

private lemma comp_swap_ne_self {n C : ℕ} {c : ColorWordC n C} {i j : Fin n}
    (hne : c i ≠ c j) : c ∘ Equiv.swap i j ≠ c := by
  intro heq
  have := congrFun heq i
  simp only [Function.comp_apply, Equiv.swap_apply_left] at this
  exact hne this.symm

private lemma mul_heckeStepC_apply {n C : ℕ}
    (M : Matrix (ColorWordC n C) (ColorWordC n C) (Polynomial ℤ))
    (step : Fin n × Fin n) (t c : ColorWordC n C) :
    (M * heckeStepC step) t c =
      if c step.1 = c step.2 then M t c * Polynomial.X
      else if c step.1 < c step.2 then M t (c ∘ Equiv.swap step.1 step.2)
      else M t (c ∘ Equiv.swap step.1 step.2) * Polynomial.X + M t c * (Polynomial.X - 1) := by
  rw [Matrix.mul_apply]
  unfold heckeStepC
  dsimp only
  by_cases heq : c step.1 = c step.2
  · rw [if_pos heq]
    have hcongr : ∀ u : ColorWordC n C,
        M t u * (if c step.1 = c step.2 then (if u = c then Polynomial.X else 0)
          else if c step.1 < c step.2 then (if u = c ∘ Equiv.swap step.1 step.2 then 1 else 0)
          else (if u = c ∘ Equiv.swap step.1 step.2 then Polynomial.X else 0) +
            (if u = c then Polynomial.X - 1 else 0)) =
        if u = c then M t c * Polynomial.X else 0 := by
      intro u
      rw [if_pos heq]
      split_ifs with h
      · subst h; rfl
      · exact mul_zero _
    simp_rw [hcongr]
    simp
  · rw [if_neg heq]
    by_cases hlt : c step.1 < c step.2
    · rw [if_pos hlt]
      have hcongr : ∀ u : ColorWordC n C,
          M t u * (if c step.1 = c step.2 then (if u = c then Polynomial.X else 0)
            else if c step.1 < c step.2 then (if u = c ∘ Equiv.swap step.1 step.2 then 1 else 0)
            else (if u = c ∘ Equiv.swap step.1 step.2 then Polynomial.X else 0) +
              (if u = c then Polynomial.X - 1 else 0)) =
          if u = c ∘ Equiv.swap step.1 step.2 then M t (c ∘ Equiv.swap step.1 step.2) else 0 := by
        intro u
        rw [if_neg heq, if_pos hlt]
        split_ifs with h
        · subst h; exact mul_one _
        · exact mul_zero _
      simp_rw [hcongr]
      simp
    · rw [if_neg hlt]
      have hne_sw : c ∘ Equiv.swap step.1 step.2 ≠ c := comp_swap_ne_self heq
      have hcongr : ∀ u : ColorWordC n C,
          M t u * (if c step.1 = c step.2 then (if u = c then Polynomial.X else 0)
            else if c step.1 < c step.2 then (if u = c ∘ Equiv.swap step.1 step.2 then 1 else 0)
            else (if u = c ∘ Equiv.swap step.1 step.2 then Polynomial.X else 0) +
              (if u = c then Polynomial.X - 1 else 0)) =
          (if u = c ∘ Equiv.swap step.1 step.2 then M t (c ∘ Equiv.swap step.1 step.2) * Polynomial.X else 0) +
          (if u = c then M t c * (Polynomial.X - 1) else 0) := by
        intro u
        rw [if_neg heq, if_neg hlt]
        by_cases h1 : u = c ∘ Equiv.swap step.1 step.2
        · subst h1
          rw [if_pos rfl, if_neg hne_sw, if_pos rfl, if_neg hne_sw, add_zero, add_zero]
        · rw [if_neg h1, if_neg h1, zero_add, zero_add]
          by_cases h2 : u = c
          · subst h2; rw [if_pos rfl, if_pos rfl]
          · rw [if_neg h2, if_neg h2, mul_zero]
      simp_rw [hcongr]
      rw [Finset.sum_add_distrib]
      simp

private lemma heckeStepC_sq {n C : ℕ} (step : Fin n × Fin n) (hne : step.1 ≠ step.2) :
    heckeStepC (C := C) step * heckeStepC step =
      (Polynomial.X - 1) • heckeStepC step + Polynomial.X • (1 : Matrix (ColorWordC n C) _ _) := by
  ext t c
  rw [mul_heckeStepC_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.smul_apply,
    Matrix.one_apply, smul_eq_mul, smul_eq_mul]
  have hs2 : (c ∘ Equiv.swap step.1 step.2) ∘ Equiv.swap step.1 step.2 = c := by
    ext x; simp [Function.comp_apply]
  have hs1 : (c ∘ Equiv.swap step.1 step.2) step.1 = c step.2 := by simp
  have hs2' : (c ∘ Equiv.swap step.1 step.2) step.2 = c step.1 := by simp
  by_cases heq : c step.1 = c step.2
  · rw [if_pos heq]
    unfold heckeStepC
    dsimp only
    rw [if_pos heq]
    split_ifs <;> ring
  · have hne' : c step.2 ≠ c step.1 := Ne.symm heq
    by_cases hlt : c step.1 < c step.2
    · rw [if_neg heq, if_pos hlt]
      unfold heckeStepC
      dsimp only
      rw [hs1, hs2', hs2, if_neg hne', if_neg (not_lt.mpr hlt.le), if_neg heq, if_pos hlt]
      by_cases htc : t = c <;> by_cases hts : t = c ∘ Equiv.swap step.1 step.2 <;>
        simp [htc, hts] <;> ring
    · have hgt : c step.2 < c step.1 := lt_of_le_of_ne (not_lt.mp hlt) hne'
      rw [if_neg heq, if_neg hlt]
      unfold heckeStepC
      dsimp only
      rw [hs1, hs2', hs2, if_neg hne', if_pos hgt, if_neg heq, if_neg hlt]
      by_cases htc : t = c <;> by_cases hts : t = c ∘ Equiv.swap step.1 step.2 <;>
        simp [htc, hts] <;> ring

private lemma heckeStepC_comm {n C : ℕ} (s₁ s₂ : Fin n × Fin n)
    (h11 : s₁.1 ≠ s₂.1) (h12 : s₁.1 ≠ s₂.2) (h21 : s₁.2 ≠ s₂.1) (h22 : s₁.2 ≠ s₂.2) :
    heckeStepC (C := C) s₁ * heckeStepC s₂ = heckeStepC s₂ * heckeStepC s₁ := by
  ext t c
  rw [mul_heckeStepC_apply, mul_heckeStepC_apply]
  have hcomm : (c ∘ Equiv.swap s₁.1 s₁.2) ∘ Equiv.swap s₂.1 s₂.2 =
      (c ∘ Equiv.swap s₂.1 s₂.2) ∘ Equiv.swap s₁.1 s₁.2 := by
    ext x
    simp only [Function.comp_apply, Equiv.swap_apply_def]
    split_ifs <;> simp_all
  have h₁_at_21 : (c ∘ Equiv.swap s₂.1 s₂.2) s₁.1 = c s₁.1 := by
    simp [Equiv.swap_apply_of_ne_of_ne h11 h12]
  have h₁_at_22 : (c ∘ Equiv.swap s₂.1 s₂.2) s₁.2 = c s₁.2 := by
    simp [Equiv.swap_apply_of_ne_of_ne h21 h22]
  have h₂_at_11 : (c ∘ Equiv.swap s₁.1 s₁.2) s₂.1 = c s₂.1 := by
    simp [Equiv.swap_apply_of_ne_of_ne h11.symm h21.symm]
  have h₂_at_12 : (c ∘ Equiv.swap s₁.1 s₁.2) s₂.2 = c s₂.2 := by
    simp [Equiv.swap_apply_of_ne_of_ne h12.symm h22.symm]
  unfold heckeStepC
  dsimp only
  simp only [h₁_at_21, h₁_at_22, h₂_at_11, h₂_at_12, hcomm]
  have hlt_simp : ∀ {x y : Fin C}, x < y →
      (x = y ↔ False) ∧ (y = x ↔ False) ∧ (x < y ↔ True) ∧ (y < x ↔ False) :=
    fun h => ⟨iff_false_intro (ne_of_lt h), iff_false_intro (ne_of_gt h),
      iff_true_intro h, iff_false_intro (not_lt_of_gt h)⟩
  have heq_simp : ∀ {x y : Fin C}, x = y →
      (x = y ↔ True) ∧ (y = x ↔ True) ∧ (x < y ↔ False) ∧ (y < x ↔ False) :=
    fun h => ⟨iff_true_intro h, iff_true_intro h.symm,
      iff_false_intro (h ▸ lt_irrefl _), iff_false_intro (h ▸ lt_irrefl _)⟩
  rcases lt_trichotomy (c s₁.1) (c s₁.2) with h1 | h1 | h1 <;>
    rcases lt_trichotomy (c s₂.1) (c s₂.2) with h2 | h2 | h2
  · have p1 := hlt_simp h1; have p2 := hlt_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring
  · have p1 := hlt_simp h1; have p2 := heq_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring
  · have p1 := hlt_simp h1; have p2 := hlt_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring
  · have p1 := heq_simp h1; have p2 := hlt_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring
  · have p1 := heq_simp h1; have p2 := heq_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring
  · have p1 := heq_simp h1; have p2 := hlt_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring
  · have p1 := hlt_simp h1; have p2 := hlt_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring
  · have p1 := hlt_simp h1; have p2 := heq_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring
  · have p1 := hlt_simp h1; have p2 := hlt_simp h2
    simp only [p1.1, p1.2.1, p1.2.2.1, p1.2.2.2, p2.1, p2.2.1, p2.2.2.1, p2.2.2.2,
      ite_true, ite_false]; split_ifs <;> ring

private lemma heckeStepC_braid_aux {n C : ℕ}
    (M : Matrix (ColorWordC n C) (ColorWordC n C) (Polynomial ℤ))
    (i j k : Fin n) (hij : i ≠ j) (hjk : j ≠ k) (hik : i ≠ k) (t c : ColorWordC n C) :
    ((M * heckeStepC (i, j)) * heckeStepC (j, k) * heckeStepC (i, j)) t c =
      ((M * heckeStepC (j, k)) * heckeStepC (i, j) * heckeStepC (j, k)) t c := by
  have stepL := mul_heckeStepC_apply ((M * heckeStepC (i, j)) * heckeStepC (j, k)) (i, j) t c
  have stepR := mul_heckeStepC_apply ((M * heckeStepC (j, k)) * heckeStepC (i, j)) (j, k) t c
  rw [stepL, stepR]
  simp only [mul_heckeStepC_apply, Function.comp_assoc]
  have hs_123 : c ∘ Equiv.swap i j ∘ Equiv.swap j k ∘ Equiv.swap i j =
      c ∘ Equiv.swap j k ∘ Equiv.swap i j ∘ Equiv.swap j k := by
    ext x
    simp only [Function.comp_apply, Equiv.swap_apply_def]
    split_ifs <;> simp_all
  have h12_i : (c ∘ Equiv.swap i j) i = c j := by simp
  have h12_j : (c ∘ Equiv.swap i j) j = c i := by simp
  have h12_k : (c ∘ Equiv.swap i j) k = c k := by
    simp [Equiv.swap_apply_of_ne_of_ne hik.symm hjk.symm]
  have h23_i : (c ∘ Equiv.swap j k) i = c i := by
    simp [Equiv.swap_apply_of_ne_of_ne hij hik]
  have h23_j : (c ∘ Equiv.swap j k) j = c k := by simp
  have h23_k : (c ∘ Equiv.swap j k) k = c j := by simp
  have h12_23_i : (c ∘ Equiv.swap i j ∘ Equiv.swap j k) i = c j := by
    simp [Function.comp_apply, Equiv.swap_apply_of_ne_of_ne hij hik]
  have h12_23_j : (c ∘ Equiv.swap i j ∘ Equiv.swap j k) j = c k := by
    simp [Function.comp_apply, Equiv.swap_apply_of_ne_of_ne hik.symm hjk.symm]
  have h23_12_j : (c ∘ Equiv.swap j k ∘ Equiv.swap i j) j = c i := by
    simp [Function.comp_apply, Equiv.swap_apply_of_ne_of_ne hij hik]
  have h23_12_k : (c ∘ Equiv.swap j k ∘ Equiv.swap i j) k = c j := by
    simp [Function.comp_apply, Equiv.swap_apply_of_ne_of_ne hik.symm hjk.symm]
  have h12_12 : c ∘ Equiv.swap i j ∘ Equiv.swap i j = c := by ext x; simp
  have h23_23 : c ∘ Equiv.swap j k ∘ Equiv.swap j k = c := by ext x; simp
  simp only [h12_i, h12_j, h12_k, h23_i, h23_j, h23_k,
    h12_23_i, h12_23_j, h23_12_j, h23_12_k, h12_12, h23_23, hs_123]
  have hlt_simp : ∀ {x y : Fin C}, x < y →
      (x = y ↔ False) ∧ (y = x ↔ False) ∧ (x < y ↔ True) ∧ (y < x ↔ False) :=
    fun h => ⟨iff_false_intro (ne_of_lt h), iff_false_intro (ne_of_gt h),
      iff_true_intro h, iff_false_intro (not_lt_of_gt h)⟩
  have heq_simp : ∀ {x y : Fin C}, x = y →
      (x = y ↔ True) ∧ (y = x ↔ True) ∧ (x < y ↔ False) ∧ (y < x ↔ False) :=
    fun h => ⟨iff_true_intro h, iff_true_intro h.symm,
      iff_false_intro (h ▸ lt_irrefl _), iff_false_intro (h ▸ lt_irrefl _)⟩
  rcases lt_trichotomy (c i) (c j) with h1 | h1 | h1 <;>
    rcases lt_trichotomy (c j) (c k) with h2 | h2 | h2
  · have h3 : c i < c k := lt_trans h1 h2
    have s1 := hlt_simp h1; have s2 := hlt_simp h2; have s3 := hlt_simp h3
    simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
      s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
  · have h3 : c i < c k := h2 ▸ h1
    have s1 := hlt_simp h1; have s2 := heq_simp h2; have s3 := hlt_simp h3
    simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
      s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
  · rcases lt_trichotomy (c i) (c k) with h3 | h3 | h3
    · have s1 := hlt_simp h1; have s2 := hlt_simp h2; have s3 := hlt_simp h3
      simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
        s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
    · have s1 := hlt_simp h1; have s2 := hlt_simp h2; have s3 := heq_simp h3
      simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
        s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
    · have s1 := hlt_simp h1; have s2 := hlt_simp h2; have s3 := hlt_simp h3
      simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
        s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
  · have h3 : c i < c k := h1.symm ▸ h2
    have s1 := heq_simp h1; have s2 := hlt_simp h2; have s3 := hlt_simp h3
    simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
      s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
  · have h3 : c i = c k := h1.trans h2
    have s1 := heq_simp h1; have s2 := heq_simp h2; have s3 := heq_simp h3
    simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
      s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
  · have h3 : c k < c i := h1.symm ▸ h2
    have s1 := heq_simp h1; have s2 := hlt_simp h2; have s3 := hlt_simp h3
    simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
      s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
  · rcases lt_trichotomy (c i) (c k) with h3 | h3 | h3
    · have s1 := hlt_simp h1; have s2 := hlt_simp h2; have s3 := hlt_simp h3
      simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
        s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
    · have s1 := hlt_simp h1; have s2 := hlt_simp h2; have s3 := heq_simp h3
      simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
        s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
    · have s1 := hlt_simp h1; have s2 := hlt_simp h2; have s3 := hlt_simp h3
      simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
        s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
  · have h3 : c k < c i := h2 ▸ h1
    have s1 := hlt_simp h1; have s2 := heq_simp h2; have s3 := hlt_simp h3
    simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
      s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring
  · have h3 : c k < c i := lt_trans h2 h1
    have s1 := hlt_simp h1; have s2 := hlt_simp h2; have s3 := hlt_simp h3
    simp only [s1.1, s1.2.1, s1.2.2.1, s1.2.2.2, s2.1, s2.2.1, s2.2.2.1, s2.2.2.2,
      s3.1, s3.2.1, s3.2.2.1, s3.2.2.2, ite_true, ite_false]; ring

private lemma heckeStepC_braid {n C : ℕ} (i j k : Fin n) (hij : j.val = i.val + 1)
    (hjk : k.val = j.val + 1) :
    heckeStepC (C := C) (i, j) * heckeStepC (j, k) * heckeStepC (i, j) =
      heckeStepC (j, k) * heckeStepC (i, j) * heckeStepC (j, k) := by
  ext t c
  have h := heckeStepC_braid_aux (1 : Matrix (ColorWordC n C) _ _) i j k
    (by intro e; exact absurd (congrArg Fin.val e) (by omega))
    (by intro e; exact absurd (congrArg Fin.val e) (by omega))
    (by intro e; exact absurd (congrArg Fin.val e) (by omega)) t c
  simpa only [one_mul] using h

private lemma inversionCount_inv {n : ℕ} (w : Perm n) :
    inversionCount w⁻¹ = inversionCount w := by
  unfold inversionCount
  refine Finset.card_nbij' (fun ij => (w⁻¹ ij.2, w⁻¹ ij.1)) (fun ab => (w ab.2, w ab.1))
    ?_ ?_ ?_ ?_
  · intro ij hij
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hij ⊢
    exact ⟨hij.2, by simpa using hij.1⟩
  · intro ab hab
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hab ⊢
    exact ⟨hab.2, by simpa using hab.1⟩
  · intro ij _; ext <;> simp
  · intro ab _; ext <;> simp

private lemma inversionCount_mul_swap_asc {n : ℕ} (w : Perm n) (i j : Fin n)
    (hadj : j.val = i.val + 1) (hasc : w i < w j) :
    inversionCount w + 1 = inversionCount (w * Equiv.swap i j) := by
  let w' := w * Equiv.swap i j
  have hdesc : w' j < w' i := by
    simp [w', Equiv.Perm.mul_apply, hasc]
  have h := countAfterDescentSwap w' i j hadj hdesc
  have hw' : w' * Equiv.swap i j = w := by
    simp [w', mul_assoc]
  rwa [hw'] at h

private lemma inversionCount_mul_swap_cases {n : ℕ} (w : Perm n) (i j : Fin n)
    (hadj : j.val = i.val + 1) :
    (w i < w j → inversionCount (w * Equiv.swap i j) = inversionCount w + 1) ∧
    (w j < w i → inversionCount (w * Equiv.swap i j) + 1 = inversionCount w) := by
  constructor
  · intro h; exact (inversionCount_mul_swap_asc w i j hadj h).symm
  · intro h; exact countAfterDescentSwap w i j hadj h

private lemma inversionCount_swap_mul_cases {n : ℕ} (w : Perm n) (i j : Fin n)
    (hadj : j.val = i.val + 1) :
    (w⁻¹ i < w⁻¹ j → inversionCount (Equiv.swap i j * w) = inversionCount w + 1) ∧
    (w⁻¹ j < w⁻¹ i → inversionCount (Equiv.swap i j * w) + 1 = inversionCount w) := by
  have heq : (Equiv.swap i j * w)⁻¹ = w⁻¹ * Equiv.swap i j := by
    rw [mul_inv_rev, Equiv.swap_inv]
  constructor
  · intro h
    rw [← inversionCount_inv (Equiv.swap i j * w), heq, ← inversionCount_inv w]
    exact (inversionCount_mul_swap_cases w⁻¹ i j hadj).1 h
  · intro h
    rw [← inversionCount_inv (Equiv.swap i j * w), heq, ← inversionCount_inv w]
    exact (inversionCount_mul_swap_cases w⁻¹ i j hadj).2 h

private lemma inversionCount_prod_le_length {n : ℕ} (steps : AdjacentWord n)
    (hadj : ∀ step ∈ steps, step.2.val = step.1.val + 1) :
    inversionCount (steps.map fun step => Equiv.swap step.1 step.2).prod ≤ steps.length := by
  induction steps with
  | nil =>
    simp only [List.map_nil, List.prod_nil, List.length_nil]
    have hnot : ∀ a b : Fin n, ¬ (a < b ∧ b < a) := fun _ _ h => h.1.not_gt h.2
    simp [inversionCount, hnot]
  | cons st rest ih =>
    simp only [List.map_cons, List.prod_cons, List.length_cons]
    have hst := hadj st List.mem_cons_self
    have hrest := ih fun s hs => hadj s (List.mem_cons_of_mem st hs)
    let w := (rest.map fun step => Equiv.swap step.1 step.2).prod
    have hne : st.1 ≠ st.2 := fun h => absurd (congrArg Fin.val h) (by omega)
    rcases lt_or_gt_of_ne (w⁻¹.injective.ne hne) with hlt | hgt
    · have hc := (inversionCount_swap_mul_cases w st.1 st.2 hst).1 hlt
      omega
    · have hc := (inversionCount_swap_mul_cases w st.1 st.2 hst).2 hgt
      omega

private noncomputable def heckeWordProd {n C : ℕ} (steps : AdjacentWord n) :
    Matrix (ColorWordC n C) (ColorWordC n C) (Polynomial ℤ) :=
  (steps.map (heckeStepC (C := C))).prod

private lemma reducedExpression_tail {n : ℕ} {w : Perm n} {step : Fin n × Fin n}
    {rest : AdjacentWord n} (hred : ReducedExpression w (step :: rest)) :
    ReducedExpression (Equiv.swap step.1 step.2 * w) rest ∧
      step.2.val = step.1.val + 1 ∧
      w⁻¹ step.2 < w⁻¹ step.1 ∧
      inversionCount (Equiv.swap step.1 step.2 * w) + 1 = inversionCount w := by
  rcases hred with ⟨hadj, hprod, hlen⟩
  have hst : step.2.val = step.1.val + 1 := hadj step List.mem_cons_self
  have hrest_adj : ∀ s ∈ rest, s.2.val = s.1.val + 1 :=
    fun s hs => hadj s (List.mem_cons_of_mem step hs)
  have hrest_prod : (rest.map fun s => Equiv.swap s.1 s.2).prod = Equiv.swap step.1 step.2 * w := by
    simp only [List.map_cons, List.prod_cons] at hprod
    rw [← hprod, ← mul_assoc, Equiv.swap_mul_self, one_mul]
  have hle := inversionCount_prod_le_length rest hrest_adj
  rw [hrest_prod] at hle
  simp only [List.length_cons] at hlen
  have hne : w⁻¹ step.1 ≠ w⁻¹ step.2 := by
    intro h
    exact absurd (congrArg Fin.val (w⁻¹.injective h)) (by omega)
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hc := (inversionCount_swap_mul_cases w step.1 step.2 hst).1 hlt
    omega
  · have hc := (inversionCount_swap_mul_cases w step.1 step.2 hst).2 hgt
    exact ⟨⟨hrest_adj, hrest_prod, by omega⟩, hst, hgt, hc⟩

private lemma inversionCount_one {n : ℕ} : inversionCount (1 : Perm n) = 0 := by
  have hnot : ∀ a b : Fin n, ¬ (a < b ∧ b < a) := fun _ _ h => h.1.not_gt h.2
  simp [inversionCount, hnot]

private lemma inversionCount_swap_adj {n : ℕ} (i j : Fin n) (hadj : j.val = i.val + 1) :
    inversionCount (Equiv.swap i j) = 1 := by
  have hlt : (1 : Perm n) i < (1 : Perm n) j := by
    simp only [Equiv.Perm.one_apply, Fin.lt_def]
    omega
  have hc := inversionCount_mul_swap_asc (1 : Perm n) i j hadj hlt
  simp only [one_mul, inversionCount_one, zero_add] at hc
  exact hc.symm

private lemma swap_mul_swap_comm {α : Type*} [DecidableEq α] {a b c d : α}
    (hac : a ≠ c) (had : a ≠ d) (hbc : b ≠ c) (hbd : b ≠ d) :
    Equiv.swap a b * Equiv.swap c d = Equiv.swap c d * Equiv.swap a b := by
  apply Equiv.ext
  intro x
  simp only [Equiv.Perm.mul_apply, Equiv.swap_apply_def]
  split_ifs <;> simp_all

private lemma heckeWordProd_eq_of_reduced {n C : ℕ} :
    ∀ d : ℕ, ∀ w : Perm n, inversionCount w = d →
      ∀ steps₁ steps₂ : AdjacentWord n,
        ReducedExpression w steps₁ → ReducedExpression w steps₂ →
        heckeWordProd (C := C) steps₁ = heckeWordProd (C := C) steps₂ := by
  intro d
  induction d using Nat.strong_induction_on with
  | h d ih =>
    intro w hd steps₁ steps₂ hr₁ hr₂
    cases steps₁ with
    | nil =>
      have hlen1 : inversionCount w = 0 := hr₁.2.2.symm
      have hlen2 : steps₂.length = 0 := by rw [hr₂.2.2, hlen1]
      rw [List.length_eq_zero_iff.mp hlen2]
    | cons st₁ rest₁ =>
      cases steps₂ with
      | nil =>
        have hlen2 : inversionCount w = 0 := hr₂.2.2.symm
        have hlen1 : (st₁ :: rest₁).length = 0 := by rw [hr₁.2.2, hlen2]
        simp at hlen1
      | cons st₂ rest₂ =>
        rcases st₁ with ⟨i₁, j₁⟩
        rcases st₂ with ⟨i₂, j₂⟩
        obtain ⟨hru, hst₁, hinv₁, hcnt₁⟩ := reducedExpression_tail hr₁
        obtain ⟨hrv, hst₂, hinv₂, hcnt₂⟩ := reducedExpression_tail hr₂
        dsimp only at hru hst₁ hinv₁ hcnt₁ hrv hst₂ hinv₂ hcnt₂
        let u := Equiv.swap i₁ j₁ * w
        let v := Equiv.swap i₂ j₂ * w
        have hdu : inversionCount u < d := by omega
        have hdv : inversionCount v < d := by omega
        rcases lt_trichotomy i₁.val i₂.val with hlt | heq | hgt
        · by_cases hgap : j₁.val = i₂.val
          · have hk : j₂.val = j₁.val + 1 := hst₂.trans (congrArg (· + 1) hgap.symm)
            have hj_eq : j₁ = i₂ := Fin.ext hgap
            have hni_i2 : i₁ ≠ i₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have hni_j2 : i₁ ≠ j₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have hnj1_j2 : j₁ ≠ j₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have hu_inv : u⁻¹ j₂ < u⁻¹ i₂ := by
              have huinv : u⁻¹ = w⁻¹ * Equiv.swap i₁ j₁ := by
                simp only [u, mul_inv_rev, Equiv.swap_inv]
              rw [huinv, Equiv.Perm.mul_apply, Equiv.Perm.mul_apply, ← hj_eq]
              have hsw2 : Equiv.swap i₁ j₁ j₂ = j₂ :=
                Equiv.swap_apply_of_ne_of_ne hni_j2 hnj1_j2.symm
              rw [hsw2, Equiv.swap_apply_right]
              exact lt_trans (by rw [hj_eq]; exact hinv₂) hinv₁
            let u₂ := Equiv.swap i₂ j₂ * u
            have hcnt_u2 : inversionCount u₂ + 1 = inversionCount u :=
              (inversionCount_swap_mul_cases u i₂ j₂ hst₂).2 hu_inv
            have hu2_inv : u₂⁻¹ j₁ < u₂⁻¹ i₁ := by
              have hu2inv : u₂⁻¹ = (w⁻¹ * Equiv.swap i₁ j₁) * Equiv.swap i₂ j₂ := by
                simp only [u₂, u, mul_inv_rev, Equiv.swap_inv, mul_assoc]
              rw [hu2inv, Equiv.Perm.mul_apply, Equiv.Perm.mul_apply,
                Equiv.Perm.mul_apply, Equiv.Perm.mul_apply]
              have h1 : Equiv.swap i₂ j₂ j₁ = j₂ := by rw [hj_eq, Equiv.swap_apply_left]
              have h2 : Equiv.swap i₁ j₁ j₂ = j₂ :=
                Equiv.swap_apply_of_ne_of_ne hni_j2 hnj1_j2.symm
              have h3 : Equiv.swap i₂ j₂ i₁ = i₁ :=
                Equiv.swap_apply_of_ne_of_ne hni_i2 hni_j2
              rw [h1, h2, h3, Equiv.swap_apply_left, hj_eq]
              exact hinv₂
            let z := Equiv.swap i₁ j₁ * u₂
            have hcnt_z : inversionCount z + 1 = inversionCount u₂ :=
              (inversionCount_swap_mul_cases u₂ i₁ j₁ hst₁).2 hu2_inv
            obtain ⟨stepsz, hrz⟩ := allReducedExpressions z
            have hbraid_perm : Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁ =
                Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂ := by
              rw [← hj_eq]
              apply Equiv.ext
              intro x
              simp only [Equiv.Perm.mul_apply, Equiv.swap_apply_def]
              have h12 : i₁ ≠ j₁ := fun h => absurd (congrArg Fin.val h) (by omega)
              have h23 : j₁ ≠ j₂ := hnj1_j2
              have h13 : i₁ ≠ j₂ := hni_j2
              split_ifs <;> simp_all
            have hru' : ReducedExpression u ((i₂, j₂) :: (i₁, j₁) :: stepsz) := by
              refine ⟨fun s hs => ?_, ?_, ?_⟩
              · rcases List.mem_cons.mp hs with rfl | hs
                · exact hst₂
                · rcases List.mem_cons.mp hs with rfl | hs
                  · exact hst₁
                  · exact hrz.1 s hs
              · simp only [List.map_cons, List.prod_cons, hrz.2.1, z, u₂, ← mul_assoc,
                  Equiv.swap_mul_self, one_mul]
              · simp only [List.length_cons, hrz.2.2]
                omega
            have hrv' : ReducedExpression v ((i₁, j₁) :: (i₂, j₂) :: stepsz) := by
              refine ⟨fun s hs => ?_, ?_, ?_⟩
              · rcases List.mem_cons.mp hs with rfl | hs
                · exact hst₁
                · rcases List.mem_cons.mp hs with rfl | hs
                  · exact hst₂
                  · exact hrz.1 s hs
              · simp only [List.map_cons, List.prod_cons, hrz.2.1, z, u₂, u]
                calc
                  Equiv.swap i₁ j₁ * (Equiv.swap i₂ j₂ * (Equiv.swap i₁ j₁ *
                      (Equiv.swap i₂ j₂ * (Equiv.swap i₁ j₁ * w))))
                      = (Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁) *
                          (Equiv.swap i₂ j₂ * (Equiv.swap i₁ j₁ * w)) := by
                          simp only [mul_assoc]
                  _ = (Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂) *
                        (Equiv.swap i₂ j₂ * (Equiv.swap i₁ j₁ * w)) := by
                        rw [hbraid_perm]
                  _ = Equiv.swap i₂ j₂ * w := by
                        simp only [mul_assoc, Equiv.swap_mul_self, one_mul, mul_one]
                        rw [← mul_assoc (Equiv.swap i₁ j₁), Equiv.swap_mul_self, one_mul]
              · simp only [List.length_cons, hrz.2.2]
                omega
            have heq1 := ih _ hdu u rfl rest₁ ((i₂, j₂) :: (i₁, j₁) :: stepsz) hru hru'
            have heq2 := ih _ hdv v rfl rest₂ ((i₁, j₁) :: (i₂, j₂) :: stepsz) hrv hrv'
            simp only [heckeWordProd, List.map_cons, List.prod_cons] at heq1 heq2 ⊢
            rw [heq1, heq2, ← mul_assoc, ← mul_assoc, ← mul_assoc, ← mul_assoc]
            congr 1
            rw [← hj_eq]
            exact heckeStepC_braid i₁ j₁ j₂ hst₁ hk
          · have h11 : i₁ ≠ i₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have h12 : i₁ ≠ j₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have h21 : j₁ ≠ i₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have h22 : j₁ ≠ j₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have hu_inv : u⁻¹ j₂ < u⁻¹ i₂ := by
              have huinv : u⁻¹ = w⁻¹ * Equiv.swap i₁ j₁ := by
                simp only [u, mul_inv_rev, Equiv.swap_inv]
              rw [huinv, Equiv.Perm.mul_apply, Equiv.Perm.mul_apply,
                Equiv.swap_apply_of_ne_of_ne h12.symm h22.symm,
                Equiv.swap_apply_of_ne_of_ne h11.symm h21.symm]
              exact hinv₂
            let z := Equiv.swap i₂ j₂ * u
            have hcnt_z : inversionCount z + 1 = inversionCount u :=
              (inversionCount_swap_mul_cases u i₂ j₂ hst₂).2 hu_inv
            obtain ⟨stepsz, hrz⟩ := allReducedExpressions z
            have hcomm_perm : Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂ =
                Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁ :=
              swap_mul_swap_comm h11 h12 h21 h22
            have hru' : ReducedExpression u ((i₂, j₂) :: stepsz) :=
              ⟨fun s hs => (List.mem_cons.mp hs).elim (fun h => by rw [h]; exact hst₂) (hrz.1 s),
                by simp only [List.map_cons, List.prod_cons, hrz.2.1, z, ← mul_assoc,
                  Equiv.swap_mul_self, one_mul],
                by simp only [List.length_cons, hrz.2.2]; omega⟩
            have hrv' : ReducedExpression v ((i₁, j₁) :: stepsz) := by
              refine ⟨fun s hs => (List.mem_cons.mp hs).elim (fun h => by rw [h]; exact hst₁) (hrz.1 s), ?_, ?_⟩
              · simp only [List.map_cons, List.prod_cons, hrz.2.1, z, u, ← mul_assoc, hcomm_perm]
                simp only [mul_assoc, Equiv.swap_mul_self, one_mul]
                rw [← mul_assoc (Equiv.swap i₁ j₁), Equiv.swap_mul_self, one_mul]
              · simp only [List.length_cons, hrz.2.2]; omega
            have heq1 := ih _ hdu u rfl rest₁ ((i₂, j₂) :: stepsz) hru hru'
            have heq2 := ih _ hdv v rfl rest₂ ((i₁, j₁) :: stepsz) hrv hrv'
            simp only [heckeWordProd, List.map_cons, List.prod_cons] at heq1 heq2 ⊢
            rw [heq1, heq2, ← mul_assoc, ← mul_assoc, heckeStepC_comm (i₁, j₁) (i₂, j₂) h11 h12 h21 h22]
        · have hi_eq : i₁ = i₂ := Fin.ext heq
          have hj_eq : j₁ = j₂ := Fin.ext (by omega)
          subst hi_eq hj_eq
          have heq1 := ih _ hdu u rfl rest₁ rest₂ hru hrv
          simp only [heckeWordProd, List.map_cons, List.prod_cons]
          rw [heq1]
        · by_cases hgap : j₂.val = i₁.val
          · have hk : j₁.val = j₂.val + 1 := hst₁.trans (congrArg (· + 1) hgap.symm)
            have hj_eq : j₂ = i₁ := Fin.ext hgap
            have hni2_i1 : i₂ ≠ i₁ := fun h => absurd (congrArg Fin.val h) (by omega)
            have hni2_j1 : i₂ ≠ j₁ := fun h => absurd (congrArg Fin.val h) (by omega)
            have hnj2_j1 : j₂ ≠ j₁ := fun h => absurd (congrArg Fin.val h) (by omega)
            have hv_inv : v⁻¹ j₁ < v⁻¹ i₁ := by
              have hvinv : v⁻¹ = w⁻¹ * Equiv.swap i₂ j₂ := by
                simp only [v, mul_inv_rev, Equiv.swap_inv]
              rw [hvinv, Equiv.Perm.mul_apply, Equiv.Perm.mul_apply, ← hj_eq]
              have hsw2 : Equiv.swap i₂ j₂ j₁ = j₁ :=
                Equiv.swap_apply_of_ne_of_ne hni2_j1 hnj2_j1
              rw [hsw2, Equiv.swap_apply_right]
              exact lt_trans (by rw [hj_eq]; exact hinv₁) hinv₂
            let v₂ := Equiv.swap i₁ j₁ * v
            have hcnt_v2 : inversionCount v₂ + 1 = inversionCount v :=
              (inversionCount_swap_mul_cases v i₁ j₁ hst₁).2 hv_inv
            have hv2_inv : v₂⁻¹ j₂ < v₂⁻¹ i₂ := by
              have hv2inv : v₂⁻¹ = (w⁻¹ * Equiv.swap i₂ j₂) * Equiv.swap i₁ j₁ := by
                simp only [v₂, v, mul_inv_rev, Equiv.swap_inv, mul_assoc]
              rw [hv2inv, Equiv.Perm.mul_apply, Equiv.Perm.mul_apply,
                Equiv.Perm.mul_apply, Equiv.Perm.mul_apply]
              have h1 : Equiv.swap i₁ j₁ j₂ = j₁ := by rw [hj_eq, Equiv.swap_apply_left]
              have h2 : Equiv.swap i₂ j₂ j₁ = j₁ :=
                Equiv.swap_apply_of_ne_of_ne hni2_j1 hnj2_j1
              have h3 : Equiv.swap i₁ j₁ i₂ = i₂ :=
                Equiv.swap_apply_of_ne_of_ne hni2_i1.symm hni2_j1.symm
              rw [h1, h2, h3, Equiv.swap_apply_left, hj_eq]
              exact hinv₁
            let z := Equiv.swap i₂ j₂ * v₂
            have hcnt_z : inversionCount z + 1 = inversionCount v₂ :=
              (inversionCount_swap_mul_cases v₂ i₂ j₂ hst₂).2 hv2_inv
            obtain ⟨stepsz, hrz⟩ := allReducedExpressions z
            have hbraid_perm : Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂ =
                Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁ := by
              rw [← hj_eq]
              apply Equiv.ext
              intro x
              simp only [Equiv.Perm.mul_apply, Equiv.swap_apply_def]
              have h12 : i₂ ≠ j₂ := fun h => absurd (congrArg Fin.val h) (by omega)
              have h23 : j₂ ≠ j₁ := hnj2_j1
              have h13 : i₂ ≠ j₁ := hni2_j1
              split_ifs <;> simp_all
            have hrv' : ReducedExpression v ((i₁, j₁) :: (i₂, j₂) :: stepsz) := by
              refine ⟨fun s hs => ?_, ?_, ?_⟩
              · rcases List.mem_cons.mp hs with rfl | hs
                · exact hst₁
                · rcases List.mem_cons.mp hs with rfl | hs
                  · exact hst₂
                  · exact hrz.1 s hs
              · simp only [List.map_cons, List.prod_cons, hrz.2.1, z, v₂, ← mul_assoc,
                  Equiv.swap_mul_self, one_mul]
              · simp only [List.length_cons, hrz.2.2]
                omega
            have hru' : ReducedExpression u ((i₂, j₂) :: (i₁, j₁) :: stepsz) := by
              refine ⟨fun s hs => ?_, ?_, ?_⟩
              · rcases List.mem_cons.mp hs with rfl | hs
                · exact hst₂
                · rcases List.mem_cons.mp hs with rfl | hs
                  · exact hst₁
                  · exact hrz.1 s hs
              · simp only [List.map_cons, List.prod_cons, hrz.2.1, z, v₂, v]
                calc
                  Equiv.swap i₂ j₂ * (Equiv.swap i₁ j₁ * (Equiv.swap i₂ j₂ *
                      (Equiv.swap i₁ j₁ * (Equiv.swap i₂ j₂ * w))))
                      = (Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂) *
                          (Equiv.swap i₁ j₁ * (Equiv.swap i₂ j₂ * w)) := by
                          simp only [mul_assoc]
                  _ = (Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁) *
                        (Equiv.swap i₁ j₁ * (Equiv.swap i₂ j₂ * w)) := by
                        rw [hbraid_perm]
                  _ = Equiv.swap i₁ j₁ * w := by
                        simp only [mul_assoc, Equiv.swap_mul_self, one_mul, mul_one]
                        rw [← mul_assoc (Equiv.swap i₂ j₂), Equiv.swap_mul_self, one_mul]
              · simp only [List.length_cons, hrz.2.2]
                omega
            have heq1 := ih _ hdu u rfl rest₁ ((i₂, j₂) :: (i₁, j₁) :: stepsz) hru hru'
            have heq2 := ih _ hdv v rfl rest₂ ((i₁, j₁) :: (i₂, j₂) :: stepsz) hrv hrv'
            simp only [heckeWordProd, List.map_cons, List.prod_cons] at heq1 heq2 ⊢
            rw [heq1, heq2, ← mul_assoc, ← mul_assoc, ← mul_assoc, ← mul_assoc]
            congr 1
            rw [← hj_eq]
            exact (heckeStepC_braid i₂ j₂ j₁ hst₂ hk).symm
          · have h11 : i₁ ≠ i₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have h12 : i₁ ≠ j₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have h21 : j₁ ≠ i₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have h22 : j₁ ≠ j₂ := fun h => absurd (congrArg Fin.val h) (by omega)
            have hu_inv : u⁻¹ j₂ < u⁻¹ i₂ := by
              have huinv : u⁻¹ = w⁻¹ * Equiv.swap i₁ j₁ := by
                simp only [u, mul_inv_rev, Equiv.swap_inv]
              rw [huinv, Equiv.Perm.mul_apply, Equiv.Perm.mul_apply,
                Equiv.swap_apply_of_ne_of_ne h12.symm h22.symm,
                Equiv.swap_apply_of_ne_of_ne h11.symm h21.symm]
              exact hinv₂
            let z := Equiv.swap i₂ j₂ * u
            have hcnt_z : inversionCount z + 1 = inversionCount u :=
              (inversionCount_swap_mul_cases u i₂ j₂ hst₂).2 hu_inv
            obtain ⟨stepsz, hrz⟩ := allReducedExpressions z
            have hcomm_perm : Equiv.swap i₁ j₁ * Equiv.swap i₂ j₂ =
                Equiv.swap i₂ j₂ * Equiv.swap i₁ j₁ :=
              swap_mul_swap_comm h11 h12 h21 h22
            have hru' : ReducedExpression u ((i₂, j₂) :: stepsz) :=
              ⟨fun s hs => (List.mem_cons.mp hs).elim (fun h => by rw [h]; exact hst₂) (hrz.1 s),
                by simp only [List.map_cons, List.prod_cons, hrz.2.1, z, ← mul_assoc,
                  Equiv.swap_mul_self, one_mul],
                by simp only [List.length_cons, hrz.2.2]; omega⟩
            have hrv' : ReducedExpression v ((i₁, j₁) :: stepsz) := by
              refine ⟨fun s hs => (List.mem_cons.mp hs).elim (fun h => by rw [h]; exact hst₁) (hrz.1 s), ?_, ?_⟩
              · simp only [List.map_cons, List.prod_cons, hrz.2.1, z, u, ← mul_assoc, hcomm_perm]
                simp only [mul_assoc, Equiv.swap_mul_self, one_mul]
                rw [← mul_assoc (Equiv.swap i₁ j₁), Equiv.swap_mul_self, one_mul]
              · simp only [List.length_cons, hrz.2.2]; omega
            have heq1 := ih _ hdu u rfl rest₁ ((i₂, j₂) :: stepsz) hru hru'
            have heq2 := ih _ hdv v rfl rest₂ ((i₁, j₁) :: stepsz) hrv hrv'
            simp only [heckeWordProd, List.map_cons, List.prod_cons] at heq1 heq2 ⊢
            rw [heq1, heq2, ← mul_assoc, ← mul_assoc, heckeStepC_comm (i₁, j₁) (i₂, j₂) h11 h12 h21 h22]

private noncomputable def heckeMat {n C : ℕ} (w : Perm n) :
    Matrix (ColorWordC n C) (ColorWordC n C) (Polynomial ℤ) :=
  heckeWordProd (C := C) (Classical.choose (allReducedExpressions w))

private lemma heckeWordProd_eq_heckeMat {n C : ℕ} {w : Perm n} {steps : AdjacentWord n}
    (hr : ReducedExpression w steps) :
    heckeWordProd (C := C) steps = heckeMat w :=
  heckeWordProd_eq_of_reduced (inversionCount w) w rfl steps _ hr
    (Classical.choose_spec (allReducedExpressions w))

private lemma heckeMat_one (n C : ℕ) : heckeMat (n := n) (C := C) 1 = 1 := by
  have hr : ReducedExpression (1 : Perm n) ([] : AdjacentWord n) := by
    refine ⟨fun _ h => by simp at h, by simp, ?_⟩
    have hnot : ∀ a b : Fin n, ¬ (a < b ∧ b < a) := fun _ _ h => h.1.not_gt h.2
    simp [inversionCount, hnot]
  rw [← heckeWordProd_eq_heckeMat hr]
  simp [heckeWordProd]

private lemma heckeMat_swap {n C : ℕ} (i j : Fin n) (hadj : j.val = i.val + 1) :
    heckeMat (C := C) (Equiv.swap i j) = heckeStepC (i, j) := by
  have h1 : inversionCount (Equiv.swap i j) = 1 := by
    have hlt : (1 : Perm n) i < (1 : Perm n) j := by
      simp only [Equiv.Perm.one_apply, Fin.lt_def]
      omega
    have hc := inversionCount_mul_swap_asc (1 : Perm n) i j hadj hlt
    have h0 : inversionCount (1 : Perm n) = 0 := by
      have hnot : ∀ a b : Fin n, ¬ (a < b ∧ b < a) := fun _ _ h => h.1.not_gt h.2
      simp [inversionCount, hnot]
    simp only [one_mul, h0, zero_add] at hc
    exact hc.symm
  have hr : ReducedExpression (Equiv.swap i j) [(i, j)] := by
    refine ⟨fun s hs => ?_, by simp, by simp [h1]⟩
    obtain rfl := List.mem_singleton.mp hs
    exact hadj
  rw [← heckeWordProd_eq_heckeMat hr]
  simp [heckeWordProd]

private lemma heckeMat_mul_of_length_add {n C : ℕ} (u v : Perm n)
    (hlen : inversionCount (u * v) = inversionCount u + inversionCount v) :
    heckeMat (C := C) (u * v) = heckeMat u * heckeMat v := by
  let su := Classical.choose (allReducedExpressions u)
  let sv := Classical.choose (allReducedExpressions v)
  have hru := Classical.choose_spec (allReducedExpressions u)
  have hrv := Classical.choose_spec (allReducedExpressions v)
  have hruv : ReducedExpression (u * v) (su ++ sv) := by
    refine ⟨fun s hs => ?_, ?_, ?_⟩
    · rcases List.mem_append.mp hs with hs | hs
      · exact hru.1 s hs
      · exact hrv.1 s hs
    · simp only [List.map_append, List.prod_append, hru.2.1, hrv.2.1]
    · simp only [List.length_append, hru.2.2, hrv.2.2, hlen]
  rw [← heckeWordProd_eq_heckeMat hruv]
  simp only [heckeWordProd, List.map_append, List.prod_append]
  rfl

private lemma heckeStepC_eval_one {n C : ℕ} (step : Fin n × Fin n) (t c : ColorWordC n C) :
    (heckeStepC step t c).eval 1 = if t = c ∘ Equiv.swap step.1 step.2 then 1 else 0 := by
  unfold heckeStepC
  dsimp only
  by_cases heq : c step.1 = c step.2
  · have hcomp : c ∘ Equiv.swap step.1 step.2 = c := by
      ext x
      simp only [Function.comp_apply, Equiv.swap_apply_def]
      split_ifs with h1 h2
      · subst h1; exact heq.symm
      · subst h2; exact heq
      · rfl
    rw [if_pos heq, hcomp]
    split_ifs <;> simp
  · rw [if_neg heq]
    by_cases hlt : c step.1 < c step.2
    · rw [if_pos hlt]
      split_ifs <;> simp
    · rw [if_neg hlt]
      split_ifs <;> simp

private lemma heckeWordProd_eval_one {n C : ℕ} (steps : AdjacentWord n) (t c : ColorWordC n C) :
    (heckeWordProd (C := C) steps t c).eval 1 =
      if t = c ∘ ((steps.map fun step => Equiv.swap step.1 step.2).prod)⁻¹ then 1 else 0 := by
  induction steps generalizing t with
  | nil =>
    simp only [heckeWordProd, List.map_nil, List.prod_nil, inv_one, Matrix.one_apply,
      Function.comp_id]
    split_ifs <;> simp
  | cons st rest ih =>
    simp only [heckeWordProd, List.map_cons, List.prod_cons, Matrix.mul_apply,
      Polynomial.eval_finsetSum, Polynomial.eval_mul]
    simp_rw [heckeStepC_eval_one st, ih]
    let p := (rest.map fun step => Equiv.swap step.1 step.2).prod
    have hprod : (Equiv.swap st.1 st.2 * p)⁻¹ = p⁻¹ * Equiv.swap st.1 st.2 := by
      rw [mul_inv_rev, Equiv.swap_inv]
    rw [hprod]
    rw [Finset.sum_eq_single (c ∘ p⁻¹)]
    · rw [if_pos rfl, mul_one]
      have hc : (c ∘ p⁻¹) ∘ Equiv.swap st.1 st.2 = c ∘ (p⁻¹ * Equiv.swap st.1 st.2) := rfl
      rw [hc]
    · intro u _ hne
      rw [if_neg hne, mul_zero]
    · intro hnot
      exact (hnot (Finset.mem_univ _)).elim

private lemma heckeMat_eval_one {n C : ℕ} (w : Perm n) (t c : ColorWordC n C) :
    (heckeMat (C := C) w t c).eval 1 = if t = c ∘ w⁻¹ then 1 else 0 := by
  have hspec := Classical.choose_spec (allReducedExpressions w)
  have h := heckeWordProd_eval_one (C := C) (Classical.choose (allReducedExpressions w)) t c
  rw [hspec.2.1] at h
  exact h

/-! ### Section 3: Intertwiner trace symmetry and block trace factorization -/

private noncomputable def wordContent {n C : ℕ} (c : ColorWordC n C) (k : Fin C) : ℕ :=
  (Finset.univ.filter fun j : Fin n => c j = k).card

private noncomputable def contentTrace {n C : ℕ} (α : Fin C → ℕ) (w : Perm n) : Polynomial ℤ :=
  ∑ c : ColorWordC n C, if wordContent c = α then heckeMat (C := C) w c c else 0

private lemma wordContent_sum {n C : ℕ} (c : ColorWordC n C) : ∑ k : Fin C, wordContent c k = n := by
  unfold wordContent
  rw [← Finset.card_biUnion]
  · have hunion : (Finset.univ.biUnion fun k : Fin C => Finset.univ.filter fun j : Fin n => c j = k) =
        Finset.univ := by
      ext j
      simp
    rw [hunion, Finset.card_univ, Fintype.card_fin]
  · intro k₁ _ k₂ _ hne
    rw [Finset.disjoint_left]
    intro j hj₁ hj₂
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj₁ hj₂
    exact hne (hj₁.symm.trans hj₂)

private lemma wordContent_comp_perm {n C : ℕ} (c : ColorWordC n C) (p : Perm n) :
    wordContent (c ∘ p) = wordContent c := by
  ext k
  unfold wordContent
  refine Finset.card_nbij' (fun j => p j) (fun j => p⁻¹ j) ?_ ?_ ?_ ?_
  · intro j hj; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply] at hj ⊢; exact hj
  · intro j hj; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply] at hj ⊢; simpa using hj
  · intro j _; simp
  · intro j _; simp

private lemma wordContent_perm_comp {n C : ℕ} (c : ColorWordC n C) (q : Perm C) :
    wordContent (q ∘ c) = wordContent c ∘ q⁻¹ := by
  ext k
  simp only [wordContent, Function.comp_apply]
  congr 1
  ext j
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  exact q.apply_eq_iff_eq_symm_apply

private lemma heckeStepC_eq_zero_of_content_ne {n C : ℕ} (step : Fin n × Fin n)
    {t c : ColorWordC n C} (hne : wordContent t ≠ wordContent c) :
    heckeStepC step t c = 0 := by
  unfold heckeStepC
  dsimp only
  have h1 : t ≠ c := fun h => hne (h ▸ rfl)
  have h2 : t ≠ c ∘ Equiv.swap step.1 step.2 := fun h => by
    apply hne
    rw [h]
    exact wordContent_comp_perm c (Equiv.swap step.1 step.2)
  split_ifs <;> simp [h1, h2]

private lemma heckeWordProd_eq_zero_of_content_ne {n C : ℕ} (steps : AdjacentWord n) :
    ∀ {t c : ColorWordC n C}, wordContent t ≠ wordContent c →
      heckeWordProd (C := C) steps t c = 0 := by
  induction steps with
  | nil =>
    intro t c hne
    simp only [heckeWordProd, List.map_nil, List.prod_nil, Matrix.one_apply]
    rw [if_neg]
    intro h; exact hne (h ▸ rfl)
  | cons st rest ih =>
    intro t c hne
    simp only [heckeWordProd, List.map_cons, List.prod_cons, Matrix.mul_apply]
    refine Finset.sum_eq_zero fun u _ => ?_
    by_cases hu : wordContent u = wordContent c
    · have hne' : wordContent t ≠ wordContent u := by rwa [hu]
      rw [heckeStepC_eq_zero_of_content_ne st hne', zero_mul]
    · rw [ih hu, mul_zero]

private lemma heckeMat_eq_zero_of_content_ne {n C : ℕ} (w : Perm n) {t c : ColorWordC n C}
    (hne : wordContent t ≠ wordContent c) : heckeMat (C := C) w t c = 0 :=
  heckeWordProd_eq_zero_of_content_ne (Classical.choose (allReducedExpressions w)) hne

private noncomputable def prefSum {C : ℕ} (α : Fin C → ℕ) (k : ℕ) : ℕ :=
  ∑ c : Fin C, if c.val < k then α c else 0

private lemma prefSum_zero {C : ℕ} (α : Fin C → ℕ) : prefSum α 0 = 0 := by
  simp [prefSum]

private lemma prefSum_ge {C : ℕ} (α : Fin C → ℕ) {k : ℕ} (hk : C ≤ k) :
    prefSum α k = ∑ c : Fin C, α c := by
  unfold prefSum
  refine Finset.sum_congr rfl fun c _ => ?_
  have := c.isLt
  rw [if_pos (by omega)]

private lemma prefSum_succ {C : ℕ} (α : Fin C → ℕ) {k : ℕ} (hk : k < C) :
    prefSum α (k + 1) = prefSum α k + α ⟨k, hk⟩ := by
  unfold prefSum
  have hsplit : ∀ c : Fin C, (if c.val < k + 1 then α c else 0) =
      (if c.val < k then α c else 0) + (if c = ⟨k, hk⟩ then α c else 0) := by
    intro c
    by_cases h1 : c.val < k
    · have hne : c ≠ ⟨k, hk⟩ := fun h => absurd (congrArg Fin.val h) (by omega)
      rw [if_pos (by omega), if_pos h1, if_neg hne, add_zero]
    · by_cases h2 : c = ⟨k, hk⟩
      · subst h2
        rw [if_pos (by omega), if_neg h1, if_pos rfl, zero_add]
      · have hv : c.val ≠ k := fun h => h2 (Fin.ext h)
        rw [if_neg (by omega), if_neg h1, if_neg h2, add_zero]
  simp_rw [hsplit, Finset.sum_add_distrib]
  simp

private lemma prefSum_monotone {C : ℕ} (α : Fin C → ℕ) : Monotone (prefSum α) := by
  intro i j hij
  unfold prefSum
  refine Finset.sum_le_sum fun c _ => ?_
  by_cases h : c.val < i
  · rw [if_pos h, if_pos (lt_of_lt_of_le h hij)]
  · rw [if_neg h]; exact Nat.zero_le _

private lemma prefSum_le_sum {C : ℕ} (α : Fin C → ℕ) (k : ℕ) :
    prefSum α k ≤ ∑ c : Fin C, α c := by
  unfold prefSum
  refine Finset.sum_le_sum fun c _ => ?_
  split_ifs <;> omega

private noncomputable def baseWord {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n)
    (j : Fin n) : Fin C :=
  let S := Finset.univ.filter fun c : Fin C => j.val < prefSum α (c.val + 1)
  have hC : 0 < C := by
    by_contra h0
    have hC0 : C = 0 := by omega
    subst hC0
    simp only [Finset.univ_eq_empty, Finset.sum_empty] at hα
    have := j.isLt
    omega
  have hne : S.Nonempty := by
    refine ⟨⟨C - 1, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
    have h1 : C - 1 + 1 = C := by omega
    rw [h1, prefSum_ge α le_rfl, hα]
    exact j.isLt
  S.min' hne

private lemma baseWord_le_iff {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n)
    (j : Fin n) (k : Fin C) :
    baseWord α hα j ≤ k ↔ j.val < prefSum α (k.val + 1) := by
  unfold baseWord
  dsimp only
  set S := Finset.univ.filter fun c : Fin C => j.val < prefSum α (c.val + 1)
  constructor
  · intro hle
    have hmem := S.min'_mem (by
      have hC : 0 < C := by
        by_contra h0
        have hC0 : C = 0 := by omega
        subst hC0
        simp only [Finset.univ_eq_empty, Finset.sum_empty] at hα
        have := j.isLt
        omega
      refine ⟨⟨C - 1, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
      have h1 : C - 1 + 1 = C := by omega
      rw [h1, prefSum_ge α le_rfl, hα]
      exact j.isLt)
    have hlt := (Finset.mem_filter.mp hmem).2
    exact lt_of_lt_of_le hlt (prefSum_monotone α (Nat.add_le_add_right (Fin.le_def.mp hle) 1))
  · intro hlt
    exact S.min'_le k (Finset.mem_filter.mpr ⟨Finset.mem_univ k, hlt⟩)

private lemma baseWord_eq_iff {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n)
    (j : Fin n) (k : Fin C) :
    baseWord α hα j = k ↔ prefSum α k.val ≤ j.val ∧ j.val < prefSum α (k.val + 1) := by
  by_cases hk0 : k.val = 0
  · have hle0 : baseWord α hα j ≤ k ↔ baseWord α hα j = k := by
      constructor
      · intro h; exact Fin.ext (by have := Fin.le_def.mp h; omega)
      · intro h; exact h ▸ le_rfl
    rw [← hle0, baseWord_le_iff, hk0, prefSum_zero]
    simp
  · let k' : Fin C := ⟨k.val - 1, by have := k.isLt; omega⟩
    have hk' : k'.val + 1 = k.val := by dsimp [k']; omega
    have heq_iff : baseWord α hα j = k ↔ baseWord α hα j ≤ k ∧ ¬ baseWord α hα j ≤ k' := by
      constructor
      · rintro rfl; refine ⟨le_rfl, fun h => by have := Fin.le_def.mp h; dsimp [k'] at this; omega⟩
      · rintro ⟨h1, h2⟩
        apply Fin.ext
        have h1' := Fin.le_def.mp h1
        have h2' : ¬ (baseWord α hα j).val ≤ k.val - 1 := fun h => h2 (Fin.le_def.mpr h)
        omega
    rw [heq_iff, baseWord_le_iff, baseWord_le_iff, hk', not_lt, and_comm]

private lemma wordContent_baseWord {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n) :
    wordContent (baseWord α hα) = α := by
  ext k
  unfold wordContent
  have hk := k.isLt
  have hle : prefSum α (k.val + 1) ≤ n := by
    rw [← hα]; exact prefSum_le_sum α _
  have hcard : (Finset.univ.filter fun j : Fin n => baseWord α hα j = k).card =
      (Finset.Ico (prefSum α k.val) (prefSum α (k.val + 1))).card := by
    refine Finset.card_bij'
      (fun j _ => j.val)
      (fun m hm => ⟨m, by have := (Finset.mem_Ico.mp hm).2; omega⟩)
      ?_ ?_ ?_ ?_
    · intro j hj
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, baseWord_eq_iff] at hj
      exact Finset.mem_Ico.mpr hj
    · intro m hm
      simp only [Finset.mem_Ico] at hm
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, baseWord_eq_iff]
      exact ⟨hm.1, hm.2⟩
    · intro j _; exact Fin.ext rfl
    · intro m _; rfl
  rw [hcard, Nat.card_Ico, prefSum_succ α hk]
  omega
private noncomputable def stdRank {n C : ℕ} (c : ColorWordC n C) (α : Fin C → ℕ)
    (i : Fin n) : ℕ :=
  prefSum α (c i).val + (Finset.univ.filter fun m : Fin n => m < i ∧ c m = c i).card

private lemma stdRank_bounds {n C : ℕ} {c : ColorWordC n C} {α : Fin C → ℕ}
    (hc : wordContent c = α) (hα : ∑ k : Fin C, α k = n) (i : Fin n) :
    prefSum α (c i).val ≤ stdRank c α i ∧ stdRank c α i < prefSum α ((c i).val + 1) := by
  have hsub : (Finset.univ.filter fun m : Fin n => m < i ∧ c m = c i) ⊂
      (Finset.univ.filter fun m : Fin n => c m = c i) := by
    rw [Finset.ssubset_iff_of_subset]
    · refine ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, rfl⟩, ?_⟩
      simp
    · intro m hm
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hm ⊢
      exact hm.2
  have hlt := Finset.card_lt_card hsub
  have hcnt : (Finset.univ.filter fun m : Fin n => c m = c i).card = α (c i) := by
    rw [← hc]; rfl
  have hsuc := prefSum_succ α (c i).isLt
  have hfin : (⟨(c i).val, (c i).isLt⟩ : Fin C) = c i := Fin.ext rfl
  rw [hfin] at hsuc
  unfold stdRank
  omega

private lemma stdRank_lt_n {n C : ℕ} {c : ColorWordC n C} {α : Fin C → ℕ}
    (hc : wordContent c = α) (hα : ∑ k : Fin C, α k = n) (i : Fin n) :
    stdRank c α i < n := by
  have hb := (stdRank_bounds hc hα i).2
  have hle : prefSum α ((c i).val + 1) ≤ n := by
    rw [← hα]; exact prefSum_le_sum α _
  omega

private noncomputable def stdInv {n C : ℕ} {α : Fin C → ℕ} (hα : ∑ k : Fin C, α k = n)
    (c : ColorWordC n C) (hc : wordContent c = α) : Perm n :=
  let f : Fin n → Fin n := fun i => ⟨stdRank c α i, stdRank_lt_n hc hα i⟩
  have hinj : Function.Injective f := by
    intro i j heq
    have hval : stdRank c α i = stdRank c α j := congrArg Fin.val heq
    have hi := stdRank_bounds hc hα i
    have hj := stdRank_bounds hc hα j
    have hcol : c i = c j := by
      by_contra hne
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · have hp : prefSum α ((c i).val + 1) ≤ prefSum α (c j).val :=
          prefSum_monotone α (Nat.succ_le_of_lt (Fin.lt_def.mp hlt))
        omega
      · have hp : prefSum α ((c j).val + 1) ≤ prefSum α (c i).val :=
          prefSum_monotone α (Nat.succ_le_of_lt (Fin.lt_def.mp hgt))
        omega
    have hcard : (Finset.univ.filter fun m : Fin n => m < i ∧ c m = c i).card =
        (Finset.univ.filter fun m : Fin n => m < j ∧ c m = c j).card := by
      unfold stdRank at hval
      rw [hcol] at hval
      omega
    rcases lt_trichotomy i j with hij | rfl | hji
    · have hsub : (Finset.univ.filter fun m : Fin n => m < i ∧ c m = c i) ⊂
          (Finset.univ.filter fun m : Fin n => m < j ∧ c m = c j) := by
        rw [Finset.ssubset_iff_of_subset]
        · refine ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hij, hcol⟩, ?_⟩
          simp
        · intro m hm
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hm ⊢
          exact ⟨lt_trans hm.1 hij, hm.2.trans hcol⟩
      have := Finset.card_lt_card hsub
      omega
    · rfl
    · have hsub : (Finset.univ.filter fun m : Fin n => m < j ∧ c m = c j) ⊂
          (Finset.univ.filter fun m : Fin n => m < i ∧ c m = c i) := by
        rw [Finset.ssubset_iff_of_subset]
        · refine ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hji, hcol.symm⟩, ?_⟩
          simp
        · intro m hm
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hm ⊢
          exact ⟨lt_trans hm.1 hji, hm.2.trans hcol.symm⟩
      have := Finset.card_lt_card hsub
      omega
  Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨hinj, rfl⟩)

private noncomputable def stdPerm {n C : ℕ} {α : Fin C → ℕ} (hα : ∑ k : Fin C, α k = n)
    (c : ColorWordC n C) (hc : wordContent c = α) : Perm n :=
  (stdInv hα c hc)⁻¹

private lemma baseWord_comp_stdInv {n C : ℕ} {α : Fin C → ℕ} (hα : ∑ k : Fin C, α k = n)
    (c : ColorWordC n C) (hc : wordContent c = α) :
    baseWord α hα ∘ stdInv hα c hc = c := by
  ext i
  change baseWord α hα ⟨stdRank c α i, stdRank_lt_n hc hα i⟩ = c i
  rw [baseWord_eq_iff]
  exact stdRank_bounds hc hα i

private lemma stdInv_adj_same {n C : ℕ} {α : Fin C → ℕ} (hα : ∑ k : Fin C, α k = n)
    (c : ColorWordC n C) (hc : wordContent c = α) {i j : Fin n} (hadj : j.val = i.val + 1)
    (hcol : c i = c j) :
    (stdInv hα c hc j).val = (stdInv hα c hc i).val + 1 := by
  change stdRank c α j = stdRank c α i + 1
  unfold stdRank
  rw [← hcol]
  have hdisj : i ∉ Finset.univ.filter (fun m : Fin n => m < i ∧ c m = c i) := by simp
  have hset : (Finset.univ.filter fun m : Fin n => m < j ∧ c m = c i) =
      insert i (Finset.univ.filter fun m : Fin n => m < i ∧ c m = c i) := by
    apply Finset.ext
    intro m
    simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨hmj, hcm⟩
      rcases lt_or_eq_of_le (show m.val ≤ i.val by have := Fin.lt_def.mp hmj; omega) with hlt | heq
      · exact Or.inr ⟨hlt, hcm⟩
      · exact Or.inl (Fin.ext heq)
    · rintro (rfl | ⟨hmi, hcm⟩)
      · exact ⟨by rw [Fin.lt_def]; omega, rfl⟩
      · exact ⟨lt_trans hmi (by rw [Fin.lt_def]; omega), hcm⟩
  rw [hset, Finset.card_insert_of_notMem hdisj]
  omega

private lemma stdInv_swap_of_lt {n C : ℕ} {α : Fin C → ℕ} (hα : ∑ k : Fin C, α k = n)
    (c : ColorWordC n C) (hc : wordContent c = α) {i j : Fin n} (hadj : j.val = i.val + 1)
    (hlt : c i < c j) :
    let c' := c ∘ Equiv.swap i j
    have hc' : wordContent c' = α := by rw [wordContent_comp_perm, hc]
    stdInv hα c' hc' = stdInv hα c hc * Equiv.swap i j ∧ stdInv hα c hc i < stdInv hα c hc j := by
  intro c' hc'
  have hne : c i ≠ c j := ne_of_lt hlt
  have hlt_inv : stdInv hα c hc i < stdInv hα c hc j := by
    change stdRank c α i < stdRank c α j
    have hi := (stdRank_bounds hc hα i).2
    have hj := (stdRank_bounds hc hα j).1
    have hp : prefSum α ((c i).val + 1) ≤ prefSum α (c j).val :=
      prefSum_monotone α (Nat.succ_le_of_lt (Fin.lt_def.mp hlt))
    omega
  refine ⟨?_, hlt_inv⟩
  apply Equiv.ext
  intro m
  apply Fin.ext
  rw [Equiv.Perm.mul_apply]
  change stdRank c' α m = stdRank c α (Equiv.swap i j m)
  unfold stdRank
  by_cases hmi : m = i
  · subst hmi
    have hc'i : c' m = c j := by simp [c']
    rw [Equiv.swap_apply_left, hc'i]
    congr 1
    refine congrArg Finset.card ?_
    ext x
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, c', Function.comp_apply]
    constructor
    · rintro ⟨hxm, hcx⟩
      have hxmj : x < j := lt_trans hxm (by rw [Fin.lt_def]; omega)
      have hxne_m : x ≠ m := ne_of_lt hxm
      have hxne_j : x ≠ j := ne_of_lt hxmj
      rw [Equiv.swap_apply_of_ne_of_ne hxne_m hxne_j] at hcx
      exact ⟨hxmj, hcx⟩
    · rintro ⟨hxj, hcx⟩
      have hx_ne : x ≠ m := by
        intro heq; subst heq; exact hne hcx
      have hxm : x < m := by
        rw [Fin.lt_def] at hxj ⊢
        have hxne' : x.val ≠ m.val := fun h => hx_ne (Fin.ext h)
        omega
      have hxne_j : x ≠ j := ne_of_lt hxj
      rw [Equiv.swap_apply_of_ne_of_ne hx_ne hxne_j]
      exact ⟨hxm, hcx⟩
  · by_cases hmj : m = j
    · subst hmj
      have hc'j : c' m = c i := by simp [c']
      rw [Equiv.swap_apply_right, hc'j]
      congr 1
      refine congrArg Finset.card ?_
      ext x
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, c', Function.comp_apply]
      constructor
      · rintro ⟨hxm, hcx⟩
        have hxi_ne : x ≠ i := by
          intro heq; subst heq
          simp only [Equiv.swap_apply_left] at hcx
          exact hne hcx.symm
        have hxm_ne : x ≠ m := ne_of_lt hxm
        have hxi : x < i := by
          rw [Fin.lt_def] at hxm ⊢
          have hxne' : x.val ≠ i.val := fun h => hxi_ne (Fin.ext h)
          omega
        rw [Equiv.swap_apply_of_ne_of_ne hxi_ne hxm_ne] at hcx
        exact ⟨hxi, hcx⟩
      · rintro ⟨hxi, hcx⟩
        have hxm : x < m := lt_trans hxi (by rw [Fin.lt_def]; omega)
        have hxne_i : x ≠ i := ne_of_lt hxi
        have hxne_m : x ≠ m := ne_of_lt hxm
        rw [Equiv.swap_apply_of_ne_of_ne hxne_i hxne_m]
        exact ⟨hxm, hcx⟩
    · rw [Equiv.swap_apply_of_ne_of_ne hmi hmj]
      have hc'm : c' m = c m := by simp [c', Equiv.swap_apply_of_ne_of_ne hmi hmj]
      rw [hc'm]
      congr 1
      refine Finset.card_nbij' (Equiv.swap i j) (Equiv.swap i j) ?_ ?_ ?_ ?_
      · intro x hx
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, c', Function.comp_apply] at hx ⊢
        refine ⟨?_, by simpa using hx.2⟩
        by_cases hxi : x = i
        · subst hxi
          have hmgt : j < m := by
            rw [Fin.lt_def] at hx ⊢
            have h1 : m.val ≠ j.val := fun h => hmj (Fin.ext h)
            have h2 : m.val ≠ x.val := fun h => hmi (Fin.ext h)
            omega
          simpa using hmgt
        · by_cases hxj : x = j
          · subst hxj
            have hmgt : i < m := lt_trans (by rw [Fin.lt_def]; omega) hx.1
            simpa using hmgt
          · rw [Equiv.swap_apply_of_ne_of_ne hxi hxj]; exact hx.1
      · intro x hx
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, c', Function.comp_apply] at hx ⊢
        refine ⟨?_, by simpa using hx.2⟩
        by_cases hxi : x = i
        · subst hxi
          have hmgt : j < m := by
            rw [Fin.lt_def] at hx ⊢
            have h1 : m.val ≠ j.val := fun h => hmj (Fin.ext h)
            have h2 : m.val ≠ x.val := fun h => hmi (Fin.ext h)
            omega
          simpa using hmgt
        · by_cases hxj : x = j
          · subst hxj
            have hmgt : i < m := lt_trans (by rw [Fin.lt_def]; omega) hx.1
            simpa using hmgt
          · rw [Equiv.swap_apply_of_ne_of_ne hxi hxj]; exact hx.1
      · intro x _; simp
      · intro x _; simp

private lemma prefSum_swap_adj {C : ℕ} (α : Fin C → ℕ) (k₀ k₁ : Fin C)
    (hk : k₁.val = k₀.val + 1) :
    let α' := α ∘ Equiv.swap k₀ k₁
    (∀ k : ℕ, k ≤ k₀.val → prefSum α' k = prefSum α k) ∧
    (prefSum α' k₁.val = prefSum α k₀.val + α k₁) ∧
    (∀ k : ℕ, k₁.val < k → prefSum α' k = prefSum α k) := by
  intro α'
  have hk_ne : k₀ ≠ k₁ := fun h => absurd (congrArg Fin.val h) (by omega)
  refine ⟨?_, ?_, ?_⟩
  · intro k hle
    unfold prefSum
    refine Finset.sum_congr rfl fun c _ => ?_
    by_cases hc : c.val < k
    · have hne0 : c ≠ k₀ := fun h => absurd (congrArg Fin.val h) (by omega)
      have hne1 : c ≠ k₁ := fun h => absurd (congrArg Fin.val h) (by omega)
      rw [if_pos hc, if_pos hc, show α' c = α c by simp [α', Equiv.swap_apply_of_ne_of_ne hne0 hne1]]
    · rw [if_neg hc, if_neg hc]
  · have hps := prefSum_succ α' k₀.isLt
    have hk_eq : (⟨k₀.val, k₀.isLt⟩ : Fin C) = k₀ := Fin.ext rfl
    rw [hk_eq, ← hk] at hps
    have hle : prefSum α' k₀.val = prefSum α k₀.val := by
      unfold prefSum
      refine Finset.sum_congr rfl fun c _ => ?_
      by_cases hc : c.val < k₀.val
      · have hne0 : c ≠ k₀ := fun h => absurd (congrArg Fin.val h) (by omega)
        have hne1 : c ≠ k₁ := fun h => absurd (congrArg Fin.val h) (by omega)
        rw [if_pos hc, if_pos hc, show α' c = α c by simp [α', Equiv.swap_apply_of_ne_of_ne hne0 hne1]]
      · rw [if_neg hc, if_neg hc]
    rw [hps, hle]
    simp [α']
  · intro k hlt
    have hk₀_lt : k₀.val < k := by omega
    unfold prefSum
    let sw := Equiv.swap k₀ k₁
    symm
    refine Finset.sum_nbij' sw sw ?_ ?_ ?_ ?_ ?_
    · intro c _; exact Finset.mem_univ _
    · intro c _; exact Finset.mem_univ _
    · intro c _; simp [sw]
    · intro c _; simp [sw]
    · intro c _
      by_cases hc0 : c = k₀
      · subst hc0
        rw [if_pos hk₀_lt]
        have h1 : (sw c).val < k := by simp [sw]; omega
        rw [if_pos h1]
        simp [α', sw]
      · by_cases hc1 : c = k₁
        · subst hc1
          rw [if_pos hlt]
          have h1 : (sw c).val < k := by simp [sw]; omega
          rw [if_pos h1]
          simp [α', sw]
        · have hsw : sw c = c := Equiv.swap_apply_of_ne_of_ne hc0 hc1
          rw [hsw]
          by_cases hck : c.val < k
          · rw [if_pos hck, if_pos hck]
            simp [α', sw, hsw]
          · rw [if_neg hck, if_neg hck]

private noncomputable def blockSwapInv {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n)
    (k₀ k₁ : Fin C) (hk : k₁.val = k₀.val + 1) : Perm n :=
  let L := prefSum α k₀.val
  let p := α k₀
  let q := α k₁
  have hLp : L + p = prefSum α k₁.val := by
    have hs := prefSum_succ α k₀.isLt
    have hk0 : (⟨k₀.val, k₀.isLt⟩ : Fin C) = k₀ := Fin.ext rfl
    rw [hk0, ← hk] at hs
    exact hs.symm
  have hLpq : L + p + q ≤ n := by
    have hs := prefSum_succ α k₁.isLt
    have hk1 : (⟨k₁.val, k₁.isLt⟩ : Fin C) = k₁ := Fin.ext rfl
    rw [hk1] at hs
    have hle := prefSum_le_sum α (k₁.val + 1)
    rw [hα] at hle
    omega
  { toFun := fun x =>
      if h1 : L ≤ x.val ∧ x.val < L + q then ⟨x.val + p, by omega⟩
      else if h2 : L + q ≤ x.val ∧ x.val < L + q + p then ⟨x.val - q, by omega⟩
      else x
    invFun := fun y =>
      if h1 : L + p ≤ y.val ∧ y.val < L + p + q then ⟨y.val - p, by omega⟩
      else if h2 : L ≤ y.val ∧ y.val < L + p then ⟨y.val + q, by omega⟩
      else y
    left_inv := by
      intro x; apply Fin.ext; dsimp only; split_ifs <;> dsimp only at * <;> omega
    right_inv := by
      intro y; apply Fin.ext; dsimp only; split_ifs <;> dsimp only at * <;> omega }

private lemma baseWord_comp_blockSwapInv {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n)
    (k₀ k₁ : Fin C) (hk : k₁.val = k₀.val + 1) :
    let α' := α ∘ Equiv.swap k₀ k₁
    have hα' : ∑ c : Fin C, α' c = n := by
      simpa only [← hα] using Equiv.sum_comp (Equiv.swap k₀ k₁) α
    baseWord α hα ∘ blockSwapInv α hα k₀ k₁ hk = Equiv.swap k₀ k₁ ∘ baseWord α' hα' := by
  intro α' hα'
  have hp := prefSum_swap_adj α k₀ k₁ hk
  have hp0 := prefSum_succ α k₀.isLt
  have hk0 : (⟨k₀.val, k₀.isLt⟩ : Fin C) = k₀ := Fin.ext rfl
  rw [hk0, ← hk] at hp0
  have hp1 := prefSum_succ α k₁.isLt
  have hk1 : (⟨k₁.val, k₁.isLt⟩ : Fin C) = k₁ := Fin.ext rfl
  rw [hk1] at hp1
  have hp'0 := hp.1 k₀.val le_rfl
  have hp'1 := hp.2.1
  have hp'2 := hp.2.2 (k₁.val + 1) (by omega)
  rw [hp1, hp0] at hp'2
  ext x
  dsimp only [Function.comp_apply]
  let c := baseWord α' hα' x
  have hc : prefSum α' c.val ≤ x.val ∧ x.val < prefSum α' (c.val + 1) :=
    (baseWord_eq_iff α' hα' x c).mp rfl
  change baseWord α hα (blockSwapInv α hα k₀ k₁ hk x) = Equiv.swap k₀ k₁ c
  rw [baseWord_eq_iff]
  unfold blockSwapInv
  dsimp only
  rcases lt_trichotomy c k₀ with hlt | hc0 | hgt
  · have hne0 : c ≠ k₀ := ne_of_lt hlt
    have hne1 : c ≠ k₁ := fun h => absurd (congrArg Fin.val h) (by have := Fin.lt_def.mp hlt; omega)
    have hpc0 : prefSum α' c.val = prefSum α c.val := hp.1 c.val (Nat.le_of_lt (Fin.lt_def.mp hlt))
    have hpc1 : prefSum α' (c.val + 1) = prefSum α (c.val + 1) :=
      hp.1 (c.val + 1) (Fin.lt_def.mp hlt)
    have hleL : prefSum α (c.val + 1) ≤ prefSum α k₀.val :=
      prefSum_monotone α (Fin.lt_def.mp hlt)
    rw [Equiv.swap_apply_of_ne_of_ne hne0 hne1, ← hpc0, ← hpc1]
    split_ifs <;> dsimp only at * <;> omega
  · rw [hc0, Equiv.swap_apply_left]
    have h1 : prefSum α' k₀.val ≤ x.val ∧ x.val < prefSum α' (k₀.val + 1) := by
      simpa only [hc0] using hc
    rw [hp'0, ← hk, hp'1] at h1
    rw [dif_pos h1, hp0, hp1]
    dsimp only
    omega
  · by_cases hc1 : c = k₁
    · rw [hc1, Equiv.swap_apply_right]
      have h1 : prefSum α' k₁.val ≤ x.val ∧ x.val < prefSum α' (k₁.val + 1) := by
        simpa only [hc1] using hc
      rw [hp'1, hp'2] at h1
      have hn1 : ¬ (prefSum α k₀.val ≤ x.val ∧ x.val < prefSum α k₀.val + α k₁) := by omega
      rw [dif_neg hn1, dif_pos (by omega)]
      dsimp only
      omega
    · have hcgt : k₁.val < c.val := by
        have := Fin.lt_def.mp hgt
        have hcne : c.val ≠ k₁.val := fun h => hc1 (Fin.ext h)
        omega
      have hpc0 : prefSum α' c.val = prefSum α c.val := hp.2.2 c.val hcgt
      have hpc1 : prefSum α' (c.val + 1) = prefSum α (c.val + 1) := hp.2.2 (c.val + 1) (by omega)
      have hgeL : prefSum α (k₁.val + 1) ≤ prefSum α c.val :=
        prefSum_monotone α hcgt
      rw [hp1, hp0] at hgeL
      have hne0 : c ≠ k₀ := ne_of_gt hgt
      rw [Equiv.swap_apply_of_ne_of_ne hne0 hc1, ← hpc0, ← hpc1]
      split_ifs <;> dsimp only at * <;> omega

private lemma blockSwapInv_adj_same {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n)
    (k₀ k₁ : Fin C) (hk : k₁.val = k₀.val + 1) :
    let α' := α ∘ Equiv.swap k₀ k₁
    have hα' : ∑ c : Fin C, α' c = n := by
      simpa only [← hα] using Equiv.sum_comp (Equiv.swap k₀ k₁) α
    ∀ a b : Fin n, b.val = a.val + 1 → baseWord α' hα' a = baseWord α' hα' b →
      (blockSwapInv α hα k₀ k₁ hk b).val = (blockSwapInv α hα k₀ k₁ hk a).val + 1 := by
  intro α' hα' a b hab hcol
  have hp := prefSum_swap_adj α k₀ k₁ hk
  have hp0 := prefSum_succ α k₀.isLt
  have hk0 : (⟨k₀.val, k₀.isLt⟩ : Fin C) = k₀ := Fin.ext rfl
  rw [hk0, ← hk] at hp0
  have hp1 := prefSum_succ α k₁.isLt
  have hk1 : (⟨k₁.val, k₁.isLt⟩ : Fin C) = k₁ := Fin.ext rfl
  rw [hk1] at hp1
  have hp'0 := hp.1 k₀.val le_rfl
  have hp'1 := hp.2.1
  have hp'2 := hp.2.2 (k₁.val + 1) (by omega)
  rw [hp1, hp0] at hp'2
  let c := baseWord α' hα' a
  have ha : prefSum α' c.val ≤ a.val ∧ a.val < prefSum α' (c.val + 1) :=
    (baseWord_eq_iff α' hα' a c).mp rfl
  have hb : prefSum α' c.val ≤ b.val ∧ b.val < prefSum α' (c.val + 1) :=
    (baseWord_eq_iff α' hα' b c).mp hcol.symm
  unfold blockSwapInv
  dsimp only
  rcases lt_trichotomy c k₀ with hlt | hc0 | hgt
  · have hle : prefSum α' (c.val + 1) ≤ prefSum α k₀.val := by
      rw [← hp'0]
      exact prefSum_monotone α' (Fin.lt_def.mp hlt)
    split_ifs <;> dsimp only at * <;> omega
  · have ha' : prefSum α' k₀.val ≤ a.val ∧ a.val < prefSum α' (k₀.val + 1) := by
      simpa only [hc0] using ha
    have hb' : prefSum α' k₀.val ≤ b.val ∧ b.val < prefSum α' (k₀.val + 1) := by
      simpa only [hc0] using hb
    rw [hp'0, ← hk, hp'1] at ha' hb'
    rw [dif_pos ha', dif_pos hb']
    dsimp only
    omega
  · by_cases hc1 : c = k₁
    · have ha' : prefSum α' k₁.val ≤ a.val ∧ a.val < prefSum α' (k₁.val + 1) := by
        simpa only [hc1] using ha
      have hb' : prefSum α' k₁.val ≤ b.val ∧ b.val < prefSum α' (k₁.val + 1) := by
        simpa only [hc1] using hb
      rw [hp'1, hp'2] at ha' hb'
      have hna : ¬ (prefSum α k₀.val ≤ a.val ∧ a.val < prefSum α k₀.val + α k₁) := by omega
      have hnb : ¬ (prefSum α k₀.val ≤ b.val ∧ b.val < prefSum α k₀.val + α k₁) := by omega
      rw [dif_neg hna, dif_pos (by omega), dif_neg hnb, dif_pos (by omega)]
      dsimp only
      omega
    · have hcgt : k₁.val < c.val := by
        have := Fin.lt_def.mp hgt
        have hcne : c.val ≠ k₁.val := fun h => hc1 (Fin.ext h)
        omega
      have hge : prefSum α k₀.val + α k₁ + α k₀ ≤ prefSum α' c.val := by
        rw [← hp'2]
        exact prefSum_monotone α' hcgt
      split_ifs <;> dsimp only at * <;> omega

private lemma heckeStepC_mul_blockSwap {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n)
    (k₀ k₁ : Fin C) (hk : k₁.val = k₀.val + 1) :
    let α' := α ∘ Equiv.swap k₀ k₁
    have hα' : ∑ c : Fin C, α' c = n := by
      simpa only [← hα] using Equiv.sum_comp (Equiv.swap k₀ k₁) α
    let πinv := blockSwapInv α hα k₀ k₁ hk
    let π := πinv⁻¹
    ∀ a b : Fin n, b.val = a.val + 1 → baseWord α' hα' a = baseWord α' hα' b →
      heckeStepC (C := C) (a, b) * heckeMat π =
        heckeMat π * heckeStepC (C := C) (πinv a, πinv b) := by
  intro α' hα' πinv π a b hab hcol
  have hadj2 : (πinv b).val = (πinv a).val + 1 :=
    blockSwapInv_adj_same α hα k₀ k₁ hk a b hab hcol
  have hcomm : Equiv.swap a b * π = π * Equiv.swap (πinv a) (πinv b) := by
    apply Equiv.ext
    intro x
    rw [Equiv.Perm.mul_apply, Equiv.Perm.mul_apply]
    simp only [Equiv.swap_apply_def]
    have h1 : π (πinv a) = a := πinv.symm_apply_apply a
    have h2 : π (πinv b) = b := πinv.symm_apply_apply b
    have hinj := π.injective
    have hab_ne : a ≠ b := fun h => absurd (congrArg Fin.val h) (by omega)
    by_cases ha : x = πinv a
    · rw [if_pos ha, ha, h1, if_pos rfl, h2]
    · by_cases hb : x = πinv b
      · rw [if_neg ha, if_pos hb, hb, h2, if_neg hab_ne.symm, if_pos rfl, h1]
      · have ha' : π x ≠ a := fun e => ha (hinj (e.trans h1.symm))
        have hb' : π x ≠ b := fun e => hb (hinj (e.trans h2.symm))
        rw [if_neg ha, if_neg hb, if_neg ha', if_neg hb']
  have h1 : inversionCount (Equiv.swap a b * π) = inversionCount π + 1 := by
    refine (inversionCount_swap_mul_cases π a b hab).1 ?_
    change πinv a < πinv b
    rw [Fin.lt_def]
    omega
  have h2 : inversionCount (π * Equiv.swap (πinv a) (πinv b)) = inversionCount π + 1 := by
    refine (inversionCount_mul_swap_cases π (πinv a) (πinv b) hadj2).1 ?_
    have ha : π (πinv a) = a := πinv.symm_apply_apply a
    have hb : π (πinv b) = b := πinv.symm_apply_apply b
    rw [ha, hb, Fin.lt_def]
    omega
  rw [← heckeMat_swap a b hab, ← heckeMat_swap (πinv a) (πinv b) hadj2,
    ← heckeMat_mul_of_length_add (Equiv.swap a b) π h1,
    ← heckeMat_mul_of_length_add π (Equiv.swap (πinv a) (πinv b)) h2,
    hcomm]

private lemma contentTrace_swap_adj {n C : ℕ} (α : Fin C → ℕ) (hα : ∑ c : Fin C, α c = n)
    (k₀ k₁ : Fin C) (hk : k₁.val = k₀.val + 1) (w : Perm n) :
    contentTrace α w = contentTrace (α ∘ Equiv.swap k₀ k₁) w := by
  let α' := α ∘ Equiv.swap k₀ k₁
  have hα' : ∑ c : Fin C, α' c = n := by
    simpa only [← hα] using Equiv.sum_comp (Equiv.swap k₀ k₁) α
  let W := {c : ColorWordC n C // wordContent c = α'}
  let W₀ := {c : ColorWordC n C // wordContent c = α}
  have hswap_α' : ∀ c : ColorWordC n C, wordContent c = α' →
      wordContent (Equiv.swap k₀ k₁ ∘ c) = α := by
    intro c hc
    rw [wordContent_perm_comp, hc, Equiv.swap_inv]
    ext k
    simp [α', Function.comp_apply]
  have hswap_α : ∀ c : ColorWordC n C, wordContent c = α →
      wordContent (Equiv.swap k₀ k₁ ∘ c) = α' := by
    intro c hc
    rw [wordContent_perm_comp, hc, Equiv.swap_inv]
    rfl
  let eSwap : W ≃ W₀ :=
    { toFun := fun c => ⟨Equiv.swap k₀ k₁ ∘ c.1, hswap_α' c.1 c.2⟩
      invFun := fun c => ⟨Equiv.swap k₀ k₁ ∘ c.1, hswap_α c.1 c.2⟩
      left_inv := by
        intro c; apply Subtype.ext; ext j
        simp [Function.comp_apply]
      right_inv := by
        intro c; apply Subtype.ext; ext j
        simp [Function.comp_apply] }
  let b₀ : ColorWordC n C := baseWord α hα
  let πinv := blockSwapInv α hα k₀ k₁ hk
  let π : Perm n := πinv⁻¹
  let Φ : Matrix W W (Polynomial ℤ) := fun t c =>
    (heckeMat (C := C) (stdPerm hα' c.1 c.2) * heckeMat π) (eSwap t).1 b₀
  let restrictL (M : Matrix (ColorWordC n C) (ColorWordC n C) (Polynomial ℤ)) :
      Matrix W W (Polynomial ℤ) := fun t c => M (eSwap t).1 (eSwap c).1
  let restrictR (M : Matrix (ColorWordC n C) (ColorWordC n C) (Polynomial ℤ)) :
      Matrix W W (Polynomial ℤ) := fun t c => M t.1 c.1
  have hinter_step : ∀ st : Fin n × Fin n, st.2.val = st.1.val + 1 →
      restrictL (heckeStepC (C := C) st) * Φ = Φ * restrictR (heckeStepC (C := C) st) := by
    rintro ⟨i, j⟩ hst
    ext t c
    have hL : (restrictL (heckeStepC (C := C) (i, j)) * Φ) t c =
        ((heckeStepC (C := C) (i, j) * heckeMat (stdPerm hα' c.1 c.2)) * heckeMat π)
          (eSwap t).1 b₀ := by
      rw [Matrix.mul_apply]
      have he1 : (∑ u : W, heckeStepC (C := C) (i, j) (eSwap t).1 (eSwap u).1 *
            (heckeMat (stdPerm hα' c.1 c.2) * heckeMat π) (eSwap u).1 b₀) =
          ∑ u₀ : W₀, heckeStepC (C := C) (i, j) (eSwap t).1 u₀.1 *
            (heckeMat (stdPerm hα' c.1 c.2) * heckeMat π) u₀.1 b₀ :=
        Fintype.sum_equiv eSwap _ _ fun _ => rfl
      rw [he1]
      have he2 : (∑ u₀ : W₀, heckeStepC (C := C) (i, j) (eSwap t).1 u₀.1 *
            (heckeMat (stdPerm hα' c.1 c.2) * heckeMat π) u₀.1 b₀) =
          ∑ y : ColorWordC n C, heckeStepC (C := C) (i, j) (eSwap t).1 y *
            (heckeMat (stdPerm hα' c.1 c.2) * heckeMat π) y b₀ := by
        symm
        rw [← Finset.sum_subtype (Finset.univ.filter fun y : ColorWordC n C => wordContent y = α)
          (fun _ => by simp)
          (fun y => heckeStepC (C := C) (i, j) (eSwap t).1 y *
            (heckeMat (stdPerm hα' c.1 c.2) * heckeMat π) y b₀)]
        rw [Finset.sum_filter]
        have hzero : ∀ y : ColorWordC n C, wordContent y ≠ α →
            heckeStepC (C := C) (i, j) (eSwap t).1 y *
              (heckeMat (stdPerm hα' c.1 c.2) * heckeMat π) y b₀ = 0 := by
          intro y hy
          have hne : wordContent (eSwap t).1 ≠ wordContent y := by
            rw [(eSwap t).2]; exact hy.symm
          rw [heckeStepC_eq_zero_of_content_ne (i, j) hne, zero_mul]
        refine Finset.sum_congr rfl fun y _ => ?_
        by_cases hy : wordContent y = α
        · rw [if_pos hy]
        · rw [if_neg hy, hzero y hy]
      rw [he2, ← Matrix.mul_apply, Matrix.mul_assoc]
    have hR : (Φ * restrictR (heckeStepC (C := C) (i, j))) t c =
        ∑ u : W, Φ t u * heckeStepC (C := C) (i, j) u.1 c.1 := Matrix.mul_apply _ _ _ _
    rw [hL, hR]
    have hc_mem : wordContent c.1 = α' := c.2
    have hc'_mem : wordContent (c.1 ∘ Equiv.swap i j) = α' := by rw [wordContent_comp_perm, hc_mem]
    let c' : W := ⟨c.1 ∘ Equiv.swap i j, hc'_mem⟩
    rcases lt_trichotomy (c.1 i) (c.1 j) with hlt | heq | hgt
    · have hne : c.1 i ≠ c.1 j := ne_of_lt hlt
      have hrhs : (∑ u : W, Φ t u * heckeStepC (C := C) (i, j) u.1 c.1) = Φ t c' := by
        rw [Finset.sum_eq_single c']
        · unfold heckeStepC; dsimp only
          rw [if_neg hne, if_pos hlt, if_pos rfl, mul_one]
        · intro u _ hu_ne
          unfold heckeStepC; dsimp only
          rw [if_neg hne, if_pos hlt]
          have hune : u.1 ≠ c'.1 := fun h => hu_ne (Subtype.ext h)
          rw [if_neg hune, mul_zero]
        · intro hnot; exact (hnot (Finset.mem_univ _)).elim
      rw [hrhs]
      have hinv := stdInv_swap_of_lt hα' c.1 hc_mem hst hlt
      have hperm_eq : stdPerm hα' c'.1 c'.2 = Equiv.swap i j * stdPerm hα' c.1 hc_mem := by
        unfold stdPerm
        rw [← mul_inv_rev, ← Equiv.swap_inv i j]
        exact congrArg Inv.inv hinv.1
      have hlen_eq : inversionCount (Equiv.swap i j * stdPerm hα' c.1 hc_mem) =
          inversionCount (stdPerm hα' c.1 hc_mem) + 1 := by
        refine (inversionCount_swap_mul_cases (stdPerm hα' c.1 hc_mem) i j hst).1 ?_
        simpa [stdPerm] using hinv.2
      have hinj_len : inversionCount (Equiv.swap i j * stdPerm hα' c.1 hc_mem) =
          inversionCount (Equiv.swap i j) + inversionCount (stdPerm hα' c.1 hc_mem) := by
        rw [inversionCount_swap_adj i j hst]
        omega
      have hmul : heckeStepC (C := C) (i, j) * heckeMat (stdPerm hα' c.1 hc_mem) =
          heckeMat (stdPerm hα' c'.1 c'.2) := by
        rw [hperm_eq, ← heckeMat_swap i j hst, ← heckeMat_mul_of_length_add _ _ hinj_len]
      change ((heckeStepC (C := C) (i, j) * heckeMat (stdPerm hα' c.1 c.2)) * heckeMat π) (eSwap t).1 b₀ =
          (heckeMat (stdPerm hα' c'.1 c'.2) * heckeMat π) (eSwap t).1 b₀
      rw [hmul]
    · have hrhs : (∑ u : W, Φ t u * heckeStepC (C := C) (i, j) u.1 c.1) = Φ t c * Polynomial.X := by
        rw [Finset.sum_eq_single c]
        · unfold heckeStepC; dsimp only
          rw [if_pos heq, if_pos rfl]
        · intro u _ hu_ne
          unfold heckeStepC; dsimp only
          rw [if_pos heq, if_neg (fun h => hu_ne (Subtype.ext h)), mul_zero]
        · intro hnot; exact (hnot (Finset.mem_univ _)).elim
      rw [hrhs]
      let a' := stdInv hα' c.1 hc_mem i
      let b' := stdInv hα' c.1 hc_mem j
      have hadj' : b'.val = a'.val + 1 := stdInv_adj_same hα' c.1 hc_mem hst heq
      have hperm_conj : Equiv.swap i j * stdPerm hα' c.1 hc_mem =
          stdPerm hα' c.1 hc_mem * Equiv.swap a' b' := by
        apply Equiv.ext
        intro x
        have heqv : Equiv.swap a' b' * stdInv hα' c.1 hc_mem =
            stdInv hα' c.1 hc_mem * Equiv.swap i j := by
          apply Equiv.ext; intro y
          rw [Equiv.Perm.mul_apply, Equiv.Perm.mul_apply]
          by_cases hy1 : y = i
          · subst hy1; rw [Equiv.swap_apply_left, Equiv.swap_apply_left]
          · by_cases hy2 : y = j
            · subst hy2; rw [Equiv.swap_apply_right, Equiv.swap_apply_right]
            · have h1 : stdInv hα' c.1 hc_mem y ≠ a' :=
                (stdInv hα' c.1 hc_mem).injective.ne hy1
              have h2 : stdInv hα' c.1 hc_mem y ≠ b' :=
                (stdInv hα' c.1 hc_mem).injective.ne hy2
              rw [Equiv.swap_apply_of_ne_of_ne h1 h2, Equiv.swap_apply_of_ne_of_ne hy1 hy2]
        have hinv_conj := congrArg Inv.inv heqv
        simp only [mul_inv_rev, Equiv.swap_inv] at hinv_conj
        exact DFunLike.congr_fun hinv_conj.symm x
      have hlen_l : inversionCount (Equiv.swap i j * stdPerm hα' c.1 hc_mem) =
          1 + inversionCount (stdPerm hα' c.1 hc_mem) := by
        have h := (inversionCount_swap_mul_cases (stdPerm hα' c.1 hc_mem) i j hst).1 (by
          change a' < b'
          rw [Fin.lt_def]
          exact hadj'.symm ▸ Nat.lt_succ_self _)
        omega
      have hlen_r : inversionCount (stdPerm hα' c.1 hc_mem * Equiv.swap a' b') =
          inversionCount (stdPerm hα' c.1 hc_mem) + 1 := by
        have h := (inversionCount_mul_swap_cases (stdPerm hα' c.1 hc_mem) a' b' hadj').1 (by
          change (stdInv hα' c.1 hc_mem)⁻¹ a' < (stdInv hα' c.1 hc_mem)⁻¹ b'
          rw [Equiv.symm_apply_apply, Equiv.symm_apply_apply, Fin.lt_def]
          omega)
        exact h
      have hsw_one : inversionCount (Equiv.swap i j) = 1 := inversionCount_swap_adj i j hst
      have hsw'_one : inversionCount (Equiv.swap a' b') = 1 := inversionCount_swap_adj a' b' hadj'
      have hstep_comm : heckeStepC (C := C) (i, j) * heckeMat (stdPerm hα' c.1 hc_mem) =
          heckeMat (stdPerm hα' c.1 hc_mem) * heckeStepC (C := C) (a', b') := by
        rw [← heckeMat_swap i j hst, ← heckeMat_swap a' b' hadj',
          ← heckeMat_mul_of_length_add (Equiv.swap i j) _ (by omega),
          ← heckeMat_mul_of_length_add _ (Equiv.swap a' b') (by omega), hperm_conj]
      have hcol_ab : baseWord α' hα' a' = baseWord α' hα' b' := by
        have ha1 : baseWord α' hα' a' = c.1 i := by
          simpa only [Function.comp_apply] using congrFun (baseWord_comp_stdInv hα' c.1 hc_mem) i
        have hb1 : baseWord α' hα' b' = c.1 j := by
          simpa only [Function.comp_apply] using congrFun (baseWord_comp_stdInv hα' c.1 hc_mem) j
        rw [ha1, hb1, heq]
      have hblock := heckeStepC_mul_blockSwap α hα k₀ k₁ hk a' b' hadj' hcol_ab
      have hb0_col : b₀ (πinv a') = b₀ (πinv b') := by
        have hcomp := baseWord_comp_blockSwapInv α hα k₀ k₁ hk
        have ha1 : b₀ (πinv a') = Equiv.swap k₀ k₁ (baseWord α' hα' a') := by
          simpa [b₀, πinv, Function.comp_apply] using congrFun hcomp a'
        have hb1 : b₀ (πinv b') = Equiv.swap k₀ k₁ (baseWord α' hα' b') := by
          simpa [b₀, πinv, Function.comp_apply] using congrFun hcomp b'
        rw [ha1, hb1, hcol_ab]
      have hL2 : ((heckeStepC (C := C) (i, j) * heckeMat (stdPerm hα' c.1 c.2)) * heckeMat π) (eSwap t).1 b₀ =
          ((heckeMat (stdPerm hα' c.1 hc_mem) * heckeMat π) *
            heckeStepC (C := C) (πinv a', πinv b')) (eSwap t).1 b₀ := by
        rw [hstep_comm, Matrix.mul_assoc, hblock, ← Matrix.mul_assoc]
      rw [hL2, mul_heckeStepC_apply, if_pos hb0_col]
    · have hne : c.1 i ≠ c.1 j := ne_of_gt hgt
      have hnot_lt : ¬ c.1 i < c.1 j := not_lt_of_gt hgt
      have hne_sw : c'.1 ≠ c.1 := comp_swap_ne_self hne
      have hrhs : (∑ u : W, Φ t u * heckeStepC (C := C) (i, j) u.1 c.1) =
          Φ t c' * Polynomial.X + Φ t c * (Polynomial.X - 1) := by
        let S : Finset W := {c', c}
        have hnot_mem : ∀ u : W, u ∉ S → Φ t u * heckeStepC (C := C) (i, j) u.1 c.1 = 0 := by
          intro u hu
          simp only [S, Finset.mem_insert, Finset.mem_singleton, not_or] at hu
          have h1 : u.1 ≠ c'.1 := fun h => hu.1 (Subtype.ext h)
          have h2 : u.1 ≠ c.1 := fun h => hu.2 (Subtype.ext h)
          unfold heckeStepC; dsimp only
          rw [if_neg hne, if_neg hnot_lt, if_neg h1, if_neg h2, add_zero, mul_zero]
        have hsub : (∑ u : W, Φ t u * heckeStepC (C := C) (i, j) u.1 c.1) =
            ∑ u ∈ S, Φ t u * heckeStepC (C := C) (i, j) u.1 c.1 := by
          symm
          exact Finset.sum_subset (Finset.subset_univ _) fun u _ hu => hnot_mem u hu
        rw [hsub, Finset.sum_pair (fun h => hne_sw (congrArg Subtype.val h))]
        have hstep_c' : heckeStepC (C := C) (i, j) c'.1 c.1 = Polynomial.X := by
          unfold heckeStepC; dsimp only
          rw [if_neg hne, if_neg hnot_lt, if_pos rfl, if_neg hne_sw, add_zero]
        have hstep_c : heckeStepC (C := C) (i, j) c.1 c.1 = Polynomial.X - 1 := by
          unfold heckeStepC; dsimp only
          rw [if_neg hne, if_neg hnot_lt, if_neg hne_sw.symm, if_pos rfl, zero_add]
        rw [hstep_c', hstep_c]
      rw [hrhs]
      have hc'_lt : c'.1 i < c'.1 j := by
        simp only [c', Function.comp_apply, Equiv.swap_apply_left, Equiv.swap_apply_right]
        exact hgt
      have hc'' : c'.1 ∘ Equiv.swap i j = c.1 := by
        ext x; simp [c', Function.comp_apply]
      have hinv := stdInv_swap_of_lt hα' c'.1 hc'_mem hst hc'_lt
      have hperm_eq : stdPerm hα' c.1 hc_mem = Equiv.swap i j * stdPerm hα' c'.1 hc'_mem := by
        have hstd_congr : ∀ {c₁ c₂ : ColorWordC n C} (h1 : wordContent c₁ = α')
            (h2 : wordContent c₂ = α'), c₁ = c₂ → stdPerm hα' c₁ h1 = stdPerm hα' c₂ h2 := by
          rintro c₁ _ h1 h2 rfl; rfl
        have hp' : stdPerm hα' (c'.1 ∘ Equiv.swap i j) (by rw [wordContent_comp_perm, hc'_mem]) =
            Equiv.swap i j * stdPerm hα' c'.1 hc'_mem := by
          unfold stdPerm
          rw [← mul_inv_rev, ← Equiv.swap_inv i j]
          exact congrArg Inv.inv hinv.1
        rw [← hstd_congr (by rw [wordContent_comp_perm, hc'_mem]) hc_mem hc'']
        exact hp'
      have hinj_len : inversionCount (Equiv.swap i j * stdPerm hα' c'.1 hc'_mem) =
          inversionCount (Equiv.swap i j) + inversionCount (stdPerm hα' c'.1 hc'_mem) := by
        have hc1 := (inversionCount_swap_mul_cases (stdPerm hα' c'.1 hc'_mem) i j hst).1 (by
          simpa [stdPerm] using hinv.2)
        rw [inversionCount_swap_adj i j hst]
        omega
      have hmul_step : heckeMat (stdPerm hα' c.1 hc_mem) =
          heckeStepC (C := C) (i, j) * heckeMat (stdPerm hα' c'.1 hc'_mem) := by
        rw [hperm_eq, ← heckeMat_swap i j hst, heckeMat_mul_of_length_add _ _ hinj_len]
      have hst_ne : i ≠ j := fun h => absurd (congrArg Fin.val h) (by omega)
      have hsq : heckeStepC (C := C) (i, j) * heckeMat (stdPerm hα' c.1 hc_mem) =
          (Polynomial.X - 1) • heckeMat (stdPerm hα' c.1 hc_mem) +
            Polynomial.X • heckeMat (stdPerm hα' c'.1 hc'_mem) := by
        rw [hmul_step, ← Matrix.mul_assoc, heckeStepC_sq (i, j) hst_ne, Matrix.add_mul,
          Matrix.smul_mul, Matrix.smul_mul, one_mul, ← hmul_step]
      change ((heckeStepC (C := C) (i, j) * heckeMat (stdPerm hα' c.1 c.2)) * heckeMat π) (eSwap t).1 b₀ = _
      rw [hsq, Matrix.add_mul, Matrix.smul_mul, Matrix.smul_mul, Matrix.add_apply,
        Matrix.smul_apply, Matrix.smul_apply, smul_eq_mul, smul_eq_mul]
      change (Polynomial.X - 1) * Φ t c + Polynomial.X * Φ t c' =
        Φ t c' * Polynomial.X + Φ t c * (Polynomial.X - 1)
      ring
  have hinter_word : ∀ steps : AdjacentWord n,
      (∀ st ∈ steps, st.2.val = st.1.val + 1) →
      restrictL (heckeWordProd (C := C) steps) * Φ = Φ * restrictR (heckeWordProd (C := C) steps) := by
    intro steps hadj
    induction steps with
    | nil =>
      have h1L : restrictL (heckeWordProd (C := C) ([] : AdjacentWord n)) = 1 := by
        ext t c
        simp only [restrictL, heckeWordProd, List.map_nil, List.prod_nil, Matrix.one_apply]
        by_cases h : (eSwap t).1 = (eSwap c).1
        · rw [if_pos h, if_pos (eSwap.injective (Subtype.ext h))]
        · rw [if_neg h, if_neg (fun h' => h (congrArg (fun x => (eSwap x).1) h'))]
      have h1R : restrictR (heckeWordProd (C := C) ([] : AdjacentWord n)) = 1 := by
        ext t c
        simp only [restrictR, heckeWordProd, List.map_nil, List.prod_nil, Matrix.one_apply]
        by_cases h : t.1 = c.1
        · rw [if_pos h, if_pos (Subtype.ext h)]
        · rw [if_neg h, if_neg (fun h' => h (congrArg Subtype.val h'))]
      rw [h1L, h1R, one_mul, mul_one]
    | cons st rest ih =>
      have hst := hadj st List.mem_cons_self
      have hrest := ih fun s hs => hadj s (List.mem_cons_of_mem st hs)
      have hsplitL : restrictL (heckeWordProd (C := C) (st :: rest)) =
          restrictL (heckeStepC (C := C) st) * restrictL (heckeWordProd (C := C) rest) := by
        ext t c
        simp only [restrictL, heckeWordProd, List.map_cons, List.prod_cons, Matrix.mul_apply]
        have he1 : (∑ u : W, heckeStepC (C := C) st (eSwap t).1 (eSwap u).1 *
              (heckeWordProd (C := C) rest) (eSwap u).1 (eSwap c).1) =
            ∑ u₀ : W₀, heckeStepC (C := C) st (eSwap t).1 u₀.1 *
              (heckeWordProd (C := C) rest) u₀.1 (eSwap c).1 :=
          Fintype.sum_equiv eSwap _ _ fun _ => rfl
        rw [he1]
        symm
        rw [← Finset.sum_subtype (Finset.univ.filter fun y : ColorWordC n C => wordContent y = α)
          (fun _ => by simp)
          (fun y => heckeStepC (C := C) st (eSwap t).1 y *
            (heckeWordProd (C := C) rest) y (eSwap c).1)]
        rw [Finset.sum_filter]
        refine Finset.sum_congr rfl fun y _ => ?_
        by_cases hy : wordContent y = α
        · rw [if_pos hy]
        · rw [if_neg hy]
          have hne : wordContent (eSwap t).1 ≠ wordContent y := by
            rw [(eSwap t).2]; exact hy.symm
          rw [heckeStepC_eq_zero_of_content_ne st hne, zero_mul]
      have hsplitR : restrictR (heckeWordProd (C := C) (st :: rest)) =
          restrictR (heckeStepC (C := C) st) * restrictR (heckeWordProd (C := C) rest) := by
        ext t c
        simp only [restrictR, heckeWordProd, List.map_cons, List.prod_cons, Matrix.mul_apply]
        symm
        rw [← Finset.sum_subtype (Finset.univ.filter fun y : ColorWordC n C => wordContent y = α')
          (fun _ => by simp)
          (fun y => heckeStepC (C := C) st t.1 y * (heckeWordProd (C := C) rest) y c.1)]
        rw [Finset.sum_filter]
        refine Finset.sum_congr rfl fun y _ => ?_
        by_cases hy : wordContent y = α'
        · rw [if_pos hy]
        · rw [if_neg hy]
          have hne : wordContent t.1 ≠ wordContent y := by rw [t.2]; exact hy.symm
          rw [heckeStepC_eq_zero_of_content_ne st hne, zero_mul]
      rw [hsplitL, hsplitR, Matrix.mul_assoc, hrest, ← Matrix.mul_assoc,
        hinter_step st hst, Matrix.mul_assoc]
  let Aw : Matrix W W (Polynomial ℤ) := restrictL (heckeMat (C := C) w)
  let Bw : Matrix W W (Polynomial ℤ) := restrictR (heckeMat (C := C) w)
  have hAB : Aw * Φ = Φ * Bw :=
    hinter_word (Classical.choose (allReducedExpressions w))
      (Classical.choose_spec (allReducedExpressions w)).1
  let f : Polynomial ℤ →+* ℤ := Polynomial.evalRingHom (1 : ℤ)
  have hfΦ : f.mapMatrix Φ = (1 : Matrix W W ℤ) := by
    ext t c
    simp only [RingHom.mapMatrix_apply, Matrix.map_apply, f, Polynomial.coe_evalRingHom, Φ]
    rw [Matrix.mul_apply, Polynomial.eval_finsetSum]
    simp_rw [Polynomial.eval_mul, heckeMat_eval_one]
    have hcomp_perm : (b₀ ∘ π⁻¹) ∘ (stdPerm hα' c.1 c.2)⁻¹ = (eSwap c).1 := by
      have hp1 : π⁻¹ = πinv := inv_inv πinv
      have hs1 : (stdPerm hα' c.1 c.2)⁻¹ = stdInv hα' c.1 c.2 := inv_inv _
      rw [hp1, hs1]
      ext x
      have h1 := congrFun (baseWord_comp_blockSwapInv α hα k₀ k₁ hk) (stdInv hα' c.1 c.2 x)
      have h2 := congrFun (baseWord_comp_stdInv hα' c.1 c.2) x
      simp only [Function.comp_apply] at h1 h2 ⊢
      change b₀ (πinv (stdInv hα' c.1 c.2 x)) = Equiv.swap k₀ k₁ (c.1 x)
      rw [h1, h2]
    rw [Finset.sum_eq_single (b₀ ∘ π⁻¹)]
    · rw [if_pos rfl, mul_one, hcomp_perm, Matrix.one_apply]
      by_cases h : (eSwap t).1 = (eSwap c).1
      · rw [if_pos h, if_pos (eSwap.injective (Subtype.ext h))]
      · rw [if_neg h, if_neg (fun h' => h (congrArg (fun x => (eSwap x).1) h'))]
    · intro u _ hne
      rw [if_neg hne, mul_zero]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  have hdet_one : f Φ.det = 1 := by
    rw [RingHom.map_det f Φ, hfΦ, Matrix.det_one]
  have hdet_ne : Φ.det ≠ 0 := by
    intro h0
    rw [h0, map_zero] at hdet_one
    exact zero_ne_one hdet_one
  let K := FractionRing (Polynomial ℤ)
  let ι : Polynomial ℤ →+* K := algebraMap (Polynomial ℤ) K
  have hdetK : (ι.mapMatrix Φ).det ≠ 0 := by
    rw [← RingHom.map_det ι Φ]
    intro h0
    exact hdet_ne (IsFractionRing.injective (Polynomial ℤ) K (h0.trans (map_zero ι).symm))
  have hunitK : IsUnit (ι.mapMatrix Φ) :=
    (Matrix.isUnit_iff_isUnit_det _).mpr (isUnit_iff_ne_zero.mpr hdetK)
  obtain ⟨U, hU⟩ := hunitK
  have hABK : ι.mapMatrix Aw * ↑U = ↑U * ι.mapMatrix Bw := by
    rw [hU, ← map_mul ι.mapMatrix, ← map_mul ι.mapMatrix, hAB]
  have htrK : Matrix.trace (ι.mapMatrix Aw) = Matrix.trace (ι.mapMatrix Bw) := by
    calc
      Matrix.trace (ι.mapMatrix Aw) = Matrix.trace ((ι.mapMatrix Aw * ↑U) * ↑U⁻¹) := by
        rw [Matrix.mul_assoc, Units.mul_inv, mul_one]
      _ = Matrix.trace ((↑U * ι.mapMatrix Bw) * ↑U⁻¹) := by rw [hABK]
      _ = Matrix.trace (↑U⁻¹ * (↑U * ι.mapMatrix Bw)) := Matrix.trace_mul_comm _ _
      _ = Matrix.trace (ι.mapMatrix Bw) := by
        rw [← Matrix.mul_assoc, Units.inv_mul, one_mul]
  have htr : Matrix.trace Aw = Matrix.trace Bw := by
    apply IsFractionRing.injective (Polynomial ℤ) K
    have hL : ι (Matrix.trace Aw) = Matrix.trace (ι.mapMatrix Aw) :=
      AddMonoidHom.map_trace ι.toAddMonoidHom Aw
    have hR : ι (Matrix.trace Bw) = Matrix.trace (ι.mapMatrix Bw) :=
      AddMonoidHom.map_trace ι.toAddMonoidHom Bw
    rw [hL, hR, htrK]
  have htrA : Matrix.trace Aw = contentTrace α w := by
    change (∑ t : W, heckeMat (C := C) w (eSwap t).1 (eSwap t).1) = contentTrace α w
    rw [Fintype.sum_equiv eSwap _ (fun u₀ : W₀ => heckeMat (C := C) w u₀.1 u₀.1) (fun _ => rfl)]
    unfold contentTrace
    rw [Finset.sum_filter]
    exact (Finset.sum_subtype (Finset.univ.filter fun c : ColorWordC n C => wordContent c = α)
      (fun _ => by simp) (fun c => heckeMat (C := C) w c c)).symm
  have htrB : Matrix.trace Bw = contentTrace α' w := by
    change (∑ t : W, heckeMat (C := C) w t.1 t.1) = contentTrace α' w
    unfold contentTrace
    rw [Finset.sum_filter]
    exact (Finset.sum_subtype (Finset.univ.filter fun c : ColorWordC n C => wordContent c = α')
      (fun _ => by simp) (fun c => heckeMat (C := C) w c c)).symm
  rw [← htrA, ← htrB, htr]

private lemma existsAdjacentAscent {C : ℕ} (α : Fin C → ℕ) (hnot : ¬ Antitone α) :
    ∃ k₀ k₁ : Fin C, k₁.val = k₀.val + 1 ∧ α k₀ < α k₁ := by
  cases C with
  | zero =>
    exfalso; apply hnot
    intro i; exact i.elim0
  | succ C =>
    by_contra! h
    apply hnot
    exact Fin.antitone_iff_succ_le.mpr fun i => h i.castSucc i.succ rfl

private noncomputable def ascentsCount {C : ℕ} (α : Fin C → ℕ) : ℕ :=
  (Finset.univ.filter fun pq : Fin C × Fin C => pq.1 < pq.2 ∧ α pq.1 < α pq.2).card

private lemma ascentsCount_swap_adj {C : ℕ} (α : Fin C → ℕ) (k₀ k₁ : Fin C)
    (hk : k₁.val = k₀.val + 1) (hasc : α k₀ < α k₁) :
    ascentsCount (α ∘ Equiv.swap k₀ k₁) < ascentsCount α := by
  let s := Equiv.swap k₀ k₁
  let e := s.prodCongr s
  let A := Finset.univ.filter fun pq : Fin C × Fin C => pq.1 < pq.2 ∧ α pq.1 < α pq.2
  have hlt : k₀ < k₁ := by rw [Fin.lt_def]; omega
  have hmem : (k₀, k₁) ∈ A := Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt, hasc⟩
  have himg : (Finset.univ.filter fun pq : Fin C × Fin C =>
      pq.1 < pq.2 ∧ (α ∘ s) pq.1 < (α ∘ s) pq.2).image e ⊆ A.erase (k₀, k₁) := by
    intro xy hxy
    rcases Finset.mem_image.mp hxy with ⟨ab, hab, rfl⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply] at hab
    rcases ab with ⟨a, b⟩
    simp only [e, Equiv.prodCongr_apply, s] at hab ⊢
    rw [Finset.mem_erase, Finset.mem_filter]
    have hnot_pair : (Equiv.swap k₀ k₁ a, Equiv.swap k₀ k₁ b) ≠ (k₀, k₁) := by
      intro heq
      rw [Prod.mk.injEq] at heq
      have ha1 : a = k₁ := (Equiv.swap k₀ k₁).injective (heq.1.trans (Equiv.swap_apply_right k₀ k₁).symm)
      have hb1 : b = k₀ := (Equiv.swap k₀ k₁).injective (heq.2.trans (Equiv.swap_apply_left k₀ k₁).symm)
      subst ha1 hb1
      exact hab.1.not_gt hlt
    refine ⟨hnot_pair, Finset.mem_univ _, ?_, hab.2⟩
    by_cases ha0 : a = k₀ <;> by_cases ha1 : a = k₁ <;>
      by_cases hb0 : b = k₀ <;> by_cases hb1 : b = k₁ <;>
      simp_all [Equiv.swap_apply_def] <;> simp only [Fin.lt_def, Fin.ext_iff] at * <;> omega
  have hcard1 := Finset.card_le_card himg
  rw [Finset.card_image_of_injective _ e.injective] at hcard1
  have hcard2 := Finset.card_erase_add_one hmem
  unfold ascentsCount
  omega

private lemma exists_antitone_contentTrace {n C : ℕ} (α : Fin C → ℕ)
    (hα : ∑ k : Fin C, α k = n) (w : Perm n) :
    ∃ β : Fin C → ℕ, Antitone β ∧ Multiset.map β Finset.univ.val = Multiset.map α Finset.univ.val ∧
      ∑ k : Fin C, β k = n ∧ contentTrace β w = contentTrace α w := by
  have hmain : ∀ m : ℕ, ∀ α : Fin C → ℕ, ascentsCount α = m → ∑ k : Fin C, α k = n →
      ∃ β : Fin C → ℕ, Antitone β ∧ Multiset.map β Finset.univ.val = Multiset.map α Finset.univ.val ∧
        ∑ k : Fin C, β k = n ∧ contentTrace β w = contentTrace α w := by
    intro m
    induction m using Nat.strong_induction_on with
    | h m ih =>
      intro α hm hα
      by_cases hant : Antitone α
      · exact ⟨α, hant, rfl, hα, rfl⟩
      · obtain ⟨k₀, k₁, hk, hasc⟩ := existsAdjacentAscent α hant
        let α' := α ∘ Equiv.swap k₀ k₁
        have hα' : ∑ k : Fin C, α' k = n := by
          simpa only [← hα] using Equiv.sum_comp (Equiv.swap k₀ k₁) α
        have hlt : ascentsCount α' < m := by
          rw [← hm]; exact ascentsCount_swap_adj α k₀ k₁ hk hasc
        obtain ⟨β, hβ_ant, hβ_ms, hβ_sum, hβ_tr⟩ := ih (ascentsCount α') hlt α' rfl hα'
        have hms : Multiset.map α' Finset.univ.val = Multiset.map α Finset.univ.val := by
          change Multiset.map (α ∘ Equiv.swap k₀ k₁) Finset.univ.val = _
          rw [← Multiset.map_map]
          congr 1
          exact congrArg Finset.val (Finset.map_univ_equiv (Equiv.swap k₀ k₁))
        have htr : contentTrace α' w = contentTrace α w :=
          (contentTrace_swap_adj α hα k₀ k₁ hk w).symm
        exact ⟨β, hβ_ant, hβ_ms.trans hms, hβ_sum, hβ_tr.trans htr⟩
  exact hmain (ascentsCount α) α rfl hα

private def partOf {C a : ℕ} (α : Fin C → ℕ) (hα : ∑ k : Fin C, α k = a) : Nat.Partition a :=
  Nat.Partition.ofSums a (Finset.univ.val.map α) (by
    change (Finset.univ.val.map α).sum = a
    simpa [Finset.sum_eq_multiset_sum] using hα)

private lemma antitone_zero_tail {a C : ℕ} (β : Fin C → ℕ) (hβ : Antitone β)
    (hsum : ∑ k : Fin C, β k = a) (k : Fin C) (hk : a ≤ k.val) : β k = 0 := by
  by_contra hpos
  have hge1 : 1 ≤ β k := Nat.pos_of_ne_zero hpos
  have hk_lt := k.isLt
  have h1 : a + 1 ≤ ∑ j : Fin C, if j.val ≤ k.val then 1 else 0 := by
    have hset : (Finset.univ.filter fun j : Fin C => j.val ≤ k.val) =
        (Finset.range (k.val + 1)).attach.image fun x => ⟨x.1, by have := Finset.mem_range.mp x.2; omega⟩ := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image, Finset.mem_attach,
        Subtype.exists]
      constructor
      · intro hj; exact ⟨j.val, Finset.mem_range.mpr (by omega), Fin.ext rfl⟩
      · rintro ⟨x, hx, rfl⟩; exact Finset.mem_range.mp hx |> Nat.lt_succ_iff.mp
    rw [← Finset.card_filter, hset, Finset.card_image_of_injective _ (fun x y h =>
      Subtype.ext (congrArg Fin.val h)), Finset.card_attach, Finset.card_range]
    omega
  have h2 : (∑ j : Fin C, if j.val ≤ k.val then 1 else 0) ≤ ∑ j : Fin C, β j := by
    refine Finset.sum_le_sum fun j _ => ?_
    split_ifs with hj
    · exact le_trans hge1 (hβ (Fin.le_def.mpr hj))
    · exact Nat.zero_le _
  omega

private lemma antitone_sort_parts {a C : ℕ} (hle : a ≤ C) (β : Fin C → ℕ) (hβ : Antitone β)
    (hsum : ∑ k : Fin C, β k = a) (i : Fin a) :
    (((partOf β hsum).parts.sort (· ≥ ·))[i.val]?.getD 0) = β (Fin.castLE hle i) := by
  let l0 : List ℕ := List.ofFn β
  have hms : (↑l0 : Multiset ℕ) = Finset.univ.val.map β := by
    dsimp only [l0]
    rw [List.ofFn_eq_map, ← Multiset.map_coe]
    rfl
  let l : List ℕ := l0.filter (· != 0)
  have hl_ms : (↑l : Multiset ℕ) = (partOf β hsum).parts := by
    change ((l0.filter (· != 0) : List ℕ) : Multiset ℕ) = (Finset.univ.val.map β).filter (· ≠ 0)
    rw [← hms, Multiset.filter_coe]
    congr 1
    apply List.filter_congr
    intro x _
    by_cases hx : x = 0 <;> simp [hx]
  have hpair0 : l0.Pairwise (· ≥ ·) := by
    rw [List.pairwise_iff_getElem]
    intro p q hp hq hpq
    simp only [l0, List.length_ofFn] at hp hq
    simp only [l0, List.getElem_ofFn]
    exact hβ (Fin.le_def.mpr hpq.le)
  have hpair : l.Pairwise (· ≥ ·) := hpair0.sublist List.filter_sublist
  have hsort : (partOf β hsum).parts.sort (· ≥ ·) = l := by
    rw [← hl_ms]
    have hperm : ((↑l : Multiset ℕ).sort (· ≥ ·)).Perm l :=
      Multiset.coe_eq_coe.mp (Multiset.sort_eq _ _)
    exact List.Perm.eq_of_pairwise (fun _ _ _ _ h1 h2 => le_antisymm h2 h1)
      (Multiset.pairwise_sort _ _) hpair hperm
  rw [hsort]
  have hz : ∀ j : Fin C, a ≤ j.val → β j = 0 := antitone_zero_tail β hβ hsum
  have hfilter_take : l = (l0.take a).filter (· != 0) := by
    have hsplit : l0 = l0.take a ++ l0.drop a := (List.take_append_drop a l0).symm
    have hdrop0 : (l0.drop a).filter (· != 0) = [] := by
      rw [List.filter_eq_nil_iff]
      intro x hx
      rw [List.mem_iff_getElem] at hx
      rcases hx with ⟨k, hk, rfl⟩
      simp only [l0, List.getElem_drop, List.length_drop, List.length_ofFn] at hk ⊢
      rw [List.getElem_ofFn]
      have hge : a ≤ a + k := Nat.le_add_right a k
      simp [hz ⟨a + k, by omega⟩ hge]
    conv_lhs => rw [hsplit, List.filter_append, hdrop0, List.append_nil]
  have hanti_take : (l0.take a).filter (· != 0) =
      (List.ofFn (fun x : Fin a => β (Fin.castLE hle x))).filter (· != 0) := by
    congr 1
    apply List.ext_getElem
    · simp [l0, List.length_take, List.length_ofFn, hle]
    · intro k hk1 hk2
      simp only [l0, List.getElem_take, List.getElem_ofFn]
      rfl
  let la := List.ofFn (fun x : Fin a => β (Fin.castLE hle x))
  let p_count := (Finset.univ.filter fun x : Fin a => β (Fin.castLE hle x) ≠ 0).card
  have hp_le : p_count ≤ a := by
    simpa using Finset.card_le_univ (Finset.univ.filter fun x : Fin a => β (Fin.castLE hle x) ≠ 0)
  have hanti_a : Antitone (fun x : Fin a => β (Fin.castLE hle x)) :=
    fun x y hxy => hβ hxy
  have hnz_iff : ∀ x : Fin a, β (Fin.castLE hle x) ≠ 0 ↔ x.val < p_count := by
    intro x
    by_cases hx : β (Fin.castLE hle x) = 0
    · constructor
      · intro h; exact (h hx).elim
      · intro hlt
        exfalso
        have hsub : (Finset.univ.filter fun y : Fin a => β (Fin.castLE hle y) ≠ 0) ⊆
            Finset.univ.filter fun y : Fin a => y.val < x.val := by
          intro y hy
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy ⊢
          by_contra hge
          have hle2 : β (Fin.castLE hle y) ≤ β (Fin.castLE hle x) :=
            hanti_a (Fin.le_def.mpr (not_lt.mp hge))
          omega
        have hcard := Finset.card_le_card hsub
        have hlt2 : (Finset.univ.filter fun y : Fin a => y.val < x.val).card ≤ x.val := by
          have hsub2 : (Finset.univ.filter fun y : Fin a => y.val < x.val) ⊆
              (Finset.range x.val).attach.image fun z => ⟨z.1, by have := Finset.mem_range.mp z.2; have := x.isLt; omega⟩ := by
            intro y hy
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy
            exact Finset.mem_image.mpr ⟨⟨y.val, Finset.mem_range.mpr hy⟩, Finset.mem_attach _ _, Fin.ext rfl⟩
          calc
            (Finset.univ.filter fun y : Fin a => y.val < x.val).card ≤ _ := Finset.card_le_card hsub2
            _ ≤ (Finset.range x.val).attach.card := Finset.card_image_le
            _ = x.val := by simp
        dsimp only [p_count] at hlt
        omega
    · constructor
      · intro _
        have hsub : (Finset.univ.filter fun y : Fin a => y.val ≤ x.val) ⊆
            Finset.univ.filter fun y : Fin a => β (Fin.castLE hle y) ≠ 0 := by
          intro y hy
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy ⊢
          have hle2 : β (Fin.castLE hle x) ≤ β (Fin.castLE hle y) := hanti_a (Fin.le_def.mpr hy)
          omega
        have hcard := Finset.card_le_card hsub
        have h1 : x.val + 1 ≤ (Finset.univ.filter fun y : Fin a => y.val ≤ x.val).card := by
          have himg : (Finset.range (x.val + 1)).attach.image (fun z =>
              (⟨z.1, by have := Finset.mem_range.mp z.2; have := x.isLt; omega⟩ : Fin a)) ⊆
              Finset.univ.filter fun y : Fin a => y.val ≤ x.val := by
            intro y hy
            rcases Finset.mem_image.mp hy with ⟨z, _, rfl⟩
            exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_range.mp z.2 |> Nat.lt_succ_iff.mp⟩
          have hc := Finset.card_le_card himg
          rw [Finset.card_image_of_injective _ (fun z₁ z₂ h => Subtype.ext (congrArg Fin.val h)),
            Finset.card_attach, Finset.card_range] at hc
          exact hc
        dsimp only [p_count]
        omega
      · intro _; exact hx
  have hft : la.filter (· != 0) = la.take p_count := by
    have hsp : la = la.take p_count ++ la.drop p_count := (List.take_append_drop p_count la).symm
    have h1 : (la.take p_count).filter (· != 0) = la.take p_count := by
      rw [List.filter_eq_self]
      intro x hx
      rw [List.mem_iff_getElem] at hx
      rcases hx with ⟨k, hk, rfl⟩
      simp only [List.length_take, la, List.length_ofFn] at hk
      simp only [List.getElem_take, la, List.getElem_ofFn, bne_iff_ne, ne_eq]
      exact (hnz_iff ⟨k, by omega⟩).mpr (by omega)
    have h2 : (la.drop p_count).filter (· != 0) = [] := by
      rw [List.filter_eq_nil_iff]
      intro x hx
      rw [List.mem_iff_getElem] at hx
      rcases hx with ⟨k, hk, rfl⟩
      simp only [List.length_drop, la, List.length_ofFn] at hk
      simp only [List.getElem_drop, la, List.getElem_ofFn, bne_iff_ne, ne_eq, not_not]
      by_contra hnz
      have hlt := (hnz_iff ⟨p_count + k, by omega⟩).mp hnz
      omega
    conv_lhs => rw [hsp, List.filter_append, h1, h2, List.append_nil]
  rw [hfilter_take, hanti_take, hft]
  by_cases hi : i.val < p_count
  · have hlt_len : i.val < (la.take p_count).length := by
      simp [la, List.length_take, List.length_ofFn, hp_le, hi]
    rw [List.getElem?_eq_getElem hlt_len]
    simp [la, List.getElem_take, List.getElem_ofFn, Fin.castLE]
  · have hge_len : (la.take p_count).length ≤ i.val := by
      simp [la, List.length_take, List.length_ofFn]; omega
    rw [List.getElem?_eq_none hge_len, Option.getD_none]
    by_contra hnz
    exact hi ((hnz_iff i).mp (Ne.symm hnz))

private lemma contentTrace_antitone_eq_induced {a C : ℕ} (hle : a ≤ C) (β : Fin C → ℕ)
    (hβ : Antitone β) (hsum : ∑ k : Fin C, β k = a)
    (word_a : Perm a → AdjacentWord a) (hred : ∀ u, ReducedExpression u (word_a u))
    (u : Perm a) :
    contentTrace (C := C) β u = inducedTrivialTrace (partOf β hsum) (word_a u) := by
  have heq_step : ∀ st : Fin a × Fin a, ∀ t c : ColorWord a,
      heckeStepC (C := C) st (Fin.castLE hle ∘ t) (Fin.castLE hle ∘ c) =
      heckeStepC (C := a) st t c := by
    intro st t c
    unfold heckeStepC
    dsimp only
    have hcomp : (Fin.castLE hle ∘ c) ∘ Equiv.swap st.1 st.2 =
        Fin.castLE hle ∘ (c ∘ Equiv.swap st.1 st.2) := rfl
    have hlt_w : ∀ x y : Fin a, Fin.castLE hle x < Fin.castLE hle y ↔ x < y :=
      fun _ _ => Iff.rfl
    have heq_w : ∀ x y : ColorWord a, Fin.castLE hle ∘ x = Fin.castLE hle ∘ y ↔ x = y := by
      intro x y
      constructor
      · intro h; ext j; exact Fin.ext (congrArg Fin.val (congrFun h j))
      · intro h; rw [h]
    simp only [Function.comp_apply, hcomp, Fin.castLE_inj, hlt_w, heq_w]
    rfl
  have hzero_step : ∀ st : Fin a × Fin a, ∀ t : ColorWord a, ∀ y : ColorWordC a C,
      heckeStepC (C := C) st (Fin.castLE hle ∘ t) y ≠ 0 → ∃ u₀ : ColorWord a, y = Fin.castLE hle ∘ u₀ := by
    intro st t y hne
    have hwc : wordContent (Fin.castLE hle ∘ t) = wordContent y := by
      by_contra hne_wc
      exact hne (heckeStepC_eq_zero_of_content_ne st hne_wc)
    have hlt_a : ∀ j : Fin a, (y j).val < a := by
      intro j
      by_contra! hge
      have hpos : 0 < wordContent y (y j) :=
        Finset.card_pos.mpr ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ j, rfl⟩⟩
      rw [← hwc] at hpos
      unfold wordContent at hpos
      have hempty : (Finset.univ.filter fun m : Fin a => Fin.castLE hle (t m) = y j) = ∅ := by
        rw [Finset.filter_eq_empty_iff]
        intro m _ hmeq
        have hv := congrArg Fin.val hmeq
        simp only [Fin.val_castLE] at hv
        have := (t m).isLt
        omega
      rw [hempty, Finset.card_empty] at hpos
      omega
    exact ⟨fun j => ⟨(y j).val, hlt_a j⟩, by ext j; rfl⟩
  have heq_word : ∀ steps : AdjacentWord a, ∀ t c : ColorWord a,
      heckeWordProd (C := C) steps (Fin.castLE hle ∘ t) (Fin.castLE hle ∘ c) =
      heckeWordProd (C := a) steps t c := by
    intro steps
    induction steps with
    | nil =>
      intro t c
      simp only [heckeWordProd, List.map_nil, List.prod_nil, Matrix.one_apply]
      split_ifs with h1 h2
      · rfl
      · exfalso; apply h2; ext j; exact Fin.ext (congrArg Fin.val (congrFun h1 j))
      · exfalso; apply h1; rw [h2]
      · rfl
    | cons st rest ih =>
      intro t c
      simp only [heckeWordProd, List.map_cons, List.prod_cons, Matrix.mul_apply]
      let lift : ColorWord a → ColorWordC a C := fun y => Fin.castLE hle ∘ y
      have hinj : Function.Injective lift := by
        intro y₁ y₂ h; ext j; exact Fin.ext (congrArg Fin.val (congrFun h j))
      have hsub : (∑ y : ColorWordC a C,
            heckeStepC (C := C) st (lift t) y * heckeWordProd (C := C) rest y (lift c)) =
          ∑ y ∈ Finset.univ.image lift,
            heckeStepC (C := C) st (lift t) y * heckeWordProd (C := C) rest y (lift c) := by
        symm
        refine Finset.sum_subset (Finset.subset_univ _) fun y _ hy_not => ?_
        by_cases hz : heckeStepC (C := C) st (lift t) y = 0
        · rw [hz, zero_mul]
        · exfalso
          obtain ⟨y₀, hy₀⟩ := hzero_step st t y hz
          exact hy_not (Finset.mem_image.mpr ⟨y₀, Finset.mem_univ _, hy₀.symm⟩)
      rw [hsub, Finset.sum_image (fun y₁ _ y₂ _ h => hinj h)]
      refine Finset.sum_congr rfl fun y _ => ?_
      dsimp only [lift]
      rw [heq_step, ih y c]
  have heq_mat : ∀ t c : ColorWord a,
      heckeMat (C := C) u (Fin.castLE hle ∘ t) (Fin.castLE hle ∘ c) =
      heckeMat (C := a) u t c := by
    intro t c
    rw [← heckeWordProd_eq_heckeMat (C := C) (hred u),
      ← heckeWordProd_eq_heckeMat (C := a) (hred u)]
    exact heq_word (word_a u) t c
  have hword_map : ∀ c : ColorWordC a C, wordContent c = β →
      ∃ c' : ColorWord a, c = Fin.castLE hle ∘ c' := by
    intro c hc
    have hlt : ∀ j : Fin a, (c j).val < a := by
      intro j
      by_contra! hge
      have hpos : 0 < β (c j) := by
        rw [← hc]
        exact Finset.card_pos.mpr ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ j, rfl⟩⟩
      have h0 := antitone_zero_tail β hβ hsum (c j) hge
      omega
    exact ⟨fun j => ⟨(c j).val, hlt j⟩, by ext j; rfl⟩
  have hwc_iff : ∀ c' : ColorWord a,
      wordContent (Fin.castLE hle ∘ c') = β ↔ HasWeight (partOf β hsum) c' := by
    intro c'
    constructor
    · intro h i
      have hi := congrFun h (Fin.castLE hle i)
      rw [antitone_sort_parts hle β hβ hsum i, ← hi]
      unfold wordContent
      congr 1
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply, Fin.castLE_inj]
    · intro hw
      ext k
      rcases lt_or_ge k.val a with hlt | hge
      · let i : Fin a := ⟨k.val, hlt⟩
        have hk : k = Fin.castLE hle i := Fin.ext rfl
        rw [hk, ← antitone_sort_parts hle β hβ hsum i, ← hw i]
        unfold wordContent
        congr 1
        ext j
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply, Fin.castLE_inj]
      · rw [antitone_zero_tail β hβ hsum k hge]
        unfold wordContent
        rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
        intro j _ heq
        have hv := congrArg Fin.val heq
        simp only [Function.comp_apply, Fin.val_castLE] at hv
        have := (c' j).isLt
        omega
  unfold contentTrace inducedTrivialTrace
  let lift : ColorWord a → ColorWordC a C := fun c' => Fin.castLE hle ∘ c'
  have hinj : Function.Injective lift := by
    intro c₁ c₂ h; ext j; exact Fin.ext (congrArg Fin.val (congrFun h j))
  have hsub : (∑ c : ColorWordC a C, if wordContent c = β then heckeMat (C := C) u c c else 0) =
      ∑ c ∈ Finset.univ.image lift, if wordContent c = β then heckeMat (C := C) u c c else 0 := by
    symm
    refine Finset.sum_subset (Finset.subset_univ _) fun c _ hc_not => ?_
    by_cases hc : wordContent c = β
    · exfalso
      obtain ⟨c', hc'⟩ := hword_map c hc
      exact hc_not (Finset.mem_image.mpr ⟨c', Finset.mem_univ _, hc'.symm⟩)
    · rw [if_neg hc]
  rw [hsub, Finset.sum_image (fun c₁ _ c₂ _ h => hinj h)]
  refine Finset.sum_congr rfl fun c' _ => ?_
  dsimp only [lift]
  rw [hwc_iff c']
  split_ifs
  · have hm : ((word_a u).map (heckeStep (n := a))).prod c' c' = heckeMat (C := a) u c' c' := by
      rw [← heckeWordProd_eq_heckeMat (C := a) (hred u)]
      simp only [heckeWordProd]
      simp_rw [heckeStepC_eq_heckeStep]
    rw [hm, heq_mat]
  · rfl

private lemma partOf_eq_of_map_eq {C a : ℕ} {α β : Fin C → ℕ}
    (hα : ∑ k : Fin C, α k = a) (hβ : ∑ k : Fin C, β k = a)
    (hms : Multiset.map β Finset.univ.val = Multiset.map α Finset.univ.val) :
    partOf β hβ = partOf α hα := by
  ext1
  change (Finset.univ.val.map β).filter (· ≠ 0) = (Finset.univ.val.map α).filter (· ≠ 0)
  rw [hms]

private lemma contentTrace_eq_induced {a C : ℕ} (hle : a ≤ C) (α : Fin C → ℕ)
    (hα : ∑ k : Fin C, α k = a)
    (word_a : Perm a → AdjacentWord a) (hred : ∀ u, ReducedExpression u (word_a u))
    (u : Perm a) :
    contentTrace (C := C) α u = inducedTrivialTrace (partOf α hα) (word_a u) := by
  obtain ⟨β, hβ_ant, hβ_ms, hβ_sum, hβ_tr⟩ := exists_antitone_contentTrace α hα u
  rw [← hβ_tr, contentTrace_antitone_eq_induced hle β hβ_ant hβ_sum word_a hred u,
    partOf_eq_of_map_eq hα hβ_sum hβ_ms]

private def liftLeft {a b : ℕ} (steps : AdjacentWord a) : AdjacentWord (a + b) :=
  steps.map fun st => (Fin.castAdd b st.1, Fin.castAdd b st.2)

private def liftRight {a b : ℕ} (steps : AdjacentWord b) : AdjacentWord (a + b) :=
  steps.map fun st => (Fin.natAdd a st.1, Fin.natAdd a st.2)

private lemma liftLeft_reduced {a b : ℕ} {u : Perm a} {steps : AdjacentWord a}
    (hr : ReducedExpression u steps) :
    (∀ st ∈ liftLeft (b := b) steps, st.2.val = st.1.val + 1) ∧
    ((liftLeft (b := b) steps).map fun st => Equiv.swap st.1 st.2).prod = blockPerm u (1 : Perm b) ∧
    (liftLeft (b := b) steps).length = inversionCount u := by
  refine ⟨?_, ?_, ?_⟩
  · intro st hst
    rcases List.mem_map.mp hst with ⟨s, hs, rfl⟩
    simpa [Fin.val_castAdd] using hr.1 s hs
  · have hmap : ((liftLeft (b := b) steps).map fun st => Equiv.swap st.1 st.2) =
        steps.map fun st => blockPerm (Equiv.swap st.1 st.2) (1 : Perm b) := by
      simp only [liftLeft, List.map_map]
      congr 1; funext st; simp [blockPerm_swap_left]
    rw [hmap]
    clear hmap
    have hprod : ∀ l : AdjacentWord a,
        (l.map fun st => blockPerm (Equiv.swap st.1 st.2) (1 : Perm b)).prod =
        blockPerm (l.map fun st => Equiv.swap st.1 st.2).prod (1 : Perm b) := by
      intro l
      induction l with
      | nil => simp [blockPerm_one]
      | cons s r ih => simp [ih, blockPerm_mul]
    rw [hprod, hr.2.1]
  · simp [liftLeft, hr.2.2]

private lemma liftRight_reduced {a b : ℕ} {v : Perm b} {steps : AdjacentWord b}
    (hr : ReducedExpression v steps) :
    (∀ st ∈ liftRight (a := a) steps, st.2.val = st.1.val + 1) ∧
    ((liftRight (a := a) steps).map fun st => Equiv.swap st.1 st.2).prod = blockPerm (1 : Perm a) v ∧
    (liftRight (a := a) steps).length = inversionCount v := by
  refine ⟨?_, ?_, ?_⟩
  · intro st hst
    rcases List.mem_map.mp hst with ⟨s, hs, rfl⟩
    simp only [Fin.val_natAdd]
    have := hr.1 s hs
    omega
  · have hmap : ((liftRight (a := a) steps).map fun st => Equiv.swap st.1 st.2) =
        steps.map fun st => blockPerm (1 : Perm a) (Equiv.swap st.1 st.2) := by
      simp only [liftRight, List.map_map]
      congr 1; funext st; simp [blockPerm_swap_right]
    rw [hmap]
    clear hmap
    have hprod : ∀ l : AdjacentWord b,
        (l.map fun st => blockPerm (1 : Perm a) (Equiv.swap st.1 st.2)).prod =
        blockPerm (1 : Perm a) (l.map fun st => Equiv.swap st.1 st.2).prod := by
      intro l
      induction l with
      | nil => simp [blockPerm_one]
      | cons s r ih => simp [ih, blockPerm_mul]
    rw [hprod, hr.2.1]
  · simp [liftRight, hr.2.2]

private lemma wordSplitEquiv_sum {a b C : ℕ} :
    ColorWordC (a + b) C ≃ ColorWordC a C × ColorWordC b C :=
  { toFun := fun c => (c ∘ Fin.castAdd b, c ∘ Fin.natAdd a)
    invFun := fun p x => Fin.addCases p.1 p.2 x
    left_inv := by
      intro c; ext x
      refine Fin.addCases (fun i => by simp) (fun j => by simp) x
    right_inv := by
      intro p; ext x <;> simp }

private lemma heckeWordProd_liftLeft {a b C : ℕ} (steps : AdjacentWord a)
    (t c : ColorWordC (a + b) C) :
    heckeWordProd (C := C) (liftLeft steps) t c =
      heckeWordProd (C := C) steps (t ∘ Fin.castAdd b) (c ∘ Fin.castAdd b) *
        (if t ∘ Fin.natAdd a = c ∘ Fin.natAdd a then 1 else 0) := by
  induction steps generalizing t with
  | nil =>
    simp only [liftLeft, List.map_nil, heckeWordProd, List.prod_nil, Matrix.one_apply]
    by_cases h : t = c
    · subst h; simp
    · rw [if_neg h]
      by_cases hL : t ∘ Fin.castAdd b = c ∘ Fin.castAdd b
      · have hR : t ∘ Fin.natAdd a ≠ c ∘ Fin.natAdd a := fun hR => h (by
          ext x; exact Fin.addCases (fun i => congrFun hL i) (fun j => congrFun hR j) x)
        rw [if_neg hR, mul_zero]
      · rw [if_neg hL, zero_mul]
  | cons st rest ih =>
    have hconsL : heckeWordProd (C := C) (liftLeft (st :: rest)) =
        heckeStepC (C := C) (Fin.castAdd b st.1, Fin.castAdd b st.2) *
        heckeWordProd (C := C) (liftLeft rest) := rfl
    rw [hconsL, Matrix.mul_apply]
    let e := wordSplitEquiv_sum (a := a) (b := b) (C := C)
    rw [Fintype.sum_equiv e _ (fun p : ColorWordC a C × ColorWordC b C =>
      heckeStepC (C := C) (Fin.castAdd b st.1, Fin.castAdd b st.2) t (e.symm p) *
        heckeWordProd (C := C) (liftLeft rest) (e.symm p) c)
      (fun _ => by simp [e])]
    have hsplit_step : ∀ p : ColorWordC a C × ColorWordC b C,
        heckeStepC (C := C) (Fin.castAdd b st.1, Fin.castAdd b st.2) t (e.symm p) =
        heckeStepC (C := C) st (t ∘ Fin.castAdd b) p.1 *
          (if t ∘ Fin.natAdd a = p.2 then 1 else 0) := by
      intro p
      have hep1 : (e.symm p) ∘ Fin.castAdd b = p.1 := by ext i; simp [e, wordSplitEquiv_sum]
      have hep2 : (e.symm p) ∘ Fin.natAdd a = p.2 := by ext j; simp [e, wordSplitEquiv_sum]
      have hcomp : (e.symm p) ∘ Equiv.swap (Fin.castAdd b st.1) (Fin.castAdd b st.2) =
          e.symm (p.1 ∘ Equiv.swap st.1 st.2, p.2) := by
        ext x
        refine Fin.addCases (fun i => ?_) (fun j => ?_) x
        · simp only [Function.comp_apply, Equiv.swap_apply_def, Fin.castAdd_inj, e, wordSplitEquiv_sum,
            Fin.addCases_left]
          split_ifs <;> rfl
        · have h1 : Fin.natAdd a j ≠ Fin.castAdd b st.1 := fun h => by
            have hv := congrArg Fin.val h; simp only [Fin.val_natAdd, Fin.val_castAdd] at hv
            have := st.1.isLt; omega
          have h2 : Fin.natAdd a j ≠ Fin.castAdd b st.2 := fun h => by
            have hv := congrArg Fin.val h; simp only [Fin.val_natAdd, Fin.val_castAdd] at hv
            have := st.2.isLt; omega
          simp only [Function.comp_apply, Equiv.swap_apply_of_ne_of_ne h1 h2, e, wordSplitEquiv_sum,
            Fin.addCases_right]
      have hteq : t = e.symm p ↔ t ∘ Fin.castAdd b = p.1 ∧ t ∘ Fin.natAdd a = p.2 := by
        constructor
        · intro h; rw [h]; exact ⟨hep1, hep2⟩
        · rintro ⟨h1, h2⟩
          ext x
          refine Fin.addCases (fun i => by simpa [e, wordSplitEquiv_sum] using congrFun h1 i)
            (fun j => by simpa [e, wordSplitEquiv_sum] using congrFun h2 j) x
      have htsw : t = (e.symm p) ∘ Equiv.swap (Fin.castAdd b st.1) (Fin.castAdd b st.2) ↔
          t ∘ Fin.castAdd b = p.1 ∘ Equiv.swap st.1 st.2 ∧ t ∘ Fin.natAdd a = p.2 := by
        rw [hcomp]
        constructor
        · intro h; rw [h]
          exact ⟨by ext i; simp [e, wordSplitEquiv_sum], by ext j; simp [e, wordSplitEquiv_sum]⟩
        · rintro ⟨h1, h2⟩
          ext x
          refine Fin.addCases (fun i => by simpa [e, wordSplitEquiv_sum] using congrFun h1 i)
            (fun j => by simpa [e, wordSplitEquiv_sum] using congrFun h2 j) x
      unfold heckeStepC
      dsimp only
      have hc1 : (e.symm p) (Fin.castAdd b st.1) = p.1 st.1 := by simp [e, wordSplitEquiv_sum]
      have hc2 : (e.symm p) (Fin.castAdd b st.2) = p.1 st.2 := by simp [e, wordSplitEquiv_sum]
      rw [hc1, hc2, hteq, htsw]
      by_cases hp2 : t ∘ Fin.natAdd a = p.2
      · rw [if_pos hp2, mul_one]
        simp only [hp2, and_true]
      · rw [if_neg hp2, mul_zero]
        simp only [hp2, and_false, ite_false, add_zero]
        split_ifs <;> rfl
    simp_rw [hsplit_step]
    have hprod_sum : (∑ p : ColorWordC a C × ColorWordC b C,
        (heckeStepC (C := C) st (t ∘ Fin.castAdd b) p.1 * (if t ∘ Fin.natAdd a = p.2 then 1 else 0)) *
        heckeWordProd (C := C) (liftLeft rest) (e.symm p) c) =
        ∑ p : ColorWordC a C × ColorWordC b C,
          (heckeStepC (C := C) st (t ∘ Fin.castAdd b) p.1 *
            heckeWordProd (C := C) rest p.1 (c ∘ Fin.castAdd b)) *
          ((if t ∘ Fin.natAdd a = p.2 then 1 else 0) *
            (if p.2 = c ∘ Fin.natAdd a then 1 else 0)) := by
      refine Finset.sum_congr rfl fun p _ => ?_
      have ihp := ih (e.symm p)
      have hep1 : (e.symm p) ∘ Fin.castAdd b = p.1 := by ext i; simp [e, wordSplitEquiv_sum]
      have hep2 : (e.symm p) ∘ Fin.natAdd a = p.2 := by ext j; simp [e, wordSplitEquiv_sum]
      rw [hep1, hep2] at ihp
      rw [ihp]
      ring
    rw [hprod_sum, Fintype.sum_prod_type]
    have hsum_R : ∀ p₁ : ColorWordC a C,
        (∑ p₂ : ColorWordC b C,
          (heckeStepC (C := C) st (t ∘ Fin.castAdd b) p₁ *
            heckeWordProd (C := C) rest p₁ (c ∘ Fin.castAdd b)) *
          ((if t ∘ Fin.natAdd a = p₂ then 1 else 0) *
            (if p₂ = c ∘ Fin.natAdd a then 1 else 0))) =
        (heckeStepC (C := C) st (t ∘ Fin.castAdd b) p₁ *
          heckeWordProd (C := C) rest p₁ (c ∘ Fin.castAdd b)) *
        (if t ∘ Fin.natAdd a = c ∘ Fin.natAdd a then 1 else 0) := by
      intro p₁
      rw [← Finset.mul_sum]
      congr 1
      rw [Finset.sum_eq_single (t ∘ Fin.natAdd a)]
      · rw [if_pos rfl, one_mul]
      · intro p₂ _ hne
        rw [if_neg hne.symm, zero_mul]
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    have hcons2 : heckeWordProd (C := C) (st :: rest) =
        heckeStepC (C := C) st * heckeWordProd (C := C) rest := rfl
    simp_rw [hsum_R, ← Finset.sum_mul]
    rw [hcons2, Matrix.mul_apply]

private lemma heckeWordProd_liftRight {a b C : ℕ} (steps : AdjacentWord b)
    (t c : ColorWordC (a + b) C) :
    heckeWordProd (C := C) (liftRight steps) t c =
      (if t ∘ Fin.castAdd b = c ∘ Fin.castAdd b then 1 else 0) *
        heckeWordProd (C := C) steps (t ∘ Fin.natAdd a) (c ∘ Fin.natAdd a) := by
  induction steps generalizing t with
  | nil =>
    simp only [liftRight, List.map_nil, heckeWordProd, List.prod_nil, Matrix.one_apply]
    by_cases h : t = c
    · subst h; simp
    · rw [if_neg h]
      by_cases hL : t ∘ Fin.castAdd b = c ∘ Fin.castAdd b
      · have hR : t ∘ Fin.natAdd a ≠ c ∘ Fin.natAdd a := fun hR => h (by
          ext x; exact Fin.addCases (fun i => congrFun hL i) (fun j => congrFun hR j) x)
        rw [if_neg hR, mul_zero]
      · rw [if_neg hL, zero_mul]
  | cons st rest ih =>
    have hconsR : heckeWordProd (C := C) (liftRight (st :: rest)) =
        heckeStepC (C := C) (Fin.natAdd a st.1, Fin.natAdd a st.2) *
        heckeWordProd (C := C) (liftRight rest) := rfl
    rw [hconsR, Matrix.mul_apply]
    let e := wordSplitEquiv_sum (a := a) (b := b) (C := C)
    rw [Fintype.sum_equiv e _ (fun p : ColorWordC a C × ColorWordC b C =>
      heckeStepC (C := C) (Fin.natAdd a st.1, Fin.natAdd a st.2) t (e.symm p) *
        heckeWordProd (C := C) (liftRight rest) (e.symm p) c)
      (fun _ => by simp [e])]
    have hsplit_step : ∀ p : ColorWordC a C × ColorWordC b C,
        heckeStepC (C := C) (Fin.natAdd a st.1, Fin.natAdd a st.2) t (e.symm p) =
        (if t ∘ Fin.castAdd b = p.1 then 1 else 0) *
          heckeStepC (C := C) st (t ∘ Fin.natAdd a) p.2 := by
      intro p
      have hep1 : (e.symm p) ∘ Fin.castAdd b = p.1 := by ext i; simp [e, wordSplitEquiv_sum]
      have hep2 : (e.symm p) ∘ Fin.natAdd a = p.2 := by ext j; simp [e, wordSplitEquiv_sum]
      have hcomp : (e.symm p) ∘ Equiv.swap (Fin.natAdd a st.1) (Fin.natAdd a st.2) =
          e.symm (p.1, p.2 ∘ Equiv.swap st.1 st.2) := by
        ext x
        refine Fin.addCases (fun i => ?_) (fun j => ?_) x
        · have h1 : Fin.castAdd b i ≠ Fin.natAdd a st.1 := fun h => by
            have hv := congrArg Fin.val h; simp only [Fin.val_natAdd, Fin.val_castAdd] at hv
            have := i.isLt; omega
          have h2 : Fin.castAdd b i ≠ Fin.natAdd a st.2 := fun h => by
            have hv := congrArg Fin.val h; simp only [Fin.val_natAdd, Fin.val_castAdd] at hv
            have := i.isLt; omega
          simp only [Function.comp_apply, Equiv.swap_apply_of_ne_of_ne h1 h2, e, wordSplitEquiv_sum,
            Fin.addCases_left]
        · simp only [Function.comp_apply, Equiv.swap_apply_def, e, wordSplitEquiv_sum,
            Fin.addCases_right]
          have heq1 : Fin.natAdd a j = Fin.natAdd a st.1 ↔ j = st.1 := by
            constructor
            · intro h; apply Fin.ext; have hv := congrArg Fin.val h; simp only [Fin.val_natAdd] at hv; omega
            · rintro rfl; rfl
          have heq2 : Fin.natAdd a j = Fin.natAdd a st.2 ↔ j = st.2 := by
            constructor
            · intro h; apply Fin.ext; have hv := congrArg Fin.val h; simp only [Fin.val_natAdd] at hv; omega
            · rintro rfl; rfl
          rw [heq1, heq2]
          split_ifs <;> rfl
      have hteq : t = e.symm p ↔ t ∘ Fin.castAdd b = p.1 ∧ t ∘ Fin.natAdd a = p.2 := by
        constructor
        · intro h; rw [h]; exact ⟨hep1, hep2⟩
        · rintro ⟨h1, h2⟩
          ext x
          refine Fin.addCases (fun i => by simpa [e, wordSplitEquiv_sum] using congrFun h1 i)
            (fun j => by simpa [e, wordSplitEquiv_sum] using congrFun h2 j) x
      have htsw : t = (e.symm p) ∘ Equiv.swap (Fin.natAdd a st.1) (Fin.natAdd a st.2) ↔
          t ∘ Fin.castAdd b = p.1 ∧ t ∘ Fin.natAdd a = p.2 ∘ Equiv.swap st.1 st.2 := by
        rw [hcomp]
        constructor
        · intro h; rw [h]
          exact ⟨by ext i; simp [e, wordSplitEquiv_sum], by ext j; simp [e, wordSplitEquiv_sum]⟩
        · rintro ⟨h1, h2⟩
          ext x
          refine Fin.addCases (fun i => by simpa [e, wordSplitEquiv_sum] using congrFun h1 i)
            (fun j => by simpa [e, wordSplitEquiv_sum] using congrFun h2 j) x
      unfold heckeStepC
      dsimp only
      have hc1 : (e.symm p) (Fin.natAdd a st.1) = p.2 st.1 := by simp [e, wordSplitEquiv_sum]
      have hc2 : (e.symm p) (Fin.natAdd a st.2) = p.2 st.2 := by simp [e, wordSplitEquiv_sum]
      rw [hc1, hc2, hteq, htsw]
      by_cases hp1 : t ∘ Fin.castAdd b = p.1
      · rw [if_pos hp1, one_mul]
        simp only [hp1, true_and]
      · rw [if_neg hp1, zero_mul]
        simp only [hp1, false_and, ite_false, add_zero]
        split_ifs <;> rfl
    simp_rw [hsplit_step]
    have hprod_sum : (∑ p : ColorWordC a C × ColorWordC b C,
        ((if t ∘ Fin.castAdd b = p.1 then 1 else 0) * heckeStepC (C := C) st (t ∘ Fin.natAdd a) p.2) *
        heckeWordProd (C := C) (liftRight rest) (e.symm p) c) =
        ∑ p : ColorWordC a C × ColorWordC b C,
          ((if t ∘ Fin.castAdd b = p.1 then 1 else 0) *
            (if p.1 = c ∘ Fin.castAdd b then 1 else 0)) *
          (heckeStepC (C := C) st (t ∘ Fin.natAdd a) p.2 *
            heckeWordProd (C := C) rest p.2 (c ∘ Fin.natAdd a)) := by
      refine Finset.sum_congr rfl fun p _ => ?_
      have ihp := ih (e.symm p)
      have hep1 : (e.symm p) ∘ Fin.castAdd b = p.1 := by ext i; simp [e, wordSplitEquiv_sum]
      have hep2 : (e.symm p) ∘ Fin.natAdd a = p.2 := by ext j; simp [e, wordSplitEquiv_sum]
      rw [hep1, hep2] at ihp
      rw [ihp]
      ring
    rw [hprod_sum, Fintype.sum_prod_type]
    have hcons2 : heckeWordProd (C := C) (st :: rest) =
        heckeStepC (C := C) st * heckeWordProd (C := C) rest := rfl
    rw [Finset.sum_eq_single (t ∘ Fin.castAdd b)]
    · rw [if_pos rfl, one_mul]
      simp_rw [← Finset.mul_sum]
      rw [hcons2, Matrix.mul_apply]
    · intro p₁ _ hne
      refine Finset.sum_eq_zero fun p₂ _ => ?_
      rw [if_neg hne.symm, zero_mul, zero_mul]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim

private lemma heckeMat_blockPerm_diag {a b : ℕ} (u : Perm a) (v : Perm b)
    (c : ColorWord (a + b)) :
    heckeMat (C := a + b) (blockPerm u v) c c =
      heckeMat (C := a + b) u (c ∘ Fin.castAdd b) (c ∘ Fin.castAdd b) *
      heckeMat (C := a + b) v (c ∘ Fin.natAdd a) (c ∘ Fin.natAdd a) := by
  let su := Classical.choose (allReducedExpressions u)
  let sv := Classical.choose (allReducedExpressions v)
  have hru := Classical.choose_spec (allReducedExpressions u)
  have hrv := Classical.choose_spec (allReducedExpressions v)
  have hL := liftLeft_reduced (b := b) hru
  have hR := liftRight_reduced (a := a) hrv
  have hred_ab : ReducedExpression (blockPerm u v) (liftLeft su ++ liftRight sv) := by
    refine ⟨fun s hs => ?_, ?_, ?_⟩
    · rcases List.mem_append.mp hs with hs | hs
      · exact hL.1 s hs
      · exact hR.1 s hs
    · simp only [List.map_append, List.prod_append, hL.2.1, hR.2.1, blockPerm_mul, mul_one, one_mul]
    · simp only [List.length_append, hL.2.2, hR.2.2]
      exact (inversionCount_block u v).symm
  rw [← heckeWordProd_eq_heckeMat hred_ab]
  simp only [heckeWordProd, List.map_append, List.prod_append]
  change (heckeWordProd (C := a + b) (liftLeft su) *
    heckeWordProd (C := a + b) (liftRight sv)) c c = _
  rw [Matrix.mul_apply]
  let e := wordSplitEquiv_sum (a := a) (b := b) (C := a + b)
  rw [Fintype.sum_equiv e _ (fun p : ColorWordC a (a + b) × ColorWordC b (a + b) =>
    heckeWordProd (C := a + b) (liftLeft su) c (e.symm p) *
      heckeWordProd (C := a + b) (liftRight sv) (e.symm p) c) (fun _ => by simp [e])]
  have hcongr : ∀ p : ColorWordC a (a + b) × ColorWordC b (a + b),
      heckeWordProd (C := a + b) (liftLeft su) c (e.symm p) *
        heckeWordProd (C := a + b) (liftRight sv) (e.symm p) c =
      (if p = e c then
        heckeWordProd (C := a + b) su (c ∘ Fin.castAdd b) (c ∘ Fin.castAdd b) *
          heckeWordProd (C := a + b) sv (c ∘ Fin.natAdd a) (c ∘ Fin.natAdd a)
      else 0) := by
    intro p
    rw [heckeWordProd_liftLeft, heckeWordProd_liftRight]
    have hep1 : (e.symm p) ∘ Fin.castAdd b = p.1 := by ext i; simp [e, wordSplitEquiv_sum]
    have hep2 : (e.symm p) ∘ Fin.natAdd a = p.2 := by ext j; simp [e, wordSplitEquiv_sum]
    rw [hep1, hep2]
    by_cases hp : p = e c
    · subst hp
      simp only [e, wordSplitEquiv_sum, Equiv.coe_fn_mk, ite_true, mul_one, one_mul]
    · have hp_or : c ∘ Fin.castAdd b ≠ p.1 ∨ p.2 ≠ c ∘ Fin.natAdd a := by
        by_contra hboth
        push_neg at hboth
        apply hp
        ext1
        · exact hboth.1.symm
        · exact hboth.2
      rw [if_neg hp]
      rcases hp_or with h1 | h2
      · rw [if_neg (fun h => h1 h.symm), zero_mul, mul_zero]
      · rw [if_neg (fun h => h2 h.symm), mul_zero, zero_mul]
  simp_rw [hcongr]
  simp [heckeMat, su, sv]

private noncomputable def partMults {n : ℕ} (π : Nat.Partition n) (k : Fin n) : ℕ :=
  ((π.parts.sort (· ≥ ·))[k.val]?.getD 0)

private lemma sum_univ_getElem_eq_list_sum (l : List ℕ) :
    (∑ k : Fin l.length, l[k.val]) = l.sum := by
  rw [← Fin.sum_ofFn (fun k : Fin l.length => l[k.val]), List.ofFn_getElem]

private lemma partMults_sum {n : ℕ} (π : Nat.Partition n) :
    ∑ k : Fin n, partMults π k = n := by
  let l := π.parts.sort (· ≥ ·)
  have hl_sum : l.sum = n := by
    rw [← Multiset.sum_coe, Multiset.sort_eq, π.parts_sum]
  have hlen : l.length ≤ n := by
    by_contra! hgt
    have hmem : ∀ x ∈ l, 1 ≤ x := by
      intro x hx
      have hx' : x ∈ π.parts := by rw [← Multiset.sort_eq (· ≥ ·) π.parts]; exact hx
      exact π.parts_pos hx'
    have h1 : l.length ≤ l.sum := by
      induction l with
      | nil => simp
      | cons a t ih =>
        have ha : 1 ≤ a := hmem a List.mem_cons_self
        have ht := ih (fun x hx => hmem x (List.mem_cons_of_mem a hx))
        simp only [List.length_cons, List.sum_cons]
        omega
    omega
  have hsum : (∑ k : Fin n, l[k.val]?.getD 0) = (∑ k : Fin l.length, l[k.val]) := by
    have hinj : ∀ k₁ k₂ : Fin l.length, Fin.castLE hlen k₁ = Fin.castLE hlen k₂ → k₁ = k₂ :=
      fun _ _ h => Fin.ext (congrArg Fin.val h)
    rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.image (Fin.castLE hlen)))]
    · rw [Finset.sum_image (fun k₁ _ k₂ _ h => hinj k₁ k₂ h)]
      refine Finset.sum_congr rfl fun k _ => ?_
      simp only [Fin.val_castLE, List.getElem?_eq_getElem k.isLt, Option.getD_some]
    · intro k _ hk_not
      have hge : l.length ≤ k.val := by
        by_contra! hlt
        exact hk_not (Finset.mem_image.mpr ⟨⟨k.val, hlt⟩, Finset.mem_univ _, Fin.ext rfl⟩)
      rw [List.getElem?_eq_none hge, Option.getD_none]
  rw [show (∑ k : Fin n, partMults π k) = ∑ k : Fin n, l[k.val]?.getD 0 from rfl,
    hsum, sum_univ_getElem_eq_list_sum l, hl_sum]

private noncomputable def splitSlices {a b : ℕ} (π : Nat.Partition (a + b)) :
    Finset (Fin (a + b) → ℕ) :=
  (Fintype.piFinset fun k : Fin (a + b) => Finset.range (partMults π k + 1)).filter
    (fun α => ∑ k : Fin (a + b), α k = a)

private noncomputable def partLeft (n C : ℕ) (α : Fin C → ℕ) : Nat.Partition n :=
  if h : ∑ k : Fin C, α k = n then partOf α h else Nat.Partition.indiscrete n

private lemma partLeft_eq_partOf {n C : ℕ} (α : Fin C → ℕ) (h : ∑ k : Fin C, α k = n) :
    partLeft n C α = partOf α h := dif_pos h

private lemma inducedTrivialTrace_blockPerm {a b : ℕ}
    (word_a : Perm a → AdjacentWord a) (hred_a : ∀ u, ReducedExpression u (word_a u))
    (word_b : Perm b → AdjacentWord b) (hred_b : ∀ v, ReducedExpression v (word_b v))
    (word_ab : Perm (a + b) → AdjacentWord (a + b)) (hred_ab : ∀ w, ReducedExpression w (word_ab w))
    (u : Perm a) (v : Perm b) (π : Nat.Partition (a + b)) :
    inducedTrivialTrace π (word_ab (blockPerm u v)) =
      ∑ α ∈ splitSlices π,
        inducedTrivialTrace (partLeft a (a + b) α) (word_a u) *
        inducedTrivialTrace (partLeft b (a + b) (fun k => partMults π k - α k)) (word_b v) := by
  have htr_ab : inducedTrivialTrace π (word_ab (blockPerm u v)) =
      ∑ c : ColorWord (a + b),
        if wordContent c = partMults π then
          heckeMat (C := a + b) u (c ∘ Fin.castAdd b) (c ∘ Fin.castAdd b) *
          heckeMat (C := a + b) v (c ∘ Fin.natAdd a) (c ∘ Fin.natAdd a)
        else 0 := by
    unfold inducedTrivialTrace
    have hm : ∀ c : ColorWord (a + b),
        ((word_ab (blockPerm u v)).map heckeStep).prod c c =
        heckeMat (C := a + b) (blockPerm u v) c c := by
      intro c
      rw [← heckeWordProd_eq_heckeMat (C := a + b) (hred_ab (blockPerm u v))]
      simp only [heckeWordProd]
      simp_rw [heckeStepC_eq_heckeStep]
    refine Finset.sum_congr rfl fun c _ => ?_
    have hw_iff : HasWeight π c ↔ wordContent c = partMults π := by
      constructor
      · intro h; ext k; exact h k
      · intro h k; exact congrFun h k
    rw [hw_iff]
    split_ifs
    · rw [hm c, heckeMat_blockPerm_diag u v c]
    · rfl
  rw [htr_ab]
  let e := wordSplitEquiv_sum (a := a) (b := b) (C := a + b)
  rw [Fintype.sum_equiv e _ (fun p : ColorWordC a (a + b) × ColorWordC b (a + b) =>
    if wordContent (e.symm p) = partMults π then
      heckeMat (C := a + b) u p.1 p.1 * heckeMat (C := a + b) v p.2 p.2
    else 0) (fun c => by
      have hc1 : (e c).1 = c ∘ Fin.castAdd b := rfl
      have hc2 : (e c).2 = c ∘ Fin.natAdd a := rfl
      simp only [Equiv.symm_apply_apply, hc1, hc2])]
  have hwc_split : ∀ p : ColorWordC a (a + b) × ColorWordC b (a + b),
      wordContent (e.symm p) = fun k => wordContent p.1 k + wordContent p.2 k := by
    intro p; ext k
    unfold wordContent
    have hc1 : (Finset.univ.filter fun j : Fin (a + b) => e.symm p j = k) =
        (Finset.univ.filter fun j : Fin a => p.1 j = k).map (Fin.castAddEmb b) ∪
        (Finset.univ.filter fun j : Fin b => p.2 j = k).map (Fin.natAddEmb a) := by
      ext j
      simp only [Finset.mem_union, Finset.mem_map, Fin.castAddEmb_apply, Fin.natAddEmb_apply,
        Finset.mem_filter, Finset.mem_univ, true_and]
      refine Fin.addCases (fun i => ?_) (fun j' => ?_) j
      · simp only [e, wordSplitEquiv_sum, Fin.addCases_left]
        constructor
        · intro hi; exact Or.inl ⟨i, hi, rfl⟩
        · rintro (⟨i', hi', heq⟩ | ⟨j', _, heq⟩)
          · rwa [← Fin.castAdd_inj.mp heq]
          · exfalso; have hv := congrArg Fin.val heq; simp only [Fin.val_natAdd, Fin.val_castAdd] at hv
            have := i.isLt; omega
      · simp only [e, wordSplitEquiv_sum, Fin.addCases_right]
        constructor
        · intro hj; exact Or.inr ⟨j', hj, rfl⟩
        · rintro (⟨i', _, heq⟩ | ⟨j'', hj'', heq⟩)
          · exfalso; have hv := congrArg Fin.val heq; simp only [Fin.val_natAdd, Fin.val_castAdd] at hv
            have := i'.isLt; omega
          · have hj_eq : j'' = j' := Fin.ext (by
              have hv := congrArg Fin.val heq; simp only [Fin.val_natAdd] at hv; omega)
            rwa [← hj_eq]
    have hdisj : Disjoint
        ((Finset.univ.filter fun j : Fin a => p.1 j = k).map (Fin.castAddEmb b))
        ((Finset.univ.filter fun j : Fin b => p.2 j = k).map (Fin.natAddEmb a)) := by
      rw [Finset.disjoint_left]
      intro x hx1 hx2
      rcases Finset.mem_map.mp hx1 with ⟨i, _, hi⟩
      rcases Finset.mem_map.mp hx2 with ⟨j, _, hj⟩
      have hv := congrArg Fin.val (hi.trans hj.symm)
      simp only [Fin.val_castAdd, Fin.val_natAdd] at hv
      have := i.isLt
      omega
    rw [hc1, Finset.card_union_of_disjoint hdisj, Finset.card_map, Finset.card_map]
  have hcond_iff : ∀ p : ColorWordC a (a + b) × ColorWordC b (a + b),
      (wordContent (e.symm p) = partMults π) ↔
      (wordContent p.1 ∈ splitSlices π ∧ wordContent p.2 = fun k => partMults π k - wordContent p.1 k) := by
    intro p
    rw [hwc_split p]
    constructor
    · intro h
      have h1 : wordContent p.1 ∈ splitSlices π := by
        simp only [splitSlices, Finset.mem_filter, Fintype.mem_piFinset, Finset.mem_range]
        refine ⟨fun k => ?_, wordContent_sum p.1⟩
        have hk := congrFun h k
        omega
      refine ⟨h1, ?_⟩
      ext k
      have hk := congrFun h k
      omega
    · rintro ⟨h1, h2⟩
      simp only [splitSlices, Finset.mem_filter, Fintype.mem_piFinset, Finset.mem_range] at h1
      ext k
      have hle := h1.1 k
      have hk := congrFun h2 k
      omega
  have hsum_alpha : (∑ p : ColorWordC a (a + b) × ColorWordC b (a + b),
        if wordContent (e.symm p) = partMults π then
          heckeMat (C := a + b) u p.1 p.1 * heckeMat (C := a + b) v p.2 p.2
        else 0) =
      ∑ α ∈ splitSlices π,
        (∑ p₁ : ColorWordC a (a + b), if wordContent p₁ = α then heckeMat (C := a + b) u p₁ p₁ else 0) *
        (∑ p₂ : ColorWordC b (a + b), if wordContent p₂ = (fun k => partMults π k - α k) then
          heckeMat (C := a + b) v p₂ p₂ else 0) := by
    have hL1 : (∑ p : ColorWordC a (a + b) × ColorWordC b (a + b),
          if wordContent (e.symm p) = partMults π then
            heckeMat (C := a + b) u p.1 p.1 * heckeMat (C := a + b) v p.2 p.2
          else 0) =
        ∑ p : ColorWordC a (a + b) × ColorWordC b (a + b),
          ∑ α ∈ splitSlices π,
            (if wordContent p.1 = α then heckeMat (C := a + b) u p.1 p.1 else 0) *
            (if wordContent p.2 = (fun k => partMults π k - α k) then
              heckeMat (C := a + b) v p.2 p.2 else 0) := by
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [hcond_iff p]
      by_cases hmem : wordContent p.1 ∈ splitSlices π
      · rw [Finset.sum_eq_single (wordContent p.1)]
        · simp only [hmem, true_and, ite_true]
          split_ifs with h2
          · rfl
          · rw [mul_zero]
        · intro α _ hne
          rw [if_neg (Ne.symm hne), zero_mul]
        · intro hnot; exact (hnot hmem).elim
      · rw [if_neg (fun h => hmem h.1)]
        symm
        refine Finset.sum_eq_zero fun α hα => ?_
        have hne : wordContent p.1 ≠ α := fun h => hmem (h ▸ hα)
        rw [if_neg hne, zero_mul]
    rw [hL1, Finset.sum_comm]
    refine Finset.sum_congr rfl fun α _ => ?_
    rw [Fintype.sum_prod_type, Finset.sum_mul]
    refine Finset.sum_congr rfl fun p₁ _ => ?_
    rw [Finset.mul_sum]
  rw [hsum_alpha]
  refine Finset.sum_congr rfl fun α hα => ?_
  have hα_mem := Finset.mem_filter.mp hα
  have hsum_a : ∑ k : Fin (a + b), α k = a := hα_mem.2
  have hsum_b : ∑ k : Fin (a + b), (partMults π k - α k) = b := by
    have hle : ∀ k : Fin (a + b), α k ≤ partMults π k := fun k => by
      have hr := (Fintype.mem_piFinset.mp hα_mem.1 k)
      rw [Finset.mem_range] at hr
      omega
    have hadd : (∑ k : Fin (a + b), (partMults π k - α k)) + ∑ k : Fin (a + b), α k =
        ∑ k : Fin (a + b), partMults π k := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      exact Nat.sub_add_cancel (hle k)
    have htot := partMults_sum π
    omega
  rw [partLeft_eq_partOf α hsum_a, partLeft_eq_partOf _ hsum_b]
  change contentTrace (C := a + b) α u * contentTrace (C := a + b) (fun k => partMults π k - α k) v = _
  rw [contentTrace_eq_induced (Nat.le_add_right a b) α hsum_a word_a hred_a u,
    contentTrace_eq_induced (Nat.le_add_left b a) _ hsum_b word_b hred_b v]


/-! ### Section 4: Symmetric polynomial coproduct and h-basis linear independence -/

private lemma multiset_prod_X_eq_monomial {σ R : Type*} [Fintype σ] [DecidableEq σ]
    [CommSemiring R] (m : Multiset σ) :
    (m.map (MvPolynomial.X : σ → MvPolynomial σ R)).prod =
      MvPolynomial.monomial (Finsupp.equivFunOnFinite.symm fun i => m.count i) (1 : R) := by
  induction m using Multiset.induction_on with
  | empty =>
    simp only [Multiset.map_zero, Multiset.prod_zero, Multiset.count_zero]
    rw [show (Finsupp.equivFunOnFinite.symm fun _ : σ => (0 : ℕ)) = 0 from Finsupp.ext fun _ => rfl,
      congrFun MvPolynomial.monomial_zero' (1 : R), map_one]
  | cons x s ih =>
    rw [Multiset.map_cons, Multiset.prod_cons, ih]
    have hX : (MvPolynomial.X x : MvPolynomial σ R) = MvPolynomial.monomial (Finsupp.single x 1) 1 := rfl
    rw [hX, MvPolynomial.monomial_mul, mul_one]
    congr 1
    ext i
    simp only [Finsupp.add_apply, Finsupp.coe_equivFunOnFinite_symm, Finsupp.single_apply]
    by_cases hxi : x = i
    · subst hxi; simp [Multiset.count_cons_self, add_comm]
    · simp [Multiset.count_cons_of_ne (Ne.symm hxi), hxi]

private noncomputable def canonMultiset {n : ℕ} (μ : Nat.Partition n) : Multiset (Fin n) :=
  let l := μ.parts.sort (· ≥ ·)
  have hl_sum : l.sum = n := by rw [← Multiset.sum_coe, Multiset.sort_eq, μ.parts_sum]
  have hmem : ∀ x ∈ l, 1 ≤ x := by
    intro x hx
    have hx' : x ∈ μ.parts := by rw [← Multiset.sort_eq (· ≥ ·) μ.parts]; exact hx
    exact μ.parts_pos hx'
  have hlen : l.length ≤ n := by
    have h1 : ∀ t : List ℕ, (∀ x ∈ t, 1 ≤ x) → t.length ≤ t.sum := by
      intro t ht
      induction t with
      | nil => simp
      | cons a r ihr =>
        have ha := ht a List.mem_cons_self
        have hr := ihr fun x hx => ht x (List.mem_cons_of_mem a hx)
        simp only [List.length_cons, List.sum_cons]
        omega
    rw [← hl_sum]
    exact h1 l hmem
  (Finset.univ : Finset (Fin l.length)).val.bind fun k =>
    Multiset.replicate l[k.val] (Fin.castLE hlen k)

private lemma canonMultiset_card {n : ℕ} (μ : Nat.Partition n) :
    (canonMultiset μ).card = n := by
  unfold canonMultiset
  dsimp only
  rw [Multiset.card_bind, Multiset.map_map]
  have hsum : (Finset.univ.val.map fun k : Fin (μ.parts.sort (· ≥ ·)).length =>
      (Multiset.replicate (μ.parts.sort (· ≥ ·))[k.val] _).card).sum =
      ∑ k : Fin (μ.parts.sort (· ≥ ·)).length, (μ.parts.sort (· ≥ ·))[k.val] := by
    simp [Finset.sum_eq_multiset_sum]
  rw [hsum, sum_univ_getElem_eq_list_sum _, ← Multiset.sum_coe, Multiset.sort_eq, μ.parts_sum]

private noncomputable def canonSym {n : ℕ} (μ : Nat.Partition n) : Sym (Fin n) n :=
  ⟨canonMultiset μ, canonMultiset_card μ⟩

private lemma ofSym_canonSym {n : ℕ} (μ : Nat.Partition n) :
    Nat.Partition.ofSym (canonSym μ) = μ := by
  let l := μ.parts.sort (· ≥ ·)
  have hl_sum : l.sum = n := by rw [← Multiset.sum_coe, Multiset.sort_eq, μ.parts_sum]
  have hmem : ∀ x ∈ l, 1 ≤ x := by
    intro x hx
    have hx' : x ∈ μ.parts := by rw [← Multiset.sort_eq (· ≥ ·) μ.parts]; exact hx
    exact μ.parts_pos hx'
  have hlen : l.length ≤ n := by
    have h1 : ∀ t : List ℕ, (∀ x ∈ t, 1 ≤ x) → t.length ≤ t.sum := by
      intro t ht
      induction t with
      | nil => simp
      | cons a r ihr =>
        have ha := ht a List.mem_cons_self
        have hr := ihr fun x hx => ht x (List.mem_cons_of_mem a hx)
        simp only [List.length_cons, List.sum_cons]
        omega
    rw [← hl_sum]
    exact h1 l hmem
  have hcount : ∀ j : Fin n, (canonMultiset μ).count j =
      if h : j.val < l.length then l[j.val] else 0 := by
    intro j
    unfold canonMultiset
    dsimp only
    rw [Multiset.count_bind]
    have hsum : (Finset.univ.val.map fun k : Fin l.length =>
        Multiset.count j (Multiset.replicate l[k.val] (Fin.castLE hlen k))).sum =
        ∑ k : Fin l.length, if Fin.castLE hlen k = j then l[k.val] else 0 := by
      rw [← Finset.sum_eq_multiset_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Multiset.count_replicate]
      split_ifs with h
      · rw [if_pos h.symm]
      · rw [if_neg (fun h' => h h'.symm)]
    rw [hsum]
    by_cases hj : j.val < l.length
    · rw [dif_pos hj, Finset.sum_eq_single ⟨j.val, hj⟩]
      · rw [if_pos (Fin.ext rfl)]
      · intro k _ hne
        rw [if_neg]
        intro heq
        exact hne (Fin.ext (congrArg Fin.val heq))
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    · rw [dif_neg hj]
      refine Finset.sum_eq_zero fun k _ => ?_
      rw [if_neg]
      intro heq
      have hv := congrArg Fin.val heq
      have := k.isLt
      omega
  have hdedup : (canonMultiset μ).dedup = Finset.univ.val.map (Fin.castLE hlen) := by
    refine Multiset.Nodup.ext (Multiset.nodup_dedup _) ?_ ?_
    · exact Multiset.Nodup.map (fun _ _ h => Fin.ext (congrArg Fin.val h)) Finset.univ.val.nodup
    · intro j
      rw [Multiset.mem_dedup, ← Multiset.count_pos, hcount j, Multiset.mem_map]
      constructor
      · intro hpos
        by_cases hj : j.val < l.length
        · exact ⟨⟨j.val, hj⟩, Finset.mem_univ _, Fin.ext rfl⟩
        · rw [dif_neg hj] at hpos; exact (Nat.lt_irrefl 0 hpos).elim
      · rintro ⟨k, _, rfl⟩
        rw [dif_pos k.isLt]
        exact hmem l[k.val] (List.getElem_mem k.isLt)
  ext1
  change (canonMultiset μ).dedup.map (canonMultiset μ).count = μ.parts
  rw [hdedup, Multiset.map_map]
  have hmap_l : (Finset.univ.val.map ((canonMultiset μ).count ∘ Fin.castLE hlen)) =
      Finset.univ.val.map (fun k : Fin l.length => l[k.val]) := by
    congr 1
    funext k
    simp only [Function.comp_apply, hcount, Fin.val_castLE, dif_pos k.isLt]
  rw [hmap_l]
  have hcoe : (Finset.univ.val.map (fun k : Fin l.length => l[k.val])) = (↑l : Multiset ℕ) := by
    have hinj_eq : (↑(List.ofFn fun k : Fin l.length => l[k.val]) : Multiset ℕ) = ↑l := by
      congr 1
      apply List.ext_getElem
      · simp
      · intro i hi _; simp
    rw [← hinj_eq, List.ofFn_eq_map, ← Multiset.map_coe]
    rfl
  rw [hcoe, Multiset.sort_eq]

private lemma linearIndependent_msymm_rat (n : ℕ) :
    LinearIndependent ℚ (fun μ : Nat.Partition n => MvPolynomial.msymm (Fin n) ℚ μ) := by
  rw [linearIndependent_iff']
  intro S g hsum μ hμ
  let e_μ : Fin n →₀ ℕ := Finsupp.equivFunOnFinite.symm fun i => (canonMultiset μ).count i
  have hcoeff : ∀ ν : Nat.Partition n, (MvPolynomial.msymm (Fin n) ℚ ν).coeff e_μ =
      if ν = μ then (1 : ℚ) else 0 := by
    intro ν
    unfold MvPolynomial.msymm
    rw [MvPolynomial.coeff_sum]
    have hterm : ∀ s : {a : Sym (Fin n) n // Nat.Partition.ofSym a = ν},
        MvPolynomial.coeff e_μ (s.1.1.map MvPolynomial.X).prod =
        if s.1.1 = canonMultiset μ then (1 : ℚ) else 0 := by
      intro s
      rw [multiset_prod_X_eq_monomial, MvPolynomial.coeff_monomial]
      split_ifs with h1 h2 h2
      · rfl
      · exfalso; apply h2; ext i; exact DFunLike.congr_fun h1 i
      · exfalso; apply h1; rw [h2]
      · rfl
    simp_rw [hterm]
    by_cases hν : ν = μ
    · subst hν
      rw [if_pos rfl, Finset.sum_eq_single ⟨canonSym ν, ofSym_canonSym ν⟩]
      · rw [if_pos rfl]
      · intro s _ hne
        rw [if_neg]
        intro hs
        apply hne
        exact Subtype.ext (Subtype.ext hs)
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    · rw [if_neg hν]
      refine Finset.sum_eq_zero fun s _ => ?_
      rw [if_neg]
      intro hs
      apply hν
      have hs_eq : s.1 = canonSym μ := Subtype.ext hs
      calc
        ν = Nat.Partition.ofSym s.1 := s.2.symm
        _ = Nat.Partition.ofSym (canonSym μ) := by rw [hs_eq]
        _ = μ := ofSym_canonSym μ
  have hev := congrArg (fun p : MvPolynomial (Fin n) ℚ => p.coeff e_μ) hsum
  simp only [MvPolynomial.coeff_sum, MvPolynomial.coeff_smul, smul_eq_mul,
    MvPolynomial.coeff_zero] at hev
  simp_rw [hcoeff] at hev
  have hmul : (∑ ν ∈ S, g ν * if ν = μ then (1 : ℚ) else 0) = g μ := by
    rw [Finset.sum_eq_single μ]
    · rw [if_pos rfl, mul_one]
    · intro ν _ hne; rw [if_neg hne, mul_zero]
    · intro hnot; exact (hnot hμ).elim
  rwa [hmul] at hev

private lemma map_msymm {σ R S : Type*} [Fintype σ] [DecidableEq σ]
    [CommSemiring R] [CommSemiring S] (f : R →+* S) {n : ℕ} (μ : Nat.Partition n) :
    MvPolynomial.map f (MvPolynomial.msymm σ R μ) = MvPolynomial.msymm σ S μ := by
  unfold MvPolynomial.msymm
  rw [map_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [← Multiset.prod_hom' s.1.1 (MvPolynomial.map f) MvPolynomial.X]
  simp only [MvPolynomial.map_X]

private lemma map_hsymmPart {σ R S : Type*} [Fintype σ] [DecidableEq σ]
    [CommSemiring R] [CommSemiring S] (f : R →+* S) {n : ℕ} (μ : Nat.Partition n) :
    MvPolynomial.map f (MvPolynomial.hsymmPart σ R μ) = MvPolynomial.hsymmPart σ S μ := by
  unfold MvPolynomial.hsymmPart
  rw [← Multiset.prod_hom' μ.parts (MvPolynomial.map f) (MvPolynomial.hsymm σ R)]
  congr 1
  exact Multiset.map_congr rfl fun k _ => MvPolynomial.map_hsymm σ R k f

private lemma linearIndependent_hsymmPart_rat (n : ℕ)
    (hw : ∀ μ : Nat.Partition n, ∃ w : Nat.Partition n →₀ ℤ, MonomialWeights μ w) :
    LinearIndependent ℚ (fun μ : Nat.Partition n => MvPolynomial.hsymmPart (Fin n) ℚ μ) := by
  let S₁ : Submodule ℚ (MvPolynomial (Fin n) ℚ) :=
    Submodule.span ℚ (Set.range fun μ : Nat.Partition n => MvPolynomial.msymm (Fin n) ℚ μ)
  let S₂ : Submodule ℚ (MvPolynomial (Fin n) ℚ) :=
    Submodule.span ℚ (Set.range fun μ : Nat.Partition n => MvPolynomial.hsymmPart (Fin n) ℚ μ)
  have hle : S₁ ≤ S₂ := by
    rw [Submodule.span_le]
    rintro _ ⟨μ, rfl⟩
    obtain ⟨w, hμ⟩ := hw μ
    have hbasis := (monomial_weights_iff_h_basis μ w).mp hμ n
    have hq := congrArg (MvPolynomial.map (Int.castRingHom ℚ)) hbasis
    rw [map_msymm, map_sum] at hq
    rw [hq]
    refine Submodule.sum_mem S₂ fun part _ => ?_
    rw [map_mul, MvPolynomial.map_C, map_hsymmPart, ← MvPolynomial.smul_eq_C_mul]
    exact Submodule.smul_mem S₂ _ (Submodule.subset_span ⟨part, rfl⟩)
  haveI : Module.Finite ℚ S₂ := Module.Finite.span_of_finite ℚ (Set.finite_range _)
  have h1 : Fintype.card (Nat.Partition n) = Module.finrank ℚ S₁ :=
    (finrank_span_eq_card (linearIndependent_msymm_rat n)).symm
  have h2 : Module.finrank ℚ S₁ ≤ Module.finrank ℚ S₂ := Submodule.finrank_mono hle
  have h3 : Module.finrank ℚ S₂ ≤ Fintype.card (Nat.Partition n) :=
    finrank_range_le_card (fun μ : Nat.Partition n => MvPolynomial.hsymmPart (Fin n) ℚ μ)
  rw [linearIndependent_iff_card_eq_finrank_span]
  change Fintype.card (Nat.Partition n) = Module.finrank ℚ S₂
  omega

private lemma coeff_rename_inl_mul_inr {a b : ℕ} {R : Type*} [CommSemiring R]
    (p : MvPolynomial (Fin a) R) (q : MvPolynomial (Fin b) R)
    (da : Fin a →₀ ℕ) (db : Fin b →₀ ℕ) :
    (MvPolynomial.rename Sum.inl p * MvPolynomial.rename Sum.inr q).coeff
      (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) =
      p.coeff da * q.coeff db := by
  let d : Fin a ⊕ Fin b →₀ ℕ := Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)
  rw [MvPolynomial.coeff_mul]
  let da' : Fin a ⊕ Fin b →₀ ℕ := da.mapDomain Sum.inl
  let db' : Fin a ⊕ Fin b →₀ ℕ := db.mapDomain Sum.inr
  have hsum_d : da' + db' = d := by
    ext x
    rcases x with i | j
    · simp only [da', db', d, Finsupp.add_apply, Finsupp.sumFinsuppAddEquivProdFinsupp_symm_inl]
      have h1 : (da.mapDomain Sum.inl) (Sum.inl i) = da i :=
        Finsupp.mapDomain_apply Sum.inl_injective da i
      have h2 : (db.mapDomain Sum.inr) (Sum.inl i) = 0 :=
        Finsupp.mapDomain_of_notMem_range _ _ (by simp)
      rw [h1, h2, add_zero]
    · simp only [da', db', d, Finsupp.add_apply, Finsupp.sumFinsuppAddEquivProdFinsupp_symm_inr]
      have h1 : (da.mapDomain Sum.inl) (Sum.inr j) = 0 :=
        Finsupp.mapDomain_of_notMem_range _ _ (by simp)
      have h2 : (db.mapDomain Sum.inr) (Sum.inr j) = db j :=
        Finsupp.mapDomain_apply Sum.inr_injective db j
      rw [h1, h2, zero_add]
  rw [Finset.sum_eq_single (da', db')]
  · dsimp only [da', db']
    rw [MvPolynomial.coeff_rename_mapDomain _ Sum.inl_injective,
      MvPolynomial.coeff_rename_mapDomain _ Sum.inr_injective]
  · intro x hx hne
    rw [Finset.mem_antidiagonal] at hx
    by_cases hp0 : (MvPolynomial.rename Sum.inl p).coeff x.1 = 0
    · rw [hp0, zero_mul]
    · by_cases hq0 : (MvPolynomial.rename Sum.inr q).coeff x.2 = 0
      · rw [hq0, mul_zero]
      · exfalso
        have hx1_supp : ∀ j : Fin b, x.1 (Sum.inr j) = 0 := by
          by_contra hnz
          push_neg at hnz
          rcases hnz with ⟨j, hj⟩
          apply hp0
          refine MvPolynomial.coeff_rename_eq_zero _ _ _ fun u hu => ?_
          exfalso
          have := congrArg (fun f : Fin a ⊕ Fin b →₀ ℕ => f (Sum.inr j)) hu
          rw [Finsupp.mapDomain_of_notMem_range _ _ (by simp)] at this
          exact hj this.symm
        have hx2_supp : ∀ i : Fin a, x.2 (Sum.inl i) = 0 := by
          by_contra hnz
          push_neg at hnz
          rcases hnz with ⟨i, hi⟩
          apply hq0
          refine MvPolynomial.coeff_rename_eq_zero _ _ _ fun v hv => ?_
          exfalso
          have := congrArg (fun f : Fin a ⊕ Fin b →₀ ℕ => f (Sum.inl i)) hv
          rw [Finsupp.mapDomain_of_notMem_range _ _ (by simp)] at this
          exact hi this.symm
        apply hne
        ext1
        · ext z
          rcases z with i | j
          · have hadd := congrArg (fun f : Fin a ⊕ Fin b →₀ ℕ => f (Sum.inl i)) hx
            simp only [Finsupp.add_apply, d, Finsupp.sumFinsuppAddEquivProdFinsupp_symm_inl,
              hx2_supp i, add_zero] at hadd
            have hda := congrArg (fun f : Fin a ⊕ Fin b →₀ ℕ => f (Sum.inl i)) hsum_d
            have hdb0 : db' (Sum.inl i) = 0 := Finsupp.mapDomain_of_notMem_range _ _ (by simp)
            simp only [Finsupp.add_apply, hdb0, add_zero, d,
              Finsupp.sumFinsuppAddEquivProdFinsupp_symm_inl] at hda
            exact hadd.trans hda.symm
          · have hda0 : da' (Sum.inr j) = 0 := Finsupp.mapDomain_of_notMem_range _ _ (by simp)
            exact (hx1_supp j).trans hda0.symm
        · ext z
          rcases z with i | j
          · have hdb0 : db' (Sum.inl i) = 0 := Finsupp.mapDomain_of_notMem_range _ _ (by simp)
            exact (hx2_supp i).trans hdb0.symm
          · have hadd := congrArg (fun f : Fin a ⊕ Fin b →₀ ℕ => f (Sum.inr j)) hx
            simp only [Finsupp.add_apply, d, Finsupp.sumFinsuppAddEquivProdFinsupp_symm_inr,
              hx1_supp j, zero_add] at hadd
            have hdb := congrArg (fun f : Fin a ⊕ Fin b →₀ ℕ => f (Sum.inr j)) hsum_d
            have hda0 : da' (Sum.inr j) = 0 := Finsupp.mapDomain_of_notMem_range _ _ (by simp)
            simp only [Finsupp.add_apply, hda0, zero_add, d,
              Finsupp.sumFinsuppAddEquivProdFinsupp_symm_inr] at hdb
            exact hadd.trans hdb.symm
  · intro hnot
    exfalso
    exact hnot (Finset.mem_antidiagonal.mpr hsum_d)

private lemma bivariate_hsymmPart_coeff_eq {a b : ℕ}
    (hla : LinearIndependent ℚ (fun σ : Nat.Partition a => MvPolynomial.hsymmPart (Fin a) ℚ σ))
    (hlb : LinearIndependent ℚ (fun τ : Nat.Partition b => MvPolynomial.hsymmPart (Fin b) ℚ τ))
    (c : Nat.Partition a → Nat.Partition b → ℤ)
    (h : (∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
      MvPolynomial.C (c σ τ) *
        (MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ σ) *
         MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ τ))) = 0) :
    ∀ σ τ, c σ τ = 0 := by
  have hcoeff : ∀ (da : Fin a →₀ ℕ) (db : Fin b →₀ ℕ),
      (∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
        (c σ τ : ℚ) * ((MvPolynomial.hsymmPart (Fin a) ℚ σ).coeff da *
          (MvPolynomial.hsymmPart (Fin b) ℚ τ).coeff db)) = 0 := by
    intro da db
    have h0 := congrArg (fun p : MvPolynomial (Fin a ⊕ Fin b) ℤ =>
      p.coeff (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db))) h
    simp only [MvPolynomial.coeff_sum, MvPolynomial.coeff_C_mul, MvPolynomial.coeff_zero] at h0
    simp_rw [coeff_rename_inl_mul_inr] at h0
    have hq : ((∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
        c σ τ * ((MvPolynomial.hsymmPart (Fin a) ℤ σ).coeff da *
          (MvPolynomial.hsymmPart (Fin b) ℤ τ).coeff db) : ℤ) : ℚ) = 0 := by
      exact_mod_cast h0
    push_cast at hq
    have hca : ∀ σ : Nat.Partition a,
        ((MvPolynomial.hsymmPart (Fin a) ℤ σ).coeff da : ℚ) =
        (MvPolynomial.hsymmPart (Fin a) ℚ σ).coeff da := by
      intro σ
      rw [← map_hsymmPart (Int.castRingHom ℚ) σ, MvPolynomial.coeff_map]
      rfl
    have hcb : ∀ τ : Nat.Partition b,
        ((MvPolynomial.hsymmPart (Fin b) ℤ τ).coeff db : ℚ) =
        (MvPolynomial.hsymmPart (Fin b) ℚ τ).coeff db := by
      intro τ
      rw [← map_hsymmPart (Int.castRingHom ℚ) τ, MvPolynomial.coeff_map]
      rfl
    simpa only [hca, hcb] using hq
  have h1 : ∀ (db : Fin b →₀ ℕ) (σ : Nat.Partition a),
      (∑ τ : Nat.Partition b, (c σ τ : ℚ) * (MvPolynomial.hsymmPart (Fin b) ℚ τ).coeff db) = 0 := by
    intro db σ
    have hpoly : (∑ σ' : Nat.Partition a,
        (∑ τ : Nat.Partition b, (c σ' τ : ℚ) * (MvPolynomial.hsymmPart (Fin b) ℚ τ).coeff db) •
          MvPolynomial.hsymmPart (Fin a) ℚ σ') = 0 := by
      apply MvPolynomial.ext
      intro da
      simp only [MvPolynomial.coeff_sum, MvPolynomial.coeff_smul, smul_eq_mul,
        MvPolynomial.coeff_zero, Finset.sum_mul]
      simpa only [mul_assoc] using hcoeff da db
    exact (linearIndependent_iff'.mp hla) Finset.univ _ hpoly σ (Finset.mem_univ σ)
  intro σ τ
  have hpoly_b : (∑ τ' : Nat.Partition b, (c σ τ' : ℚ) • MvPolynomial.hsymmPart (Fin b) ℚ τ') = 0 := by
    apply MvPolynomial.ext
    intro db
    simp only [MvPolynomial.coeff_sum, MvPolynomial.coeff_smul, smul_eq_mul,
      MvPolynomial.coeff_zero]
    exact h1 db σ
  have hq0 := (linearIndependent_iff'.mp hlb) Finset.univ _ hpoly_b τ (Finset.mem_univ τ)
  exact Int.cast_eq_zero.mp hq0

private lemma multiset_split_sum {A B : ℕ} (s : Multiset (Fin A ⊕ Fin B)) :
    let m₁ : Multiset (Fin A) := Finset.univ.val.bind fun x : Fin A => Multiset.replicate (s.count (Sum.inl x)) x
    let m₂ : Multiset (Fin B) := Finset.univ.val.bind fun y : Fin B => Multiset.replicate (s.count (Sum.inr y)) y
    m₁.map Sum.inl + m₂.map Sum.inr = s := by
  intro m₁ m₂
  ext z
  rw [Multiset.count_add]
  rcases z with x | y
  · have h2 : (m₂.map Sum.inr).count (Sum.inl x) = 0 := by
      rw [Multiset.count_eq_zero, Multiset.mem_map]
      rintro ⟨y, _, h⟩; exact Sum.inr_ne_inl h
    have h1 : (m₁.map Sum.inl).count (Sum.inl x) = m₁.count x :=
      Multiset.count_map_eq_count' Sum.inl _ Sum.inl_injective _
    rw [h2, add_zero, h1]
    dsimp only [m₁]
    rw [Multiset.count_bind, ← Finset.sum_eq_multiset_sum]
    rw [Finset.sum_eq_single x]
    · simp
    · intro x' _ hne
      rw [Multiset.count_replicate, if_neg (Ne.symm hne)]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  · have h1 : (m₁.map Sum.inl).count (Sum.inr y) = 0 := by
      rw [Multiset.count_eq_zero, Multiset.mem_map]
      rintro ⟨x, _, h⟩; exact Sum.inl_ne_inr h
    have h2 : (m₂.map Sum.inr).count (Sum.inr y) = m₂.count y :=
      Multiset.count_map_eq_count' Sum.inr _ Sum.inr_injective _
    rw [h1, zero_add, h2]
    dsimp only [m₂]
    rw [Multiset.count_bind, ← Finset.sum_eq_multiset_sum]
    rw [Finset.sum_eq_single y]
    · simp
    · intro y' _ hne
      rw [Multiset.count_replicate, if_neg (Ne.symm hne)]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim

private noncomputable def symSumEquiv (A B k : ℕ) :
    (Σ i : Fin (k + 1), Sym (Fin A) i.val × Sym (Fin B) (k - i.val)) ≃ Sym (Fin A ⊕ Fin B) k where
  toFun p :=
    Sym.cast (Nat.add_sub_cancel' (Nat.lt_succ_iff.mp p.1.isLt))
      ((p.2.1.map Sum.inl).append (p.2.2.map Sum.inr))
  invFun s :=
    let m₁ : Multiset (Fin A) := Finset.univ.val.bind fun x : Fin A =>
      Multiset.replicate (s.1.count (Sum.inl x)) x
    let m₂ : Multiset (Fin B) := Finset.univ.val.bind fun y : Fin B =>
      Multiset.replicate (s.1.count (Sum.inr y)) y
    have hsplit : m₁.map Sum.inl + m₂.map Sum.inr = s.1 := multiset_split_sum s.1
    have hcard : m₁.card + m₂.card = k := by
      have hc := congrArg Multiset.card hsplit
      rw [Multiset.card_add, Multiset.card_map, Multiset.card_map, s.2] at hc
      exact hc
    ⟨⟨m₁.card, by omega⟩, ⟨m₁, rfl⟩, ⟨m₂, by dsimp; omega⟩⟩
  left_inv p := by
    rcases p with ⟨⟨i, hi⟩, ⟨m₁, hm₁⟩, ⟨m₂, hm₂⟩⟩
    cases hm₁
    dsimp only
    have hc : (Sym.cast (Nat.add_sub_cancel' (Nat.lt_succ_iff.mp hi))
        (((⟨m₁, rfl⟩ : Sym (Fin A) m₁.card).map Sum.inl).append
          ((⟨m₂, hm₂⟩ : Sym (Fin B) (k - m₁.card)).map Sum.inr))).1 =
        m₁.map Sum.inl + m₂.map Sum.inr := rfl
    have hm1 : (Finset.univ.val.bind fun x : Fin A =>
        Multiset.replicate ((m₁.map Sum.inl + m₂.map Sum.inr).count (Sum.inl x)) x) = m₁ := by
      ext x
      have hcnt : ∀ x' : Fin A, (m₁.map Sum.inl + m₂.map Sum.inr).count (Sum.inl x') = m₁.count x' := by
        intro x'
        rw [Multiset.count_add, Multiset.count_map_eq_count' Sum.inl _ Sum.inl_injective]
        have h0 : (m₂.map Sum.inr).count (Sum.inl x') = 0 := by
          rw [Multiset.count_eq_zero, Multiset.mem_map]; rintro ⟨_, _, h⟩; exact Sum.inr_ne_inl h
        rw [h0, add_zero]
      rw [Multiset.count_bind, ← Finset.sum_eq_multiset_sum]
      rw [Finset.sum_eq_single x]
      · simp [hcnt x]
      · intro x' _ hne; rw [Multiset.count_replicate, if_neg (Ne.symm hne)]
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    have hm2 : (Finset.univ.val.bind fun y : Fin B =>
        Multiset.replicate ((m₁.map Sum.inl + m₂.map Sum.inr).count (Sum.inr y)) y) = m₂ := by
      ext y
      have hcnt : ∀ y' : Fin B, (m₁.map Sum.inl + m₂.map Sum.inr).count (Sum.inr y') = m₂.count y' := by
        intro y'
        rw [Multiset.count_add, Multiset.count_map_eq_count' Sum.inr _ Sum.inr_injective]
        have h0 : (m₁.map Sum.inl).count (Sum.inr y') = 0 := by
          rw [Multiset.count_eq_zero, Multiset.mem_map]; rintro ⟨_, _, h⟩; exact Sum.inl_ne_inr h
        rw [h0, zero_add]
      rw [Multiset.count_bind, ← Finset.sum_eq_multiset_sum]
      rw [Finset.sum_eq_single y]
      · simp [hcnt y]
      · intro y' _ hne; rw [Multiset.count_replicate, if_neg (Ne.symm hne)]
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    simp only [hc, hm1, hm2]
  right_inv s := by
    apply Subtype.ext
    change ((Finset.univ.val.bind fun x : Fin A => Multiset.replicate (s.1.count (Sum.inl x)) x).map Sum.inl +
      (Finset.univ.val.bind fun y : Fin B => Multiset.replicate (s.1.count (Sum.inr y)) y).map Sum.inr) = s.1
    exact multiset_split_sum s.1

private lemma hsymm_sum_eq (A B k : ℕ) :
    MvPolynomial.hsymm (Fin A ⊕ Fin B) ℤ k =
      ∑ i ∈ Finset.range (k + 1),
        MvPolynomial.rename Sum.inl (MvPolynomial.hsymm (Fin A) ℤ i) *
        MvPolynomial.rename Sum.inr (MvPolynomial.hsymm (Fin B) ℤ (k - i)) := by
  unfold MvPolynomial.hsymm
  rw [← Fintype.sum_equiv (symSumEquiv A B k).symm _ (fun p =>
    (p.2.1.1.map (MvPolynomial.X ∘ Sum.inl)).prod * (p.2.2.1.map (MvPolynomial.X ∘ Sum.inr)).prod)
    (fun s => ?_)]
  · rw [Fintype.sum_sigma]
    have hfin : ∀ i : Fin (k + 1),
        (∑ x : Sym (Fin A) i.val × Sym (Fin B) (k - i.val),
          (x.1.1.map (MvPolynomial.X ∘ Sum.inl)).prod * (x.2.1.map (MvPolynomial.X ∘ Sum.inr)).prod) =
        MvPolynomial.rename Sum.inl (∑ s₁ : Sym (Fin A) i.val, (s₁.1.map MvPolynomial.X).prod) *
        MvPolynomial.rename Sum.inr (∑ s₂ : Sym (Fin B) (k - i.val), (s₂.1.map MvPolynomial.X).prod) := by
      intro i
      rw [Fintype.sum_prod_type, map_sum, map_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun s₁ _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun s₂ _ => ?_
      have h1 : MvPolynomial.rename Sum.inl (s₁.1.map MvPolynomial.X).prod =
          (s₁.1.map (MvPolynomial.X ∘ Sum.inl)).prod := by
        rw [← Multiset.prod_hom' s₁.1 (MvPolynomial.rename Sum.inl) MvPolynomial.X]
        congr 1
        exact Multiset.map_congr rfl fun x _ => MvPolynomial.rename_X Sum.inl x
      have h2 : MvPolynomial.rename Sum.inr (s₂.1.map MvPolynomial.X).prod =
          (s₂.1.map (MvPolynomial.X ∘ Sum.inr)).prod := by
        rw [← Multiset.prod_hom' s₂.1 (MvPolynomial.rename Sum.inr) MvPolynomial.X]
        congr 1
        exact Multiset.map_congr rfl fun y _ => MvPolynomial.rename_X Sum.inr y
      rw [h1, h2]
    simp_rw [hfin]
    exact Fin.sum_univ_eq_sum_range (fun i =>
      MvPolynomial.rename Sum.inl (∑ s₁ : Sym (Fin A) i, (s₁.1.map MvPolynomial.X).prod) *
      MvPolynomial.rename Sum.inr (∑ s₂ : Sym (Fin B) (k - i), (s₂.1.map MvPolynomial.X).prod)) (k + 1)
  · intro s
    let p := (symSumEquiv A B k).symm s
    have hs_eq : (symSumEquiv A B k p).1 = s.1 :=
      congrArg Subtype.val ((symSumEquiv A B k).apply_symm_apply s)
    have hmap : p.2.1.1.map Sum.inl + p.2.2.1.map Sum.inr = s.1 := by
      rw [← hs_eq]; rfl
    rw [← hmap, Multiset.map_add, Multiset.prod_add, Multiset.map_map, Multiset.map_map]

private lemma hsymmPart_eq_prod_partMults {σ : Type*} [Fintype σ] [DecidableEq σ]
    {n : ℕ} (π : Nat.Partition n) :
    MvPolynomial.hsymmPart σ ℤ π = ∏ k : Fin n, MvPolynomial.hsymm σ ℤ (partMults π k) := by
  unfold MvPolynomial.hsymmPart
  let l := π.parts.sort (· ≥ ·)
  have hmem : ∀ x ∈ l, 1 ≤ x := by
    intro x hx
    have hx' : x ∈ π.parts := by rw [← Multiset.sort_eq (· ≥ ·) π.parts]; exact hx
    exact π.parts_pos hx'
  have hl_sum : l.sum = n := by rw [← Multiset.sum_coe, Multiset.sort_eq, π.parts_sum]
  have hlen : l.length ≤ n := by
    have h1 : ∀ t : List ℕ, (∀ x ∈ t, 1 ≤ x) → t.length ≤ t.sum := by
      intro t ht
      induction t with
      | nil => simp
      | cons a r ihr =>
        have ha := ht a List.mem_cons_self
        have hr := ihr fun x hx => ht x (List.mem_cons_of_mem a hx)
        simp only [List.length_cons, List.sum_cons]
        omega
    rw [← hl_sum]
    exact h1 l hmem
  have hprod1 : (π.parts.map (MvPolynomial.hsymm σ ℤ)).prod =
      ∏ k : Fin l.length, MvPolynomial.hsymm σ ℤ l[k.val] := by
    rw [← Multiset.sort_eq (· ≥ ·) π.parts, Multiset.map_coe, Multiset.prod_coe]
    have hl_eq : l = List.ofFn fun k : Fin l.length => l[k.val] := by
      apply List.ext_getElem <;> simp
    conv_lhs => rw [hl_eq, List.map_ofFn, List.prod_ofFn]
    rfl
  rw [hprod1]
  symm
  rw [← Finset.prod_subset (Finset.subset_univ (Finset.univ.image (Fin.castLE hlen)))]
  · rw [Finset.prod_image (fun _ _ _ _ h => Fin.ext (congrArg Fin.val h))]
    refine Finset.prod_congr rfl fun k _ => ?_
    unfold partMults
    simp only [Fin.val_castLE, List.getElem?_eq_getElem k.isLt, Option.getD_some]
  · intro k _ hk_not
    have hge : l.length ≤ k.val := by
      by_contra! hlt
      exact hk_not (Finset.mem_image.mpr ⟨⟨k.val, hlt⟩, Finset.mem_univ _, Fin.ext rfl⟩)
    unfold partMults
    rw [List.getElem?_eq_none hge, Option.getD_none, MvPolynomial.hsymm_zero]

private lemma coeff_hsymm_eq_zero_of_sum_ne {σ R : Type*} [Fintype σ] [DecidableEq σ]
    [CommSemiring R] (k : ℕ) (d : σ →₀ ℕ) (hne : ∑ x : σ, d x ≠ k) :
    (MvPolynomial.hsymm σ R k).coeff d = 0 := by
  unfold MvPolynomial.hsymm
  rw [MvPolynomial.coeff_sum]
  refine Finset.sum_eq_zero fun s _ => ?_
  rw [multiset_prod_X_eq_monomial, MvPolynomial.coeff_monomial, if_neg]
  intro heq
  apply hne
  have hsum : ∑ x : σ, s.1.count x = s.1.card :=
    Multiset.sum_count_eq_card fun x _ => Finset.mem_univ x
  have hdeq : ∀ x : σ, d x = s.1.count x := fun x => (DFunLike.congr_fun heq x).symm
  simp_rw [hdeq, hsum, s.2]

private lemma coeff_prod_hsymm_eq_zero_of_sum_ne {σ C R : Type*} [Fintype σ] [DecidableEq σ]
    [CommSemiring R] (s : Finset (Fin C)) (γ : Fin C → ℕ) (d : σ →₀ ℕ)
    (hne : ∑ x : σ, d x ≠ ∑ i ∈ s, γ i) :
    (∏ i ∈ s, MvPolynomial.hsymm σ R (γ i)).coeff d = 0 := by
  induction s using Finset.induction_on generalizing d with
  | empty =>
    simp only [Finset.prod_empty, Finset.sum_empty] at hne ⊢
    rw [MvPolynomial.coeff_one, if_neg]
    intro hd0
    apply hne
    simp [hd0]
  | @insert i s hi ih =>
    rw [Finset.prod_insert hi, MvPolynomial.coeff_mul]
    rw [Finset.sum_insert hi] at hne
    refine Finset.sum_eq_zero fun ab hab => ?_
    rw [Finset.mem_antidiagonal] at hab
    have hsum_d : ∑ x : σ, ab.1 x + ∑ x : σ, ab.2 x = ∑ x : σ, d x := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [← Finsupp.add_apply, hab]
    by_cases h1 : ∑ x : σ, ab.1 x = γ i
    · have h2 : ∑ x : σ, ab.2 x ≠ ∑ j ∈ s, γ j := by omega
      rw [ih ab.2 h2, mul_zero]
    · rw [coeff_hsymm_eq_zero_of_sum_ne (γ i) ab.1 h1, zero_mul]

private lemma hsymmPart_partLeft_eq_prod {C n : ℕ} (σ : Type*) [Fintype σ] [DecidableEq σ]
    (α : Fin C → ℕ) (hα : ∑ k : Fin C, α k = n) :
    MvPolynomial.hsymmPart σ ℤ (partLeft n C α) = ∏ k : Fin C, MvPolynomial.hsymm σ ℤ (α k) := by
  rw [partLeft_eq_partOf α hα]
  unfold MvPolynomial.hsymmPart partOf
  dsimp only
  change ((Multiset.filter (· ≠ 0) (Finset.univ.val.map α)).map (MvPolynomial.hsymm σ ℤ)).prod = _
  let m0 := Finset.univ.val.map α
  have hsplit : m0 = m0.filter (· ≠ 0) + m0.filter (· = 0) := by
    rw [add_comm]
    exact (Multiset.filter_add_not (· = 0) m0).symm
  have hm0_prod : (m0.map (MvPolynomial.hsymm σ ℤ)).prod =
      ∏ k : Fin C, MvPolynomial.hsymm σ ℤ (α k) := by
    simp only [m0, Multiset.map_map, Function.comp_def, Finset.prod_eq_multiset_prod]
  rw [← hm0_prod]
  conv_rhs => rw [hsplit, Multiset.map_add, Multiset.prod_add]
  have hzero_prod : ((m0.filter (· = 0)).map (MvPolynomial.hsymm σ ℤ)).prod = 1 := by
    have h1 : ∀ y ∈ (m0.filter (· = 0)).map (MvPolynomial.hsymm σ ℤ), y = (1 : MvPolynomial σ ℤ) := by
      intro y hy
      rcases Multiset.mem_map.mp hy with ⟨z, hz, rfl⟩
      rw [(Multiset.mem_filter.mp hz).2, MvPolynomial.hsymm_zero]
    exact Multiset.prod_eq_one h1
  rw [hzero_prod, mul_one]

private lemma hsymmPart_bidegree_coeff {a b : ℕ} (π : Nat.Partition (a + b))
    (da : Fin a →₀ ℕ) (db : Fin b →₀ ℕ) (hda : ∑ i : Fin a, da i = a)
    (hdb : ∑ j : Fin b, db j = b) :
    (MvPolynomial.hsymmPart (Fin a ⊕ Fin b) ℤ π).coeff
        (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) =
      (∑ α ∈ splitSlices π,
        MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ (partLeft a (a + b) α)) *
        MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ
          (partLeft b (a + b) (fun k => partMults π k - α k)))).coeff
        (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) := by
  let d := Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)
  rw [hsymmPart_eq_prod_partMults (n := a + b) π]
  simp_rw [hsymm_sum_eq a b]
  rw [Finset.prod_univ_sum]
  let P := Fintype.piFinset fun k : Fin (a + b) => Finset.range (partMults π k + 1)
  have hterm_eq : ∀ α : Fin (a + b) → ℕ,
      (∏ k : Fin (a + b),
        MvPolynomial.rename Sum.inl (MvPolynomial.hsymm (Fin a) ℤ (α k)) *
        MvPolynomial.rename Sum.inr (MvPolynomial.hsymm (Fin b) ℤ (partMults π k - α k))) =
      MvPolynomial.rename Sum.inl (∏ k : Fin (a + b), MvPolynomial.hsymm (Fin a) ℤ (α k)) *
      MvPolynomial.rename Sum.inr (∏ k : Fin (a + b), MvPolynomial.hsymm (Fin b) ℤ (partMults π k - α k)) := by
    intro α
    rw [Finset.prod_mul_distrib, map_prod, map_prod]
  simp_rw [hterm_eq, MvPolynomial.coeff_sum, coeff_rename_inl_mul_inr]
  symm
  rw [MvPolynomial.coeff_sum]
  simp_rw [coeff_rename_inl_mul_inr]
  symm
  have hsub : (∑ α ∈ P, (∏ k : Fin (a + b), MvPolynomial.hsymm (Fin a) ℤ (α k)).coeff da *
        (∏ k : Fin (a + b), MvPolynomial.hsymm (Fin b) ℤ (partMults π k - α k)).coeff db) =
      ∑ α ∈ splitSlices π, (∏ k : Fin (a + b), MvPolynomial.hsymm (Fin a) ℤ (α k)).coeff da *
        (∏ k : Fin (a + b), MvPolynomial.hsymm (Fin b) ℤ (partMults π k - α k)).coeff db := by
    symm
    refine Finset.sum_subset (Finset.filter_subset _ _) fun α hαP hα_not => ?_
    simp only [splitSlices, Finset.mem_filter, hαP, true_and] at hα_not
    have h0 : (∏ k : Fin (a + b), MvPolynomial.hsymm (Fin a) ℤ (α k)).coeff da = 0 :=
      coeff_prod_hsymm_eq_zero_of_sum_ne Finset.univ α da (by rw [hda]; exact Ne.symm hα_not)
    rw [h0, zero_mul]
  rw [hsub]
  refine Finset.sum_congr rfl fun α hα => ?_
  have hα_mem := Finset.mem_filter.mp hα
  have hsum_a : ∑ k : Fin (a + b), α k = a := hα_mem.2
  have hle : ∀ k : Fin (a + b), α k ≤ partMults π k := fun k => by
    have hk := Fintype.mem_piFinset.mp hα_mem.1 k
    rw [Finset.mem_range] at hk
    omega
  have hsum_b : ∑ k : Fin (a + b), (partMults π k - α k) = b := by
    have hadd : (∑ k : Fin (a + b), (partMults π k - α k)) + ∑ k : Fin (a + b), α k =
        ∑ k : Fin (a + b), partMults π k := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => Nat.sub_add_cancel (hle k)
    have htot := partMults_sum π
    omega
  rw [hsymmPart_partLeft_eq_prod _ α hsum_a,
    hsymmPart_partLeft_eq_prod _ (fun k => partMults π k - α k) hsum_b]

private lemma ofSym_append_split {a b : ℕ} (s₁ : Sym (Fin a) a) (s₂ : Sym (Fin b) b) :
    let s : Sym (Fin a ⊕ Fin b) (a + b) := (s₁.map Sum.inl).append (s₂.map Sum.inr)
    (Nat.Partition.ofSym s).parts = (Nat.Partition.ofSym s₁).parts + (Nat.Partition.ofSym s₂).parts := by
  intro s
  have hs1 : s.1 = s₁.1.map Sum.inl + s₂.1.map Sum.inr := rfl
  have hdedup : s.1.dedup = s₁.1.dedup.map Sum.inl + s₂.1.dedup.map Sum.inr := by
    refine Multiset.Nodup.ext (Multiset.nodup_dedup _) ?_ ?_
    · rw [Multiset.nodup_add]
      refine ⟨Multiset.Nodup.map Sum.inl_injective (Multiset.nodup_dedup _),
        Multiset.Nodup.map Sum.inr_injective (Multiset.nodup_dedup _), ?_⟩
      intro z hz1 hz2
      rcases Multiset.mem_map.mp hz1 with ⟨x, _, rfl⟩
      rcases Multiset.mem_map.mp hz2 with ⟨y, _, h⟩
      exact Sum.inr_ne_inl h
    · intro z
      rw [Multiset.mem_dedup, hs1, Multiset.mem_add, Multiset.mem_add,
        Multiset.mem_map, Multiset.mem_map, Multiset.mem_map, Multiset.mem_map]
      rcases z with x | y
      · simp [Multiset.mem_dedup]
      · simp [Multiset.mem_dedup]
  change (s.1.dedup.map s.1.count) = (s₁.1.dedup.map s₁.1.count) + (s₂.1.dedup.map s₂.1.count)
  rw [hdedup, Multiset.map_add]
  congr 1
  · rw [Multiset.map_map]
    congr 1
    funext x
    rw [Function.comp_apply, hs1, Multiset.count_add,
      Multiset.count_map_eq_count' Sum.inl _ Sum.inl_injective]
    have h0 : (s₂.1.map Sum.inr).count (Sum.inl x) = 0 := by
      rw [Multiset.count_eq_zero, Multiset.mem_map]; rintro ⟨_, _, h⟩; exact Sum.inr_ne_inl h
    rw [h0, add_zero]
  · rw [Multiset.map_map]
    congr 1
    funext y
    rw [Function.comp_apply, hs1, Multiset.count_add,
      Multiset.count_map_eq_count' Sum.inr _ Sum.inr_injective]
    have h0 : (s₁.1.map Sum.inl).count (Sum.inr y) = 0 := by
      rw [Multiset.count_eq_zero, Multiset.mem_map]; rintro ⟨_, _, h⟩; exact Sum.inl_ne_inr h
    rw [h0, zero_add]

private lemma msymm_bidegree_coeff {a b : ℕ} (shape : Nat.Partition (a + b))
    (da : Fin a →₀ ℕ) (db : Fin b →₀ ℕ) (hda : ∑ i : Fin a, da i = a)
    (hdb : ∑ j : Fin b, db j = b) :
    (MvPolynomial.msymm (Fin a ⊕ Fin b) ℤ shape).coeff
        (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) =
      (∑ pair : Nat.Partition a × Nat.Partition b,
        if pair.1.parts + pair.2.parts = shape.parts then
          MvPolynomial.rename Sum.inl (MvPolynomial.msymm (Fin a) ℤ pair.1) *
          MvPolynomial.rename Sum.inr (MvPolynomial.msymm (Fin b) ℤ pair.2)
        else 0).coeff (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) := by
  let d : Fin a ⊕ Fin b →₀ ℕ := Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)
  let ma : Multiset (Fin a) := Finset.univ.val.bind fun x : Fin a => Multiset.replicate (da x) x
  let mb : Multiset (Fin b) := Finset.univ.val.bind fun y : Fin b => Multiset.replicate (db y) y
  have hma_card : ma.card = a := by
    dsimp only [ma]
    rw [Multiset.card_bind, Multiset.map_map, ← Finset.sum_eq_multiset_sum]
    simpa [Function.comp_def] using hda
  have hmb_card : mb.card = b := by
    dsimp only [mb]
    rw [Multiset.card_bind, Multiset.map_map, ← Finset.sum_eq_multiset_sum]
    simpa [Function.comp_def] using hdb
  let sa : Sym (Fin a) a := ⟨ma, hma_card⟩
  let sb : Sym (Fin b) b := ⟨mb, hmb_card⟩
  let sab : Sym (Fin a ⊕ Fin b) (a + b) := (sa.map Sum.inl).append (sb.map Sum.inr)
  have hcnt_a : ∀ x : Fin a, ma.count x = da x := by
    intro x
    dsimp only [ma]
    rw [Multiset.count_bind, ← Finset.sum_eq_multiset_sum, Finset.sum_eq_single x]
    · simp
    · intro x' _ hne; rw [Multiset.count_replicate, if_neg (Ne.symm hne)]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  have hcnt_b : ∀ y : Fin b, mb.count y = db y := by
    intro y
    dsimp only [mb]
    rw [Multiset.count_bind, ← Finset.sum_eq_multiset_sum, Finset.sum_eq_single y]
    · simp
    · intro y' _ hne; rw [Multiset.count_replicate, if_neg (Ne.symm hne)]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  have hcnt_ab : ∀ z : Fin a ⊕ Fin b, sab.1.count z = d z := by
    intro z
    have hsab : sab.1 = ma.map Sum.inl + mb.map Sum.inr := rfl
    rcases z with x | y
    · rw [hsab, Multiset.count_add, Multiset.count_map_eq_count' Sum.inl _ Sum.inl_injective]
      have h0 : (mb.map Sum.inr).count (Sum.inl x) = 0 := by
        rw [Multiset.count_eq_zero, Multiset.mem_map]; rintro ⟨_, _, h⟩; exact Sum.inr_ne_inl h
      rw [h0, add_zero, hcnt_a x]
      rfl
    · rw [hsab, Multiset.count_add, Multiset.count_map_eq_count' Sum.inr _ Sum.inr_injective]
      have h0 : (ma.map Sum.inl).count (Sum.inr y) = 0 := by
        rw [Multiset.count_eq_zero, Multiset.mem_map]; rintro ⟨_, _, h⟩; exact Sum.inl_ne_inr h
      rw [h0, zero_add, hcnt_b y]
      rfl
  have hmsymm_eval : ∀ {σ : Type*} [Fintype σ] [DecidableEq σ] {m : ℕ}
      (ν : Nat.Partition m) (e : σ →₀ ℕ) (m0 : Sym σ m) (hm0 : ∀ x, m0.1.count x = e x),
      (MvPolynomial.msymm σ ℤ ν).coeff e = if Nat.Partition.ofSym m0 = ν then 1 else 0 := by
    intro σ _ _ m ν e m0 hm0
    unfold MvPolynomial.msymm
    rw [MvPolynomial.coeff_sum]
    have hterm : ∀ s : {a : Sym σ m // Nat.Partition.ofSym a = ν},
        (s.1.1.map (MvPolynomial.X : σ → MvPolynomial σ ℤ)).prod.coeff e =
        if s.1 = m0 then 1 else 0 := by
      intro s
      rw [multiset_prod_X_eq_monomial, MvPolynomial.coeff_monomial]
      split_ifs with h1 h2 h2
      · rfl
      · exfalso; apply h2; apply Subtype.ext; ext x
        exact (DFunLike.congr_fun h1 x).trans (hm0 x).symm
      · exfalso; apply h1; ext x
        rw [h2]; exact hm0 x
      · rfl
    simp_rw [hterm]
    by_cases hν : Nat.Partition.ofSym m0 = ν
    · rw [if_pos hν, Finset.sum_eq_single ⟨m0, hν⟩]
      · rw [if_pos rfl]
      · intro s _ hne; rw [if_neg (fun h => hne (Subtype.ext h))]
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    · rw [if_neg hν]
      refine Finset.sum_eq_zero fun s _ => ?_
      rw [if_neg]
      intro h
      apply hν
      rw [← h, s.2]
  have hL : (MvPolynomial.msymm (Fin a ⊕ Fin b) ℤ shape).coeff d =
      if Nat.Partition.ofSym sab = shape then 1 else 0 :=
    hmsymm_eval shape d sab hcnt_ab
  rw [hL, MvPolynomial.coeff_sum]
  have hRterm : ∀ pair : Nat.Partition a × Nat.Partition b,
      (if pair.1.parts + pair.2.parts = shape.parts then
        MvPolynomial.rename Sum.inl (MvPolynomial.msymm (Fin a) ℤ pair.1) *
        MvPolynomial.rename Sum.inr (MvPolynomial.msymm (Fin b) ℤ pair.2)
      else 0).coeff d =
      if pair = (Nat.Partition.ofSym sa, Nat.Partition.ofSym sb) ∧
        (Nat.Partition.ofSym sa).parts + (Nat.Partition.ofSym sb).parts = shape.parts then 1 else 0 := by
    intro pair
    by_cases hpart : pair.1.parts + pair.2.parts = shape.parts
    · rw [if_pos hpart, coeff_rename_inl_mul_inr,
        hmsymm_eval pair.1 da sa hcnt_a, hmsymm_eval pair.2 db sb hcnt_b]
      by_cases hp : pair = (Nat.Partition.ofSym sa, Nat.Partition.ofSym sb)
      · rw [hp] at hpart
        rw [if_pos ⟨hp, hpart⟩]
        simp [hp]
      · rw [if_neg (fun h => hp h.1)]
        have hp_or : Nat.Partition.ofSym sa ≠ pair.1 ∨ Nat.Partition.ofSym sb ≠ pair.2 := by
          by_contra hboth
          push_neg at hboth
          exact hp (Prod.ext hboth.1.symm hboth.2.symm)
        rcases hp_or with h1 | h2
        · rw [if_neg h1, zero_mul]
        · rw [if_neg h2, mul_zero]
    · rw [if_neg hpart, MvPolynomial.coeff_zero, if_neg]
      intro hpair
      apply hpart
      rw [hpair.1]
      exact hpair.2
  simp_rw [hRterm]
  have hof : Nat.Partition.ofSym sab = shape ↔
      (Nat.Partition.ofSym sa).parts + (Nat.Partition.ofSym sb).parts = shape.parts := by
    constructor
    · intro h; rw [← h]; exact (ofSym_append_split sa sb).symm
    · intro h; ext1; exact (ofSym_append_split sa sb).trans h
  rw [hof]
  by_cases hs : (Nat.Partition.ofSym sa).parts + (Nat.Partition.ofSym sb).parts = shape.parts
  · rw [if_pos hs, Finset.sum_eq_single (Nat.Partition.ofSym sa, Nat.Partition.ofSym sb)]
    · rw [if_pos ⟨rfl, hs⟩]
    · intro pair _ hne
      rw [if_neg (fun h => hne h.1)]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  · rw [if_neg hs]
    symm
    refine Finset.sum_eq_zero fun pair _ => ?_
    rw [if_neg (fun h => hs h.2)]

private lemma coeff_msymm_eq_zero_of_sum_ne {σ R : Type*} [Fintype σ] [DecidableEq σ]
    [CommSemiring R] {n : ℕ} (μ : Nat.Partition n) (d : σ →₀ ℕ) (hne : ∑ x : σ, d x ≠ n) :
    (MvPolynomial.msymm σ R μ).coeff d = 0 := by
  unfold MvPolynomial.msymm
  rw [MvPolynomial.coeff_sum]
  refine Finset.sum_eq_zero fun s _ => ?_
  rw [multiset_prod_X_eq_monomial, MvPolynomial.coeff_monomial, if_neg]
  intro heq
  apply hne
  have hsum : ∑ x : σ, s.1.1.count x = s.1.1.card :=
    Multiset.sum_count_eq_card fun x _ => Finset.mem_univ x
  have hdeq : ∀ x : σ, d x = s.1.1.count x := fun x => (DFunLike.congr_fun heq x).symm
  simp_rw [hdeq, hsum, s.1.2]

private lemma coeff_hsymmPart_eq_zero_of_sum_ne {σ R : Type*} [Fintype σ] [DecidableEq σ]
    [CommSemiring R] {n : ℕ} (μ : Nat.Partition n) (d : σ →₀ ℕ) (hne : ∑ x : σ, d x ≠ n) :
    (MvPolynomial.hsymmPart σ R μ).coeff d = 0 := by
  unfold MvPolynomial.hsymmPart
  let l := μ.parts.sort (· ≥ ·)
  have hl_sum : l.sum = n := by rw [← Multiset.sum_coe, Multiset.sort_eq, μ.parts_sum]
  rw [← Multiset.sort_eq (· ≥ ·) μ.parts, Multiset.map_coe, Multiset.prod_coe]
  have hgen : ∀ (t : List ℕ) (d' : σ →₀ ℕ), ∑ x : σ, d' x ≠ t.sum →
      (t.map (MvPolynomial.hsymm σ R)).prod.coeff d' = 0 := by
    intro t
    induction t with
    | nil =>
      intro d' hne'
      simp only [List.map_nil, List.prod_nil, List.sum_nil] at hne' ⊢
      rw [MvPolynomial.coeff_one, if_neg]
      intro h0
      apply hne'
      simp [h0]
    | cons k rest ih =>
      intro d' hne'
      simp only [List.map_cons, List.prod_cons, List.sum_cons] at hne' ⊢
      rw [MvPolynomial.coeff_mul]
      refine Finset.sum_eq_zero fun ab hab => ?_
      rw [Finset.mem_antidiagonal] at hab
      have hsum_d : ∑ x : σ, ab.1 x + ∑ x : σ, ab.2 x = ∑ x : σ, d' x := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [← Finsupp.add_apply, hab]
      by_cases h1 : ∑ x : σ, ab.1 x = k
      · have h2 : ∑ x : σ, ab.2 x ≠ rest.sum := by omega
        rw [ih ab.2 h2, mul_zero]
      · rw [coeff_hsymm_eq_zero_of_sum_ne k ab.1 h1, zero_mul]
  exact hgen l d (by rw [hl_sum]; exact hne)

private lemma rename_hsymmPart {σ τ R : Type*} [Fintype σ] [Fintype τ]
    [DecidableEq σ] [DecidableEq τ] [CommSemiring R] (e : σ ≃ τ)
    {n : ℕ} (π : Nat.Partition n) :
    MvPolynomial.rename e (MvPolynomial.hsymmPart σ R π) = MvPolynomial.hsymmPart τ R π := by
  unfold MvPolynomial.hsymmPart
  rw [← Multiset.prod_hom' π.parts (MvPolynomial.rename e) (MvPolynomial.hsymm σ R)]
  congr 1
  exact Multiset.map_congr rfl fun k _ => MvPolynomial.rename_hsymm σ R k e

private lemma weight_coproduct_identity {a b : ℕ}
    (hla : LinearIndependent ℚ (fun σ : Nat.Partition a => MvPolynomial.hsymmPart (Fin a) ℚ σ))
    (hlb : LinearIndependent ℚ (fun τ : Nat.Partition b => MvPolynomial.hsymmPart (Fin b) ℚ τ))
    (shape : Nat.Partition (a + b)) (w_ab : Nat.Partition (a + b) →₀ ℤ)
    (hw_ab : MonomialWeights shape w_ab)
    (w_a : Nat.Partition a → Nat.Partition a →₀ ℤ)
    (hw_a : ∀ μ : Nat.Partition a, MonomialWeights μ (w_a μ))
    (w_b : Nat.Partition b → Nat.Partition b →₀ ℤ)
    (hw_b : ∀ ν : Nat.Partition b, MonomialWeights ν (w_b ν))
    (σ : Nat.Partition a) (τ : Nat.Partition b) :
    ∑ π : Nat.Partition (a + b),
      w_ab π * (((splitSlices π).filter fun α =>
        partLeft a (a + b) α = σ ∧
        partLeft b (a + b) (fun k => partMults π k - α k) = τ).card : ℤ) =
    ∑ pair : Nat.Partition a × Nat.Partition b,
      if pair.1.parts + pair.2.parts = shape.parts then w_a pair.1 σ * w_b pair.2 τ else 0 := by
  let L_coef : Nat.Partition a → Nat.Partition b → ℤ := fun σ' τ' =>
    ∑ π : Nat.Partition (a + b),
      w_ab π * (((splitSlices π).filter fun α =>
        partLeft a (a + b) α = σ' ∧
        partLeft b (a + b) (fun k => partMults π k - α k) = τ').card : ℤ)
  let R_coef : Nat.Partition a → Nat.Partition b → ℤ := fun σ' τ' =>
    ∑ pair : Nat.Partition a × Nat.Partition b,
      if pair.1.parts + pair.2.parts = shape.parts then w_a pair.1 σ' * w_b pair.2 τ' else 0
  let LHS_poly : MvPolynomial (Fin a ⊕ Fin b) ℤ :=
    ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b, MvPolynomial.C (L_coef σ' τ') *
      (MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ σ') *
       MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ τ'))
  let RHS_poly : MvPolynomial (Fin a ⊕ Fin b) ℤ :=
    ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b, MvPolynomial.C (R_coef σ' τ') *
      (MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ σ') *
       MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ τ'))
  have hpoly_eq : LHS_poly = RHS_poly := by
    apply MvPolynomial.ext
    intro d
    obtain ⟨⟨da, db⟩, hd⟩ : ∃ ab : (Fin a →₀ ℕ) × (Fin b →₀ ℕ),
        Finsupp.sumFinsuppAddEquivProdFinsupp.symm ab = d :=
      ⟨Finsupp.sumFinsuppAddEquivProdFinsupp d, Finsupp.sumFinsuppAddEquivProdFinsupp.symm_apply_apply d⟩
    rw [← hd]
    by_cases hdeg : (∑ i : Fin a, da i = a) ∧ (∑ j : Fin b, db j = b)
    · have hbasis_ab := congrArg (MvPolynomial.rename finSumFinEquiv.symm)
        ((monomial_weights_iff_h_basis shape w_ab).mp hw_ab (a + b))
      rw [MvPolynomial.rename_msymm] at hbasis_ab
      have hbasis_sum : MvPolynomial.msymm (Fin a ⊕ Fin b) ℤ shape =
          ∑ π : Nat.Partition (a + b), MvPolynomial.C (w_ab π) * MvPolynomial.hsymmPart (Fin a ⊕ Fin b) ℤ π := by
        rw [hbasis_ab]
        unfold Finsupp.sum
        rw [map_sum]
        have h1 : (∑ π ∈ w_ab.support, MvPolynomial.rename finSumFinEquiv.symm
            (MvPolynomial.C (w_ab π) * MvPolynomial.hsymmPart (Fin (a + b)) ℤ π)) =
            ∑ π ∈ w_ab.support, MvPolynomial.C (w_ab π) * MvPolynomial.hsymmPart (Fin a ⊕ Fin b) ℤ π := by
          refine Finset.sum_congr rfl fun π _ => ?_
          rw [map_mul, MvPolynomial.rename_C, rename_hsymmPart]
        rw [h1]
        exact Finset.sum_subset (Finset.subset_univ _) fun π _ hnot => by
          have hw0 : w_ab π = 0 := Finsupp.notMem_support_iff.mp hnot
          rw [hw0, map_zero, zero_mul]
      have hL_eval : LHS_poly.coeff (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) =
          (MvPolynomial.msymm (Fin a ⊕ Fin b) ℤ shape).coeff
            (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) := by
        have h1 : (MvPolynomial.msymm (Fin a ⊕ Fin b) ℤ shape).coeff
              (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) =
            ∑ π : Nat.Partition (a + b), w_ab π *
              (∑ α ∈ splitSlices π,
                MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ (partLeft a (a + b) α)) *
                MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ
                  (partLeft b (a + b) (fun k => partMults π k - α k)))).coeff
                (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) := by
          rw [hbasis_sum, MvPolynomial.coeff_sum]
          refine Finset.sum_congr rfl fun π _ => ?_
          rw [MvPolynomial.coeff_C_mul, hsymmPart_bidegree_coeff π da db hdeg.1 hdeg.2]
        have hinner : ∀ π : Nat.Partition (a + b),
            (∑ α ∈ splitSlices π,
              (MvPolynomial.hsymmPart (Fin a) ℤ (partLeft a (a + b) α)).coeff da *
              (MvPolynomial.hsymmPart (Fin b) ℤ
                (partLeft b (a + b) (fun k => partMults π k - α k))).coeff db) =
            ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
              (((splitSlices π).filter fun α => partLeft a (a + b) α = σ' ∧
                partLeft b (a + b) (fun k => partMults π k - α k) = τ').card : ℤ) *
                ((MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                 (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db) := by
          intro π
          have hpart : ∀ α ∈ splitSlices π,
              (MvPolynomial.hsymmPart (Fin a) ℤ (partLeft a (a + b) α)).coeff da *
              (MvPolynomial.hsymmPart (Fin b) ℤ
                (partLeft b (a + b) (fun k => partMults π k - α k))).coeff db =
              ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
                if partLeft a (a + b) α = σ' ∧
                  partLeft b (a + b) (fun k => partMults π k - α k) = τ' then
                  (MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                  (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db else 0 := by
            intro α _
            symm
            rw [Finset.sum_eq_single (partLeft a (a + b) α)]
            · rw [Finset.sum_eq_single (partLeft b (a + b) (fun k => partMults π k - α k))]
              · rw [if_pos ⟨rfl, rfl⟩]
              · intro τ' _ hne
                rw [if_neg (fun h => hne h.2.symm)]
              · intro hnot; exact (hnot (Finset.mem_univ _)).elim
            · intro σ' _ hne
              refine Finset.sum_eq_zero fun τ' _ => ?_
              rw [if_neg (fun h => hne h.1.symm)]
            · intro hnot; exact (hnot (Finset.mem_univ _)).elim
          calc
            (∑ α ∈ splitSlices π,
                (MvPolynomial.hsymmPart (Fin a) ℤ (partLeft a (a + b) α)).coeff da *
                (MvPolynomial.hsymmPart (Fin b) ℤ
                  (partLeft b (a + b) (fun k => partMults π k - α k))).coeff db)
                = ∑ α ∈ splitSlices π, ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
                    if partLeft a (a + b) α = σ' ∧
                      partLeft b (a + b) (fun k => partMults π k - α k) = τ' then
                      (MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                      (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db else 0 :=
                  Finset.sum_congr rfl hpart
            _ = ∑ σ' : Nat.Partition a, ∑ α ∈ splitSlices π, ∑ τ' : Nat.Partition b,
                    if partLeft a (a + b) α = σ' ∧
                      partLeft b (a + b) (fun k => partMults π k - α k) = τ' then
                      (MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                      (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db else 0 := Finset.sum_comm
            _ = ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b, ∑ α ∈ splitSlices π,
                    if partLeft a (a + b) α = σ' ∧
                      partLeft b (a + b) (fun k => partMults π k - α k) = τ' then
                      (MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                      (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db else 0 := by
                  refine Finset.sum_congr rfl fun σ' _ => Finset.sum_comm
            _ = ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
                  (((splitSlices π).filter fun α => partLeft a (a + b) α = σ' ∧
                    partLeft b (a + b) (fun k => partMults π k - α k) = τ').card : ℤ) *
                    ((MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                     (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db) := by
                  refine Finset.sum_congr rfl fun σ' _ => Finset.sum_congr rfl fun τ' _ => ?_
                  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
        rw [h1]
        calc
          LHS_poly.coeff (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db))
              = ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b, L_coef σ' τ' *
                  ((MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                   (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db) := by
                simp only [LHS_poly, MvPolynomial.coeff_sum, MvPolynomial.coeff_C_mul]
                refine Finset.sum_congr rfl fun σ' _ => Finset.sum_congr rfl fun τ' _ => ?_
                rw [coeff_rename_inl_mul_inr]
          _ = ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b, ∑ π : Nat.Partition (a + b),
                w_ab π * ((((splitSlices π).filter fun α =>
                  partLeft a (a + b) α = σ' ∧
                  partLeft b (a + b) (fun k => partMults π k - α k) = τ').card : ℤ) *
                  ((MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                   (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db)) := by
                refine Finset.sum_congr rfl fun σ' _ => Finset.sum_congr rfl fun τ' _ => ?_
                dsimp only [L_coef]
                rw [Finset.sum_mul]
                refine Finset.sum_congr rfl fun π _ => ?_
                ring
          _ = ∑ σ' : Nat.Partition a, ∑ π : Nat.Partition (a + b), ∑ τ' : Nat.Partition b,
                w_ab π * ((((splitSlices π).filter fun α =>
                  partLeft a (a + b) α = σ' ∧
                  partLeft b (a + b) (fun k => partMults π k - α k) = τ').card : ℤ) *
                  ((MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                   (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db)) := by
                refine Finset.sum_congr rfl fun σ' _ => Finset.sum_comm
          _ = ∑ π : Nat.Partition (a + b), ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
                w_ab π * ((((splitSlices π).filter fun α =>
                  partLeft a (a + b) α = σ' ∧
                  partLeft b (a + b) (fun k => partMults π k - α k) = τ').card : ℤ) *
                  ((MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                   (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db)) := Finset.sum_comm
          _ = ∑ π : Nat.Partition (a + b), w_ab π *
                (∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
                  (((splitSlices π).filter fun α =>
                    partLeft a (a + b) α = σ' ∧
                    partLeft b (a + b) (fun k => partMults π k - α k) = τ').card : ℤ) *
                    ((MvPolynomial.hsymmPart (Fin a) ℤ σ').coeff da *
                     (MvPolynomial.hsymmPart (Fin b) ℤ τ').coeff db)) := by
                refine Finset.sum_congr rfl fun π _ => ?_
                simp_rw [← Finset.mul_sum]
          _ = ∑ π : Nat.Partition (a + b), w_ab π *
                (∑ α ∈ splitSlices π,
                  (MvPolynomial.hsymmPart (Fin a) ℤ (partLeft a (a + b) α)).coeff da *
                  (MvPolynomial.hsymmPart (Fin b) ℤ
                    (partLeft b (a + b) (fun k => partMults π k - α k))).coeff db) := by
                refine Finset.sum_congr rfl fun π _ => ?_
                rw [hinner π]
          _ = ∑ π : Nat.Partition (a + b), w_ab π *
                (∑ α ∈ splitSlices π,
                  MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ (partLeft a (a + b) α)) *
                  MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ
                    (partLeft b (a + b) (fun k => partMults π k - α k)))).coeff
                  (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) := by
                refine Finset.sum_congr rfl fun π _ => ?_
                congr 1
                rw [MvPolynomial.coeff_sum]
                refine Finset.sum_congr rfl fun α _ => ?_
                exact (coeff_rename_inl_mul_inr _ _ da db).symm
      have hR_eval : RHS_poly.coeff (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) =
          (MvPolynomial.msymm (Fin a ⊕ Fin b) ℤ shape).coeff
            (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) := by
        rw [msymm_bidegree_coeff shape da db hdeg.1 hdeg.2]
        have hexp_a : ∀ μ : Nat.Partition a, MvPolynomial.msymm (Fin a) ℤ μ =
            ∑ σ' : Nat.Partition a, MvPolynomial.C (w_a μ σ') * MvPolynomial.hsymmPart (Fin a) ℤ σ' := by
          intro μ
          have h := (monomial_weights_iff_h_basis μ (w_a μ)).mp (hw_a μ) a
          rw [h]
          have h1 : ((w_a μ).sum fun σ' c => MvPolynomial.C c * MvPolynomial.hsymmPart (Fin a) ℤ σ') =
              ∑ σ' ∈ (w_a μ).support, MvPolynomial.C (w_a μ σ') * MvPolynomial.hsymmPart (Fin a) ℤ σ' := rfl
          rw [h1]
          exact Finset.sum_subset (Finset.subset_univ _) fun σ' _ hnot => by
            have hw0 : w_a μ σ' = 0 := Finsupp.notMem_support_iff.mp hnot
            rw [hw0, map_zero, zero_mul]
        have hexp_b : ∀ ν : Nat.Partition b, MvPolynomial.msymm (Fin b) ℤ ν =
            ∑ τ' : Nat.Partition b, MvPolynomial.C (w_b ν τ') * MvPolynomial.hsymmPart (Fin b) ℤ τ' := by
          intro ν
          have h := (monomial_weights_iff_h_basis ν (w_b ν)).mp (hw_b ν) b
          rw [h]
          have h1 : ((w_b ν).sum fun τ' c => MvPolynomial.C c * MvPolynomial.hsymmPart (Fin b) ℤ τ') =
              ∑ τ' ∈ (w_b ν).support, MvPolynomial.C (w_b ν τ') * MvPolynomial.hsymmPart (Fin b) ℤ τ' := rfl
          rw [h1]
          exact Finset.sum_subset (Finset.subset_univ _) fun τ' _ hnot => by
            have hw0 : w_b ν τ' = 0 := Finsupp.notMem_support_iff.mp hnot
            rw [hw0, map_zero, zero_mul]
        have hRpoly_eq : (∑ pair : Nat.Partition a × Nat.Partition b,
              if pair.1.parts + pair.2.parts = shape.parts then
                MvPolynomial.rename Sum.inl (MvPolynomial.msymm (Fin a) ℤ pair.1) *
                MvPolynomial.rename Sum.inr (MvPolynomial.msymm (Fin b) ℤ pair.2)
              else 0) = RHS_poly := by
          have hexp : ∀ pair : Nat.Partition a × Nat.Partition b,
              (if pair.1.parts + pair.2.parts = shape.parts then
                MvPolynomial.rename Sum.inl (MvPolynomial.msymm (Fin a) ℤ pair.1) *
                MvPolynomial.rename Sum.inr (MvPolynomial.msymm (Fin b) ℤ pair.2)
              else 0) =
              ∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
                MvPolynomial.C (if pair.1.parts + pair.2.parts = shape.parts then
                    w_a pair.1 σ' * w_b pair.2 τ' else 0) *
                  (MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ σ') *
                   MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ τ')) := by
            intro pair
            by_cases hp : pair.1.parts + pair.2.parts = shape.parts
            · rw [if_pos hp, hexp_a pair.1, hexp_b pair.2, map_sum, map_sum, Finset.sum_mul]
              refine Finset.sum_congr rfl fun σ' _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun τ' _ => ?_
              rw [if_pos hp, map_mul, map_mul, MvPolynomial.rename_C, MvPolynomial.rename_C,
                ← MvPolynomial.C_mul]
              ring
            · rw [if_neg hp]
              symm
              refine Finset.sum_eq_zero fun σ' _ => Finset.sum_eq_zero fun τ' _ => ?_
              rw [if_neg hp, map_zero, zero_mul]
          simp_rw [hexp]
          rw [Finset.sum_comm]
          dsimp only [RHS_poly, R_coef]
          refine Finset.sum_congr rfl fun σ' _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun τ' _ => ?_
          rw [← Finset.sum_mul, ← map_sum]
        rw [hRpoly_eq]
      rw [hL_eval, hR_eval]
    · have hna_or_nb : (∑ i : Fin a, da i ≠ a) ∨ (∑ j : Fin b, db j ≠ b) := by
        by_contra hboth; push_neg at hboth; exact hdeg hboth
      have hL0 : LHS_poly.coeff (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) = 0 := by
        simp only [LHS_poly, MvPolynomial.coeff_sum, MvPolynomial.coeff_C_mul]
        simp_rw [coeff_rename_inl_mul_inr]
        refine Finset.sum_eq_zero fun σ' _ => Finset.sum_eq_zero fun τ' _ => ?_
        rcases hna_or_nb with ha_ne | hb_ne
        · rw [coeff_hsymmPart_eq_zero_of_sum_ne σ' da ha_ne, zero_mul, mul_zero]
        · rw [coeff_hsymmPart_eq_zero_of_sum_ne τ' db hb_ne, mul_zero, mul_zero]
      have hR0 : RHS_poly.coeff (Finsupp.sumFinsuppAddEquivProdFinsupp.symm (da, db)) = 0 := by
        simp only [RHS_poly, MvPolynomial.coeff_sum, MvPolynomial.coeff_C_mul]
        simp_rw [coeff_rename_inl_mul_inr]
        refine Finset.sum_eq_zero fun σ' _ => Finset.sum_eq_zero fun τ' _ => ?_
        rcases hna_or_nb with ha_ne | hb_ne
        · rw [coeff_hsymmPart_eq_zero_of_sum_ne σ' da ha_ne, zero_mul, mul_zero]
        · rw [coeff_hsymmPart_eq_zero_of_sum_ne τ' db hb_ne, mul_zero, mul_zero]
      rw [hL0, hR0]
  have hdiff : (∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
      MvPolynomial.C (L_coef σ' τ' - R_coef σ' τ') *
        (MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ σ') *
         MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ τ'))) = 0 := by
    have hsub : (∑ σ' : Nat.Partition a, ∑ τ' : Nat.Partition b,
        MvPolynomial.C (L_coef σ' τ' - R_coef σ' τ') *
          (MvPolynomial.rename Sum.inl (MvPolynomial.hsymmPart (Fin a) ℤ σ') *
           MvPolynomial.rename Sum.inr (MvPolynomial.hsymmPart (Fin b) ℤ τ'))) =
        LHS_poly - RHS_poly := by
      simp only [LHS_poly, RHS_poly, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun σ' _ => Finset.sum_congr rfl fun τ' _ => ?_
      rw [map_sub, sub_mul]
    rw [hsub, hpoly_eq, sub_self]
  exact sub_eq_zero.mp (bivariate_hsymmPart_coeff_eq hla hlb (fun σ' τ' => L_coef σ' τ' - R_coef σ' τ')
    hdiff σ τ)

/-! ### Section 5: Final assembly of H3 -/

private theorem solve_H3 : OMA.R_arxiv_2605_20131_R1.H3 := by
  dsimp only [H3]
  intro F hF a b ha hb u v shape
  obtain ⟨Rab, Kab, word_ab, hRab, hKab, hred_ab, hcomp_ab⟩ := hF (a + b)
  obtain ⟨Ra, Ka, word_a, hRa, hKa, hred_a, hcomp_a⟩ := hF a
  obtain ⟨Rb, Kb, word_b, hRb, hKb, hred_b, hcomp_b⟩ := hF b
  obtain ⟨w_shape, hw_shape, heval_shape⟩ := hcomp_ab shape
  let w_a_fn : Nat.Partition a → Nat.Partition a →₀ ℤ :=
    fun μ => Classical.choose (hcomp_a μ)
  have hw_a : ∀ μ : Nat.Partition a, MonomialWeights μ (w_a_fn μ) :=
    fun μ => (Classical.choose_spec (hcomp_a μ)).1
  have heval_a : ∀ μ : Nat.Partition a,
      F a μ u = monomialEvaluation Ka word_a (w_a_fn μ) u :=
    fun μ => (Classical.choose_spec (hcomp_a μ)).2 u
  let w_b_fn : Nat.Partition b → Nat.Partition b →₀ ℤ :=
    fun ν => Classical.choose (hcomp_b ν)
  have hw_b : ∀ ν : Nat.Partition b, MonomialWeights ν (w_b_fn ν) :=
    fun ν => (Classical.choose_spec (hcomp_b ν)).1
  have heval_b : ∀ ν : Nat.Partition b,
      F b ν v = monomialEvaluation Kb word_b (w_b_fn ν) v :=
    fun ν => (Classical.choose_spec (hcomp_b ν)).2 v
  have hla := linearIndependent_hsymmPart_rat a (fun μ => ⟨w_a_fn μ, hw_a μ⟩)
  have hlb := linearIndependent_hsymmPart_rat b (fun ν => ⟨w_b_fn ν, hw_b ν⟩)
  change F (a + b) shape (blockPerm u v) = _
  rw [heval_shape (blockPerm u v)]
  simp_rw [heval_a, heval_b]
  unfold monomialEvaluation
  have h_eval_ab : (∑ z : Perm (a + b), Kab z (blockPerm u v) *
        w_shape.sum (fun π c => Polynomial.C c * inducedTrivialTrace π (word_ab z))) =
      ∑ p : Perm a × Perm b, (Ka p.1 u * Kb p.2 v) *
        (∑ π : Nat.Partition (a + b), Polynomial.C (w_shape π) *
          ∑ α ∈ splitSlices π,
            inducedTrivialTrace (partLeft a (a + b) α) (word_a p.1) *
            inducedTrivialTrace (partLeft b (a + b) (fun k => partMults π k - α k)) (word_b p.2)) := by
    let term : Perm (a + b) → Polynomial ℤ := fun z =>
      Kab z (blockPerm u v) *
        w_shape.sum (fun π c => Polynomial.C c * inducedTrivialTrace π (word_ab z))
    have hinj : Function.Injective (fun p : Perm a × Perm b => blockPerm p.1 p.2) := by
      intro p q hpq
      have h := blockPerm_injective hpq
      exact Prod.ext h.1 h.2
    have hsub : (∑ z : Perm (a + b), term z) =
        ∑ p : Perm a × Perm b, term (blockPerm p.1 p.2) := by
      rw [← Finset.sum_subset (Finset.subset_univ
        (Finset.univ.image fun p : Perm a × Perm b => blockPerm p.1 p.2))]
      · rw [Finset.sum_image (fun p _ q _ h => hinj h)]
      · intro z _ hz_not
        dsimp only [term]
        by_cases hle : BruhatLE z (blockPerm u v)
        · exfalso
          obtain ⟨u', v', hw_eq, _, _⟩ := bruhatLE_of_blockPerm ha hb z u v hle
          exact hz_not (Finset.mem_image.mpr ⟨(u', v'), Finset.mem_univ _, hw_eq.symm⟩)
        · rw [hKab.2.1 _ _ hle, zero_mul]
    rw [hsub]
    refine Finset.sum_congr rfl fun p _ => ?_
    dsimp only [term]
    rw [K_blockPerm ha hb hRab hKab hRa hKa hRb hKb p.1 u p.2 v]
    congr 1
    have hsum_w : (w_shape.sum fun π c => Polynomial.C c * inducedTrivialTrace π (word_ab (blockPerm p.1 p.2))) =
        ∑ π : Nat.Partition (a + b),
          Polynomial.C (w_shape π) * inducedTrivialTrace π (word_ab (blockPerm p.1 p.2)) := by
      unfold Finsupp.sum
      exact Finset.sum_subset (Finset.subset_univ _) fun π _ hnot => by
        have hw0 : w_shape π = 0 := Finsupp.notMem_support_iff.mp hnot
        rw [hw0, map_zero, zero_mul]
    rw [hsum_w]
    refine Finset.sum_congr rfl fun π _ => ?_
    rw [inducedTrivialTrace_blockPerm word_a hred_a word_b hred_b word_ab hred_ab p.1 p.2 π]
  rw [h_eval_ab]
  have hgroup : (∑ p : Perm a × Perm b, (Ka p.1 u * Kb p.2 v) *
        (∑ π : Nat.Partition (a + b), Polynomial.C (w_shape π) *
          ∑ α ∈ splitSlices π,
            inducedTrivialTrace (partLeft a (a + b) α) (word_a p.1) *
            inducedTrivialTrace (partLeft b (a + b) (fun k => partMults π k - α k)) (word_b p.2))) =
      ∑ p : Perm a × Perm b, ∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
        Polynomial.C (∑ π : Nat.Partition (a + b),
          w_shape π * (((splitSlices π).filter fun α =>
            partLeft a (a + b) α = σ ∧
            partLeft b (a + b) (fun k => partMults π k - α k) = τ).card : ℤ)) *
        ((Ka p.1 u * inducedTrivialTrace σ (word_a p.1)) *
         (Kb p.2 v * inducedTrivialTrace τ (word_b p.2))) := by
    refine Finset.sum_congr rfl fun p _ => ?_
    have hsplit_inner : ∀ π : Nat.Partition (a + b),
        (∑ α ∈ splitSlices π,
          inducedTrivialTrace (partLeft a (a + b) α) (word_a p.1) *
          inducedTrivialTrace (partLeft b (a + b) (fun k => partMults π k - α k)) (word_b p.2)) =
        ∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
          Polynomial.C (((splitSlices π).filter fun α =>
            partLeft a (a + b) α = σ ∧
            partLeft b (a + b) (fun k => partMults π k - α k) = τ).card : ℤ) *
          (inducedTrivialTrace σ (word_a p.1) * inducedTrivialTrace τ (word_b p.2)) := by
      intro π
      have hterm : ∀ α ∈ splitSlices π,
          inducedTrivialTrace (partLeft a (a + b) α) (word_a p.1) *
          inducedTrivialTrace (partLeft b (a + b) (fun k => partMults π k - α k)) (word_b p.2) =
          ∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
            if partLeft a (a + b) α = σ ∧
              partLeft b (a + b) (fun k => partMults π k - α k) = τ then
              inducedTrivialTrace σ (word_a p.1) * inducedTrivialTrace τ (word_b p.2) else 0 := by
        intro α _
        symm
        rw [Finset.sum_eq_single (partLeft a (a + b) α)]
        · rw [Finset.sum_eq_single (partLeft b (a + b) (fun k => partMults π k - α k))]
          · rw [if_pos ⟨rfl, rfl⟩]
          · intro τ _ hne; rw [if_neg (fun h => hne h.2.symm)]
          · intro hnot; exact (hnot (Finset.mem_univ _)).elim
        · intro σ _ hne
          refine Finset.sum_eq_zero fun τ _ => ?_
          rw [if_neg (fun h => hne h.1.symm)]
        · intro hnot; exact (hnot (Finset.mem_univ _)).elim
      calc
        (∑ α ∈ splitSlices π,
            inducedTrivialTrace (partLeft a (a + b) α) (word_a p.1) *
            inducedTrivialTrace (partLeft b (a + b) (fun k => partMults π k - α k)) (word_b p.2))
            = ∑ α ∈ splitSlices π, ∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
                if partLeft a (a + b) α = σ ∧
                  partLeft b (a + b) (fun k => partMults π k - α k) = τ then
                  inducedTrivialTrace σ (word_a p.1) * inducedTrivialTrace τ (word_b p.2) else 0 :=
              Finset.sum_congr rfl hterm
        _ = ∑ σ : Nat.Partition a, ∑ α ∈ splitSlices π, ∑ τ : Nat.Partition b,
                if partLeft a (a + b) α = σ ∧
                  partLeft b (a + b) (fun k => partMults π k - α k) = τ then
                  inducedTrivialTrace σ (word_a p.1) * inducedTrivialTrace τ (word_b p.2) else 0 :=
              Finset.sum_comm
        _ = ∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b, ∑ α ∈ splitSlices π,
                if partLeft a (a + b) α = σ ∧
                  partLeft b (a + b) (fun k => partMults π k - α k) = τ then
                  inducedTrivialTrace σ (word_a p.1) * inducedTrivialTrace τ (word_b p.2) else 0 :=
              Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = _ := by
              refine Finset.sum_congr rfl fun σ _ => Finset.sum_congr rfl fun τ _ => ?_
              rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, ← Polynomial.C_eq_natCast]
    have hswap : (∑ π : Nat.Partition (a + b), Polynomial.C (w_shape π) *
          ∑ α ∈ splitSlices π,
            inducedTrivialTrace (partLeft a (a + b) α) (word_a p.1) *
            inducedTrivialTrace (partLeft b (a + b) (fun k => partMults π k - α k)) (word_b p.2)) =
        ∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
          Polynomial.C (∑ π : Nat.Partition (a + b),
            w_shape π * (((splitSlices π).filter fun α =>
              partLeft a (a + b) α = σ ∧
              partLeft b (a + b) (fun k => partMults π k - α k) = τ).card : ℤ)) *
          (inducedTrivialTrace σ (word_a p.1) * inducedTrivialTrace τ (word_b p.2)) := by
      simp_rw [hsplit_inner, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun σ _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun τ _ => ?_
      rw [map_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun π _ => ?_
      rw [map_mul]
      ring
    rw [hswap, Finset.mul_sum]
    refine Finset.sum_congr rfl fun σ _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun τ _ => ?_
    ring
  rw [hgroup]
  have hid : ∀ σ τ,
      (∑ π : Nat.Partition (a + b),
        w_shape π * (((splitSlices π).filter fun α =>
          partLeft a (a + b) α = σ ∧
          partLeft b (a + b) (fun k => partMults π k - α k) = τ).card : ℤ)) =
      ∑ pair : Nat.Partition a × Nat.Partition b,
        if pair.1.parts + pair.2.parts = shape.parts then w_a_fn pair.1 σ * w_b_fn pair.2 τ else 0 :=
    fun σ τ => weight_coproduct_identity hla hlb shape w_shape hw_shape w_a_fn hw_a w_b_fn hw_b σ τ
  simp_rw [hid]
  have hrhs_expand : (∑ pair : Nat.Partition a × Nat.Partition b,
        if pair.1.parts + pair.2.parts = shape.parts then
          (∑ u₁ : Perm a, Ka u₁ u * (w_a_fn pair.1).sum fun σ c =>
            Polynomial.C c * inducedTrivialTrace σ (word_a u₁)) *
          (∑ v₁ : Perm b, Kb v₁ v * (w_b_fn pair.2).sum fun τ c =>
            Polynomial.C c * inducedTrivialTrace τ (word_b v₁))
        else 0) =
      ∑ p : Perm a × Perm b, ∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
        Polynomial.C (∑ pair : Nat.Partition a × Nat.Partition b,
          if pair.1.parts + pair.2.parts = shape.parts then w_a_fn pair.1 σ * w_b_fn pair.2 τ else 0) *
        ((Ka p.1 u * inducedTrivialTrace σ (word_a p.1)) *
         (Kb p.2 v * inducedTrivialTrace τ (word_b p.2))) := by
    have hw_a_sum : ∀ (μ : Nat.Partition a) (u₁ : Perm a),
        ((w_a_fn μ).sum fun σ c => Polynomial.C c * inducedTrivialTrace σ (word_a u₁)) =
        ∑ σ : Nat.Partition a, Polynomial.C (w_a_fn μ σ) * inducedTrivialTrace σ (word_a u₁) := by
      intro μ u₁
      unfold Finsupp.sum
      exact Finset.sum_subset (Finset.subset_univ _) fun σ _ hnot => by
        have hw0 : w_a_fn μ σ = 0 := Finsupp.notMem_support_iff.mp hnot
        rw [hw0, map_zero, zero_mul]
    have hw_b_sum : ∀ (ν : Nat.Partition b) (v₁ : Perm b),
        ((w_b_fn ν).sum fun τ c => Polynomial.C c * inducedTrivialTrace τ (word_b v₁)) =
        ∑ τ : Nat.Partition b, Polynomial.C (w_b_fn ν τ) * inducedTrivialTrace τ (word_b v₁) := by
      intro ν v₁
      unfold Finsupp.sum
      exact Finset.sum_subset (Finset.subset_univ _) fun τ _ hnot => by
        have hw0 : w_b_fn ν τ = 0 := Finsupp.notMem_support_iff.mp hnot
        rw [hw0, map_zero, zero_mul]
    simp_rw [hw_a_sum, hw_b_sum]
    have hfactor : ∀ pair : Nat.Partition a × Nat.Partition b,
        (if pair.1.parts + pair.2.parts = shape.parts then
          (∑ u₁ : Perm a, Ka u₁ u *
            ∑ σ : Nat.Partition a, Polynomial.C (w_a_fn pair.1 σ) * inducedTrivialTrace σ (word_a u₁)) *
          (∑ v₁ : Perm b, Kb v₁ v *
            ∑ τ : Nat.Partition b, Polynomial.C (w_b_fn pair.2 τ) * inducedTrivialTrace τ (word_b v₁))
        else 0) =
        ∑ p : Perm a × Perm b, ∑ σ : Nat.Partition a, ∑ τ : Nat.Partition b,
          Polynomial.C (if pair.1.parts + pair.2.parts = shape.parts then
            w_a_fn pair.1 σ * w_b_fn pair.2 τ else 0) *
          ((Ka p.1 u * inducedTrivialTrace σ (word_a p.1)) *
           (Kb p.2 v * inducedTrivialTrace τ (word_b p.2))) := by
      intro pair
      by_cases hp : pair.1.parts + pair.2.parts = shape.parts
      · rw [if_pos hp, Finset.sum_mul]
        rw [Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun u₁ _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun v₁ _ => ?_
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun σ _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun τ _ => ?_
        rw [if_pos hp, map_mul]
        ring
      · rw [if_neg hp]
        symm
        refine Finset.sum_eq_zero fun p _ => Finset.sum_eq_zero fun σ _ => Finset.sum_eq_zero fun τ _ => ?_
        rw [if_neg hp, map_zero, zero_mul]
    simp_rw [hfactor]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun σ _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun τ _ => ?_
    rw [map_sum, Finset.sum_mul]
  exact hrhs_expand.symm

end OMA_Arxiv260520131_R1_H3

theorem OMA.solution : OMA.R_arxiv_2605_20131_R1.H3 :=
  OMA_Arxiv260520131_R1_H3.solve_H3
