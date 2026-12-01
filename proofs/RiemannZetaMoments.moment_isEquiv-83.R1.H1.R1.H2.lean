import OMAReductions.R_RiemannZetaMoments_moment_isEquiv_83_R1_H1_R1
import Mathlib

/-! Dirichlet hyperbola bound for the divisor summatory function. -/

-- Step RiemannZetaMoments.moment_isEquiv-83.R1.H1.R1.H2: Dirichlet hyperbola bound
-- Credit: @flash631

namespace OMA_Proof_RiemannZetaMoments_H2

private lemma divisor_sum_eq_card_pairs (N : ℕ) :
    ∑ n ∈ Finset.Icc 1 N, ArithmeticFunction.sigma 0 n =
      ((Finset.Icc 1 N ×ˢ Finset.Icc 1 N).filter (fun p => p.1 * p.2 ≤ N)).card := by
  let S := (Finset.Icc 1 N ×ˢ Finset.Icc 1 N).filter (fun p => p.1 * p.2 ≤ N)
  change _ = S.card
  have hmaps : (S : Set (ℕ × ℕ)).MapsTo (fun p => p.1 * p.2) (Finset.Icc 1 N : Set ℕ) := by
    intro p hp
    have hp' := Finset.mem_coe.mp hp
    simp only [S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp'
    exact Finset.mem_coe.mpr (Finset.mem_Icc.mpr ⟨Nat.mul_pos (by omega) (by omega), hp'.2⟩)
  rw [Finset.card_eq_sum_card_fiberwise hmaps]
  refine Finset.sum_congr rfl fun n hn => ?_
  have hn1 : 1 ≤ n := (Finset.mem_Icc.mp hn).1
  have hnN : n ≤ N := (Finset.mem_Icc.mp hn).2
  rw [ArithmeticFunction.sigma_zero_apply]
  refine Finset.card_bij (fun d _ => (d, n / d)) ?_ ?_ ?_
  · intro d hd
    obtain ⟨hdvd, hn0⟩ := Nat.mem_divisors.mp hd
    have hd_pos : 0 < d := by
      by_contra h
      have h0 : d = 0 := by omega
      subst h0
      obtain ⟨k, hk⟩ := hdvd
      simp at hk
      omega
    have hd_le : d ≤ n := Nat.le_of_dvd (by omega) hdvd
    have hmul : d * (n / d) = n := Nat.mul_div_cancel' hdvd
    have hq_pos : 0 < n / d := Nat.pos_of_ne_zero fun h0 => by
      rw [h0, mul_zero] at hmul
      omega
    have hq_le : n / d ≤ n := Nat.div_le_self n d
    simp only [S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
    exact ⟨⟨⟨⟨hd_pos, by omega⟩, ⟨hq_pos, by omega⟩⟩, by rw [hmul]; exact hnN⟩, hmul⟩
  · intro d₁ _ d₂ _ h
    exact (Prod.mk.inj h).1
  · intro p hp
    simp only [S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp
    obtain ⟨⟨⟨⟨hp1_pos, _⟩, _⟩, _⟩, hmul⟩ := hp
    have hdvd : p.1 ∣ n := ⟨p.2, hmul.symm⟩
    refine ⟨p.1, Nat.mem_divisors.mpr ⟨hdvd, by omega⟩, ?_⟩
    exact Prod.ext rfl (by rw [← hmul, Nat.mul_div_cancel_left p.2 hp1_pos])

private lemma hyperbola_identity (N : ℕ) :
    (∑ n ∈ Finset.Icc 1 N, ArithmeticFunction.sigma 0 n) + Nat.sqrt N * Nat.sqrt N =
      2 * ∑ d ∈ Finset.Icc 1 (Nat.sqrt N), N / d := by
  let M := Nat.sqrt N
  let S := (Finset.Icc 1 N ×ˢ Finset.Icc 1 N).filter (fun p => p.1 * p.2 ≤ N)
  let S₁ := S.filter (fun p => p.1 ≤ M)
  let S₂ := S.filter (fun p => p.2 ≤ M)
  rw [divisor_sum_eq_card_pairs N]
  change S.card + M * M = 2 * ∑ d ∈ Finset.Icc 1 M, N / d
  have hunion : S = S₁ ∪ S₂ := by
    ext p
    simp only [S₁, S₂, Finset.mem_union, Finset.mem_filter]
    constructor
    · intro hp
      by_cases h1 : p.1 ≤ M
      · exact Or.inl ⟨hp, h1⟩
      · right
        refine ⟨hp, ?_⟩
        by_contra h2
        have hpmul : p.1 * p.2 ≤ N := (Finset.mem_filter.mp hp).2
        have hge : (M + 1) * (M + 1) ≤ p.1 * p.2 := Nat.mul_le_mul (by omega) (by omega)
        have hlt : N < (M + 1) * (M + 1) := Nat.lt_succ_sqrt N
        omega
    · rintro (⟨hp, _⟩ | ⟨hp, _⟩) <;> exact hp
  have hinter : S₁ ∩ S₂ = Finset.Icc 1 M ×ˢ Finset.Icc 1 M := by
    ext ⟨a, b⟩
    simp only [S₁, S₂, S, Finset.mem_inter, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
    constructor
    · rintro ⟨⟨⟨⟨⟨ha1, _⟩, ⟨hb1, _⟩⟩, _⟩, haM⟩, ⟨_, hbM⟩⟩
      exact ⟨⟨ha1, haM⟩, ⟨hb1, hbM⟩⟩
    · rintro ⟨⟨ha1, haM⟩, ⟨hb1, hbM⟩⟩
      have hMN : M ≤ N := Nat.sqrt_le_self N
      have hab : a * b ≤ N := (Nat.mul_le_mul haM hbM).trans (Nat.sqrt_le N)
      exact ⟨⟨⟨⟨⟨ha1, by omega⟩, ⟨hb1, by omega⟩⟩, hab⟩, haM⟩,
        ⟨⟨⟨⟨ha1, by omega⟩, ⟨hb1, by omega⟩⟩, hab⟩, hbM⟩⟩
  have hcard_inter : (S₁ ∩ S₂).card = M * M := by
    rw [hinter, Finset.card_product]
    simp
  have hcard_eq : S₂.card = S₁.card := by
    refine Finset.card_bij (fun p _ => (p.2, p.1)) ?_ ?_ ?_
    · intro p hp
      simp only [S₁, S₂, S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp ⊢
      obtain ⟨⟨⟨hp1, hp2⟩, hmul⟩, hp2M⟩ := hp
      exact ⟨⟨⟨hp2, hp1⟩, by rw [Nat.mul_comm]; exact hmul⟩, hp2M⟩
    · intro p₁ _ p₂ _ h
      have h' := Prod.mk.inj h
      exact Prod.ext h'.2 h'.1
    · intro p hp
      simp only [S₁, S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp
      obtain ⟨⟨⟨hp1, hp2⟩, hmul⟩, hp1M⟩ := hp
      refine ⟨(p.2, p.1), ?_, Prod.ext rfl rfl⟩
      simp only [S₂, S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
      exact ⟨⟨⟨hp2, hp1⟩, by rw [Nat.mul_comm]; exact hmul⟩, hp1M⟩
  have hcard_S1 : S₁.card = ∑ d ∈ Finset.Icc 1 M, N / d := by
    have hmaps : (S₁ : Set (ℕ × ℕ)).MapsTo Prod.fst (Finset.Icc 1 M : Set ℕ) := by
      intro p hp
      have hp' := Finset.mem_coe.mp hp
      simp only [S₁, S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp'
      exact Finset.mem_coe.mpr (Finset.mem_Icc.mpr ⟨hp'.1.1.1.1, hp'.2⟩)
    rw [Finset.card_eq_sum_card_fiberwise hmaps]
    refine Finset.sum_congr rfl fun d hd => ?_
    have hd1 : 1 ≤ d := (Finset.mem_Icc.mp hd).1
    have hdM : d ≤ M := (Finset.mem_Icc.mp hd).2
    have hMN : M ≤ N := Nat.sqrt_le_self N
    have hbij : (S₁.filter (fun p => p.1 = d)).card = (Finset.Icc 1 (N / d)).card := by
      refine Finset.card_bij (fun p _ => p.2) ?_ ?_ ?_
      · intro p hp
        simp only [S₁, S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp
        obtain ⟨⟨⟨⟨_, ⟨hp2_pos, _⟩⟩, hmul⟩, _⟩, hp1d⟩ := hp
        rw [hp1d] at hmul
        exact Finset.mem_Icc.mpr
          ⟨hp2_pos, (Nat.le_div_iff_mul_le (by omega)).mpr (by rw [Nat.mul_comm]; exact hmul)⟩
      · intro p₁ hp₁ p₂ hp₂ h
        have h1 : p₁.1 = d := (Finset.mem_filter.mp hp₁).2
        have h2 : p₂.1 = d := (Finset.mem_filter.mp hp₂).2
        exact Prod.ext (h1.trans h2.symm) h
      · intro b hb
        obtain ⟨hb1, hbdiv⟩ := Finset.mem_Icc.mp hb
        have hdb : d * b ≤ N :=
          (Nat.mul_le_mul_left d hbdiv).trans (Nat.mul_div_le N d)
        have hbN : b ≤ N := hbdiv.trans (Nat.div_le_self N d)
        refine ⟨(d, b), ?_, rfl⟩
        simp only [S₁, S, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
        exact ⟨⟨⟨⟨⟨hd1, by omega⟩, ⟨hb1, hbN⟩⟩, hdb⟩, hdM⟩, trivial⟩
    rw [hbij]
    simp
  have hinc := Finset.card_union_add_card_inter S₁ S₂
  rw [← hunion, hcard_inter, hcard_eq, hcard_S1] at hinc
  omega

end OMA_Proof_RiemannZetaMoments_H2

theorem OMA.solution : OMA.R_RiemannZetaMoments_moment_isEquiv_83_R1_H1_R1.H2 := by
  refine ⟨8, fun x hx => ?_⟩
  by_cases hx1 : x < 1
  · have hfl : ⌊x⌋₊ = 0 := Nat.floor_eq_zero.mpr hx1
    have hIcc : Finset.Icc 1 ⌊x⌋₊ = ∅ := by
      rw [hfl]
      exact Finset.Icc_eq_empty_of_lt (by norm_num)
    rw [hIcc, Finset.sum_empty, zero_sub, abs_neg]
    have hlog_le : Real.log x ≤ 0 := Real.log_nonpos hx.le hx1.le
    have hlog_inv : -Real.log x ≤ x⁻¹ - 1 := by
      rw [← Real.log_inv]
      exact Real.log_le_sub_one_of_pos (inv_pos.mpr hx)
    have hxlog_neg : -(x * Real.log x) ≤ 1 := by
      have h := mul_le_mul_of_nonneg_left hlog_inv hx.le
      rw [mul_sub, mul_inv_cancel₀ hx.ne', mul_one] at h
      linarith
    have hxlog_nonpos : x * Real.log x ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hx.le hlog_le
    have hg1 : (1 : ℝ) / 2 < Real.eulerMascheroniConstant :=
      Real.one_half_lt_eulerMascheroniConstant
    have hg2 : Real.eulerMascheroniConstant < 2 / 3 :=
      Real.eulerMascheroniConstant_lt_two_thirds
    have hbound : |x * (Real.log x + 2 * Real.eulerMascheroniConstant - 1)| ≤ 2 := by
      rw [abs_le]
      constructor <;> nlinarith
    have hsq : 0 ≤ Real.sqrt x := Real.sqrt_nonneg x
    linarith
  · push Not at hx1
    set N := ⌊x⌋₊
    set M := Nat.sqrt N
    have hN1 : 1 ≤ N := (Nat.le_floor_iff hx.le).mpr (by norm_num; exact hx1)
    have hM1 : 1 ≤ M := Nat.le_sqrt.mpr (by omega)
    have hM_pos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (by omega : 0 < M)
    have hN_le : (N : ℝ) ≤ x := Nat.floor_le hx.le
    have hx_lt_N1 : x < (N : ℝ) + 1 := Nat.lt_floor_add_one x
    have hM2_le : (M : ℝ) ^ 2 ≤ x := by
      have h : M * M ≤ N := Nat.sqrt_le N
      have h' : ((M * M : ℕ) : ℝ) ≤ (N : ℝ) := by exact_mod_cast h
      push_cast at h'
      rw [sq]
      linarith
    have hM_le_sq : (M : ℝ) ≤ Real.sqrt x := Real.le_sqrt_of_sq_le hM2_le
    have hx_lt_M1sq : x < ((M : ℝ) + 1) ^ 2 := by
      have h : N + 1 ≤ (M + 1) * (M + 1) := Nat.lt_succ_sqrt N
      have h' : ((N + 1 : ℕ) : ℝ) ≤ (((M + 1) * (M + 1) : ℕ) : ℝ) := by exact_mod_cast h
      push_cast at h'
      nlinarith
    have hsq_lt_M1 : Real.sqrt x < (M : ℝ) + 1 :=
      (Real.sqrt_lt' (by linarith)).mpr hx_lt_M1sq
    have hhyp :
        (∑ n ∈ Finset.Icc 1 N, ((ArithmeticFunction.sigma 0 n : ℕ) : ℝ)) =
          2 * (∑ d ∈ Finset.Icc 1 M, ((N / d : ℕ) : ℝ)) - (M : ℝ) ^ 2 := by
      have h := congrArg (fun k : ℕ => (k : ℝ)) (OMA_Proof_RiemannZetaMoments_H2.hyperbola_identity N)
      push_cast at h
      rw [sq]
      linarith
    have hxharm : x * (harmonic M : ℝ) = ∑ d ∈ Finset.Icc 1 M, x / (d : ℝ) := by
      rw [harmonic_eq_sum_Icc, Rat.cast_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun d _ => ?_
      simp [div_eq_mul_inv]
    have herr1 : |∑ d ∈ Finset.Icc 1 M, ((N / d : ℕ) : ℝ) - x * (harmonic M : ℝ)| ≤ Real.sqrt x := by
      have hup : ∑ d ∈ Finset.Icc 1 M, ((N / d : ℕ) : ℝ) ≤ ∑ d ∈ Finset.Icc 1 M, x / (d : ℝ) := by
        refine Finset.sum_le_sum fun d hd => ?_
        have hd1 : 1 ≤ d := (Finset.mem_Icc.mp hd).1
        have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
        rw [le_div_iff₀ hd_pos]
        have h1 : N / d * d ≤ N := Nat.div_mul_le_self N d
        have h2 : ((N / d * d : ℕ) : ℝ) ≤ (N : ℝ) := by exact_mod_cast h1
        push_cast at h2
        linarith
      have hlo : ∑ d ∈ Finset.Icc 1 M, (x / (d : ℝ) - 1) ≤ ∑ d ∈ Finset.Icc 1 M, ((N / d : ℕ) : ℝ) := by
        refine Finset.sum_le_sum fun d hd => ?_
        have hd1 : 1 ≤ d := (Finset.mem_Icc.mp hd).1
        have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
        have hnat : N + 1 ≤ (N / d + 1) * d := by
          have hdm := Nat.div_add_mod N d
          have hmod := Nat.mod_lt N (by omega : 0 < d)
          nlinarith
        have hreal : ((N + 1 : ℕ) : ℝ) ≤ (((N / d + 1) * d : ℕ) : ℝ) := by exact_mod_cast hnat
        push_cast at hreal
        have hdiv : x / (d : ℝ) < ((N / d : ℕ) : ℝ) + 1 := (div_lt_iff₀ hd_pos).mpr (by linarith)
        linarith
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, mul_one] at hlo
      have hcardM : ((Finset.Icc 1 M).card : ℝ) = (M : ℝ) := by simp
      rw [hcardM, ← hxharm] at hlo
      rw [← hxharm] at hup
      rw [abs_le]
      constructor <;> linarith
    have herr2 :
        |2 * x * ((harmonic M : ℝ) - Real.eulerMascheroniConstant) - x * Real.log x| ≤
          4 * Real.sqrt x := by
      have hlow_g : (harmonic M : ℝ) - Real.log ((M : ℝ) + 1) < Real.eulerMascheroniConstant :=
        Real.eulerMascheroniSeq_lt_eulerMascheroniConstant M
      have hhigh_g : Real.eulerMascheroniConstant < (harmonic M : ℝ) - Real.log (M : ℝ) := by
        have h := Real.eulerMascheroniConstant_lt_eulerMascheroniSeq' M
        have hM0 : M ≠ 0 := by omega
        simpa [Real.eulerMascheroniSeq', hM0] using h
      have hlog_lo : Real.log (M : ℝ) ≤ Real.log (Real.sqrt x) :=
        Real.log_le_log hM_pos hM_le_sq
      have hlog_hi : Real.log (Real.sqrt x) ≤ Real.log ((M : ℝ) + 1) :=
        Real.log_le_log (Real.sqrt_pos.mpr hx) hsq_lt_M1.le
      have hlog_gap : Real.log ((M : ℝ) + 1) - Real.log (M : ℝ) ≤ 1 / (M : ℝ) := by
        rw [← Real.log_div (by positivity) (by positivity)]
        have h := Real.log_le_sub_one_of_pos (div_pos (by positivity : (0 : ℝ) < (M : ℝ) + 1) hM_pos)
        have hEq : ((M : ℝ) + 1) / (M : ℝ) - 1 = 1 / (M : ℝ) := by
          field_simp
          ring
        linarith
      have hdiff :
          |(harmonic M : ℝ) - Real.eulerMascheroniConstant - Real.log (Real.sqrt x)| ≤ 1 / (M : ℝ) := by
        rw [abs_le]
        constructor <;> linarith
      have heq :
          2 * x * ((harmonic M : ℝ) - Real.eulerMascheroniConstant) - x * Real.log x =
            (2 * x) * ((harmonic M : ℝ) - Real.eulerMascheroniConstant - Real.log (Real.sqrt x)) := by
        rw [Real.log_sqrt hx.le]
        ring
      rw [heq, abs_mul, abs_of_pos (by linarith : (0 : ℝ) < 2 * x)]
      have h1 :
          2 * x * |(harmonic M : ℝ) - Real.eulerMascheroniConstant - Real.log (Real.sqrt x)| ≤
            2 * x * (1 / (M : ℝ)) :=
        mul_le_mul_of_nonneg_left hdiff (by linarith)
      have h2 : 2 * x * (1 / (M : ℝ)) ≤ 4 * Real.sqrt x := by
        rw [mul_one_div, div_le_iff₀ hM_pos]
        have hMge1 : (1 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM1
        nlinarith [Real.sq_sqrt hx.le, Real.sqrt_nonneg x]
      linarith
    have herr3 : |x - (M : ℝ) ^ 2| ≤ 2 * Real.sqrt x := by
      have hprod :
          (Real.sqrt x - (M : ℝ)) * (Real.sqrt x + (M : ℝ)) ≤ 1 * (2 * Real.sqrt x) :=
        mul_le_mul (by linarith) (by linarith) (by linarith [Real.sqrt_nonneg x]) (by norm_num)
      rw [abs_le]
      constructor <;> nlinarith [Real.sq_sqrt hx.le, Real.sqrt_nonneg x]
    rw [hhyp]
    have hsplit :
        (2 * (∑ d ∈ Finset.Icc 1 M, ((N / d : ℕ) : ℝ)) - (M : ℝ) ^ 2) -
          x * (Real.log x + 2 * Real.eulerMascheroniConstant - 1) =
          2 * ((∑ d ∈ Finset.Icc 1 M, ((N / d : ℕ) : ℝ)) - x * (harmonic M : ℝ)) +
            (2 * x * ((harmonic M : ℝ) - Real.eulerMascheroniConstant) - x * Real.log x) +
            (x - (M : ℝ) ^ 2) := by
      ring
    rw [hsplit]
    have htri1 :=
      abs_add_le
        (2 * ((∑ d ∈ Finset.Icc 1 M, ((N / d : ℕ) : ℝ)) - x * (harmonic M : ℝ)) +
          (2 * x * ((harmonic M : ℝ) - Real.eulerMascheroniConstant) - x * Real.log x))
        (x - (M : ℝ) ^ 2)
    have htri2 :=
      abs_add_le
        (2 * ((∑ d ∈ Finset.Icc 1 M, ((N / d : ℕ) : ℝ)) - x * (harmonic M : ℝ)))
        (2 * x * ((harmonic M : ℝ) - Real.eulerMascheroniConstant) - x * Real.log x)
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at htri2
    linarith
