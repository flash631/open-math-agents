import OMAReductions.R_arxiv_2503_08406_R1
import Mathlib

-- Step: arxiv-2503.08406.R1.H1
-- Credit: @flash631

open OMA.S_arxiv_2503_08406

private lemma card_biUnion_le_const {α β : Type*} [DecidableEq α] [DecidableEq β]
    (s : Finset α) (f : α → Finset β) (k : ℕ) (hk : ∀ a ∈ s, (f a).card ≤ k) :
    (s.biUnion f).card ≤ s.card * k := by
  induction s using Finset.induction_on with
  | empty =>
    have hemp : (∅ : Finset α).biUnion f = ∅ := by
      ext b
      simp
    rw [hemp, Finset.card_empty]
    omega
  | @insert a s ha ih =>
    have ih' := ih (fun x hx => hk x (Finset.mem_insert.mpr (Or.inr hx)))
    rw [Finset.biUnion_insert, Finset.card_insert_of_notMem ha]
    have hunion : (f a ∪ s.biUnion f).card ≤ (f a).card + (s.biUnion f).card :=
      Finset.card_union_le (f a) (s.biUnion f)
    have hfa : (f a).card ≤ k := hk a (Finset.mem_insert.mpr (Or.inl rfl))
    have hmul : (s.card + 1) * k = s.card * k + k := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

private lemma exists_disjoint_of_card_le_two {n : ℕ} {edges : Finset (Finset (Fin n))}
    (hres : IsResilient edges 1) (deleted : Finset (Fin n)) (hdel : deleted.card ≤ 2) :
    ∃ e ∈ edges, Disjoint e deleted := by
  obtain ⟨m, hm, hm_card, hm_disj⟩ := hres deleted hdel
  obtain ⟨e, rfl⟩ := Finset.card_eq_one.mp hm_card
  exact ⟨e, hm.1 (Finset.mem_singleton.mpr rfl), hm_disj e (Finset.mem_singleton.mpr rfl)⟩

private lemma eq_triple_of_mem_mem {α : Type*} [DecidableEq α] {e : Finset α}
    (he : e.card = 3) {a b c : α} (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c)
    (ha : a ∈ e) (hb : b ∈ e) (hc : c ∈ e) :
    e = ({a, b, c} : Finset α) := by
  have hsub : ({a, b, c} : Finset α) ⊆ e := by
    intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl | rfl <;> assumption
  have ha_not : a ∉ ({b, c} : Finset α) := by
    simp only [Finset.mem_insert, Finset.mem_singleton]
    exact fun h => h.elim hab hac
  have hcard : ({a, b, c} : Finset α).card = 3 := by
    rw [Finset.card_insert_of_notMem ha_not, Finset.card_pair hbc]
  have hle : e.card ≤ ({a, b, c} : Finset α).card := by omega
  exact (Finset.eq_of_subset_of_card_le hsub hle).symm

private lemma exists_third_of_card_three {α : Type*} [DecidableEq α] {e : Finset α}
    (he : e.card = 3) {a b : α} (hab : a ≠ b) (ha : a ∈ e) (hb : b ∈ e) :
    ∃ c, c ≠ a ∧ c ≠ b ∧ e = ({a, b, c} : Finset α) := by
  have ha1 : (e.erase a).card = 2 := by
    rw [Finset.card_erase_of_mem ha, he]
  have hb_in : b ∈ e.erase a := Finset.mem_erase.mpr ⟨hab.symm, hb⟩
  have h1 : ((e.erase a).erase b).card = 1 := by
    rw [Finset.card_erase_of_mem hb_in, ha1]
  obtain ⟨c, hc⟩ := Finset.card_eq_one.mp h1
  have hc_mem : c ∈ (e.erase a).erase b := by rw [hc]; exact Finset.mem_singleton.mpr rfl
  rw [Finset.mem_erase, Finset.mem_erase] at hc_mem
  rcases hc_mem with ⟨hcb, hca, hce⟩
  exact ⟨c, hca, hcb, eq_triple_of_mem_mem he hab hca.symm hcb.symm ha hb hce⟩

private def codeg {n : ℕ} (edges : Finset (Finset (Fin n))) (u v : Fin n) : ℕ :=
  (edges.filter (fun e => u ∈ e ∧ v ∈ e)).card

private lemma edges_card_partition_le {n : ℕ} (edges : Finset (Finset (Fin n))) (u v : Fin n) :
    edges.card ≤
      (edges.filter (fun e => u ∈ e ∧ v ∈ e)).card +
      (edges.filter (fun e => u ∉ e ∧ v ∉ e)).card +
      ((edges.filter (fun e => u ∈ e ∧ v ∉ e)) ∪
       (edges.filter (fun e => v ∈ e ∧ u ∉ e))).card := by
  have hsub : edges ⊆
      ((edges.filter (fun e => u ∈ e ∧ v ∈ e) ∪
        edges.filter (fun e => u ∉ e ∧ v ∉ e)) ∪
       (edges.filter (fun e => u ∈ e ∧ v ∉ e) ∪
        edges.filter (fun e => v ∈ e ∧ u ∉ e))) := by
    intro e he
    by_cases hu : u ∈ e <;> by_cases hv : v ∈ e <;>
      simp only [Finset.mem_union, Finset.mem_filter]
    · left; left; left; exact ⟨he, hu, hv⟩
    · right; left; exact ⟨he, hu, hv⟩
    · right; right; exact ⟨he, hv, hu⟩
    · left; left; right; exact ⟨he, hu, hv⟩
  have h1 := Finset.card_le_card hsub
  have h2 := Finset.card_union_le
    (edges.filter (fun e => u ∈ e ∧ v ∈ e) ∪ edges.filter (fun e => u ∉ e ∧ v ∉ e))
    (edges.filter (fun e => u ∈ e ∧ v ∉ e) ∪ edges.filter (fun e => v ∈ e ∧ u ∉ e))
  have h3 := Finset.card_union_le
    (edges.filter (fun e => u ∈ e ∧ v ∈ e))
    (edges.filter (fun e => u ∉ e ∧ v ∉ e))
  omega

private def bucket {n : ℕ} (edges : Finset (Finset (Fin n)))
    (C : Finset (Fin n)) (x y c : Fin n) : Finset (Finset (Fin n)) :=
  edges.filter (fun e => (x ∈ e ∧ y ∉ e ∧ e ∩ C = {c}) ∨ e = insert y (C.erase c))

private lemma card_bucket_le_one {n : ℕ} {edges : Finset (Finset (Fin n))}
    (h3 : ∀ e ∈ edges, e.card = 3)
    (hint : ∀ e ∈ edges, ∀ f ∈ edges, ¬ Disjoint e f)
    (hres : IsResilient edges 1)
    {C : Finset (Fin n)} (hC_mem : C ∈ edges)
    {x y c : Fin n} (hxy : x ≠ y) (hxC : x ∉ C) (hyC : y ∉ C) (hcC : c ∈ C)
    (hcover : ∀ e ∈ edges, x ∈ e ∨ y ∈ e ∨ e = C) :
    (bucket edges C x y c).card ≤ 1 := by
  have hxc : x ≠ c := fun h => hxC (h ▸ hcC)
  have hyc : y ≠ c := fun h => hyC (h ▸ hcC)
  apply Finset.card_le_one.mpr
  intro e₁ he₁ e₂ he₂
  rw [bucket, Finset.mem_filter] at he₁ he₂
  rcases he₁ with ⟨he₁_mem, h₁⟩
  rcases he₂ with ⟨he₂_mem, h₂⟩
  rcases h₁ with ⟨hx₁, hy₁, hinter₁⟩ | rfl
  · rcases h₂ with ⟨hx₂, hy₂, hinter₂⟩ | rfl
    · have hc_inter₁ : c ∈ e₁ ∩ C := by rw [hinter₁]; exact Finset.mem_singleton.mpr rfl
      have hc_e₁ : c ∈ e₁ := (Finset.mem_inter.mp hc_inter₁).1
      have hc_inter₂ : c ∈ e₂ ∩ C := by rw [hinter₂]; exact Finset.mem_singleton.mpr rfl
      have hc_e₂ : c ∈ e₂ := (Finset.mem_inter.mp hc_inter₂).1
      obtain ⟨z₁, hz₁x, hz₁c, he₁_eq⟩ :=
        exists_third_of_card_three (h3 e₁ he₁_mem) hxc hx₁ hc_e₁
      obtain ⟨z₂, hz₂x, hz₂c, he₂_eq⟩ :=
        exists_third_of_card_three (h3 e₂ he₂_mem) hxc hx₂ hc_e₂
      have hz₁_in : z₁ ∈ e₁ := by
        rw [he₁_eq]
        simp only [Finset.mem_insert, Finset.mem_singleton, true_or, or_true]
      have hz₂_in : z₂ ∈ e₂ := by
        rw [he₂_eq]
        simp only [Finset.mem_insert, Finset.mem_singleton, true_or, or_true]
      have hz₁C : z₁ ∉ C := by
        intro h
        have hmem : z₁ ∈ e₁ ∩ C := Finset.mem_inter.mpr ⟨hz₁_in, h⟩
        rw [hinter₁, Finset.mem_singleton] at hmem
        exact hz₁c hmem
      have hz₂C : z₂ ∉ C := by
        intro h
        have hmem : z₂ ∈ e₂ ∩ C := Finset.mem_inter.mpr ⟨hz₂_in, h⟩
        rw [hinter₂, Finset.mem_singleton] at hmem
        exact hz₂c hmem
      have hz₁y : z₁ ≠ y := fun h => hy₁ (h ▸ hz₁_in)
      have hz₂y : z₂ ≠ y := fun h => hy₂ (h ▸ hz₂_in)
      have hdel_xc : ({x, c} : Finset (Fin n)).card ≤ 2 :=
        le_of_eq (Finset.card_pair hxc)
      obtain ⟨F, hF_mem, hF_disj⟩ := exists_disjoint_of_card_le_two hres {x, c} hdel_xc
      have hxF : x ∉ F := fun h =>
        Finset.disjoint_left.mp hF_disj h (Finset.mem_insert.mpr (Or.inl rfl))
      have hcF : c ∉ F := fun h =>
        Finset.disjoint_left.mp hF_disj h (Finset.mem_insert.mpr (Or.inr (Finset.mem_singleton.mpr rfl)))
      have hyF : y ∈ F := by
        rcases hcover F hF_mem with hx | hy | rfl
        · exact absurd hx hxF
        · exact hy
        · exact absurd hcC hcF
      obtain ⟨c', hc'F, hc'C⟩ := Finset.not_disjoint_iff.mp (hint F hF_mem C hC_mem)
      have hc'_ne_c : c' ≠ c := fun h => hcF (h ▸ hc'F)
      have hy_ne_c' : y ≠ c' := fun h => hyC (h ▸ hc'C)
      obtain ⟨w, hwy, hwc', hF_eq⟩ :=
        exists_third_of_card_three (h3 F hF_mem) hy_ne_c' hyF hc'F
      have hz₁F : z₁ ∈ F := by
        obtain ⟨a, ha₁, haF⟩ := Finset.not_disjoint_iff.mp (hint e₁ he₁_mem F hF_mem)
        rw [he₁_eq] at ha₁
        simp only [Finset.mem_insert, Finset.mem_singleton] at ha₁
        rcases ha₁ with rfl | rfl | rfl
        · exact absurd haF hxF
        · exact absurd haF hcF
        · exact haF
      have hz₂F : z₂ ∈ F := by
        obtain ⟨a, ha₂, haF⟩ := Finset.not_disjoint_iff.mp (hint e₂ he₂_mem F hF_mem)
        rw [he₂_eq] at ha₂
        simp only [Finset.mem_insert, Finset.mem_singleton] at ha₂
        rcases ha₂ with rfl | rfl | rfl
        · exact absurd haF hxF
        · exact absurd haF hcF
        · exact haF
      have hz₁c' : z₁ ≠ c' := fun h => hz₁C (h ▸ hc'C)
      have hz₂c' : z₂ ≠ c' := fun h => hz₂C (h ▸ hc'C)
      have hz₁_w : z₁ = w := by
        rw [hF_eq] at hz₁F
        simp only [Finset.mem_insert, Finset.mem_singleton] at hz₁F
        rcases hz₁F with h | h | h
        · exact absurd h hz₁y
        · exact absurd h hz₁c'
        · exact h
      have hz₂_w : z₂ = w := by
        rw [hF_eq] at hz₂F
        simp only [Finset.mem_insert, Finset.mem_singleton] at hz₂F
        rcases hz₂F with h | h | h
        · exact absurd h hz₂y
        · exact absurd h hz₂c'
        · exact h
      rw [he₁_eq, he₂_eq, hz₁_w, hz₂_w]
    · exfalso
      apply hint e₁ he₁_mem (insert y (C.erase c)) he₂_mem
      rw [Finset.disjoint_left]
      intro w hw₁ hw₂
      rw [Finset.mem_insert, Finset.mem_erase] at hw₂
      rcases hw₂ with rfl | ⟨hwc, hwC⟩
      · exact hy₁ hw₁
      · have hmem : w ∈ e₁ ∩ C := Finset.mem_inter.mpr ⟨hw₁, hwC⟩
        rw [hinter₁, Finset.mem_singleton] at hmem
        exact hwc hmem
  · rcases h₂ with ⟨hx₂, hy₂, hinter₂⟩ | h₂_eq
    · exfalso
      apply hint e₂ he₂_mem (insert y (C.erase c)) he₁_mem
      rw [Finset.disjoint_left]
      intro w hw₂ hw₁
      rw [Finset.mem_insert, Finset.mem_erase] at hw₁
      rcases hw₁ with rfl | ⟨hwc, hwC⟩
      · exact hy₂ hw₂
      · have hmem : w ∈ e₂ ∩ C := Finset.mem_inter.mpr ⟨hw₂, hwC⟩
        rw [hinter₂, Finset.mem_singleton] at hmem
        exact hwc hmem
    · exact h₂_eq.symm

private lemma mem_buckets_of_one {n : ℕ} {edges : Finset (Finset (Fin n))}
    (h3 : ∀ e ∈ edges, e.card = 3)
    (hint : ∀ e ∈ edges, ∀ f ∈ edges, ¬ Disjoint e f)
    {C : Finset (Fin n)} (hC_mem : C ∈ edges)
    {x y : Fin n} (hxC : x ∉ C)
    {e : Finset (Fin n)} (he_mem : e ∈ edges) (hxe : x ∈ e) (hye : y ∉ e) :
    e ∈ C.biUnion (bucket edges C x y) ∪ C.biUnion (bucket edges C y x) := by
  have hinter_pos : 1 ≤ (e ∩ C).card := by
    apply Finset.one_le_card.mpr
    obtain ⟨c, hce, hcC⟩ := Finset.not_disjoint_iff.mp (hint e he_mem C hC_mem)
    exact ⟨c, Finset.mem_inter.mpr ⟨hce, hcC⟩⟩
  have hinter_le_three : (e ∩ C).card ≤ 3 := by
    have hle := Finset.card_le_card (Finset.inter_subset_right (s₁ := e) (s₂ := C))
    have hC3 := h3 C hC_mem
    omega
  have hinter_ne_three : (e ∩ C).card ≠ 3 := by
    intro h3i
    have heC : e ∩ C = C := by
      have hsub : e ∩ C ⊆ C := Finset.inter_subset_right
      have hC3 := h3 C hC_mem
      exact Finset.eq_of_subset_of_card_le hsub (by omega)
    have hCe : C ⊆ e := by
      intro w hw
      rw [← heC] at hw
      exact (Finset.mem_inter.mp hw).1
    have he_eq_C : e = C := by
      have he3 := h3 e he_mem
      have hC3 := h3 C hC_mem
      exact (Finset.eq_of_subset_of_card_le hCe (by omega)).symm
    exact hxC (he_eq_C ▸ hxe)
  have hcases : (e ∩ C).card = 1 ∨ (e ∩ C).card = 2 := by omega
  rcases hcases with h1 | h2
  · obtain ⟨c, hc_eq⟩ := Finset.card_eq_one.mp h1
    have hc_inter : c ∈ e ∩ C := by rw [hc_eq]; exact Finset.mem_singleton.mpr rfl
    have hcC : c ∈ C := (Finset.mem_inter.mp hc_inter).2
    rw [Finset.mem_union]
    left
    refine Finset.mem_biUnion.mpr ⟨c, hcC, ?_⟩
    rw [bucket, Finset.mem_filter]
    exact ⟨he_mem, Or.inl ⟨hxe, hye, hc_eq⟩⟩
  · have hsdiff : (C \ (e ∩ C)).card = 1 := by
      rw [Finset.card_sdiff_of_subset Finset.inter_subset_right, h3 C hC_mem, h2]
    obtain ⟨c, hc_eq⟩ := Finset.card_eq_one.mp hsdiff
    have hc_sdiff : c ∈ C \ (e ∩ C) := by rw [hc_eq]; exact Finset.mem_singleton.mpr rfl
    have hcC : c ∈ C := (Finset.mem_sdiff.mp hc_sdiff).1
    have hsub : insert x (C.erase c) ⊆ e := by
      intro w hw
      rw [Finset.mem_insert, Finset.mem_erase] at hw
      rcases hw with rfl | ⟨hwc, hwC⟩
      · exact hxe
      · by_contra hwe
        have hws : w ∈ C \ (e ∩ C) := by
          rw [Finset.mem_sdiff, Finset.mem_inter]
          exact ⟨hwC, fun ⟨h1, _⟩ => hwe h1⟩
        rw [hc_eq, Finset.mem_singleton] at hws
        exact hwc hws
    have hx_not : x ∉ C.erase c := fun h => hxC (Finset.erase_subset c C h)
    have hcard_ins : (insert x (C.erase c)).card = 3 := by
      rw [Finset.card_insert_of_notMem hx_not, Finset.card_erase_of_mem hcC, h3 C hC_mem]
    have he_eq : e = insert x (C.erase c) := by
      have he3 := h3 e he_mem
      exact (Finset.eq_of_subset_of_card_le hsub (by omega)).symm
    rw [Finset.mem_union]
    right
    refine Finset.mem_biUnion.mpr ⟨c, hcC, ?_⟩
    rw [bucket, Finset.mem_filter]
    exact ⟨he_mem, Or.inr he_eq⟩

private lemma case_codeg_three {n : ℕ} {edges : Finset (Finset (Fin n))}
    (h3 : ∀ e ∈ edges, e.card = 3)
    (hint : ∀ e ∈ edges, ∀ f ∈ edges, ¬ Disjoint e f)
    (hres : IsResilient edges 1)
    {u v : Fin n} (huv : u ≠ v) (hc3 : 3 ≤ codeg edges u v) :
    edges.card ≤ 10 := by
  have hdel_uv : ({u, v} : Finset (Fin n)).card ≤ 2 :=
    le_of_eq (Finset.card_pair huv)
  obtain ⟨C, hC_mem, hC_disj⟩ := exists_disjoint_of_card_le_two hres {u, v} hdel_uv
  have huC : u ∉ C := fun h =>
    Finset.disjoint_left.mp hC_disj h (Finset.mem_insert.mpr (Or.inl rfl))
  have hvC : v ∉ C := fun h =>
    Finset.disjoint_left.mp hC_disj h (Finset.mem_insert.mpr (Or.inr (Finset.mem_singleton.mpr rfl)))
  let S_uv := edges.filter (fun e => u ∈ e ∧ v ∈ e)
  have hS_sub : S_uv ⊆ C.image (fun c => ({u, v, c} : Finset (Fin n))) := by
    intro e he
    rw [Finset.mem_filter] at he
    rcases he with ⟨he_mem, hue, hve⟩
    obtain ⟨c, hce, hcC⟩ := Finset.not_disjoint_iff.mp (hint e he_mem C hC_mem)
    have huc : u ≠ c := fun h => huC (h ▸ hcC)
    have hvc : v ≠ c := fun h => hvC (h ▸ hcC)
    have he_eq := eq_triple_of_mem_mem (h3 e he_mem) huv huc hvc hue hve hce
    exact Finset.mem_image.mpr ⟨c, hcC, he_eq.symm⟩
  have himg_le : (C.image (fun c => ({u, v, c} : Finset (Fin n)))).card ≤ 3 := by
    have h1 := Finset.card_image_le (s := C) (f := fun c => ({u, v, c} : Finset (Fin n)))
    have hC3 := h3 C hC_mem
    omega
  have hS_uv_eq : S_uv = C.image (fun c => ({u, v, c} : Finset (Fin n))) := by
    have hcard_uv : 3 ≤ S_uv.card := hc3
    exact Finset.eq_of_subset_of_card_le hS_sub (by omega)
  have hS_uv_le : S_uv.card ≤ 3 := by
    rw [hS_uv_eq]
    exact himg_le
  have h_triples_mem : ∀ c ∈ C, ({u, v, c} : Finset (Fin n)) ∈ edges := by
    intro c hc
    have hmem : ({u, v, c} : Finset (Fin n)) ∈ C.image (fun c => ({u, v, c} : Finset (Fin n))) :=
      Finset.mem_image.mpr ⟨c, hc, rfl⟩
    rw [← hS_uv_eq] at hmem
    exact (Finset.mem_filter.mp hmem).1
  have hnone_eq_C : ∀ e ∈ edges, u ∉ e → v ∉ e → e = C := by
    intro e he_mem hue hve
    have hCe : C ⊆ e := by
      intro c hc
      by_contra hce
      apply hint e he_mem {u, v, c} (h_triples_mem c hc)
      rw [Finset.disjoint_left]
      intro w hwe hw3
      rw [Finset.mem_insert, Finset.mem_insert, Finset.mem_singleton] at hw3
      rcases hw3 with rfl | rfl | rfl
      · exact hue hwe
      · exact hve hwe
      · exact hce hwe
    have he3 := h3 e he_mem
    have hC3 := h3 C hC_mem
    exact (Finset.eq_of_subset_of_card_le hCe (by omega)).symm
  have hcover_uv : ∀ e ∈ edges, u ∈ e ∨ v ∈ e ∨ e = C := by
    intro e he
    by_cases hu : u ∈ e
    · exact Or.inl hu
    · by_cases hv : v ∈ e
      · exact Or.inr (Or.inl hv)
      · exact Or.inr (Or.inr (hnone_eq_C e he hu hv))
  have hcover_vu : ∀ e ∈ edges, v ∈ e ∨ u ∈ e ∨ e = C := by
    intro e he
    rcases hcover_uv e he with hu | hv | rfl
    · exact Or.inr (Or.inl hu)
    · exact Or.inl hv
    · exact Or.inr (Or.inr rfl)
  have hnone_le : (edges.filter (fun e => u ∉ e ∧ v ∉ e)).card ≤ 1 := by
    apply Finset.card_le_one.mpr
    intro a ha b hb
    rw [Finset.mem_filter] at ha hb
    rw [hnone_eq_C a ha.1 ha.2.1 ha.2.2, hnone_eq_C b hb.1 hb.2.1 hb.2.2]
  have hone_sub :
      (edges.filter (fun e => u ∈ e ∧ v ∉ e) ∪ edges.filter (fun e => v ∈ e ∧ u ∉ e)) ⊆
        C.biUnion (bucket edges C u v) ∪ C.biUnion (bucket edges C v u) := by
    intro e he
    rw [Finset.mem_union, Finset.mem_filter, Finset.mem_filter] at he
    rcases he with ⟨he_mem, hue, hve⟩ | ⟨he_mem, hve, hue⟩
    · exact mem_buckets_of_one h3 hint hC_mem huC he_mem hue hve
    · rw [Finset.union_comm]
      exact mem_buckets_of_one h3 hint hC_mem hvC he_mem hve hue
  have hbuv : (C.biUnion (bucket edges C u v)).card ≤ C.card * 1 := by
    apply card_biUnion_le_const
    intro c hc
    exact card_bucket_le_one h3 hint hres hC_mem huv huC hvC hc hcover_uv
  have hbvu : (C.biUnion (bucket edges C v u)).card ≤ C.card * 1 := by
    apply card_biUnion_le_const
    intro c hc
    exact card_bucket_le_one h3 hint hres hC_mem huv.symm hvC huC hc hcover_vu
  have hone_le :
      (edges.filter (fun e => u ∈ e ∧ v ∉ e) ∪ edges.filter (fun e => v ∈ e ∧ u ∉ e)).card ≤ 6 := by
    have h1 := Finset.card_le_card hone_sub
    have h2 := Finset.card_union_le
      (C.biUnion (bucket edges C u v)) (C.biUnion (bucket edges C v u))
    have hC3 := h3 C hC_mem
    omega
  have hpart := edges_card_partition_le edges u v
  change edges.card ≤
    S_uv.card + (edges.filter (fun e => u ∉ e ∧ v ∉ e)).card +
      (edges.filter (fun e => u ∈ e ∧ v ∉ e) ∪ edges.filter (fun e => v ∈ e ∧ u ∉ e)).card at hpart
  omega

private lemma case_codeg_le_one {n : ℕ} {edges : Finset (Finset (Fin n))}
    (h3 : ∀ e ∈ edges, e.card = 3)
    (hint : ∀ e ∈ edges, ∀ f ∈ edges, ¬ Disjoint e f)
    (hres : IsResilient edges 1)
    (hle1 : ∀ a b : Fin n, a ≠ b → codeg edges a b ≤ 1) :
    edges.card ≤ 10 := by
  have h0 : (∅ : Finset (Fin n)).card ≤ 2 := by
    rw [Finset.card_empty]
    omega
  obtain ⟨A, hA_mem, _⟩ := exists_disjoint_of_card_le_two hres ∅ h0
  have hper_a : ∀ a ∈ A, (edges.filter (fun e => e ≠ A ∧ a ∈ e)).card ≤ 2 := by
    intro a haA
    have h1 : ({a} : Finset (Fin n)).card ≤ 2 := by
      rw [Finset.card_singleton]
      omega
    obtain ⟨B, hB_mem, hB_disj⟩ := exists_disjoint_of_card_le_two hres {a} h1
    have haB : a ∉ B := fun h =>
      Finset.disjoint_left.mp hB_disj h (Finset.mem_singleton.mpr rfl)
    obtain ⟨b, hbB, hbA⟩ := Finset.not_disjoint_iff.mp (hint B hB_mem A hA_mem)
    have hab : a ≠ b := fun h => haB (h ▸ hbB)
    have hsub :
        edges.filter (fun e => e ≠ A ∧ a ∈ e) ⊆
          (B.erase b).biUnion (fun y => edges.filter (fun e => a ∈ e ∧ y ∈ e)) := by
      intro e he
      rw [Finset.mem_filter] at he
      rcases he with ⟨he_mem, hene, hae⟩
      have hbe : b ∉ e := by
        intro hbe_mem
        have hsub2 : ({A, e} : Finset (Finset (Fin n))) ⊆ edges.filter (fun f => a ∈ f ∧ b ∈ f) := by
          intro f hf
          rw [Finset.mem_insert, Finset.mem_singleton] at hf
          rw [Finset.mem_filter]
          rcases hf with rfl | rfl
          · exact ⟨hA_mem, haA, hbA⟩
          · exact ⟨he_mem, hae, hbe_mem⟩
        have hcard2 := Finset.card_le_card hsub2
        rw [Finset.card_pair hene.symm] at hcard2
        have hc := hle1 a b hab
        change codeg edges a b ≤ 1 at hc
        unfold codeg at hc
        omega
      obtain ⟨y, hye, hyB⟩ := Finset.not_disjoint_iff.mp (hint e he_mem B hB_mem)
      have hyb : y ≠ b := fun h => hbe (h ▸ hye)
      refine Finset.mem_biUnion.mpr ⟨y, Finset.mem_erase.mpr ⟨hyb, hyB⟩, ?_⟩
      rw [Finset.mem_filter]
      exact ⟨he_mem, hae, hye⟩
    have hbi := card_biUnion_le_const (B.erase b)
      (fun y => edges.filter (fun e => a ∈ e ∧ y ∈ e)) 1 (by
        intro y hy
        have hyB := (Finset.mem_erase.mp hy).2
        have hay : a ≠ y := fun h => haB (h ▸ hyB)
        exact hle1 a y hay)
    have hcard_erase : (B.erase b).card = 2 := by
      rw [Finset.card_erase_of_mem hbB, h3 B hB_mem]
    have hcard_le := Finset.card_le_card hsub
    rw [hcard_erase] at hbi
    omega
  have herase_sub :
      edges.erase A ⊆ A.biUnion (fun a => edges.filter (fun e => e ≠ A ∧ a ∈ e)) := by
    intro e he
    rw [Finset.mem_erase] at he
    rcases he with ⟨hene, he_mem⟩
    obtain ⟨a, hae, haA⟩ := Finset.not_disjoint_iff.mp (hint e he_mem A hA_mem)
    refine Finset.mem_biUnion.mpr ⟨a, haA, ?_⟩
    rw [Finset.mem_filter]
    exact ⟨he_mem, hene, hae⟩
  have hbiA := card_biUnion_le_const A
    (fun a => edges.filter (fun e => e ≠ A ∧ a ∈ e)) 2 hper_a
  have hleA := Finset.card_le_card herase_sub
  have hcard_er : (edges.erase A).card = edges.card - 1 := Finset.card_erase_of_mem hA_mem
  have hA3 := h3 A hA_mem
  omega

private lemma card_filter_one_c_le_one {n : ℕ} {edges : Finset (Finset (Fin n))}
    (hle2 : ∀ a b : Fin n, a ≠ b → codeg edges a b ≤ 2)
    {E : Finset (Fin n)} (hE : E ∈ edges)
    {x y c : Fin n} (hxE : x ∈ E) (hyE : y ∈ E) (hcE : c ∈ E) (hxc : x ≠ c) :
    ((edges.filter (fun e => x ∈ e ∧ y ∉ e)).filter (fun e => c ∈ e)).card ≤ 1 := by
  have hsub :
      (edges.filter (fun e => x ∈ e ∧ y ∉ e)).filter (fun e => c ∈ e) ⊆
        (edges.filter (fun e => x ∈ e ∧ c ∈ e)).erase E := by
    intro e he
    rw [Finset.mem_filter, Finset.mem_filter] at he
    rcases he with ⟨⟨he_mem, hxe, hye⟩, hce⟩
    have hene : e ≠ E := fun h => hye (h ▸ hyE)
    rw [Finset.mem_erase, Finset.mem_filter]
    exact ⟨hene, he_mem, hxe, hce⟩
  have hE_in : E ∈ edges.filter (fun e => x ∈ e ∧ c ∈ e) := by
    rw [Finset.mem_filter]
    exact ⟨hE, hxE, hcE⟩
  have hle := Finset.card_le_card hsub
  have her := Finset.card_erase_of_mem hE_in
  have hc2 := hle2 x c hxc
  unfold codeg at hc2
  omega

private lemma case_codeg_two_none_two {n : ℕ} {edges : Finset (Finset (Fin n))}
    (h3 : ∀ e ∈ edges, e.card = 3)
    (hint : ∀ e ∈ edges, ∀ f ∈ edges, ¬ Disjoint e f)
    (hle2 : ∀ a b : Fin n, a ≠ b → codeg edges a b ≤ 2)
    {u v c₁ c₂ c₃ c₄ : Fin n}
    {E₁ E₂ : Finset (Fin n)}
    (hE₁ : E₁ ∈ edges) (hu₁ : u ∈ E₁) (hv₁ : v ∈ E₁) (hc₁₁ : c₁ ∈ E₁) (huc₁ : u ≠ c₁) (hvc₁ : v ≠ c₁)
    (hE₂ : E₂ ∈ edges) (hu₂ : u ∈ E₂) (hv₂ : v ∈ E₂) (hc₂₂ : c₂ ∈ E₂) (huc₂ : u ≠ c₂) (hvc₂ : v ≠ c₂)
    {x y : Fin n} (hxy : (x = u ∧ y = v) ∨ (x = v ∧ y = u))
    (hc₃x : c₃ ≠ x) (hc₄x : c₄ ≠ x) (hc₃₄ : c₃ ≠ c₄)
    (hC₁_c : ∀ e ∈ edges, x ∈ e → y ∉ e → c₁ ∉ e → c₂ ∉ e → c₃ ∈ e)
    (hC₂_c : ∀ e ∈ edges, x ∈ e → y ∉ e → c₁ ∉ e → c₂ ∉ e → c₄ ∈ e) :
    (edges.filter (fun e => x ∈ e ∧ y ∉ e)).card ≤ 3 := by
  have hx₁ : x ∈ E₁ := by rcases hxy with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> assumption
  have hy₁ : y ∈ E₁ := by rcases hxy with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> assumption
  have hx₂ : x ∈ E₂ := by rcases hxy with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> assumption
  have hy₂ : y ∈ E₂ := by rcases hxy with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> assumption
  have hxc₁ : x ≠ c₁ := by rcases hxy with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> assumption
  have hxc₂ : x ≠ c₂ := by rcases hxy with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> assumption
  let S_x := edges.filter (fun e => x ∈ e ∧ y ∉ e)
  have hb₁ : (S_x.filter (fun e => c₁ ∈ e)).card ≤ 1 :=
    card_filter_one_c_le_one hle2 hE₁ hx₁ hy₁ hc₁₁ hxc₁
  have hb₂ : (S_x.filter (fun e => c₂ ∈ e)).card ≤ 1 :=
    card_filter_one_c_le_one hle2 hE₂ hx₂ hy₂ hc₂₂ hxc₂
  have hsub :
      S_x ⊆ S_x.filter (fun e => c₁ ∈ e) ∪ S_x.filter (fun e => c₂ ∈ e) ∪ {({x, c₃, c₄} : Finset (Fin n))} := by
    intro e he
    rw [Finset.mem_union, Finset.mem_union, Finset.mem_filter, Finset.mem_filter, Finset.mem_singleton]
    have he' := he
    rw [Finset.mem_filter] at he'
    rcases he' with ⟨he_mem, hxe, hye⟩
    by_cases hc₁e : c₁ ∈ e
    · left; left; exact ⟨he, hc₁e⟩
    · by_cases hc₂e : c₂ ∈ e
      · left; right; exact ⟨he, hc₂e⟩
      · right
        have hc₃e := hC₁_c e he_mem hxe hye hc₁e hc₂e
        have hc₄e := hC₂_c e he_mem hxe hye hc₁e hc₂e
        exact eq_triple_of_mem_mem (h3 e he_mem) hc₃x.symm hc₄x.symm hc₃₄ hxe hc₃e hc₄e
  have h1 := Finset.card_le_card hsub
  have h2 := Finset.card_union_le
    (S_x.filter (fun e => c₁ ∈ e) ∪ S_x.filter (fun e => c₂ ∈ e))
    {({x, c₃, c₄} : Finset (Fin n))}
  have h3u := Finset.card_union_le
    (S_x.filter (fun e => c₁ ∈ e)) (S_x.filter (fun e => c₂ ∈ e))
  have hsing : ({({x, c₃, c₄} : Finset (Fin n))} : Finset (Finset (Fin n))).card = 1 :=
    Finset.card_singleton _
  change S_x.card ≤ 3
  omega

private lemma case_codeg_two {n : ℕ} {edges : Finset (Finset (Fin n))}
    (h3 : ∀ e ∈ edges, e.card = 3)
    (hint : ∀ e ∈ edges, ∀ f ∈ edges, ¬ Disjoint e f)
    (hres : IsResilient edges 1)
    (hle2 : ∀ a b : Fin n, a ≠ b → codeg edges a b ≤ 2)
    {u v : Fin n} (huv : u ≠ v) (hc2 : codeg edges u v = 2) :
    edges.card ≤ 10 := by
  let S_uv := edges.filter (fun e => u ∈ e ∧ v ∈ e)
  have hSuv_card : S_uv.card = 2 := hc2
  obtain ⟨E₁, E₂, hE₁₂, hS_uv_eq⟩ := Finset.card_eq_two.mp hSuv_card
  have hE₁_in : E₁ ∈ S_uv := by rw [hS_uv_eq]; exact Finset.mem_insert.mpr (Or.inl rfl)
  have hE₂_in : E₂ ∈ S_uv := by
    rw [hS_uv_eq]; exact Finset.mem_insert.mpr (Or.inr (Finset.mem_singleton.mpr rfl))
  rw [Finset.mem_filter] at hE₁_in hE₂_in
  rcases hE₁_in with ⟨hE₁_mem, hu₁, hv₁⟩
  rcases hE₂_in with ⟨hE₂_mem, hu₂, hv₂⟩
  obtain ⟨c₁, hc₁u, hc₁v, hE₁_eq⟩ :=
    exists_third_of_card_three (h3 E₁ hE₁_mem) huv hu₁ hv₁
  obtain ⟨c₂, hc₂u, hc₂v, hE₂_eq⟩ :=
    exists_third_of_card_three (h3 E₂ hE₂_mem) huv hu₂ hv₂
  have hc₁₂ : c₁ ≠ c₂ := by
    intro h
    rw [h] at hE₁_eq
    exact hE₁₂ (hE₁_eq.trans hE₂_eq.symm)
  have hc₁_in₁ : c₁ ∈ E₁ := by
    rw [hE₁_eq]
    simp only [Finset.mem_insert, Finset.mem_singleton, true_or, or_true]
  have hc₂_in₂ : c₂ ∈ E₂ := by
    rw [hE₂_eq]
    simp only [Finset.mem_insert, Finset.mem_singleton, true_or, or_true]
  let S_none := edges.filter (fun e => u ∉ e ∧ v ∉ e)
  have hnone_c : ∀ e ∈ S_none, c₁ ∈ e ∧ c₂ ∈ e := by
    intro e he
    rw [Finset.mem_filter] at he
    rcases he with ⟨he_mem, hue, hve⟩
    have hc₁e : c₁ ∈ e := by
      obtain ⟨a, hae, ha₁⟩ := Finset.not_disjoint_iff.mp (hint e he_mem E₁ hE₁_mem)
      rw [hE₁_eq] at ha₁
      simp only [Finset.mem_insert, Finset.mem_singleton] at ha₁
      rcases ha₁ with rfl | rfl | rfl
      · exact absurd hae hue
      · exact absurd hae hve
      · exact hae
    have hc₂e : c₂ ∈ e := by
      obtain ⟨a, hae, ha₂⟩ := Finset.not_disjoint_iff.mp (hint e he_mem E₂ hE₂_mem)
      rw [hE₂_eq] at ha₂
      simp only [Finset.mem_insert, Finset.mem_singleton] at ha₂
      rcases ha₂ with rfl | rfl | rfl
      · exact absurd hae hue
      · exact absurd hae hve
      · exact hae
    exact ⟨hc₁e, hc₂e⟩
  have hnone_sub : S_none ⊆ edges.filter (fun e => c₁ ∈ e ∧ c₂ ∈ e) := by
    intro e he
    have hc := hnone_c e he
    rw [Finset.mem_filter] at he ⊢
    exact ⟨he.1, hc.1, hc.2⟩
  have hnone_le2 : S_none.card ≤ 2 := by
    have h1 := Finset.card_le_card hnone_sub
    have h2 := hle2 c₁ c₂ hc₁₂
    unfold codeg at h2
    omega
  have hnone_ge1 : 1 ≤ S_none.card := by
    have hdel_uv : ({u, v} : Finset (Fin n)).card ≤ 2 := le_of_eq (Finset.card_pair huv)
    obtain ⟨C₀, hC₀_mem, hC₀_disj⟩ := exists_disjoint_of_card_le_two hres {u, v} hdel_uv
    have huC₀ : u ∉ C₀ := fun h =>
      Finset.disjoint_left.mp hC₀_disj h (Finset.mem_insert.mpr (Or.inl rfl))
    have hvC₀ : v ∉ C₀ := fun h =>
      Finset.disjoint_left.mp hC₀_disj h (Finset.mem_insert.mpr (Or.inr (Finset.mem_singleton.mpr rfl)))
    apply Finset.one_le_card.mpr
    refine ⟨C₀, Finset.mem_filter.mpr ⟨hC₀_mem, huC₀, hvC₀⟩⟩
  by_cases hsn2 : S_none.card = 2
  · obtain ⟨C₁, C₂, hC₁₂, hS_none_eq⟩ := Finset.card_eq_two.mp hsn2
    have hC₁_in : C₁ ∈ S_none := by rw [hS_none_eq]; exact Finset.mem_insert.mpr (Or.inl rfl)
    have hC₂_in : C₂ ∈ S_none := by
      rw [hS_none_eq]; exact Finset.mem_insert.mpr (Or.inr (Finset.mem_singleton.mpr rfl))
    have hc_C₁ := hnone_c C₁ hC₁_in
    have hc_C₂ := hnone_c C₂ hC₂_in
    rw [Finset.mem_filter] at hC₁_in hC₂_in
    rcases hC₁_in with ⟨hC₁_mem, huC₁, hvC₁⟩
    rcases hC₂_in with ⟨hC₂_mem, huC₂, hvC₂⟩
    obtain ⟨c₃, hc₃₁, hc₃₂, hC₁_eq⟩ :=
      exists_third_of_card_three (h3 C₁ hC₁_mem) hc₁₂ hc_C₁.1 hc_C₁.2
    obtain ⟨c₄, hc₄₁, hc₄₂, hC₂_eq⟩ :=
      exists_third_of_card_three (h3 C₂ hC₂_mem) hc₁₂ hc_C₂.1 hc_C₂.2
    have hc₃₄ : c₃ ≠ c₄ := by
      intro h
      rw [h] at hC₁_eq
      exact hC₁₂ (hC₁_eq.trans hC₂_eq.symm)
    have hc₃_in : c₃ ∈ C₁ := by
      rw [hC₁_eq]
      simp only [Finset.mem_insert, Finset.mem_singleton, true_or, or_true]
    have hc₄_in : c₄ ∈ C₂ := by
      rw [hC₂_eq]
      simp only [Finset.mem_insert, Finset.mem_singleton, true_or, or_true]
    have hc₃u : c₃ ≠ u := fun h => huC₁ (h ▸ hc₃_in)
    have hc₃v : c₃ ≠ v := fun h => hvC₁ (h ▸ hc₃_in)
    have hc₄u : c₄ ≠ u := fun h => huC₂ (h ▸ hc₄_in)
    have hc₄v : c₄ ≠ v := fun h => hvC₂ (h ▸ hc₄_in)
    have hhit_C₁ : ∀ {e : Finset (Fin n)}, e ∈ edges → c₁ ∉ e → c₂ ∉ e → c₃ ∈ e := by
      intro e he hc₁e hc₂e
      obtain ⟨a, hae, haC₁⟩ := Finset.not_disjoint_iff.mp (hint e he C₁ hC₁_mem)
      rw [hC₁_eq] at haC₁
      simp only [Finset.mem_insert, Finset.mem_singleton] at haC₁
      rcases haC₁ with rfl | rfl | rfl
      · exact absurd hae hc₁e
      · exact absurd hae hc₂e
      · exact hae
    have hhit_C₂ : ∀ {e : Finset (Fin n)}, e ∈ edges → c₁ ∉ e → c₂ ∉ e → c₄ ∈ e := by
      intro e he hc₁e hc₂e
      obtain ⟨a, hae, haC₂⟩ := Finset.not_disjoint_iff.mp (hint e he C₂ hC₂_mem)
      rw [hC₂_eq] at haC₂
      simp only [Finset.mem_insert, Finset.mem_singleton] at haC₂
      rcases haC₂ with rfl | rfl | rfl
      · exact absurd hae hc₁e
      · exact absurd hae hc₂e
      · exact hae
    have hSu : (edges.filter (fun e => u ∈ e ∧ v ∉ e)).card ≤ 3 :=
      case_codeg_two_none_two h3 hint hle2 hE₁_mem hu₁ hv₁ hc₁_in₁ hc₁u.symm hc₁v.symm
        hE₂_mem hu₂ hv₂ hc₂_in₂ hc₂u.symm hc₂v.symm (Or.inl ⟨rfl, rfl⟩)
        hc₃u hc₄u hc₃₄ (fun e he _ _ h1 h2 => hhit_C₁ he h1 h2)
        (fun e he _ _ h1 h2 => hhit_C₂ he h1 h2)
    have hSv : (edges.filter (fun e => v ∈ e ∧ u ∉ e)).card ≤ 3 :=
      case_codeg_two_none_two h3 hint hle2 hE₁_mem hu₁ hv₁ hc₁_in₁ hc₁u.symm hc₁v.symm
        hE₂_mem hu₂ hv₂ hc₂_in₂ hc₂u.symm hc₂v.symm (Or.inr ⟨rfl, rfl⟩)
        hc₃v hc₄v hc₃₄ (fun e he _ _ h1 h2 => hhit_C₁ he h1 h2)
        (fun e he _ _ h1 h2 => hhit_C₂ he h1 h2)
    have hpart := edges_card_partition_le edges u v
    have hun := Finset.card_union_le
      (edges.filter (fun e => u ∈ e ∧ v ∉ e)) (edges.filter (fun e => v ∈ e ∧ u ∉ e))
    change edges.card ≤ S_uv.card + S_none.card +
      (edges.filter (fun e => u ∈ e ∧ v ∉ e) ∪ edges.filter (fun e => v ∈ e ∧ u ∉ e)).card at hpart
    omega
  · have hsn1 : S_none.card = 1 := by omega
    obtain ⟨C, hS_none_eq⟩ := Finset.card_eq_one.mp hsn1
    have hC_in : C ∈ S_none := by rw [hS_none_eq]; exact Finset.mem_singleton.mpr rfl
    have hc_C := hnone_c C hC_in
    rw [Finset.mem_filter] at hC_in
    rcases hC_in with ⟨hC_mem, huC, hvC⟩
    obtain ⟨c₃, hc₃₁, hc₃₂, hC_eq⟩ :=
      exists_third_of_card_three (h3 C hC_mem) hc₁₂ hc_C.1 hc_C.2
    have hc₃_in : c₃ ∈ C := by
      rw [hC_eq]
      simp only [Finset.mem_insert, Finset.mem_singleton, true_or, or_true]
    have hc₃u : c₃ ≠ u := fun h => huC (h ▸ hc₃_in)
    have hc₃v : c₃ ≠ v := fun h => hvC (h ▸ hc₃_in)
    let A₁ : Fin n → Fin n → Finset (Finset (Fin n)) := fun x y =>
      (edges.filter (fun e => x ∈ e ∧ y ∉ e)).filter (fun e => c₁ ∈ e)
    let A₂ : Fin n → Fin n → Finset (Finset (Fin n)) := fun x y =>
      (edges.filter (fun e => x ∈ e ∧ y ∉ e)).filter (fun e => c₂ ∈ e)
    let A₃ : Fin n → Fin n → Finset (Finset (Fin n)) := fun x y =>
      (edges.filter (fun e => x ∈ e ∧ y ∉ e)).filter (fun e => c₃ ∈ e ∧ c₁ ∉ e ∧ c₂ ∉ e)
    have hSx_sub : ∀ {x y : Fin n},
        edges.filter (fun e => x ∈ e ∧ y ∉ e) ⊆ A₁ x y ∪ A₂ x y ∪ A₃ x y := by
      intro x y e he
      rw [Finset.mem_union, Finset.mem_union, Finset.mem_filter, Finset.mem_filter, Finset.mem_filter]
      have he_mem := (Finset.mem_filter.mp he).1
      by_cases hc₁e : c₁ ∈ e
      · left; left; exact ⟨he, hc₁e⟩
      · by_cases hc₂e : c₂ ∈ e
        · left; right; exact ⟨he, hc₂e⟩
        · right
          have hc₃e : c₃ ∈ e := by
            obtain ⟨a, hae, haC⟩ := Finset.not_disjoint_iff.mp (hint e he_mem C hC_mem)
            rw [hC_eq] at haC
            simp only [Finset.mem_insert, Finset.mem_singleton] at haC
            rcases haC with rfl | rfl | rfl
            · exact absurd hae hc₁e
            · exact absurd hae hc₂e
            · exact hae
          exact ⟨he, hc₃e, hc₁e, hc₂e⟩
    have hA₁u : (A₁ u v).card ≤ 1 :=
      card_filter_one_c_le_one hle2 hE₁_mem hu₁ hv₁ hc₁_in₁ hc₁u.symm
    have hA₂u : (A₂ u v).card ≤ 1 :=
      card_filter_one_c_le_one hle2 hE₂_mem hu₂ hv₂ hc₂_in₂ hc₂u.symm
    have hA₁v : (A₁ v u).card ≤ 1 :=
      card_filter_one_c_le_one hle2 hE₁_mem hv₁ hu₁ hc₁_in₁ hc₁v.symm
    have hA₂v : (A₂ v u).card ≤ 1 :=
      card_filter_one_c_le_one hle2 hE₂_mem hv₂ hu₂ hc₂_in₂ hc₂v.symm
    have hA₃_le : ∀ {x y : Fin n}, x ≠ c₃ → (A₃ x y).card ≤ 2 := by
      intro x y hxc₃
      have hsub : A₃ x y ⊆ edges.filter (fun e => x ∈ e ∧ c₃ ∈ e) := by
        intro e he
        rw [Finset.mem_filter, Finset.mem_filter] at he
        rw [Finset.mem_filter]
        exact ⟨he.1.1, he.1.2.1, he.2.1⟩
      have h1 := Finset.card_le_card hsub
      have h2 := hle2 x c₃ hxc₃
      unfold codeg at h2
      omega
    have hA₃u : (A₃ u v).card ≤ 2 := hA₃_le hc₃u.symm
    have hA₃v : (A₃ v u).card ≤ 2 := hA₃_le hc₃v.symm
    have hSu_le :
        (edges.filter (fun e => u ∈ e ∧ v ∉ e)).card ≤
          (A₁ u v).card + (A₂ u v).card + (A₃ u v).card := by
      have h1 := Finset.card_le_card (hSx_sub (x := u) (y := v))
      have h2 := Finset.card_union_le (A₁ u v ∪ A₂ u v) (A₃ u v)
      have h3u := Finset.card_union_le (A₁ u v) (A₂ u v)
      omega
    have hSv_le :
        (edges.filter (fun e => v ∈ e ∧ u ∉ e)).card ≤
          (A₁ v u).card + (A₂ v u).card + (A₃ v u).card := by
      have h1 := Finset.card_le_card (hSx_sub (x := v) (y := u))
      have h2 := Finset.card_union_le (A₁ v u ∪ A₂ v u) (A₃ v u)
      have h3v := Finset.card_union_le (A₁ v u) (A₂ v u)
      omega
    by_contra hnot
    have hpart := edges_card_partition_le edges u v
    have hun := Finset.card_union_le
      (edges.filter (fun e => u ∈ e ∧ v ∉ e)) (edges.filter (fun e => v ∈ e ∧ u ∉ e))
    change edges.card ≤ S_uv.card + S_none.card +
      (edges.filter (fun e => u ∈ e ∧ v ∉ e) ∪ edges.filter (fun e => v ∈ e ∧ u ∉ e)).card at hpart
    have hcA₁u : (A₁ u v).card = 1 := by omega
    have hcA₃u : (A₃ u v).card = 2 := by omega
    have hcA₃v : (A₃ v u).card = 2 := by omega
    obtain ⟨eA, heA_eq⟩ := Finset.card_eq_one.mp hcA₁u
    have heA_in : eA ∈ A₁ u v := by rw [heA_eq]; exact Finset.mem_singleton.mpr rfl
    rw [Finset.mem_filter, Finset.mem_filter] at heA_in
    rcases heA_in with ⟨⟨heA_mem, hueA, hveA⟩, hc₁eA⟩
    have hc₃_not_eA : c₃ ∉ eA := by
      intro hc₃eA
      have hsub_er : A₃ u v ⊆ (edges.filter (fun e => u ∈ e ∧ c₃ ∈ e)).erase eA := by
        intro e he
        have he_in := he
        rw [Finset.mem_filter, Finset.mem_filter] at he_in
        have hene : e ≠ eA := by
          intro heq
          rw [heq] at he_in
          exact he_in.2.2.1 hc₁eA
        rw [Finset.mem_erase, Finset.mem_filter]
        exact ⟨hene, he_in.1.1, he_in.1.2.1, he_in.2.1⟩
      have heA_in_f : eA ∈ edges.filter (fun e => u ∈ e ∧ c₃ ∈ e) := by
        rw [Finset.mem_filter]
        exact ⟨heA_mem, hueA, hc₃eA⟩
      have h1 := Finset.card_le_card hsub_er
      have her := Finset.card_erase_of_mem heA_in_f
      have h2 := hle2 u c₃ hc₃u.symm
      unfold codeg at h2
      omega
    obtain ⟨f₁, f₂, hf₁₂, hA₃v_eq⟩ := Finset.card_eq_two.mp hcA₃v
    have hf₁_in : f₁ ∈ A₃ v u := by rw [hA₃v_eq]; exact Finset.mem_insert.mpr (Or.inl rfl)
    have hf₂_in : f₂ ∈ A₃ v u := by
      rw [hA₃v_eq]; exact Finset.mem_insert.mpr (Or.inr (Finset.mem_singleton.mpr rfl))
    rw [Finset.mem_filter, Finset.mem_filter] at hf₁_in hf₂_in
    rcases hf₁_in with ⟨⟨hf₁_mem, hvf₁, huf₁⟩, hc₃f₁, hc₁f₁, _⟩
    rcases hf₂_in with ⟨⟨hf₂_mem, hvf₂, huf₂⟩, hc₃f₂, hc₁f₂, _⟩
    obtain ⟨z, hzu, hzc₁, heA_triple⟩ :=
      exists_third_of_card_three (h3 eA heA_mem) hc₁u.symm hueA hc₁eA
    have hz_in_eA : z ∈ eA := by
      rw [heA_triple]
      simp only [Finset.mem_insert, Finset.mem_singleton, true_or, or_true]
    have hzv : z ≠ v := fun h => hveA (h ▸ hz_in_eA)
    have hzc₃ : z ≠ c₃ := fun h => hc₃_not_eA (h ▸ hz_in_eA)
    have hzf₁ : z ∈ f₁ := by
      obtain ⟨a, hae, haf⟩ := Finset.not_disjoint_iff.mp (hint eA heA_mem f₁ hf₁_mem)
      rw [heA_triple] at hae
      simp only [Finset.mem_insert, Finset.mem_singleton] at hae
      rcases hae with rfl | rfl | rfl
      · exact absurd haf huf₁
      · exact absurd haf hc₁f₁
      · exact haf
    have hzf₂ : z ∈ f₂ := by
      obtain ⟨a, hae, haf⟩ := Finset.not_disjoint_iff.mp (hint eA heA_mem f₂ hf₂_mem)
      rw [heA_triple] at hae
      simp only [Finset.mem_insert, Finset.mem_singleton] at hae
      rcases hae with rfl | rfl | rfl
      · exact absurd haf huf₂
      · exact absurd haf hc₁f₂
      · exact haf
    have hf₁_eq := eq_triple_of_mem_mem (h3 f₁ hf₁_mem) hc₃v.symm hzv.symm hzc₃.symm hvf₁ hc₃f₁ hzf₁
    have hf₂_eq := eq_triple_of_mem_mem (h3 f₂ hf₂_mem) hc₃v.symm hzv.symm hzc₃.symm hvf₂ hc₃f₂ hzf₂
    exact hf₁₂ (hf₁_eq.trans hf₂_eq.symm)

theorem OMA.solution : OMA.R_arxiv_2503_08406_R1.H1 := by
  intro n edges _ h3 hint _ hres
  have h10 : (5 : ℕ).choose 3 = 10 := by decide
  rw [h10]
  by_cases hgt : ∃ u v : Fin n, u ≠ v ∧ 3 ≤ codeg edges u v
  · obtain ⟨u, v, huv, h3uv⟩ := hgt
    exact case_codeg_three h3 hint hres huv h3uv
  · have hle2 : ∀ a b : Fin n, a ≠ b → codeg edges a b ≤ 2 := by
      intro a b hab
      by_contra h
      exact hgt ⟨a, b, hab, by omega⟩
    by_cases h2 : ∃ u v : Fin n, u ≠ v ∧ codeg edges u v = 2
    · obtain ⟨u, v, huv, h2uv⟩ := h2
      exact case_codeg_two h3 hint hres hle2 huv h2uv
    · have hle1 : ∀ a b : Fin n, a ≠ b → codeg edges a b ≤ 1 := by
        intro a b hab
        have h2ab := hle2 a b hab
        by_contra h
        exact h2 ⟨a, b, hab, by omega⟩
      exact case_codeg_le_one h3 hint hres hle1
