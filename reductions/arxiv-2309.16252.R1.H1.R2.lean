import OMAReductions.R_arxiv_2309_16252_R1
import Mathlib.Data.Finset.Union
import Mathlib.Data.Fintype.EquivFin
import Mathlib.GroupTheory.Frattini
import Mathlib.GroupTheory.Subgroup.Simple

/-!
# Finite dictionaries from groups with semisimple Frattini quotient

Give each map from the auxiliary group to the target its own block of free generators.
The dictionary consists of the original words included into each block. The images of the
blocks generate the target, so their joint evaluation is surjective.

The second hypothesis follows on paper by applying Nikolov and Segal, Theorem 1.1
(https://arxiv.org/pdf/1102.3037#page=3), to a subgroup minimal among supplements
to the intersection of the kernels of all almost-simple quotients. The first hypothesis
asks for the remaining uniform dictionary on the restricted family.
-/

namespace OMA.R_arxiv_2309_16252_R1_H1_R2

/-- A uniform dictionary on the groups whose simple quotients separate elements outside the
Frattini subgroup. -/
def H1 : Prop :=
  ∀ d : ℕ, 2 ≤ d → ∃ (n : ℕ) (W : Finset (commutator (FreeGroup (Fin n)))),
    ∀ (J : Type) [Group J] [Finite J], commutator J = ⊤ →
      (∃ s : Finset J, s.card ≤ d ∧ Subgroup.closure (s : Set J) = ⊤) →
      (∀ x : J, x ∉ frattini J → ∃ (N : Subgroup J) (normal : N.Normal),
        letI := normal
        x ∉ N ∧ IsSimpleGroup (J ⧸ N)) →
      ∃ f : FreeGroup (Fin n) →* J, Function.Surjective f ∧
        ∀ i, ∃ w ∈ W, f (FreeGroup.of i) = f w.val

/-- Boundedly many images of one auxiliary group from the restricted family generate each
finite perfect target. -/
def H2 : Prop :=
  ∀ d : ℕ, 2 ≤ d → ∃ k : ℕ,
    ∀ (G : Type) [Group G] [Finite G], commutator G = ⊤ →
      (∃ s : Finset G, s.card ≤ d ∧ Subgroup.closure (s : Set G) = ⊤) →
      ∃ (J : Type) (groupJ : Group J) (_ : Finite J),
        letI := groupJ
        commutator J = ⊤ ∧
        (∃ s : Finset J, s.card ≤ d ∧ Subgroup.closure (s : Set J) = ⊤) ∧
        (∀ x : J, x ∉ frattini J → ∃ (N : Subgroup J) (normal : N.Normal),
          letI := normal
          x ∉ N ∧ IsSimpleGroup (J ⧸ N)) ∧
        ∃ φ : Fin k → (J →* G), (⨆ j, (φ j).range) = ⊤

theorem main : H1 → H2 → OMA.R_arxiv_2309_16252_R1.H1 := by
  classical
  intro hDictionary hGenerate d hd
  obtain ⟨n, W, hW⟩ := hDictionary d hd
  obtain ⟨k, hk⟩ := hGenerate d hd
  let m := Fintype.card (Fin k × Fin n)
  let reindex : Fin k × Fin n ≃ Fin m := Fintype.equivFin _
  let block (j : Fin k) : FreeGroup (Fin n) →* FreeGroup (Fin m) :=
    FreeGroup.map fun i => reindex (j, i)
  let word (j : Fin k) (w : commutator (FreeGroup (Fin n))) :
      commutator (FreeGroup (Fin m)) := ⟨block j w.val, by
    have hmap : (commutator (FreeGroup (Fin n))).map (block j) ≤
        commutator (FreeGroup (Fin m)) := by
      rw [map_commutator_eq, commutator_def]
      exact Subgroup.commutator_mono le_top le_top
    exact hmap (Subgroup.mem_map_of_mem (block j) w.property)⟩
  let W' := (Finset.univ : Finset (Fin k)).biUnion fun j => W.image (word j)
  refine ⟨m, W', ?_⟩
  intro G _ _ hPerfect hGen
  obtain ⟨J, groupJ, finiteJ, hJPerfect, hJGen, hJFrattini, φ, hφ⟩ := hk G hPerfect hGen
  let _ := groupJ
  let _ := finiteJ
  obtain ⟨q, hq, hqW⟩ := hW J hJPerfect hJGen hJFrattini
  let f : FreeGroup (Fin m) →* G :=
    FreeGroup.lift fun a => φ (reindex.symm a).1 (q (FreeGroup.of (reindex.symm a).2))
  have hf (j : Fin k) : f.comp (block j) = (φ j).comp q := by
    apply FreeGroup.ext_hom
    intro i
    simp only [MonoidHom.comp_apply, block, FreeGroup.map.of, f, FreeGroup.lift_apply_of,
      Equiv.symm_apply_apply]
  refine ⟨f, ?_, ?_⟩
  · apply MonoidHom.range_eq_top.mp
    apply top_unique
    rw [← hφ, iSup_le_iff]
    intro j x hx
    obtain ⟨y, rfl⟩ := hx
    obtain ⟨z, rfl⟩ := hq y
    exact ⟨block j z, DFunLike.congr_fun (hf j) z⟩
  · intro a
    obtain ⟨⟨j, i⟩, rfl⟩ := reindex.surjective a
    obtain ⟨w, hw, heq⟩ := hqW i
    refine ⟨word j w, ?_, ?_⟩
    · exact Finset.mem_biUnion.mpr ⟨j, Finset.mem_univ j, Finset.mem_image_of_mem _ hw⟩
    · calc
        f (FreeGroup.of (reindex (j, i))) = φ j (q (FreeGroup.of i)) := by
          simp only [f, FreeGroup.lift_apply_of, Equiv.symm_apply_apply]
        _ = φ j (q w.val) := congrArg (φ j) heq
        _ = f (word j w).val := (DFunLike.congr_fun (hf j) w.val).symm

end OMA.R_arxiv_2309_16252_R1_H1_R2
