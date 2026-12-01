import Mathlib

/-!
# What is the shape of the perfect coffee cup for heat retention assuming coffee is being drunk at a constant rate?

Source: https://mathoverflow.net/questions/447083
Credit: @flash631

The source leaves the regularity of the radius profile implicit. Here a profile is
nonnegative and absolutely continuous on the closed height interval. The radius
can vanish, and a vertical tangent at either endpoint is allowed.

The theorem formalizes the primary question by asserting that the profile
proposed at https://mathoverflow.net/a/447705 minimizes average surface area
at every fixed positive volume, with height free to vary. The scaling is
given at https://math.stackexchange.com/a/4704272. The question's guess about
the surface area of a sphere with the same maximum radius is a separate claim.
-/

namespace OMA.S_mo_447083

open MeasureTheory

/-- The volume of the cup with height `h` and radius profile `r`. -/
noncomputable def cupVolume (h : ℝ) (r : ℝ → ℝ) : ℝ :=
  Real.pi * (∫ z in 0..h, r z ^ 2)

/-- The average surface area during constant-rate draining, as in equation (2). -/
noncomputable def averageArea (V h : ℝ) (r : ℝ → ℝ) : ℝ :=
  Real.pi * r 0 ^ 2 +
    Real.pi ^ 2 / V * (∫ s in 0..h, r s ^ 4) +
    2 * Real.pi ^ 2 / V * (∫ s in 0..h,
      r s * (∫ z in s..h, r z ^ 2) * Real.sqrt (1 + (deriv r s) ^ 2))

def Admissible (V h : ℝ) (r : ℝ → ℝ) : Prop :=
  0 < h ∧ AbsolutelyContinuousOnInterval r 0 h ∧
    (∀ z ∈ Set.Icc 0 h, 0 ≤ r z) ∧ cupVolume h r = V

def MinimizesAverageArea (V h : ℝ) (r : ℝ → ℝ) : Prop :=
  Admissible V h r ∧
    ∀ (h' : ℝ) (r' : ℝ → ℝ),
      Admissible V h' r' → averageArea V h r ≤ averageArea V h' r'

/-- The length scale for volume `V`, relative to the reference volume `81 * Real.pi / 32`. -/
noncomputable def volumeScale (V : ℝ) : ℝ :=
  Real.rpow (32 * V / (81 * Real.pi)) (1 / 3 : ℝ)

/-- The proposed radius profile after scaling both coordinates by `k`. -/
noncomputable def scaledRadius (k z : ℝ) : ℝ :=
  let x := z / k
  k * Real.sqrt (3 * x / 2) * (1 - 2 * x / 9)

theorem main : ∀ V : ℝ, 0 < V →
    let k := volumeScale V
    MinimizesAverageArea V ((9 / 2 : ℝ) * k) (scaledRadius k) := by
  sorry

end OMA.S_mo_447083
