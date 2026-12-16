import JointDiscreteDiffusion.Attenuation
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp

/-!
# Binary sharpness with directional ReLU features

The binary law qγ(x,y) = (1 + γxy)/4 has uniform singleton marginals.
This makes its reveal divergence exactly r² times the joint divergence.
We give explicit feature and gate parameters that realize the same law.
-/

namespace JointDiscreteDiffusion
noncomputable section
open Finset

-- Bool represents the two spins, -1 and +1.
def spin (x : Bool) : ℝ := if x then 1 else -1

/-- The unbiased law on a single binary token. -/
def uniformBit : PositiveLaw Bool where
  mass _ := 1 / 2
  positive _ := by norm_num
  total := by norm_num

/-- Allowing `γ = 0` also includes the independent uniform pair. -/
def binaryPair (γ : ℝ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) : PositiveLaw (Bool × Bool) where
  mass z := (1 + γ * spin z.1 * spin z.2) / 4
  positive z := by
    rcases z with ⟨x, y⟩
    cases x <;> cases y <;> simp [spin] <;> linarith
  total := by
    simp [Fintype.sum_prod_type, spin]
    ring

theorem binaryPair_left (γ : ℝ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) :
    leftMarginal (binaryPair γ hγ hγ1) = uniformBit := by
  apply PositiveLaw.ext
  intro x
  cases x <;> simp [leftMarginal, binaryPair, uniformBit, spin] <;> ring

theorem binaryPair_right (γ : ℝ) (hγ : 0 ≤ γ) (hγ1 : γ < 1) :
    rightMarginal (binaryPair γ hγ hγ1) = uniformBit := by
  apply PositiveLaw.ext
  intro y
  cases y <;> simp [rightMarginal_mass, binaryPair, uniformBit, spin] <;> ring

/-- Dependence is visible only when both sites are revealed. -/
theorem binary_attenuation_sharpness (r γ₁ γ₂ : ℝ)
    (h₁ : 0 ≤ γ₁) (h₁1 : γ₁ < 1) (h₂ : 0 ≤ γ₂) (h₂1 : γ₂ < 1) :
    Bernoulli.revealKL (n := 1) r (binaryPair γ₁ h₁ h₁1) (binaryPair γ₂ h₂ h₂1) =
      r ^ 2 * kl (binaryPair γ₁ h₁ h₁1) (binaryPair γ₂ h₂ h₂1) := by
  rw [Bernoulli.revealKL_pair (binaryPair γ₁ h₁ h₁1) (binaryPair γ₂ h₂ h₂1) r]
  simp [binaryPair_left, binaryPair_right]

-- Rank-16 realization. Index the channels by a sign and one of eight copies.
-- Thus `Bool × Fin 8` has 16 elements, with eight channels of each sign.

/-- The affine part of both feature maps, with equal directions for each channel. -/
def feature (δ : ℝ) (x : Bool) (a : Bool × Fin 8) : ℝ :=
  (1 + spin a.1 * δ * spin x) / 16

theorem feature_positive (δ : ℝ) (hδ : 0 < δ) (hδ1 : δ < 1)
    (x : Bool) (a : Bool × Fin 8) : 0 < feature δ x a := by
  rcases a with ⟨s, i⟩
  cases s <;> cases x <;> simp [feature, spin] <;> linarith

theorem sum_feature (δ : ℝ) (x : Bool) :
    ∑ a : Bool × Fin 8, feature δ x a = 1 := by
  -- The eight positive and eight negative contributions cancel.
  cases x <;> simp [feature, spin, Fintype.sum_prod_type] <;> ring

theorem feature_contraction (δ : ℝ) (x y : Bool) :
    16 * ∑ a : Bool × Fin 8, feature δ x a * feature δ y a =
      1 + δ ^ 2 * spin x * spin y := by
  -- Summing the two signs cancels the linear terms and keeps the quadratic term.
  cases x <;> cases y <;> simp [feature, spin, Fintype.sum_prod_type] <;> ring

/-- The potential before normalizing over the four binary pairs. -/
def pairPotential (η δ : ℝ) (x y : Bool) : ℝ :=
  1 + η * (16 * ∑ a : Bool × Fin 8, feature δ x a * feature δ y a)

theorem pairPotential_total (η δ : ℝ) :
    ∑ x : Bool, ∑ y : Bool, pairPotential η δ x y = 4 * (1 + η) := by
  simp [pairPotential, feature_contraction, spin]
  ring

/-- A finite positive gate realizes the desired correlation.
The features are positive for `0 < δ < 1`, by `feature_positive`. -/
theorem binaryPair_rank16 (γ δ : ℝ) (hγ : 0 < γ) (hγ1 : γ < 1)
    (hγδ : γ < δ ^ 2) :
    let η := γ / (δ ^ 2 - γ)
    0 < η ∧ ∀ x y : Bool, pairPotential η δ x y / (4 * (1 + η)) =
      (binaryPair γ hγ.le hγ1).mass (x, y) := by
  let η := γ / (δ ^ 2 - γ)
  have hdiff : 0 < δ ^ 2 - γ := sub_pos.mpr hγδ
  have hη : 0 < η := div_pos hγ hdiff
  refine ⟨hη, ?_⟩
  intro x y
  change pairPotential η δ x y / (4 * (1 + η)) = _
  rw [pairPotential, feature_contraction]
  change (1 + η * (1 + δ ^ 2 * spin x * spin y)) / (4 * (1 + η)) =
    (1 + γ * spin x * spin y) / 4
  dsimp [η]
  field_simp
  ring

/-- Scalar unit embeddings, as used in the binary construction. -/
theorem spin_unit (x : Bool) : |spin x| = 1 := by
  cases x <;> norm_num [spin]

/-- Each channel uses a unit direction, log scale `α`, and bias `1 / 16`. -/
def reluFeature (α : ℝ) (x : Bool) (a : Bool × Fin 8) : ℝ :=
  max 0 (Real.exp α * (spin x * spin a.1) + 1 / 16)

theorem reluFeature_eq_feature (δ : ℝ) (hδ : 0 < δ) (hδ1 : δ < 1)
    (x : Bool) (a : Bool × Fin 8) :
    reluFeature (Real.log (δ / 16)) x a = feature δ x a := by
  have affine : δ / 16 * (spin x * spin a.1) + 1 / 16 = feature δ x a := by
    unfold feature
    ring
  rw [reluFeature, Real.exp_log (div_pos hδ (by norm_num)), affine,
    max_eq_right (feature_positive δ hδ hδ1 x a).le]

/-- Uniform unaries and constant gate with log strength `s`.
The contextual weights and bias vanish for every hidden state `H`. -/
def binaryHead (α s H : ℝ) : PositiveLaw (Bool × Bool) := by
  let potential (z : Bool × Bool) :=
    1 + Real.exp (s + 2 * Real.tanh ((0 * H + 0) / 2)) *
      (16 * ∑ a : Bool × Fin 8, reluFeature α z.1 a * reluFeature α z.2 a)
  have hpos (z) : 0 < potential z := by
    apply add_pos_of_pos_of_nonneg zero_lt_one
    apply mul_nonneg (Real.exp_pos _).le
    apply mul_nonneg (by norm_num)
    exact Finset.sum_nonneg fun _ _ => mul_nonneg (le_max_left _ _) (le_max_left _ _)
  have htotal : 0 < ∑ z, potential z := Finset.sum_pos (fun z _ => hpos z) Finset.univ_nonempty
  exact {
    mass := fun z => potential z / ∑ z, potential z
    positive := fun z => div_pos (hpos z) htotal
    total := by
      simp only [div_eq_mul_inv, ← Finset.sum_mul]
      exact mul_inv_cancel₀ (ne_of_gt htotal) }

/-- Any correlation between zero and `δ²` is realized by a finite ReLU head. -/
theorem binaryHead_eq_binaryPair (γ δ : ℝ) (hγ : 0 < γ) (hδ : 0 < δ)
    (hδ1 : δ < 1) (hγδ : γ < δ ^ 2) (H : ℝ) :
    binaryHead (Real.log (δ / 16)) (Real.log (γ / (δ ^ 2 - γ))) H =
      binaryPair γ hγ.le (by nlinarith) := by
  let η := γ / (δ ^ 2 - γ)
  obtain ⟨hη, hmass⟩ := binaryPair_rank16 γ δ hγ (by nlinarith) hγδ
  apply PositiveLaw.ext
  rintro ⟨x, y⟩
  change (1 + Real.exp (Real.log η + 2 * Real.tanh ((0 * H + 0) / 2)) * _) / _ = _
  dsimp [η]
  simp_rw [reluFeature_eq_feature δ hδ hδ1]
  simp only [zero_mul, zero_div, Real.tanh_zero, mul_zero, add_zero, Real.exp_log hη]
  change pairPotential η δ x y / (∑ z : Bool × Bool, pairPotential η δ z.1 z.2) = _
  rw [Fintype.sum_prod_type, pairPotential_total]
  exact hmass x y

/-- No larger coefficient works even at the fixed feature scale for `δ = 0.95`. -/
theorem quadratic_coefficient_optimal (r c : ℝ)
    (hbound : ∀ s t : ℝ,
      let head := fun u => binaryHead (Real.log (19 / 20 / 16)) u 0
      c * kl (head s) (head t) ≤ Bernoulli.revealKL (n := 1) r (head s) (head t)) :
    c ≤ r ^ 2 := by
  let p := binaryPair (1 / 3) (by norm_num) (by norm_num)
  let q := binaryPair (2 / 3) (by norm_num) (by norm_num)
  have hpos : 0 < kl p q := by
    -- These two correlations give KL = log(32/25)/3 > 0.
    have hlog : 0 < Real.log (32 / 25 : ℝ) := Real.log_pos (by norm_num)
    have hproduct := Real.log_mul (by norm_num : (4 / 5 : ℝ) ^ 2 ≠ 0)
      (by norm_num : (2 : ℝ) ≠ 0)
    rw [Real.log_pow] at hproduct
    norm_num at hproduct
    norm_num [p, q, kl, binaryPair, spin, Fintype.sum_prod_type]
    linarith
  -- Both correlations are below (19/20)², so only the gate needs to change.
  have h := hbound (Real.log ((1 / 3) / ((19 / 20) ^ 2 - 1 / 3)))
    (Real.log ((2 / 3) / ((19 / 20) ^ 2 - 2 / 3)))
  dsimp only at h
  rw [binaryHead_eq_binaryPair _ _ (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    binaryHead_eq_binaryPair _ _ (by norm_num) (by norm_num) (by norm_num) (by norm_num)] at h
  rw [binary_attenuation_sharpness] at h
  exact (mul_le_mul_iff_left₀ hpos).mp h

end
end JointDiscreteDiffusion
