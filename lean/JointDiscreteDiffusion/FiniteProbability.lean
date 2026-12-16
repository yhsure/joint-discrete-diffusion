import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Strictly positive finite probability laws

Strictly positive masses let us use ordinary real logarithms and division.
-/

open scoped BigOperators

namespace JointDiscreteDiffusion
noncomputable section

/-- A probability law on a finite set, assigning positive mass to every point. -/
structure PositiveLaw (α : Type*) [Fintype α] where
  mass : α → ℝ
  positive : ∀ x, 0 < mass x
  total : ∑ x, mass x = 1

namespace PositiveLaw

variable {α : Type*} [Fintype α]

@[ext]
theorem ext {p q : PositiveLaw α} (h : ∀ x, p.mass x = q.mass x) : p = q := by
  cases p
  cases q
  congr
  exact funext h

theorem mass_ne_zero (p : PositiveLaw α) (x : α) : p.mass x ≠ 0 :=
  ne_of_gt (p.positive x)

end PositiveLaw

variable {α β : Type*} [Fintype α] [Fintype β]

/-- Relabel a finite sample space by a bijection. -/
def reindexLaw (p : PositiveLaw α) (e : α ≃ β) : PositiveLaw β where
  mass y := p.mass (e.symm y)
  positive y := p.positive (e.symm y)
  total := by
    rw [Equiv.sum_comp e.symm]
    exact p.total

/-- Relative entropy, also called Kullback--Leibler divergence. -/
def kl (p q : PositiveLaw α) : ℝ :=
  ∑ x, p.mass x * Real.log (p.mass x / q.mass x)

@[simp]
theorem kl_self (p : PositiveLaw α) : kl p p = 0 := by
  simp [kl, p.mass_ne_zero]

/-- Relabeling the outcomes leaves their KL divergence unchanged. -/
theorem kl_reindexLaw (p q : PositiveLaw α) (e : α ≃ β) :
    kl (reindexLaw p e) (reindexLaw q e) = kl p q :=
  Equiv.sum_comp e.symm (fun x => p.mass x * Real.log (p.mass x / q.mass x))

/-- Write KL as the difference of two expected log probabilities. -/
theorem kl_eq_sum_log_sub (p q : PositiveLaw α) :
    kl p q = (∑ x, p.mass x * Real.log (p.mass x)) -
      ∑ x, p.mass x * Real.log (q.mass x) := by
  unfold kl
  simp_rw [Real.log_div (p.mass_ne_zero _) (q.mass_ne_zero _), mul_sub]
  rw [Finset.sum_sub_distrib]

/-- Gibbs' inequality. Sum the pointwise bound
`p(x) * (1 - q(x)/p(x)) ≤ p(x) * log(p(x)/q(x))`; the left side sums to zero. -/
theorem kl_nonneg (p q : PositiveLaw α) : 0 ≤ kl p q := by
  have hsum := Finset.sum_le_sum (fun x (_ : x ∈ Finset.univ) =>
    mul_le_mul_of_nonneg_left
      (Real.one_sub_inv_le_log_of_pos (div_pos (p.positive x) (q.positive x)))
      (p.positive x).le)
  simpa only [inv_div, mul_sub, mul_one, mul_div_cancel₀ _ (p.mass_ne_zero _),
    Finset.sum_sub_distrib, p.total, q.total, sub_self, kl] using hsum

/-- Append a sample from a transition law to a sample from `p`. -/
def appendLaw (p : PositiveLaw α) (transition : α → PositiveLaw β) :
    PositiveLaw (α × β) where
  mass z := p.mass z.1 * (transition z.1).mass z.2
  positive z := mul_pos (p.positive z.1) ((transition z.1).positive z.2)
  total := by
    rw [Fintype.sum_prod_type]
    simp_rw [← Finset.mul_sum, PositiveLaw.total, mul_one]
    exact p.total

@[simp]
theorem appendLaw_mass (p : PositiveLaw α) (transition : α → PositiveLaw β)
    (x : α) (y : β) :
    (appendLaw p transition).mass (x, y) = p.mass x * (transition x).mass y := rfl

/-- Independence is the case where the transition does not depend on the first sample. -/
def productLaw (p : PositiveLaw α) (q : PositiveLaw β) :
    PositiveLaw (α × β) := appendLaw p (fun _ => q)

/-- The first-coordinate marginal, obtained by summing out the second coordinate. -/
def leftMarginal [Nonempty β] (p : PositiveLaw (α × β)) :
    PositiveLaw α where
  mass x := ∑ y, p.mass (x, y)
  positive x := Finset.sum_pos (fun y _ => p.positive (x, y)) Finset.univ_nonempty
  total := by
    rw [← Fintype.sum_prod_type]
    exact p.total

/-- Swap the coordinates to obtain the second marginal. -/
def rightMarginal [Nonempty α] (p : PositiveLaw (α × β)) :
    PositiveLaw β := leftMarginal (reindexLaw p (Equiv.prodComm α β))

@[simp]
theorem leftMarginal_mass [Nonempty β] (p : PositiveLaw (α × β)) (x : α) :
    (leftMarginal p).mass x = ∑ y, p.mass (x, y) := rfl

@[simp]
theorem rightMarginal_mass [Nonempty α] (p : PositiveLaw (α × β)) (y : β) :
    (rightMarginal p).mass y = ∑ x, p.mass (x, y) := rfl

@[simp]
theorem leftMarginal_appendLaw [Nonempty β] (p : PositiveLaw α)
    (transition : α → PositiveLaw β) : leftMarginal (appendLaw p transition) = p := by
  apply PositiveLaw.ext
  intro x
  simp [← Finset.mul_sum, PositiveLaw.total]

/-- An average of a function of the first coordinate only uses its marginal. -/
theorem sum_leftMarginal [Nonempty β] (p : PositiveLaw (α × β)) (f : α → ℝ) :
    (∑ z, p.mass z * f z.1) = ∑ x, (leftMarginal p).mass x * f x := by
  rw [Fintype.sum_prod_type]
  simp_rw [leftMarginal_mass, Finset.sum_mul]

/-- Expectations of functions of the second coordinate depend only on its marginal. -/
theorem sum_rightMarginal [Nonempty α] (p : PositiveLaw (α × β)) (f : β → ℝ) :
    (∑ z, p.mass z * f z.2) = ∑ y, (rightMarginal p).mass y * f y := by
  rw [Fintype.sum_prod_type, Finset.sum_comm]
  simp_rw [rightMarginal_mass, Finset.sum_mul]

/-- Keep the final two coordinates of a triple by summing out the first. -/
def pairMarginal {γ : Type*} [Fintype γ] [Nonempty α]
    (p : PositiveLaw ((α × β) × γ)) : PositiveLaw (β × γ) :=
  rightMarginal (reindexLaw p (Equiv.prodAssoc α β γ))

@[simp]
theorem pairMarginal_appendLaw {γ : Type*} [Fintype γ] [Nonempty α]
    (p : PositiveLaw (α × β)) (transition : β → PositiveLaw γ) :
    pairMarginal (appendLaw p (fun x => transition x.2)) =
      appendLaw (rightMarginal p) transition := by
  ext x
  change (∑ a, p.mass (a, x.1) * (transition x.1).mass x.2) = _
  rw [← Finset.sum_mul]
  rfl

@[simp]
theorem leftMarginal_pairMarginal {γ : Type*} [Fintype γ] [Nonempty α] [Nonempty γ]
    (p : PositiveLaw ((α × β) × γ)) :
    leftMarginal (pairMarginal p) = rightMarginal (leftMarginal p) := by
  ext b
  exact Finset.sum_comm

/-! ## Conditional laws and the KL chain rule -/

/-- The law of the second coordinate conditional on the first coordinate being `x`. -/
def conditionalLaw [Nonempty β] (p : PositiveLaw (α × β)) (x : α) :
    PositiveLaw β where
  mass y := p.mass (x, y) / (leftMarginal p).mass x
  positive y := div_pos (p.positive (x, y)) ((leftMarginal p).positive x)
  total := by
    simp_rw [div_eq_mul_inv]
    rw [← Finset.sum_mul]
    exact mul_inv_cancel₀ ((leftMarginal p).mass_ne_zero x)

@[simp]
theorem conditionalLaw_mass [Nonempty β] (p : PositiveLaw (α × β)) (x : α) (y : β) :
    (conditionalLaw p x).mass y = p.mass (x, y) / (leftMarginal p).mass x := rfl

@[simp]
theorem conditionalLaw_appendLaw [Nonempty β] (p : PositiveLaw α)
    (transition : α → PositiveLaw β) (x : α) :
    conditionalLaw (appendLaw p transition) x = transition x := by
  apply PositiveLaw.ext
  intro y
  simp [p.mass_ne_zero x]

/-- Joint mass equals marginal mass times conditional mass. -/
theorem marginal_mul_conditional [Nonempty β] (p : PositiveLaw (α × β)) (x : α) (y : β) :
    (leftMarginal p).mass x * (conditionalLaw p x).mass y = p.mass (x, y) :=
  mul_div_cancel₀ _ ((leftMarginal p).mass_ne_zero x)

/-- Marginal and conditional laws reconstruct the original joint law. -/
theorem appendLaw_conditionalLaw [Nonempty β] (p : PositiveLaw (α × β)) :
    appendLaw (leftMarginal p) (conditionalLaw p) = p := by
  apply PositiveLaw.ext
  intro z
  exact marginal_mul_conditional p z.1 z.2

/-- KL splits into marginal error plus average conditional error. -/
theorem kl_chain_rule [Nonempty β] (p q : PositiveLaw (α × β)) :
    kl p q = kl (leftMarginal p) (leftMarginal q) +
      ∑ x, (leftMarginal p).mass x * kl (conditionalLaw p x) (conditionalLaw q x) := by
  unfold kl
  rw [Fintype.sum_prod_type]
  -- Marginal times conditional mass recovers the joint mass.
  simp_rw [Finset.mul_sum, ← mul_assoc, marginal_mul_conditional]
  -- Expand both the joint and conditional log ratios.
  simp_rw [Real.log_div (PositiveLaw.mass_ne_zero _ _) (PositiveLaw.mass_ne_zero _ _),
    conditionalLaw_mass,
    Real.log_div (PositiveLaw.mass_ne_zero _ _) (PositiveLaw.mass_ne_zero _ _)]
  -- Sum the marginal terms over the second coordinate.
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  simp_rw [← Finset.sum_mul]
  simp_rw [← leftMarginal_mass p]
  ring

/-- Forgetting the second coordinate cannot increase KL divergence. -/
theorem kl_leftMarginal_le [Nonempty β] (p q : PositiveLaw (α × β)) :
    kl (leftMarginal p) (leftMarginal q) ≤ kl p q := by
  rw [kl_chain_rule]
  apply le_add_of_nonneg_right
  apply Finset.sum_nonneg
  intro x _
  exact mul_nonneg (le_of_lt ((leftMarginal p).positive x)) (kl_nonneg _ _)

/-- Forgetting the first coordinate cannot increase KL divergence either. -/
theorem kl_rightMarginal_le [Nonempty α] (p q : PositiveLaw (α × β)) :
    kl (rightMarginal p) (rightMarginal q) ≤ kl p q := by
  have bound := kl_leftMarginal_le
    (reindexLaw p (Equiv.prodComm α β)) (reindexLaw q (Equiv.prodComm α β))
  rwa [kl_reindexLaw] at bound

/-! ## Product approximation -/

variable [Nonempty α] [Nonempty β]

/-- Mutual information measures the divergence from independence. -/
def mutualInformation (p : PositiveLaw (α × β)) : ℝ :=
  kl p (productLaw (leftMarginal p) (rightMarginal p))

/-- The cost of independence, plus the two errors in fitting the marginals. -/
theorem kl_product_decomposition (p : PositiveLaw (α × β))
    (q₁ : PositiveLaw α) (q₂ : PositiveLaw β) :
    kl p (productLaw q₁ q₂) =
      mutualInformation p + kl (leftMarginal p) q₁ + kl (rightMarginal p) q₂ := by
  -- The log of a product separates into one term for each coordinate.
  have product_log (a : PositiveLaw α) (b : PositiveLaw β) (z : α × β) :
      Real.log ((productLaw a b).mass z) =
        Real.log (a.mass z.1) + Real.log (b.mass z.2) :=
    Real.log_mul (a.mass_ne_zero z.1) (b.mass_ne_zero z.2)
  rw [mutualInformation]
  simp_rw [kl_eq_sum_log_sub, product_log, mul_add, Finset.sum_add_distrib]
  -- Each coordinate term depends only on its marginal.
  rw [sum_leftMarginal p (fun x => Real.log (q₁.mass x)),
    sum_rightMarginal p (fun y => Real.log (q₂.mass y)),
    sum_leftMarginal p (fun x => Real.log ((leftMarginal p).mass x)),
    sum_rightMarginal p (fun y => Real.log ((rightMarginal p).mass y))]
  ring

end
end JointDiscreteDiffusion
