import JointDiscreteDiffusion.Chains
import Mathlib.Tactic.FieldSimp
import Mathlib.Algebra.BigOperators.Field

/-!
# Exact inference for finite chain CRFs

The model consists of finite unary tables and low-rank factors for each edge.
Transfer matrices compute the partition function and arbitrary subset marginals;
backward messages give an exact joint sampler. Strict positivity is needed only
for the original law and sampler: clamped evidence may vanish.
-/

namespace JointDiscreteDiffusion
namespace CRF
noncomputable section
open scoped Classical

variable {α σ : Type*} [Fintype α] [Fintype σ] [Nonempty α]

/-- A pair potential expressed as a contraction of two factors. -/
def lowRankPair (left : α → σ → ℝ) (right : σ → α → ℝ) (x y : α) : ℝ :=
  ∑ a, left x a * right a y

/-- A chain with one unary potential per site and factored pair potentials. -/
inductive Potentials (α σ : Type*) : ℕ → Type _
  | start (unary : α → ℝ) : Potentials α σ 0
  | step {n : ℕ} (previous : Potentials α σ n)
      (left : α → σ → ℝ) (right : σ → α → ℝ) (unary : α → ℝ) :
      Potentials α σ (n + 1)

namespace Potentials

def weight : {n : ℕ} → Potentials α σ n → History α n → ℝ
  | _, .start u, x => u x
  | _, .step p left right u, x =>
    p.weight x.1 * lowRankPair left right (History.last x.1) x.2 * u x.2

def Positive : {n : ℕ} → Potentials α σ n → Prop
  | _, .start u => ∀ x, 0 < u x
  | _, .step p left right u =>
    p.Positive ∧ (∀ x y, 0 < lowRankPair left right x y) ∧ ∀ y, 0 < u y

def partition {n : ℕ} (p : Potentials α σ n) : ℝ := ∑ x, p.weight x

/-- A boundary function accounts for the remaining suffix of the chain. -/
def boundarySum {n : ℕ} (p : Potentials α σ n) (h : α → ℝ) : ℝ :=
  ∑ x, p.weight x * h (History.last x)

def backward (k : α → α → ℝ) (u h : α → ℝ) (x : α) : ℝ :=
  ∑ y, k x y * u y * h y

omit [Nonempty α] in
theorem boundarySum_step {n : ℕ} (p : Potentials α σ n)
    (left : α → σ → ℝ) (right : σ → α → ℝ) (u h : α → ℝ) :
    boundarySum (.step p left right u) h =
      p.boundarySum (backward (lowRankPair left right) u h) := by
  simp [boundarySum, weight, History.last, backward, Fintype.sum_prod_type,
    Finset.mul_sum, mul_assoc]

omit [Fintype α] [Nonempty α] in
theorem weight_pos {n : ℕ} (p : Potentials α σ n) (hp : p.Positive)
    (x : History α n) : 0 < p.weight x := by
  induction p with
  | start u => exact hp x
  | step p left right u ih => exact mul_pos (mul_pos (ih hp.1 x.1) (hp.2.1 _ _)) (hp.2.2 _)

theorem backward_pos (k : α → α → ℝ) (u h : α → ℝ)
    (hk : ∀ x y, 0 < k x y) (hu : ∀ y, 0 < u y) (hh : ∀ y, 0 < h y) (x : α) :
    0 < backward k u h x :=
  Finset.sum_pos (fun y _ => mul_pos (mul_pos (hk x y) (hu y)) (hh y))
    Finset.univ_nonempty

private def normalize {β : Type*} [Fintype β] [Nonempty β]
    (w : β → ℝ) (hw : ∀ x, 0 < w x) : PositiveLaw β where
  mass x := w x / ∑ y, w y
  positive x := div_pos (hw x) (Finset.sum_pos (fun y _ => hw y) Finset.univ_nonempty)
  total := by
    rw [← Finset.sum_div]
    exact div_self (ne_of_gt (Finset.sum_pos (fun y _ => hw y) Finset.univ_nonempty))

/-- The CRF law is its product of potentials divided by the partition function. -/
def law {n : ℕ} (p : Potentials α σ n) (hp : p.Positive) : PositiveLaw (History α n) :=
  normalize p.weight (p.weight_pos hp)

@[simp]
theorem law_mass {n : ℕ} (p : Potentials α σ n) (hp : p.Positive) (x : History α n) :
    (p.law hp).mass x = p.weight x / p.partition := rfl

/-- One transfer-matrix entry given its incoming row and outgoing column. -/
def transferEntry (unary incoming outgoing : α → ℝ) : ℝ :=
  ∑ x, incoming x * unary x * outgoing x

/-- Low-rank transfer with a terminal boundary. In each update, the second
sum is the vocabulary contraction for one outgoing column. -/
def transferMessage : {n : ℕ} → Potentials α σ n → (α → ℝ) → ℝ
  | _, .start u, h => ∑ x, u x * h x
  | _, .step p left right u, h =>
    ∑ a, p.transferMessage (fun x => left x a) * transferEntry u (right a) h

omit [Nonempty α] in
/-- The backward pass contracts through the low-rank factors. -/
theorem backward_lowRank (left : α → σ → ℝ) (right : σ → α → ℝ)
    (unary h : α → ℝ) (x : α) :
    backward (lowRankPair left right) unary h x =
      ∑ a, left x a * ∑ y, right a y * unary y * h y := by
  simp only [backward, lowRankPair, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

omit [Nonempty α] in
/-- Transfer messages sum the weights of all token histories, including the final boundary factor. -/
theorem transferMessage_exact {n : ℕ} (p : Potentials α σ n)
    (h : α → ℝ) :
    p.transferMessage h = p.boundarySum h := by
  induction p generalizing h with
  | start u => rfl
  | step p left right u ih =>
    rw [boundarySum_step]
    simp only [transferMessage, ih, boundarySum, backward_lowRank, transferEntry,
      Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
    simp only [Finset.mul_sum]

/-- Close the transfer with no terminal evidence. -/
def transferPartition {n : ℕ} (p : Potentials α σ n) : ℝ :=
  p.transferMessage (fun _ => 1)

omit [Nonempty α] in
/-- Low-rank transfer computes the full token partition sum. -/
theorem transferPartition_exact {n : ℕ} (p : Potentials α σ n) :
    p.transferPartition = p.partition := by
  simp [transferPartition, transferMessage_exact, boundarySum, partition]

/-- Multiply each unary by its local evidence, leaving pair factors fixed. -/
def withEvidence : {n : ℕ} → Potentials α σ n → History (α → ℝ) n → Potentials α σ n
  | _, .start u, e => .start (fun a => u a * e a)
  | _, .step p left right u, e => .step (p.withEvidence e.1) left right (fun a => u a * e.2 a)

def evidenceWeight : {n : ℕ} → History (α → ℝ) n → History α n → ℝ
  | 0, e, x => e x
  | _ + 1, e, x => evidenceWeight e.1 x.1 * e.2 x.2

omit [Fintype α] [Nonempty α] in
theorem weight_withEvidence {n : ℕ} (p : Potentials α σ n)
    (e : History (α → ℝ) n) (x : History α n) :
    (p.withEvidence e).weight x = p.weight x * evidenceWeight e x := by
  induction p with
  | start u => rfl
  | step p left right u ih =>
    simp only [withEvidence, weight, evidenceWeight, ih]
    ring

/-- The partition ratio computes the expectation of arbitrary local evidence. -/
theorem evidence_ratio {n : ℕ} (p : Potentials α σ n) (hp : p.Positive)
    (e : History (α → ℝ) n) :
    (∑ x, (p.law hp).mass x * evidenceWeight e x) =
      (p.withEvidence e).transferPartition / p.transferPartition := by
  rw [transferPartition_exact, transferPartition_exact]
  simp_rw [law_mass, div_mul_eq_mul_div, ← Finset.sum_div]
  simp only [partition, weight_withEvidence]

/-- Conditional evidence as a ratio of clamped partitions.
For indicator evidence `e` and query `f`, the left side is the conditional
probability of the query whenever its denominator is positive. -/
theorem conditioned_evidence_ratio {n : ℕ} (p : Potentials α σ n) (hp : p.Positive)
    (e f : History (α → ℝ) n) :
    (∑ x, (p.law hp).mass x * evidenceWeight e x * evidenceWeight f x) /
      (∑ x, (p.law hp).mass x * evidenceWeight e x) =
      ((p.withEvidence e).withEvidence f).transferPartition /
        (p.withEvidence e).transferPartition := by
  have hZ : p.partition ≠ 0 := ne_of_gt
    (Finset.sum_pos (fun x _ => p.weight_pos hp x) Finset.univ_nonempty)
  rw [transferPartition_exact, transferPartition_exact]
  simp_rw [law_mass, div_mul_eq_mul_div, ← Finset.sum_div]
  rw [div_div_div_cancel_right₀ hZ]
  simp only [partition, weight_withEvidence]

/-- A clamped partition ratio gives the queried subset's probability.
The product of the local evidence tables must equal the query indicator. -/
theorem subset_marginal {n : ℕ} (p : Potentials α σ n) (hp : p.Positive)
    (e : History (α → ℝ) n) (query : History α n → Prop)
    (indicator : ∀ x, evidenceWeight e x = if query x then 1 else 0) :
    (p.withEvidence e).transferPartition / p.transferPartition =
      ∑ x, if query x then (p.law hp).mass x else 0 := by
  rw [← evidence_ratio p hp]
  simp only [indicator, mul_ite, mul_one, mul_zero]

/-- Compute the suffix boundary backwards, then draw tokens forwards from the
resulting normalized conditionals. Each later draw uses the previous token. -/
def sample : {n : ℕ} → (p : Potentials α σ n) → p.Positive →
    (h : α → ℝ) → (∀ a, 0 < h a) → MarkovChain α n
  | _, .start u, hu, h, hh =>
    .start (normalize (fun a => u a * h a) (fun a => mul_pos (hu a) (hh a)))
  | _, .step p left right u, hp, h, hh =>
    let k := lowRankPair left right
    .step (p.sample hp.1 (backward k u h) (backward_pos k u h hp.2.1 hp.2.2 hh))
      (fun a => normalize (fun y => k a y * u y * h y)
        (fun y => mul_pos (mul_pos (hp.2.1 _ _) (hp.2.2 y)) (hh y)))

/-- The product of the sampling conditionals telescopes to the CRF weight. -/
theorem sample_mass {n : ℕ} (p : Potentials α σ n) (hp : p.Positive)
    (h : α → ℝ) (hh : ∀ a, 0 < h a) (x : History α n) :
    (p.sample hp h hh).law.mass x = p.weight x * h (History.last x) / p.boundarySum h := by
  induction p generalizing h with
  | start u => rfl
  | step p left right u ih =>
    let k := lowRankPair left right
    change (p.sample hp.1 _ _).law.mass x.1 *
      (k (History.last x.1) x.2 * u x.2 * h x.2 / backward k u h (History.last x.1)) = _
    rw [ih, boundarySum_step]
    have hb := backward_pos k u h hp.2.1 hp.2.2 hh (History.last x.1)
    change _ = (p.weight x.1 * k (History.last x.1) x.2 * u x.2) * h x.2 / _
    field_simp [hb.ne']
    dsimp [k]
    ring

/-- With no terminal evidence, the sampler returns exactly the original joint law. -/
theorem sample_exact {n : ℕ} (p : Potentials α σ n) (hp : p.Positive) :
    (p.sample hp (fun _ => 1) (fun _ => zero_lt_one)).law = p.law hp := by
  apply PositiveLaw.ext
  intro x
  simp [sample_mass, boundarySum, partition]

end Potentials

omit [Fintype α] [Nonempty α] in
/-- Adding a constant factor uses one extra edge state, hence rank at most `ρ + 1`.
The scalar `scale` can be chosen as `η * ρ`, as in the paper. -/
theorem augmented_pair (scale : ℝ) (A B : α → σ → ℝ) (x y : α) :
    1 + scale * ∑ a, A x a * B y a =
      lowRankPair
        (fun c a => match a with | none => 1 | some a => scale * A c a)
        (fun a c => match a with | none => 1 | some a => B c a) x y := by
  simp [lowRankPair, Fintype.sum_option, Finset.mul_sum, mul_assoc]

end
end CRF
end JointDiscreteDiffusion
