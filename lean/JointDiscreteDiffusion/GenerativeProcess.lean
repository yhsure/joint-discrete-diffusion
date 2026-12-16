import JointDiscreteDiffusion.FiniteProbability
import Mathlib.Data.Fintype.Pi

/-!
# A finite sequence of joint reveals

For fixed text length L, take `Text = Fin L → α`. A reveal order specifies
batch sizes and a bijection from batch values to texts. `Order.fromMasks`
constructs this bijection by revealing selected positions, then all positions
still hidden in a final batch. Empty batches are allowed; each batch law may
depend on all earlier values.

The schedule is a normalized, value-independent law over complete orders.
Its admissible orders and all batch values have strictly positive probabilities.
-/

namespace JointDiscreteDiffusion
namespace Reveal
noncomputable section

/-- The token values drawn in successive reveal batches. -/
abbrev Values (α : Type) : List ℕ → Type _
  | [] => Unit
  | m :: rest => (Fin m → α) × Values α rest

instance valuesFintype {α : Type} [Fintype α] :
    (sizes : List ℕ) → Fintype (Values α sizes)
  | [] => inferInstanceAs (Fintype Unit)
  | m :: rest =>
    letI := valuesFintype (α := α) rest
    inferInstanceAs (Fintype ((Fin m → α) × Values α rest))

/-- Identify batch outcomes with final texts. `fromMasks` constructs the
bijection by placing each token at its original position. -/
structure Order (α Text : Type) where
  sizes : List ℕ
  complete : Values α sizes ≃ Text

/-- Apply the masks to positions still hidden, then reveal all remaining positions.
The equivalence places batch values at their original coordinates; its inverse
extracts them from a complete text. -/
def Order.fromMasks (α : Type) : (steps : ℕ) → (I : Type) → [Fintype I] →
    (Fin steps → I → Bool) → Order α (I → α)
  | 0, I, _, _ =>
    { sizes := [Fintype.card I]
      complete := (Equiv.prodUnique (Fin (Fintype.card I) → α) Unit).trans
        ((Fintype.equivFin I).symm.arrowCongr (Equiv.refl α)) }
  | n + 1, I, _, masks =>
    let batch := { i : I // masks 0 i = true }
    let hidden := { i : I // ¬masks 0 i = true }
    let remaining := Order.fromMasks α n hidden (fun t i => masks t.succ i.val)
    { sizes := Fintype.card batch :: remaining.sizes
      complete := (Equiv.prodCongr
        ((Fintype.equivFin batch).symm.arrowCongr (Equiv.refl α))
        remaining.complete).trans
        (Equiv.piEquivPiSubtypeProd (fun i => masks 0 i = true) (fun _ => α)).symm }

/-- Extraction uses the selected positions for this batch and leaves only the
unselected coordinates for later batches. -/
theorem Order.fromMasks_extract_step (α : Type) (n : ℕ) (I : Type) [Fintype I]
    (masks : Fin (n + 1) → I → Bool) (text : I → α) :
    (Order.fromMasks α (n + 1) I masks).complete.symm text =
      (fun j => text ((Fintype.equivFin { i : I // masks 0 i = true }).symm j).val,
       (Order.fromMasks α n { i : I // ¬masks 0 i = true }
         (fun t i => masks t.succ i.val)).complete.symm (fun i => text i.val)) := rfl

/-- With no masks left, the last batch contains every remaining position. -/
theorem Order.fromMasks_extract_final (α I : Type) [Fintype I]
    (masks : Fin 0 → I → Bool) (text : I → α) :
    (Order.fromMasks α 0 I masks).complete.symm text =
      (fun j => text ((Fintype.equivFin I).symm j), ()) := rfl

variable {α : Type} [Fintype α]

/-- Draw a batch, then let its values determine the remaining draws. -/
abbrev Sampler : List ℕ → Type _
  | [] => Unit
  | m :: rest => PositiveLaw (Fin m → α) × ((Fin m → α) → Sampler rest)

/-- Summing out the last conditional draws proves normalization. -/
def Sampler.law : {sizes : List ℕ} → Sampler (α := α) sizes → PositiveLaw (Values α sizes)
  | [], _ => { mass := fun _ => 1, positive := fun _ => zero_lt_one, total := by simp }
  | _ :: _, sampler => appendLaw sampler.1 (fun batch => (sampler.2 batch).law)

/-- The training score is the sum of the log probabilities of the reveal batches. -/
def Sampler.logScore : {sizes : List ℕ} → Sampler (α := α) sizes → Values α sizes → ℝ
  | [], _, _ => 0
  | _ :: _, sampler, values =>
    Real.log (sampler.1.mass values.1) + (sampler.2 values.1).logScore values.2

theorem Sampler.logScore_eq_log_mass {sizes : List ℕ} (sampler : Sampler (α := α) sizes)
    (values : Values α sizes) : sampler.logScore values = Real.log (sampler.law.mass values) := by
  induction sizes with
  | nil => simp [logScore, law]
  | cons m rest ih =>
    rw [logScore, law, appendLaw_mass, Real.log_mul
      (sampler.1.mass_ne_zero _) ((sampler.2 values.1).law.mass_ne_zero _), ih]

variable {Text Ω : Type} [Fintype Text] [Fintype Ω] [Nonempty Ω]

/-- The normalized text law for one fixed complete reveal order. -/
def orderLaw (order : Order α Text) (sampler : Sampler (α := α) order.sizes) :
    PositiveLaw Text :=
  reindexLaw sampler.law order.complete

/-- Draw an order and its batches, then forget the order.
Marginalizing the normalized joint law proves normalization of the output. -/
def outputLaw (schedule : PositiveLaw Ω) (orders : Ω → Order α Text)
    (samplers : (o : Ω) → Sampler (α := α) (orders o).sizes) : PositiveLaw Text :=
  rightMarginal (appendLaw schedule (fun o => orderLaw (orders o) (samplers o)))

/-- The finite variational inequality for strictly positive laws.
The joint law is arbitrary on a finite Cartesian product of texts and latent values. -/
theorem variational_elbo (joint : PositiveLaw (Ω × Text))
    (proposal : PositiveLaw Ω) (x : Text) :
    -Real.log ((rightMarginal joint).mass x) ≤
      ∑ o, proposal.mass o * (Real.log (proposal.mass o) - Real.log (joint.mass (o, x))) := by
  -- Nonnegativity of KL to the posterior gives the variational bound.
  have bound := kl_nonneg proposal
    (conditionalLaw (reindexLaw joint (Equiv.prodComm Ω Text)) x)
  rw [kl_eq_sum_log_sub] at bound
  simp_rw [conditionalLaw_mass, Real.log_div (PositiveLaw.mass_ne_zero _ _)
    (PositiveLaw.mass_ne_zero _ _), mul_sub, Finset.sum_sub_distrib] at bound ⊢
  rw [← Finset.sum_mul, proposal.total, one_mul] at bound
  dsimp [rightMarginal, reindexLaw] at bound ⊢
  linarith

/-- Using the reveal schedule as the proposal cancels its log
probabilities. Each remaining log likelihood is the sum of its batch scores. -/
theorem reveal_elbo (schedule : PositiveLaw Ω) (orders : Ω → Order α Text)
    (samplers : (o : Ω) → Sampler (α := α) (orders o).sizes) (x : Text) :
    (∑ o, schedule.mass o * (samplers o).logScore ((orders o).complete.symm x)) ≤
      Real.log ((outputLaw schedule orders samplers).mass x) := by
  have bound := variational_elbo
    (appendLaw schedule (fun o => orderLaw (orders o) (samplers o))) schedule x
  simp_rw [appendLaw_mass, Real.log_mul (schedule.mass_ne_zero _)
    ((orderLaw (orders _) (samplers _)).mass_ne_zero _), sub_add_cancel_left,
    mul_neg, Finset.sum_neg_distrib] at bound
  simpa only [Sampler.logScore_eq_log_mass, orderLaw, reindexLaw, outputLaw,
    neg_le_neg_iff] using bound

end
end Reveal
end JointDiscreteDiffusion
