import JointDiscreteDiffusion.FiniteProbability

/-!
# The factorization gap on a finite chain

We build a history by appending one site at a time. `History α n` has `n + 1`
sites: for example, `History α 2` is `(α × α) × α`. We also use `History`
for the sequence of one-site laws in an independent reference distribution.
-/

namespace JointDiscreteDiffusion
noncomputable section

/-- A nonempty history, with `n` transitions and `n + 1` sites. -/
abbrev History (α : Type*) : ℕ → Type _
  | 0 => α
  | n + 1 => History α n × α

namespace History

instance instFintype {α : Type*} [Fintype α] : (n : ℕ) → Fintype (History α n)
  | 0 => inferInstanceAs (Fintype α)
  | n + 1 =>
    letI : Fintype (History α n) := History.instFintype n
    inferInstanceAs (Fintype (History α n × α))

instance instNonempty {α : Type*} [Nonempty α] : (n : ℕ) → Nonempty (History α n)
  | 0 => inferInstanceAs (Nonempty α)
  | n + 1 =>
    letI : Nonempty (History α n) := History.instNonempty n
    inferInstanceAs (Nonempty (History α n × α))

def last {α : Type*} : {n : ℕ} → History α n → α
  | 0, x => x
  | _ + 1, x => x.2

end History

variable {α : Type*} [Fintype α] [Nonempty α]

/-- The independent law `∏ᵢ qᵢ`, built by appending independent sites. -/
def independentLaw : {n : ℕ} → History (PositiveLaw α) n → PositiveLaw (History α n)
  | 0, q => q
  | _ + 1, q => productLaw (independentLaw q.1) q.2

/-- All singleton marginals of a history, in their original order. -/
def marginals : {n : ℕ} → PositiveLaw (History α n) → History (PositiveLaw α) n
  | 0, p => p
  | _ + 1, p => (marginals (leftMarginal p), rightMarginal p)

/-- Total correlation is the KL cost of replacing the joint law by the product
of its singleton marginals. -/
def totalCorrelation {n : ℕ} (p : PositiveLaw (History α n)) : ℝ :=
  kl p (independentLaw (marginals p))

/-- The sum `∑ᵢ KL(pᵢ ∥ qᵢ)`, written recursively over the sites. -/
def marginalError : {n : ℕ} → History (PositiveLaw α) n →
    History (PositiveLaw α) n → ℝ
  | 0, p, q => kl p q
  | _ + 1, p, q => marginalError p.1 q.1 + kl p.2 q.2

-- Appending a site adds its mutual information with the preceding history.
theorem totalCorrelation_step {n : ℕ} (p : PositiveLaw (History α (n + 1))) :
    totalCorrelation p = totalCorrelation (leftMarginal p) + mutualInformation p := by
  change kl p (productLaw (independentLaw (marginals (leftMarginal p)))
    (rightMarginal p)) = _
  rw [kl_product_decomposition, kl_self]
  change mutualInformation p + totalCorrelation (leftMarginal p) + 0 = _
  ring

/-- For any finite joint law, fitting independent factors costs total correlation
plus the sum of the errors in fitting its individual marginals. -/
theorem kl_independent_decomposition {n : ℕ} (p : PositiveLaw (History α n))
    (q : History (PositiveLaw α) n) :
    kl p (independentLaw q) = totalCorrelation p + marginalError (marginals p) q := by
  induction n with
  | zero => simp [totalCorrelation, marginals, independentLaw, marginalError]
  | succ n ih =>
    -- Apply the two-variable formula to (history, last site).
    change kl p (productLaw (independentLaw q.1) q.2) =
      totalCorrelation p +
        (marginalError (marginals (leftMarginal p)) q.1 + kl (rightMarginal p) q.2)
    rw [kl_product_decomposition, ih, totalCorrelation_step]
    ring

/-- The product of the true marginals is an optimal independent approximation. -/
theorem marginal_product_minimizes {n : ℕ} (p : PositiveLaw (History α n))
    (q : History (PositiveLaw α) n) :
    kl p (independentLaw (marginals p)) ≤ kl p (independentLaw q) := by
  rw [kl_independent_decomposition p q]
  apply le_add_of_nonneg_right
  induction n with
  | zero => exact kl_nonneg p q
  | succ n ih => exact add_nonneg (ih (leftMarginal p) q.1) (kl_nonneg _ _)

/-!
## Adding a Markov transition

When the new site's law depends only on the last site of the history, the
mutual information with the whole history reduces to the adjacent-pair term.
-/

def lastMarginal : {n : ℕ} → PositiveLaw (History α n) → PositiveLaw α
  | 0, p => p
  | _ + 1, p => rightMarginal p

theorem sum_lastMarginal {n : ℕ} (p : PositiveLaw (History α n)) (f : α → ℝ) :
    (∑ x, p.mass x * f (History.last x)) = ∑ a, (lastMarginal p).mass a * f a := by
  cases n with
  | zero => rfl
  | succ n => exact sum_rightMarginal p f

/-- Regroup `((history, a), b)` as `(history, (a, b))`, then sum out the history. -/
def lastPairMarginal : {n : ℕ} → PositiveLaw (History α (n + 1)) → PositiveLaw (α × α)
  | 0, p => p
  | _ + 1, p => pairMarginal p

theorem sum_lastPairMarginal {n : ℕ} (p : PositiveLaw (History α (n + 1)))
    (f : α × α → ℝ) :
    (∑ z, p.mass z * f (History.last z.1, z.2)) =
      ∑ ab, (lastPairMarginal p).mass ab * f ab := by
  cases n with
  | zero => rfl
  | succ n =>
    simp only [lastPairMarginal, pairMarginal, rightMarginal_mass, reindexLaw,
      Equiv.prodAssoc_symm_apply, History.last, Finset.sum_mul]
    rw [Finset.sum_comm]
    simp only [Fintype.sum_prod_type]

@[simp]
theorem leftMarginal_lastPairMarginal {n : ℕ}
    (p : PositiveLaw (History α (n + 1))) :
    leftMarginal (lastPairMarginal p) = lastMarginal (leftMarginal p) := by
  cases n with
  | zero => rfl
  | succ n => exact leftMarginal_pairMarginal p

@[simp]
theorem rightMarginal_lastPairMarginal {n : ℕ}
    (p : PositiveLaw (History α (n + 1))) :
    rightMarginal (lastPairMarginal p) = rightMarginal p := by
  cases n with
  | zero => rfl
  | succ n =>
    apply PositiveLaw.ext
    intro b
    simp only [rightMarginal_mass, lastPairMarginal, pairMarginal, Fintype.sum_prod_type]
    exact Finset.sum_comm

@[simp]
theorem lastPairMarginal_appendLaw {n : ℕ} (p : PositiveLaw (History α n))
    (transition : α → PositiveLaw α) :
    lastPairMarginal (n := n) (appendLaw p (fun x => transition (History.last x))) =
      appendLaw (lastMarginal p) transition := by
  cases n with
  | zero => rfl
  | succ n => exact pairMarginal_appendLaw p transition

/-- For a Markov step, `I(history; new site) = I(last site; new site)`. -/
theorem mutualInformation_append_last {n : ℕ} (p : PositiveLaw (History α n))
    (transition : α → PositiveLaw α) :
    mutualInformation (appendLaw p (fun x => transition (History.last x))) =
      mutualInformation (appendLaw (lastMarginal p) transition) := by
  -- Both sides average the KL of the same transition against the new marginal.
  simp only [mutualInformation, productLaw, kl_chain_rule,
    leftMarginal_appendLaw, conditionalLaw_appendLaw, kl_self, zero_add]
  rw [← rightMarginal_lastPairMarginal (n := n), lastPairMarginal_appendLaw]
  -- The transition depends only on the last site, so only its marginal matters.
  exact sum_lastMarginal p (fun a => kl (transition a)
    (rightMarginal (appendLaw (lastMarginal p) transition)))

/-- A finite Markov chain: start with a law, then append normalized transitions. -/
inductive MarkovChain (α : Type*) [Fintype α] : ℕ → Type _
  | start (initial : PositiveLaw α) : MarkovChain α 0
  | step {n : ℕ} (previous : MarkovChain α n) (transition : α → PositiveLaw α) :
      MarkovChain α (n + 1)

namespace MarkovChain

/-- The joint law is constructed from its initial law and transition laws. -/
def law : {n : ℕ} → MarkovChain α n → PositiveLaw (History α n)
  | _, .start initial => initial
  | _, .step previous transition =>
    appendLaw previous.law (fun x => transition (History.last x))

/-- The sum `∑ᵢ I(Xᵢ; Xᵢ₊₁)` of adjacent mutual informations. -/
def adjacentInformation : {n : ℕ} → MarkovChain α n → ℝ
  | _, .start _ => 0
  | _, .step previous transition => previous.adjacentInformation +
    mutualInformation (appendLaw (lastMarginal previous.law) transition)

/-- On a Markov chain, total correlation is the sum of adjacent mutual informations. -/
theorem totalCorrelation_eq_adjacentInformation {n : ℕ} (chain : MarkovChain α n) :
    totalCorrelation chain.law = chain.adjacentInformation := by
  induction chain with
  | start initial => simp [law, totalCorrelation, marginals, independentLaw, adjacentInformation]
  | step previous transition ih =>
    change totalCorrelation (n := _ + 1)
      (appendLaw previous.law (fun x => transition (History.last x))) =
      previous.adjacentInformation +
        mutualInformation (appendLaw (lastMarginal previous.law) transition)
    rw [totalCorrelation_step, leftMarginal_appendLaw, ih, mutualInformation_append_last]

/-- The factorization-gap identity for a finite Markov chain. -/
theorem factorization_gap {n : ℕ} (chain : MarkovChain α n)
    (q : History (PositiveLaw α) n) :
    kl chain.law (independentLaw q) =
      chain.adjacentInformation + marginalError (marginals chain.law) q := by
  rw [kl_independent_decomposition, totalCorrelation_eq_adjacentInformation]

end MarkovChain

/-!
## Markov projection

Keep the first-site law and use the conditionals of the original adjacent pairs.
The resulting Markov law preserves the relevant marginals. Matching them gives
KL(P ∥ Q) = KL(P ∥ Pᶜʰ) + KL(Pᶜʰ ∥ Q) for any Markov reference Q.
-/

/-- Keep the first-site law, then use each original adjacent pair's conditional law. -/
def MarkovChain.project : {n : ℕ} → PositiveLaw (History α n) → MarkovChain α n
  | 0, p => .start p
  | _ + 1, p => .step (MarkovChain.project (leftMarginal p))
      (conditionalLaw (lastPairMarginal p))

/-- The joint law of the Markov projection. -/
def markovProjection {n : ℕ} (p : PositiveLaw (History α n)) : PositiveLaw (History α n) :=
  (MarkovChain.project p).law

theorem markovProjection_step {n : ℕ} (p : PositiveLaw (History α (n + 1))) :
    markovProjection p = appendLaw (markovProjection (leftMarginal p))
      (fun x => conditionalLaw (lastPairMarginal p) (History.last x)) := rfl

/-- Projecting a law that is already Markov leaves it unchanged. -/
@[simp]
theorem markovProjection_law {n : ℕ} (chain : MarkovChain α n) :
    markovProjection chain.law = chain.law := by
  induction chain with
  | start initial => rfl
  | step previous transition ih =>
    rw [MarkovChain.law, markovProjection_step, leftMarginal_appendLaw, ih,
      lastPairMarginal_appendLaw]
    simp only [conditionalLaw_appendLaw]

@[simp]
theorem leftMarginal_markovProjection {n : ℕ} (p : PositiveLaw (History α (n + 1))) :
    leftMarginal (markovProjection p) = markovProjection (leftMarginal p) := by
  rw [markovProjection_step, leftMarginal_appendLaw]

-- Preserving the preceding marginal also preserves the last marginal.
@[simp]
theorem lastMarginal_markovProjection {n : ℕ} (p : PositiveLaw (History α n)) :
    lastMarginal (markovProjection p) = lastMarginal p := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change rightMarginal (markovProjection p) = rightMarginal p
    rw [markovProjection_step, ← rightMarginal_lastPairMarginal (n := n),
      lastPairMarginal_appendLaw, ih, ← leftMarginal_lastPairMarginal,
      appendLaw_conditionalLaw, rightMarginal_lastPairMarginal]

-- Combining the correct preceding marginal with the original conditional recovers the pair.
@[simp]
theorem lastPairMarginal_markovProjection {n : ℕ} (p : PositiveLaw (History α (n + 1))) :
    lastPairMarginal (markovProjection p) = lastPairMarginal p := by
  rw [markovProjection_step, lastPairMarginal_appendLaw, lastMarginal_markovProjection,
    ← leftMarginal_lastPairMarginal, appendLaw_conditionalLaw]

/-- Every singleton marginal is preserved, in the original site order. -/
theorem marginals_markovProjection {n : ℕ} (p : PositiveLaw (History α n)) :
    marginals (markovProjection p) = marginals p := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [marginals, leftMarginal_markovProjection]
    exact congrArg₂ Prod.mk (ih (leftMarginal p)) (lastMarginal_markovProjection p)

-- The expected Markov log probability splits into history and adjacent-pair terms.
private theorem sum_log_step {n : ℕ} (p : PositiveLaw (History α (n + 1)))
    (previous : MarkovChain α n) (transition : α → PositiveLaw α) :
    (∑ x, p.mass x * Real.log ((MarkovChain.step previous transition).law.mass x)) =
      (∑ x, (leftMarginal p).mass x * Real.log (previous.law.mass x)) +
      ∑ z, (lastPairMarginal p).mass z * Real.log ((transition z.1).mass z.2) := by
  change (∑ x, p.mass x * Real.log (previous.law.mass x.1 *
    (transition (History.last x.1)).mass x.2)) = _
  simp_rw [Real.log_mul (previous.law.mass_ne_zero _)
    ((transition _).mass_ne_zero _), mul_add, Finset.sum_add_distrib]
  rw [sum_leftMarginal p (fun x => Real.log (previous.law.mass x)),
    sum_lastPairMarginal p (fun z => Real.log ((transition z.1).mass z.2))]

/-- The expected Markov log probability depends only on the preserved marginals. -/
theorem sum_log_markovProjection {n : ℕ} (p : PositiveLaw (History α n))
    (q : MarkovChain α n) :
    (∑ x, p.mass x * Real.log (q.law.mass x)) =
      ∑ x, (markovProjection p).mass x * Real.log (q.law.mass x) := by
  induction q with
  | start initial => rfl
  | step previous transition ih =>
    rw [sum_log_step, sum_log_step,
      leftMarginal_markovProjection, lastPairMarginal_markovProjection, ih]

/-- The KL decomposition for the Markov projection. -/
theorem markovProjection_kl_decomposition {n : ℕ} (p : PositiveLaw (History α n))
    (q : MarkovChain α n) :
    kl p q.law = kl p (markovProjection p) + kl (markovProjection p) q.law := by
  simp only [kl_eq_sum_log_sub, markovProjection]
  rw [sum_log_markovProjection p (MarkovChain.project p), sum_log_markovProjection p q]
  dsimp only [markovProjection]
  ring

/-- The projection is an optimal approximation among positive Markov laws. -/
theorem markovProjection_minimizes {n : ℕ} (p : PositiveLaw (History α n))
    (q : MarkovChain α n) : kl p (markovProjection p) ≤ kl p q.law := by
  rw [markovProjection_kl_decomposition p q]
  exact le_add_of_nonneg_right (kl_nonneg _ _)

end
end JointDiscreteDiffusion
