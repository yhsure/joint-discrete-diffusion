import JointDiscreteDiffusion.Chains

/-!
# Attenuation under partial reveals

We construct each masked marginal by separating revealed and hidden coordinates.
The proof retains the first-site term and edges whose two endpoints are revealed,
then averages with their Bernoulli weights. Data need not be Markov.
-/

namespace JointDiscreteDiffusion

noncomputable section
variable {α : Type*} [Fintype α] [Nonempty α]

/-- The contribution from an adjacent pair, compared with a reference transition. -/
def conditionalDivergence (pair : PositiveLaw (α × α))
    (transition : α → PositiveLaw α) : ℝ :=
  ∑ a, (leftMarginal pair).mass a * kl (conditionalLaw pair a) (transition a)

/-- Appending a site adds its adjacent conditional KL to the projection divergence. -/
theorem projection_kl_step {n : ℕ} (p : PositiveLaw (History α (n + 1)))
    (q : MarkovChain α n) (k : α → PositiveLaw α) :
    kl (markovProjection p) (q.step k).law =
      kl (markovProjection (leftMarginal p)) q.law +
        conditionalDivergence (lastPairMarginal p) k := by
  rw [MarkovChain.law, markovProjection_step, kl_chain_rule]
  simp only [leftMarginal_appendLaw, conditionalLaw_appendLaw]
  rw [sum_lastMarginal _ (fun a => kl (conditionalLaw (lastPairMarginal p) a) (k a)),
    lastMarginal_markovProjection, ← leftMarginal_lastPairMarginal]
  rfl

end

/-! ## Bernoulli masks at arbitrary lengths -/

namespace Bernoulli
noncomputable section

/-- Revealed coordinates, in their original order. The empty observation is `PUnit`. -/
abbrev Observed (α : Type*) : {n : ℕ} → History Bool n → Type _
  | 0, true => α
  | 0, false => PUnit
  | _ + 1, (m, true) => Observed α m × α
  | _ + 1, (m, false) => Observed α m

/-- Swap the revealed and hidden sites. -/
abbrev complement : {n : ℕ} → History Bool n → History Bool n
  | 0, b => !b
  | _ + 1, (m, b) => (complement m, !b)

/-- Hidden coordinates are the observations of the complementary mask. -/
abbrev Hidden (α : Type*) {n : ℕ} (m : History Bool n) :=
  Observed α (complement m)

instance observedFinite {α : Type*} [Fintype α] :
    {n : ℕ} → (m : History Bool n) → Fintype (Observed α m)
  | 0, true => inferInstanceAs (Fintype α)
  | 0, false => inferInstanceAs (Fintype PUnit)
  | _ + 1, (m, true) =>
    letI : Fintype (Observed α m) := observedFinite m
    inferInstanceAs (Fintype (Observed α m × α))
  | _ + 1, (m, false) => observedFinite m

instance observedNonempty {α : Type*} [Nonempty α] :
    {n : ℕ} → (m : History Bool n) → Nonempty (Observed α m)
  | 0, true => inferInstanceAs (Nonempty α)
  | 0, false => inferInstanceAs (Nonempty PUnit)
  | _ + 1, (m, true) =>
    letI : Nonempty (Observed α m) := observedNonempty m
    inferInstanceAs (Nonempty (Observed α m × α))
  | _ + 1, (m, false) => observedNonempty m

-- Separate the revealed and hidden coordinates.
def split {α : Type*} : {n : ℕ} → (m : History Bool n) →
    History α n ≃ (Observed α m × Hidden α m)
  | 0, true => (Equiv.prodPUnit α).symm
  | 0, false => (Equiv.punitProd α).symm
  | _ + 1, (m, false) => ((split (α := α) m).prodCongr (Equiv.refl α)).trans
      (Equiv.prodAssoc _ _ _)
  | _ + 1, (m, true) =>
      { toFun := fun x => (((split (α := α) m x.1).1, x.2), (split (α := α) m x.1).2)
        invFun := fun x => ((split (α := α) m).symm (x.1.1, x.2), x.1.2)
        left_inv := by intro x; simp
        right_inv := by rintro ⟨⟨x, a⟩, h⟩; simp }

variable {α : Type*} [Fintype α] [Nonempty α] {n : ℕ}

/-- The marginal obtained by summing out hidden coordinates. -/
def observe (p : PositiveLaw (History α n)) (m : History Bool n) :
    PositiveLaw (Observed α m) := leftMarginal (reindexLaw p (split (α := α) m))

@[simp] theorem observe_one (p : PositiveLaw α) : observe (n := 0) p true = p := by
  ext x
  change (∑ _ : PUnit, p.mass x) = p.mass x
  simp

@[simp] theorem observe_pair (p : PositiveLaw (α × α)) : observe (n := 1) p (true, true) = p := by
  ext x
  change (∑ _ : PUnit, p.mass x) = p.mass x
  simp

@[simp] theorem observe_drop (p : PositiveLaw (History α (n + 1))) (m : History Bool n) :
    observe p (m, false) = observe (leftMarginal p) m := by
  ext x
  change (∑ h : Hidden α m × α, p.mass ((split (α := α) m).symm (x, h.1), h.2)) = _
  rw [Fintype.sum_prod_type]
  rfl

@[simp] theorem observe_keep_left (p : PositiveLaw (History α (n + 1))) (m : History Bool n) :
    leftMarginal (observe p (m, true)) = observe (leftMarginal p) m := by
  ext x
  change (∑ a, ∑ h : Hidden α m, p.mass ((split (α := α) m).symm (x, h), a)) =
    ∑ h : Hidden α m, ∑ a, p.mass ((split (α := α) m).symm (x, h), a)
  rw [Finset.sum_comm]

theorem observe_kl_le (p q : PositiveLaw (History α n)) (m : History Bool n) :
    kl (observe p m) (observe q m) ≤ kl p q := by
  have bound := kl_leftMarginal_le (reindexLaw p (split (α := α) m)) (reindexLaw q (split (α := α) m))
  rwa [kl_reindexLaw] at bound

-- The final transition is unchanged when its preceding site is revealed.
theorem observe_append_retained (q : PositiveLaw (History α (n + 1)))
    (k : α → PositiveLaw α) (m : History Bool n) :
    observe (n := n + 2) (appendLaw q (fun x => k (History.last x))) ((m, true), true) =
      appendLaw (observe q (m, true)) (fun x => k x.2) := by
  ext x
  change (∑ h, q.mass ((split (α := α) m).symm (x.1.1, h), x.1.2) * (k x.1.2).mass x.2) =
    (∑ h : Hidden α m, q.mass ((split (α := α) m).symm (x.1.1, h), x.1.2)) *
      (k x.1.2).mass x.2
  rw [← Finset.sum_mul]

variable {A : Type*} [Fintype A] [Nonempty A]

-- Discarding earlier conditioning information can only lower this edge term.
theorem edge_lower (p : PositiveLaw ((A × α) × α)) (q : PositiveLaw (A × α))
    (k : α → PositiveLaw α) :
    kl (leftMarginal p) q + conditionalDivergence (pairMarginal p) k ≤
      kl p (appendLaw q (fun x => k x.2)) := by
  have bound := kl_rightMarginal_le
    (reindexLaw p (Equiv.prodAssoc A α α))
    (reindexLaw (appendLaw (leftMarginal p) (fun x => k x.2)) (Equiv.prodAssoc A α α))
  change kl (pairMarginal p) (pairMarginal (appendLaw (leftMarginal p) (fun x => k x.2))) ≤ _ at bound
  rw [kl_reindexLaw, pairMarginal_appendLaw, kl_chain_rule, kl_chain_rule] at bound
  simp only [leftMarginal_appendLaw, conditionalLaw_appendLaw, leftMarginal_pairMarginal,
    kl_self, zero_add] at bound
  rw [kl_chain_rule p (appendLaw q (fun x => k x.2))]
  simp only [leftMarginal_appendLaw, conditionalLaw_appendLaw]
  simpa only [conditionalDivergence, leftMarginal_pairMarginal] using
    add_le_add (le_refl (kl (leftMarginal p) q)) bound

@[simp] theorem pair_observe (p : PositiveLaw (History α (n + 2))) (m : History Bool n) :
    pairMarginal (observe p ((m, true), true)) = lastPairMarginal p := by
  ext z
  change (∑ x : Observed α m, ∑ h : Hidden α m,
    p.mass (((split (α := α) m).symm (x, h), z.1), z.2)) = _
  rw [← Fintype.sum_prod_type (fun z : Observed α m × Hidden α m =>
    p.mass (((split (α := α) m).symm z, _), _)),
    Equiv.sum_comp (split (α := α) m).symm
      (fun x : History α n => p.mass ((x, z.1), z.2))]
  rfl

-- Only the first-site term and edges with both endpoints revealed are retained.
def retained : {n : ℕ} → PositiveLaw (History α n) → MarkovChain α n → History Bool n → ℝ
  | 0, p, .start q, b => if b then kl p q else 0
  | _ + 1, p, .step q k, (m, b) => retained (leftMarginal p) q m +
      if b && History.last m then conditionalDivergence (lastPairMarginal p) k else 0

theorem retained_le (p : PositiveLaw (History α n)) (q : MarkovChain α n)
    (m : History Bool n) : retained p q m ≤ kl (observe p m) (observe q.law m) := by
  induction q with
  | start q =>
    cases m
    · exact kl_nonneg _ _
    · simp only [retained, ite_true, MarkovChain.law, observe_one]
      exact le_refl _
  | @step n q k ih =>
    rcases m with ⟨m, b⟩
    cases b
    · simp only [retained, Bool.false_and, Bool.false_eq_true, ite_false, add_zero,
        MarkovChain.law, observe_drop, leftMarginal_appendLaw]
      exact ih (leftMarginal p) m
    · have previous := ih (leftMarginal p) m
      change retained (leftMarginal p) q m +
        (if History.last m then conditionalDivergence (lastPairMarginal p) k else 0) ≤ _
      -- A new edge contributes only if the preceding site was also revealed.
      by_cases kept : History.last m = true
      · cases n with
        | zero =>
          change m = true at kept
          subst m
          rw [observe_pair, observe_pair]
          cases q with
          | start initial =>
            change kl (leftMarginal p) initial + conditionalDivergence p k ≤
              kl p (appendLaw initial k)
            simpa only [leftMarginal_appendLaw, conditionalLaw_appendLaw,
              conditionalDivergence] using (kl_chain_rule p (appendLaw initial k)).symm.le
        | succ n =>
          rcases m with ⟨m, b⟩
          change b = true at kept
          subst b
          have edge := edge_lower (observe p ((m, true), true)) (observe q.law (m, true)) k
          simp only [observe_keep_left p (m, true), pair_observe p m] at edge
          rw [← observe_append_retained q.law k m] at edge
          exact (add_le_add previous (le_refl _)).trans edge
      · have monotone := kl_leftMarginal_le (observe p (m, true))
          (observe (MarkovChain.step q k).law (m, true))
        simp only [observe_keep_left, MarkovChain.law, leftMarginal_appendLaw] at monotone
        simpa only [kept, Bool.false_eq_true, ite_false, add_zero, MarkovChain.law]
          using previous.trans monotone

-- Independent reveal decisions, including the empty mask.
def weight (r : ℝ) : {n : ℕ} → History Bool n → ℝ
  | 0, b => if b then r else 1 - r
  | _ + 1, (m, b) => weight r m * if b then r else 1 - r

theorem weight_nonneg (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1) (m : History Bool n) :
    0 ≤ weight r m := by
  induction n with
  | zero => cases m <;> simp [weight, hr, hr1]
  | succ n ih =>
    exact mul_nonneg (ih m.1) (by cases m.2 <;> simp [hr, hr1])

theorem weight_total (r : ℝ) (n : ℕ) : (∑ m : History Bool n, weight r m) = 1 := by
  induction n with
  | zero => simp [weight]
  | succ n ih => simp [weight, Fintype.sum_prod_type, ← mul_add, ih]

theorem weight_last (r : ℝ) (n : ℕ) :
    (∑ m : History Bool n, if History.last m then weight r m else 0) = r := by
  cases n with
  | zero => simp [weight, History.last]
  | succ n => simp [weight, History.last, Fintype.sum_prod_type, ← Finset.sum_mul, weight_total]

-- The first term is retained with probability r; each edge with probability r².
theorem retained_average_lower (p : PositiveLaw (History α n)) (q : MarkovChain α n)
    (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1) :
    r ^ 2 * kl (markovProjection p) q.law ≤
      ∑ m, weight r m * retained p q m := by
  induction q with
  | start q =>
    change r ^ 2 * kl p q ≤ ∑ m : Bool, weight (n := 0) r m * retained p (.start q) m
    simp only [Fintype.sum_bool, weight, retained, Bool.false_eq_true, ite_false,
      ite_true, mul_zero]
    nlinarith only [mul_nonneg (mul_nonneg hr (sub_nonneg.mpr hr1)) (kl_nonneg p q)]
  | @step n q k ih =>
    let B := conditionalDivergence (lastPairMarginal p) k
    have average : (∑ m, weight r m * retained p (q.step k) m) =
        (∑ m, weight r m * retained (leftMarginal p) q m) + r ^ 2 * B := by
      change (∑ m : History Bool n × Bool, _) = _
      rw [Fintype.sum_prod_type]
      have next (m : History Bool n) :
          (∑ b : Bool, weight (n := n + 1) r (m, b) * retained p (q.step k) (m, b)) =
          weight r m * retained (leftMarginal p) q m +
            r * (if History.last m then weight r m else 0) * B := by
        cases h : History.last m <;> simp [weight, retained, h, B] <;> ring
      simp_rw [next, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, weight_last]
      ring
    rw [average, projection_kl_step, mul_add]
    exact add_le_add (ih (leftMarginal p)) (le_refl _)

/-- Average the marginal divergence over all Bernoulli masks. -/
def revealKL (r : ℝ) (p q : PositiveLaw (History α n)) : ℝ :=
  ∑ m : History Bool n, weight r m * kl (observe p m) (observe q m)

/-- Bernoulli attenuation for arbitrary positive data and a Markov reference. -/
theorem projected_attenuation (p : PositiveLaw (History α n)) (q : MarkovChain α n)
    (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1) :
    r ^ 2 * kl (markovProjection p) q.law ≤ revealKL r p q.law := by
  apply (retained_average_lower p q r hr hr1).trans
  exact Finset.sum_le_sum (fun m _ =>
    mul_le_mul_of_nonneg_left (retained_le p q m) (weight_nonneg r hr hr1 m))

/-- Marginalization bounds each summand, and the mask weights sum to one. -/
theorem revealKL_le (p q : PositiveLaw (History α n))
    (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1) : revealKL r p q ≤ kl p q := by
  calc
    revealKL r p q ≤ ∑ m : History Bool n, weight r m * kl p q :=
      Finset.sum_le_sum (fun m _ =>
        mul_le_mul_of_nonneg_left (observe_kl_le p q m) (weight_nonneg r hr hr1 m))
    _ = kl p q := by rw [← Finset.sum_mul, weight_total, one_mul]

/-- Attenuation bounds for any nonempty finite Markov chain. -/
theorem attenuation (p q : MarkovChain α n) (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1) :
    r ^ 2 * kl p.law q.law ≤ revealKL r p.law q.law ∧
      revealKL r p.law q.law ≤ kl p.law q.law := by
  have lower := projected_attenuation p.law q r hr hr1
  rw [markovProjection_law] at lower
  exact ⟨lower, revealKL_le p.law q.law r hr hr1⟩

-- For two sites, expand the sum over the four masks.
theorem revealKL_pair (p q : PositiveLaw (α × α)) (r : ℝ) :
    revealKL (n := 1) r p q =
      r * (1 - r) * (kl (leftMarginal p) (leftMarginal q) +
        kl (rightMarginal p) (rightMarginal q)) + r ^ 2 * kl p q := by
  have total (s : PositiveLaw (α × α)) : (∑ a, ∑ b, s.mass (a, b)) = 1 := by
    rw [← Fintype.sum_prod_type]
    exact s.total
  simp [revealKL, weight, observe, split, reindexLaw, kl,
    leftMarginal_mass, rightMarginal_mass, Fintype.sum_prod_type, Observed, Hidden,
    complement, Bool.not, total]
  ring

end
end Bernoulli
end JointDiscreteDiffusion
