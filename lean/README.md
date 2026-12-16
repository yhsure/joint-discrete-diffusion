# Joint discrete diffusion in Lean

The proofs use finite alphabets and strictly positive probability laws.
Start with [the binary example](JointDiscreteDiffusion/Examples.lean).
It shows why observing each token independently with probability `r`
can retain exactly `r²` of the joint KL divergence. Each token alone is
uniform, so only revealing both tokens distinguishes the two laws.

## Check the proofs

Lean and mathlib are pinned to `v4.34.1`. With [elan](https://github.com/leanprover/elan)
installed, run these commands from this directory. The first downloads the
precompiled mathlib dependencies used here.

```sh
lake exe cache get Mathlib.Analysis.SpecialFunctions.Log.Basic Mathlib.Algebra.BigOperators.Field
lake build
lake env lean Audit.lean
```

[Audit.lean](Audit.lean) checks transitive axiom dependencies, including private
helpers. It permits only `propext`, `Classical.choice`, and `Quot.sound`.

## Where to look

| File | Main results |
| --- | --- |
| [Examples](JointDiscreteDiffusion/Examples.lean) | `binaryHead_eq_binaryPair` constructs a rank-16 directional ReLU head for every `0 < δ < 1` and `0 < γ < δ²`. `quadratic_coefficient_optimal` proves sharpness with fixed features and two different gates. |
| [Attenuation](JointDiscreteDiffusion/Attenuation.lean) | `Bernoulli.attenuation` bounds expected marginal KL for Markov chains. `Bernoulli.projected_attenuation` extends the lower bound via Markov projection. |
| [Chains](JointDiscreteDiffusion/Chains.lean) | `MarkovChain.factorization_gap` and `markovProjection_kl_decomposition` quantify the cost of dropping dependencies. |
| [FiniteProbability](JointDiscreteDiffusion/FiniteProbability.lean) | `PositiveLaw` provides finite probability tables, marginals, conditionals, and KL identities. |
| [GenerativeProcess](JointDiscreteDiffusion/GenerativeProcess.lean) | `Reveal.outputLaw` defines the normalized text distribution. `Reveal.reveal_elbo` bounds its log likelihood. |
| [CRFInference](JointDiscreteDiffusion/CRFInference.lean) | `transferPartition_exact`, `subset_marginal`, and `sample_exact` verify exact inference and sampling. |
