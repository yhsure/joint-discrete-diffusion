![Joint Discrete Diffusion](paper/banner.png)

<!-- Banner rendered with the BEND2 adaptation of React Bits' Grainient and Newsreader.
https://github.com/MachineLearningLifeScience/BEND2/blob/main/website/src/hero-flux.js
https://reactbits.dev/backgrounds/grainient -->

Suppose our training set contains *the cat meows* and *the dog barks* in
equal numbers. If we mask the last two words and sample them independently,
we get *the cat barks* as often as *the cat meows*.

Joint discrete diffusion (JoDD) adds a small [conditional random field
(CRF)](src/joint_diffusion/head.py) to a frozen diffusion language model.
The CRF scores neighboring tokens so we can [sample them together](src/joint_diffusion/chain.py)
at each denoising step.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="paper/pair_factor-dark.png">
  <img src="paper/pair_factor.png" alt="The cat row and meow column interact through a diagonal matrix with one constant and 16 learned features.">
</picture>

To score *cat* followed by *meow*, we multiply the highlighted row, the
middle matrix and the highlighted column. With 16 learned features (orange)
and one constant (blue), we can do this without storing a score for every
pair of tokens.

## Text generation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="paper/frontiers-dark.png">
  <img src="paper/frontiers.png" alt="Generation time and Qwen negative log-likelihood on iLLaDA, Dream, MDLM and Duo">
</picture>

We used the same CRF for joint sampling (orange) and independent sampling
from its marginals (blue). With half as many model calls as Native, joint
sampling gave [1.84–1.91× the throughput](paper/data/throughput.csv) and
lower mean negative log-likelihood (NLL) on all four models.

## Human preference

In a blind study, 16 people compared 320 pairs of iLLaDA continuations.
At matched generation time, joint sampling scored 79% against Finetuned
Native, 88% against CoDD and 86% against Tensor train, counting ties as half
a win. Reviewers preferred Finetuned Native when it took 3.2× as long.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="paper/human_preference-dark.png">
  <img src="paper/human_preference.png" alt="Overall and pairwise preferences, and the effect of omitting each reviewer in turn">
</picture>

## Usage

Requires Python 3.10+ and PyTorch.

```bash
python -m pip install git+https://github.com/yhsure/joint-discrete-diffusion.git@v1.0.1
```

This CPU example uses random weights. `-1` marks a missing token.

```python
import torch
from joint_diffusion import JointHead

torch.manual_seed(0)
head = JointHead(torch.randn(64, 16))  # 64 tokens, 16 dimensions
logits = torch.randn(1, 4, 64)
hidden = torch.randn(1, 4, 16)
fixed = torch.tensor([[7, -1, -1, 9]])

joint = head(logits, hidden, fixed=fixed)
tokens = joint.sample()
print(tokens)
print(joint.log_prob(tokens))
print(joint.marginals().shape)
```

The [iLLaDA example](examples/illada.py) requires a BF16 GPU and the
[GitHub CLI](https://cli.github.com/). Run it from the repository root.
It downloads the backbone from Hugging Face and runs its custom code.

```bash
python -m pip install '.[examples]'
gh release download v1.0.1 -p illada.safetensors
python examples/illada.py "The largest planet in our solar system is"
```

[Training and examples](examples/) · [Checkpoints](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.1) · [Figures and data](paper/) · [Lean proofs](lean/) · [MIT license](LICENSE.md)
