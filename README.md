![Joint Discrete Diffusion](paper/banner.png)

<!-- Banner rendered with the BEND2 adaptation of React Bits' Grainient and Newsreader.
https://github.com/MachineLearningLifeScience/BEND2/blob/main/website/src/hero-flux.js
https://reactbits.dev/backgrounds/grainient -->

Suppose our training set contains *the cat meows* and *the dog barks* in
equal numbers. If we mask the last two words and sample them independently,
we get *the cat barks* as often as *the cat meows*.

We train a small [conditional random field](src/joint_diffusion/head.py) on top
of a frozen diffusion language model so we can [sample the missing tokens
jointly](src/joint_diffusion/chain.py) at each step.

![Generation time and Qwen negative log-likelihood on iLLaDA, Dream, MDLM and Duo](paper/frontiers.png)

We used the same CRF for joint sampling (orange) and independent sampling
from its marginals (blue). With half as many model calls as Native, joint
sampling gave [1.84–1.91× the throughput](paper/data/throughput.csv) and
lower mean NLL on all four models.

## Human preference

In a blind study, 16 people compared 320 pairs of iLLaDA continuations.
At matched generation time, joint sampling scored 79% against finetuned
Native, 88% against CoDD and 86% against Tensor train, counting ties as half
a win. Reviewers preferred Native when it took 3.2× as long.

![Overall and pairwise preferences, with each reviewer omitted in turn](paper/human_preference.png)

## Usage

Requires Python 3.10+ and PyTorch.

```bash
python -m pip install git+https://github.com/yhsure/joint-discrete-diffusion.git@v1.0.0
```

<details>
<summary>Sample two missing tokens on CPU</summary>

This example uses random weights. `-1` marks a missing token.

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

</details>

The [iLLaDA example](examples/illada.py) requires a BF16 GPU and the
[GitHub CLI](https://cli.github.com/). Run it from the repository root.
It downloads the backbone from Hugging Face and runs its custom code.

```bash
python -m pip install '.[examples]'
gh release download v1.0.0 -p illada.safetensors
python examples/illada.py "The largest planet in our solar system is"
```

[Training and examples](examples/) · [Checkpoints](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.0) · [Figures and data](paper/) · [Lean proofs](lean/) · [Usage terms](LICENSE.md)
