![Joint Discrete Diffusion](paper/banner.png)

<!-- Banner rendered with the BEND2 adaptation of React Bits' Grainient and Newsreader.
https://github.com/MachineLearningLifeScience/BEND2/blob/main/website/src/hero-flux.js
https://reactbits.dev/backgrounds/grainient -->

**Joint discrete diffusion (JoDD)** adds a lightweight (~100k-parameter) linear-chain [conditional random field (CRF)](src/joint_diffusion/head.py) to a frozen discrete diffusion language model to sample missing tokens jointly with exact full-vocabulary normalization, marginalization, and [sampling](src/joint_diffusion/chain.py).

Standard discrete diffusion decoders sample each token independently within a step: if *the cat meows* and *the dog barks* are both plausible continuations, independent draws produce *the cat barks* just as often. JoDD couples neighboring tokens through low-rank contextual pair factors and trains with a **reveal-all** objective that scores all missing tokens at once, so a single head works across decoding budgets.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="paper/frontiers-dark.png">
  <img src="paper/frontiers.png" alt="Generation time and Qwen negative log-likelihood on iLLaDA, Dream, MDLM and Duo">
</picture>

**Text generation.** A single ~100k-parameter head outperforms native decoding in half the steps ([1.9× throughput](paper/data/throughput.csv)) across all four frozen backbones, and a shared head extends these gains to math and code (~1.2× faster at matched accuracy). See [our ICLR 2027 paper](https://arxiv.org/abs/2612.29437).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="paper/pair_factor-dark.png">
  <img src="paper/pair_factor.png" alt="The cat row and meow column interact through a diagonal matrix with one constant and 16 learned features.">
</picture>

JoDD multiplies the backbone's factorized per-token probabilities $u_i$ by low-rank pairwise compatibility factors $K_i$ between adjacent positions:

$$
\begin{aligned}
p_\theta(x \mid z) &\propto \underbrace{\prod_{i=1}^{L} u_i(x_i; z)}_{\text{backbone marginals}} \underbrace{\prod_{i=1}^{L-1} K_i(x_i, x_{i+1}; z)}_{\text{pairwise factors}}, \\
K_i(c, d; z) &= 1 + \rho\,\eta_i(z) \sum_{a=1}^{\rho} A_a(c) B_a(d)
\end{aligned}
$$

Here $A(c), B(d) \in \mathbb{R}_{\ge 0}^{\rho}$ are ReLU features of the frozen output embeddings (orange) and $\eta_i(z) > 0$ is a scalar contextual gate. Factoring $K_i$ into $V \times (\rho+1)$ matrices allows exact dynamic programming for normalization, marginalization, and sampling in $O(LV)$ instead of $O(LV^2)$ ([`head.py`](src/joint_diffusion/head.py), [`chain.py`](src/joint_diffusion/chain.py), [`_triton.py`](src/joint_diffusion/_triton.py)).

## Human preference

In a blinded text-arena study on iLLaDA 8B (16 reviewers, 320 pairs), reviewers strongly prefer frozen-backbone JoDD over both a 1.7× slower finetuned iLLaDA (69% preference) and competing joint baselines (86–88% at matched runtime).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="paper/human_preference-dark.png">
  <img src="paper/human_preference.png" alt="Overall and pairwise human preferences and generation times">
</picture>

## Usage

Requires Python 3.10+ and PyTorch 2.4+.

```bash
pip install joint-diffusion
```

Quick CPU example with random weights (`-1` marks a missing token):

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

From a clone of this repository, generate with [iLLaDA 8B](examples/illada.py) on a BF16 GPU:

```bash
python -m pip install '.[examples]'
curl -LO https://github.com/yhsure/joint-discrete-diffusion/releases/download/v1.0.1/illada.safetensors
python examples/illada.py "The largest planet in our solar system is"
```

See [examples/](examples/) for Dream, SDLLM-MDLM, SDLLM-Duo, shared math/code/text checkpoints, and [training a head](examples/train.py) with the reveal-all objective.

## Citation

Accepted at **ICLR 2027** ([arXiv:2612.29437](https://arxiv.org/abs/2612.29437)). If you use this code or paper, please cite:

```bibtex
@inproceedings{bjerregaard2027jodd,
  title     = {Joint Discrete Diffusion},
  author    = {Bjerregaard, Andreas and Winther, Ole},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  eprint    = {2612.29437},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2612.29437}
}
```

[Paper](https://arxiv.org/abs/2612.29437) · [Examples](examples/) · [PyPI](https://pypi.org/project/joint-diffusion/) · [Hugging Face](https://huggingface.co/yhsure/joint-discrete-diffusion) · [Checkpoints](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.1) · [Figures & data](paper/) · [Lean 4 proofs](lean/) · [Citation](CITATION.cff) · [MIT license](LICENSE.md)
