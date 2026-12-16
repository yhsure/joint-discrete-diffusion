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

Across four frozen backbones (iLLaDA 8B, Dream 7B, SDLLM-MDLM 1.7B, and SDLLM-Duo 1.7B), a single 72k–135k-parameter CRF head outperforms native decoding in half the steps ([1.84–1.91× throughput](paper/data/throughput.csv)), even at matched token entropy. A single shared rank-64 head with LoRA adapters extends these gains to math (GSM8K) and code (MBPP), matching finetuned accuracy roughly 1.2× faster. Full results and ablations are in the [paper (arXiv, coming soon)](#citation).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="paper/pair_factor-dark.png">
  <img src="paper/pair_factor.png" alt="The cat row and meow column interact through a diagonal matrix with one constant and 16 learned features.">
</picture>

To score *cat* followed by *meow*, we multiply the highlighted row, the diagonal interaction matrix, and the highlighted column. Each pairwise factor combines a constant channel (blue) with 16 learned directional ReLU features built from the backbone's frozen output embeddings (orange), scaled by a single contextual gate predicted from the backbone hidden state. This avoids materializing a vocabulary-by-vocabulary transition table, so exact sum–product normalization, marginalization, and joint sampling stay linear in sequence length and vocabulary size ([`head.py`](src/joint_diffusion/head.py), [`chain.py`](src/joint_diffusion/chain.py), with a fused [Triton sampler](src/joint_diffusion/_triton.py) on GPU).

## Human preference

In a blind text-arena study on iLLaDA 8B, 16 reviewers compared 320 pairs of continuations. Counting ties as half a win, reviewers preferred frozen-backbone JoDD over every baseline at matched runtime (79% against Finetuned Native, 88% against CoDD, and 86% against Tensor train), and still preferred JoDD 69% of the time against Finetuned Native running 1.7× slower.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="paper/human_preference-dark.png">
  <img src="paper/human_preference.png" alt="Overall and pairwise human preferences and generation times">
</picture>

## Usage

Requires Python 3.10+ and PyTorch 2.4+.

```bash
python -m pip install git+https://github.com/yhsure/joint-discrete-diffusion.git@v1.0.1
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

To generate with [iLLaDA 8B](examples/illada.py) on a BF16 GPU using the [GitHub CLI](https://cli.github.com/):

```bash
python -m pip install '.[examples]'
gh release download v1.0.1 -p illada.safetensors
python examples/illada.py "The largest planet in our solar system is"
```

See [examples/](examples/) for Dream, SDLLM-MDLM, SDLLM-Duo, shared math/code/text checkpoints, and [training a head](examples/train.py) with the reveal-all objective.

## Formal proofs (Lean 4)

The [`lean/`](lean/) directory contains Lean 4 proofs (pinned to `v4.34.1` and checked against standard axioms only via [`Audit.lean`](lean/Audit.lean)) of the reveal-order ELBO, exact low-rank CRF normalization, marginalization, and sampling, the $r^2$ attenuation bound under partial reveals (including the non-Markov projection bound), and sharpness inside our rank-16 directional ReLU head.

## Citation

Preprint link coming soon. If you use this code or paper, please cite:

```bibtex
@article{bjerregaard2026jodd,
  title   = {Joint Discrete Diffusion},
  author  = {Bjerregaard, Andreas and Winther, Ole},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

[Examples](examples/) · [Checkpoints](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.1) · [Figures & data](paper/) · [Lean 4 proofs](lean/) · [Citation](CITATION.cff) · [MIT license](LICENSE.md)
