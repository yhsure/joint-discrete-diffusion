![Joint Discrete Diffusion](https://huggingface.co/yhsure/joint-discrete-diffusion/resolve/main/assets/banner.png)

[Paper (ICLR 2027)](https://arxiv.org/abs/2612.29437) ·
[Code](https://github.com/yhsure/joint-discrete-diffusion) ·
[Checkpoints (Hugging Face)](https://huggingface.co/yhsure/joint-discrete-diffusion) ·
[Lean 4 proofs](https://github.com/yhsure/joint-discrete-diffusion/tree/main/lean)

**Joint discrete diffusion (JoDD)** adds a lightweight (~100k-parameter) linear-chain conditional random field (CRF) head to a frozen discrete diffusion language model to sample missing tokens jointly with exact full-vocabulary normalization, marginalization, and sampling.

Standard discrete diffusion decoders sample each token independently within a step: if *the cat meows* and *the dog barks* are both plausible continuations, independent draws produce *the cat barks* just as often. JoDD couples neighboring tokens through low-rank contextual pair factors and trains with a **reveal-all** objective that scores all missing tokens at once, so a single head works across decoding budgets.

![Generation time and Qwen negative log-likelihood on iLLaDA, Dream, MDLM, and Duo](https://huggingface.co/yhsure/joint-discrete-diffusion/resolve/main/assets/frontiers.png)

A single ~100k-parameter head outperforms native decoding in half the steps (1.84–1.91× throughput) across iLLaDA 8B, Dream 7B, SDLLM-MDLM 1.7B, and SDLLM-Duo 1.7B. A shared rank-64 head extends these gains to math (GSM8K) and code (MBPP), matching finetuned accuracy roughly 1.2× faster.

Requires Python 3.10+ and PyTorch 2.4+.

```bash
pip install joint-diffusion
```

## Quick start

Run a self-contained CPU example with random weights (`-1` marks a missing token):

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

Load a pretrained frozen-backbone head directly from [Hugging Face](https://huggingface.co/yhsure/joint-discrete-diffusion):

```python
import torch
from huggingface_hub import hf_hub_download
from joint_diffusion import JointHead

path = hf_hub_download("yhsure/joint-discrete-diffusion", "illada.safetensors")
head = JointHead.from_pretrained(path, projection.weight)  # backbone lm_head.weight

logits = projection(hidden).float()
logits[..., mask_id] = -torch.inf
joint = head(logits, hidden, fixed=current.masked_fill(current == mask_id, -1))
tokens = joint.sample()
```

See the [examples guide](https://github.com/yhsure/joint-discrete-diffusion/blob/main/examples/README.md) for end-to-end generation with iLLaDA 8B, Dream 7B, SDLLM-MDLM, SDLLM-Duo, shared math/code/text checkpoints, and training a head with the reveal-all objective.

## How it works

![Rank-17 factorization of the pair factor K_i into [1, A], diagonal interaction strength, and [1, B]^T](https://huggingface.co/yhsure/joint-discrete-diffusion/resolve/main/assets/pair_factor.png)

JoDD multiplies the backbone's per-token probabilities by low-rank pairwise compatibility factors between adjacent positions, built from nonnegative ReLU features of the frozen output embeddings and a scalar contextual gate at each edge. Factoring the pair matrix into *V* × (*ρ* + 1) matrices enables exact dynamic programming for normalization, marginalization, and joint sampling in *O*(*LV*) time instead of *O*(*LV*²).

## Pretrained checkpoints

All checkpoints are hosted on [Hugging Face](https://huggingface.co/yhsure/joint-discrete-diffusion) and [GitHub Releases](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.1):

| File | Backbone | Task | Rank | Parameters | Size |
| --- | --- | --- | ---: | ---: | ---: |
| `illada.safetensors` | [iLLaDA-8B-Base](https://huggingface.co/GSAI-ML/iLLaDA-8B-Base) | Text (frozen backbone) | 16 | 135,234 | 542 KB |
| `dream.safetensors` | [Dream-v0-Base-7B](https://huggingface.co/Dream-org/Dream-v0-Base-7B) | Text (frozen backbone) | 16 | 118,338 | 474 KB |
| `mdlm.safetensors` | [SDLLM-MDLM-1.7B-Base](https://huggingface.co/nvidia/SDLLM-MDLM-1.7B-Base) | Text (frozen backbone) | 16 | 71,874 | 288 KB |
| `duo.safetensors` | [SDLLM-Duo-1.7B-Base](https://huggingface.co/nvidia/SDLLM-Duo-1.7B-Base) | Text (frozen backbone) | 16 | 71,874 | 288 KB |
| `shared-{1,2,3}.safetensors` | [iLLaDA-8B-Base](https://huggingface.co/GSAI-ML/iLLaDA-8B-Base) | Text, GSM8K, MBPP (3 seeds) | 64 | 528,642 | 2.1 MB |

## Human preference

In a blinded text-arena study on iLLaDA 8B (16 reviewers, 320 pairs), reviewers strongly prefer frozen-backbone JoDD over a 1.7× slower finetuned iLLaDA (69%) and competing joint baselines (86–88% at matched runtime).

![Overall and pairwise human preferences and generation times](https://huggingface.co/yhsure/joint-discrete-diffusion/resolve/main/assets/human_preference.png)

## Citation

Accepted at **ICLR 2027** ([arXiv:2612.29437](https://arxiv.org/abs/2612.29437)).

```bibtex
@inproceedings{bjerregaard2027jodd,
  title         = {Joint Discrete Diffusion},
  author        = {Bjerregaard, Andreas and Winther, Ole},
  booktitle     = {International Conference on Learning Representations (ICLR)},
  year          = {2027},
  eprint        = {2612.29437},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.29437}
}
```
