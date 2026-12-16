# Joint Discrete Diffusion

[Examples](examples/) · [Checkpoints](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.0) · [Figures and data](paper/) · [Lean proofs](lean/)

A diffusion language model predicts a distribution for each token. **Joint Discrete
Diffusion** connects neighboring predictions with a small conditional random field
(CRF). One backbone call gives a joint draw, exact token marginals and the log
probability of any subset of tokens.

![Generation time versus Qwen NLL for iLLaDA, Dream, MDLM and Duo, with Native and independent marginal baselines](paper/frontiers.png)

At half the backbone calls, joint sampling achieved [1.84–1.91× the throughput of
Native](paper/data/throughput.csv) and lower mean NLL on all four backbones.
The orange and blue curves use the same head. Only the orange curve samples
tokens jointly.

## Install

Use Python 3.10+ and a PyTorch build for your hardware. From a checkout,
run `python -m pip install .`. To install directly from GitHub, run

```bash
python -m pip install git+https://github.com/yhsure/joint-discrete-diffusion.git@v1.0.0
```

## Try it on CPU

This example uses a tiny random head and requires no model download. Positions marked `-1` are unknown.

```python
import torch
from joint_diffusion import JointHead

torch.manual_seed(0)
head = JointHead(torch.randn(64, 16))  # output projection, [vocab, hidden size]
logits = torch.randn(1, 4, 64)
hidden = torch.randn(1, 4, 16)
fixed = torch.tensor([[7, -1, -1, 9]])

joint = head(logits, hidden, fixed=fixed)
tokens = joint.sample()
print(tokens)  # first and last tokens stay fixed
print(joint.log_prob(tokens))  # one log probability per sequence
print(joint.marginals().shape)  # [1, 4, 64]
```

For a worked example, [two fair binary tokens](examples/binary.py) agree 90% of
the time. Sampling their marginals independently would give 50%.

## Generate with iLLaDA

From a checkout, use a BF16 GPU and the [GitHub CLI](https://cli.github.com/).
The example downloads the pinned iLLaDA-8B-Base backbone and runs its custom
model code. The trained head is 542 KB.

```bash
python -m pip install '.[examples]'
gh release download v1.0.0 -p illada.safetensors
python examples/illada.py "The largest planet in our solar system is"
```

See [examples](examples/) to train a head, load the shared text, math and code
model, or connect Dream, MDLM and Duo.

## Human preference

![Blinded comparisons of iLLaDA continuations at matched and longer generation times](paper/human_preference.png)

In 320 blinded comparisons, 16 reviewers judged pairs of iLLaDA continuations.
At matched generation time, joint sampling scored 79% against finetuned Native,
88% against CoDD and 86% against Tensor train. At 3.2× the generation time,
finetuned Native won the comparison. [Ties count as half a win.](paper/data/human_preference.csv)

## Code map

- [Head](src/joint_diffusion/head.py) builds directional ReLU features and a contextual gate.
- [Chain](src/joint_diffusion/chain.py) implements sum-product inference and joint sampling.
- [Tests](tests/test_joint.py) check probabilities and gradients against enumeration.
  Run `python -m pip install '.[test]'` and `python -m pytest`.

[Usage terms](LICENSE.md)
