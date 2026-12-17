# Examples

From the repository root, run `python -m pip install .`. The [binary
example](binary.py) runs on CPU without a checkpoint.

```bash
python examples/binary.py
```

Each token has a 50% chance of being 1, but the two agree 90% of the time.
The [Lean proof](../lean/JointDiscreteDiffusion/Examples.lean) gives the
corresponding joint distribution.

## Generate with iLLaDA

Use a BF16 GPU. The script downloads [iLLaDA-8B-Base](https://huggingface.co/GSAI-ML/iLLaDA-8B-Base)
unless you pass `--model /path/to/snapshot`. Use a trusted snapshot since
the model runs its own Python code.

```bash
python -m pip install '.[examples]'
curl -LO https://github.com/yhsure/joint-discrete-diffusion/releases/download/v1.0.1/illada.safetensors
python examples/illada.py "It was a bright cold day in April," --length 128 --steps 16
```

[Generation](illada.py) starts with a masked continuation. With *k* steps
left, we draw the missing tokens jointly and reveal each with probability
1/*k*. Revealed tokens stay fixed.

### Shared model for text, math, and code

We trained a single head and two stages of LoRA adapters per run. Download
all three files from the same run (1, 2, or 3). The script merges the adapters
in order and uses the text sampler above. The paper averages scores across runs.

```bash
curl -LO https://github.com/yhsure/joint-discrete-diffusion/releases/download/v1.0.1/shared-2.safetensors
curl -LO https://github.com/yhsure/joint-discrete-diffusion/releases/download/v1.0.1/shared-2-stage1.safetensors
curl -LO https://github.com/yhsure/joint-discrete-diffusion/releases/download/v1.0.1/shared-2-stage2.safetensors
python examples/illada.py "The first step is" --head shared-2.safetensors
```

## Train an iLLaDA head

[train.py](train.py) freezes iLLaDA and trains the head on 160-token
passages. We keep the first 32 tokens as a prefix and mask a random subset
of the remaining 128. The loss is the joint negative log probability of the
missing tokens divided by their count. This example uses a batch size of
four and a constant learning rate.

```bash
python examples/train.py corpus.txt --steps 100 --output trained.safetensors
python examples/illada.py "The first step is" --head trained.safetensors
```

## Load a trained head

Download the matching file from [the release](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.1).
Use the full output projection matrix, including any extra vocabulary rows.
The hidden state is the input to that projection. The backbones and tokenizers
have their own licenses, linked on the model pages below.

| Backbone | File | Projection | Mask ID | Chain length |
| --- | --- | --- | ---: | ---: |
| [iLLaDA](https://huggingface.co/GSAI-ML/iLLaDA-8B-Base) | `illada.safetensors` | `lm_head` | 5 | 32 |
| [Dream](https://huggingface.co/Dream-org/Dream-v0-Base-7B) | `dream.safetensors` | `lm_head` | 151666 | 32 |
| [SDLLM-MDLM](https://huggingface.co/nvidia/SDLLM-MDLM-1.7B-Base) | `mdlm.safetensors` | `output_layer.linear` | 3 | 16 |
| [SDLLM-Duo](https://huggingface.co/nvidia/SDLLM-Duo-1.7B-Base) | `duo.safetensors` | `output_layer.linear` | 3 | 16 |

For absorbing-mask models, slice off the prefix after the backbone pass.
For Dream first align the full hidden sequence using
`torch.cat([h[:, :1], h[:, :-1]], dim=1)` and project the shifted states.

```python
from joint_diffusion import JointHead

head = JointHead.from_pretrained(path, projection.weight)
logits = projection(hidden).float()
logits[..., mask_id] = -torch.inf
joint = head(logits, hidden, fixed=current.masked_fill(current == mask_id, -1))
proposal = joint.sample()
```

`joint.log_prob(target, observed=mask)` scores only the selected tokens,
summing over the rest. Use a boolean mask shaped like `current`.
`joint.marginals()` gives each token's exact distribution.

Duo uses uniform noise. Condition the backbone on `sigma = -log(alpha_t)`
and use [duo_step](duo.py) on the suffix. This function applies the corruption
likelihood once, draws a clean sequence, and samples the reverse transition.
The paper uses `alpha_i = 1 - 0.999 * (1 - i / steps)` for `i = 0, …, steps`.
