# Using the joint head

Run the commands below from the repository root. Start with `python -m pip install .`
and `python examples/binary.py` for a CPU example with no downloads.

## iLLaDA on one GPU

Install PyTorch for your GPU, then run the following. The model comes from
[the pinned iLLaDA release](https://huggingface.co/GSAI-ML/iLLaDA-8B-Base/tree/a1b5b5f8a31a3854a46205ee584178c04b45ec9a).
Pass `--model /path/to/snapshot` to reuse a local copy. Only use trusted
snapshots since the model loads custom Python code.

```bash
python -m pip install '.[examples]'
gh release download v1.0.0 -p illada.safetensors -p SHA256SUMS
sha256sum --check --ignore-missing SHA256SUMS
python examples/illada.py "It was a bright cold day in April," --length 128 --steps 16
```

[Generation](illada.py) starts from masks. With *k* steps remaining it samples
the whole continuation jointly, then reveals each remaining mask with
probability 1/*k*. Visible tokens remain fixed.

For the shared model, download one run's head and both LoRA stages. The example
merges the stages in order on a fresh BF16 backbone. Choose run 1, 2 or 3.
The paper averages scores across runs. This command uses the same text reveal
schedule as above. Task-specific benchmark evaluation is separate.

```bash
gh release download v1.0.0 -p 'shared-2*.safetensors'
python examples/illada.py "The first step is" --head shared-2.safetensors
```

### Train on your own text

[Training](train.py) keeps the backbone frozen. Each example uses a 32-token
prefix and a 128-token continuation. We randomly mask part of the continuation
and minimize its joint negative log probability per missing token. This short
single-GPU example uses constant learning rate and a batch of four.

```bash
python examples/train.py corpus.txt --steps 100 --output trained.safetensors
python examples/illada.py "The first step is" --head trained.safetensors
```

## Bring a backbone

Download the matching file from [the release](https://github.com/yhsure/joint-discrete-diffusion/releases/tag/v1.0.0).
Use the exact model revision linked below. The projection is the full weight
matrix, including any extra vocabulary rows. Use its input as the hidden state.

| Backbone | File | Projection | Mask ID | Chain length |
| --- | --- | --- | ---: | ---: |
| [iLLaDA](https://huggingface.co/GSAI-ML/iLLaDA-8B-Base/tree/a1b5b5f8a31a3854a46205ee584178c04b45ec9a) | `illada.safetensors` | `lm_head` | 5 | 32 |
| [Dream](https://huggingface.co/Dream-org/Dream-v0-Base-7B/tree/6572adb5535263e4d1a337b56942ba48b6dee2a9) | `dream.safetensors` | `lm_head` | 151666 | 32 |
| [SDLLM-MDLM](https://huggingface.co/nvidia/SDLLM-MDLM-1.7B-Base/tree/4007e0b2a23465a31adf282d843a61172932af2a) | `mdlm.safetensors` | `output_layer.linear` | 3 | 16 |
| [SDLLM-Duo](https://huggingface.co/nvidia/SDLLM-Duo-1.7B-Base/tree/a5d1368dd6129f050f8819541822260681bb494b) | `duo.safetensors` | `output_layer.linear` | 3 | 16 |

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
likelihood once, draws a clean sequence and samples the reverse channel.
The paper uses `alpha_i = 1 - 0.999 * (1 - i / steps)` for `i = 0, …, steps`.
