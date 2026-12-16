# Paper figures

[All 14 figures in paper order](figures.pdf) · [Pair factor](pair_factor.png) · [Generation frontiers](frontiers.png) · [Human preference](human_preference.png)

We trained a CRF with 16 learned ReLU features for each frozen backbone.
The [throughput comparison](data/throughput.csv) uses 16 calls for joint
sampling and 32 for Native on iLLaDA, Dream and MDLM. On Duo we used 64 and
128 calls, respectively. All timings use batches of eight continuations.

## Replot the Qwen and GPT-2 frontiers

From the repository root, run

```bash
python -m pip install "matplotlib>=3.6"
python paper/plot.py
```

The script reads [frontiers.csv](data/frontiers.csv) and writes
`frontiers-qwen.png` and `frontiers-gpt2.png` using Matplotlib's default font.
No model weights or GPU are needed.

## Figure data

| PDF page | Figure and source |
| --- | --- |
| 1 | [Denoising steps](data/frontiers.csv) · [Throughput](data/throughput.csv) |
| 2 | [Generation time and Qwen NLL](data/frontiers.csv) |
| 3 | [Pair factor](pair_factor.png) · [CRF head](../src/joint_diffusion/head.py) |
| 4 | [Matched entropy](data/entropy_matched.csv) |
| 5 | [GSM8K, MBPP and text continuation on shared iLLaDA](data/shared_frontiers.csv) |
| 6 | [Local dependence](data/locality.csv) |
| 7 | [Human preference scores, pairwise results and generation times](data/human_preference.csv) |
| 8 | [Binary learning curves](data/binary.csv) · [Python example](../examples/binary.py) · [Lean proof](../lean/JointDiscreteDiffusion/Examples.lean) |
| 9 | [Tensor train comparison](data/tensor_train.csv) |
| 10 | [Training and sampling](data/objective.csv) |
| 11 | [Transfer across budgets](data/transfer.csv) |
| 12 | [Likelihood and chain boundaries](data/likelihood.csv) |
| 13 | [Temperature control](data/temperature_control.csv) |
| 14 | [Generation time and GPT-2 NLL](data/frontiers.csv) |

The appendix also reports the effect of chain width on generation.
See the [additional plot](width_generation.pdf) and [measurements](data/width_generation.csv).

- `qwen` measures NLL in nats per byte and `gpt2` in nats per token. Lower is better.
  `product` samples the fitted CRF’s token marginals independently.
- `low` and `high` mark the reported 95% interval bounds. The NELBO contrasts
  on page 12 use a Bonferroni correction across 24 comparisons.
- On page 4, `selected` marks the points used for entropy matching. The same
  prompts were used to select temperatures and measure NLL.
- Page 5 uses one CRF with 64 learned ReLU features and the same trained adapters
  across all tasks. `math` and `code` report accuracy in percent, and `text`
  reports Qwen NLL. `tpc` is tokens per backbone call.
- On page 7, each `vs_` column gives the row method’s preference fraction against
  that opponent. Ties count as half a win. The overall score averages the five
  fractions equally. We resampled comparisons within each pair of methods to
  compute the 95% intervals. The CSV contains aggregate results only.
- On page 8, revealing each token with probability `r` retains a fraction `r` of
  singleton information and `r²` of pair information. The CSV tracks the learned
  pair correlation at each reveal rate. The target is 0.8.
