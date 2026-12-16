# Paper figures

[Browse all 14 figures](figures.pdf) · [Generation frontiers](frontiers.png) · [Human preference](human_preference.png)

The four-backbone comparison uses rank-16 directional ReLU heads. At the call counts
in [the throughput table](data/throughput.csv), joint sampling takes half as many
backbone calls as Native and achieves 1.84–1.91× its throughput. Both evaluators
give joint sampling lower mean negative log-likelihood (NLL) on all four backbones.

## Replot the generation frontiers

Run these commands from the repository root.

```bash
python -m pip install "matplotlib>=3.6"
python paper/plot.py
```

This writes `frontiers-qwen.png` and `frontiers-gpt2.png` in the current directory
using Matplotlib’s default font. The script reads the aggregate scores and runs
on CPU without model weights.

## Figure data

| PDF page | Measurements |
| --- | --- |
| 1–3 | [Generation time and NLL](data/frontiers.csv) · [Throughput](data/throughput.csv) |
| 4 | [GSM8K, MBPP and text continuation on shared iLLaDA](data/shared_frontiers.csv) |
| 5 | [Human preference scores, pairwise results and generation times](data/human_preference.csv) |
| 6 | [Tensor train comparison](data/tensor_train.csv) |
| 7–8 | [Matched entropy](data/entropy_matched.csv) · [Temperature control](data/temperature_control.csv) |
| 9–10 | [Local dependence](data/locality.csv) · [Chain width](data/width_generation.csv) |
| 11–13 | [Likelihood](data/likelihood.csv) · [Training and sampling](data/objective.csv) · [Transfer across budgets](data/transfer.csv) |
| 14 | [Binary learning curves](data/binary.csv) · [Python example](../examples/binary.py) · [Lean proof](../lean/JointDiscreteDiffusion/Examples.lean) |

- `qwen` measures NLL in nats per byte and `gpt2` in nats per token. Lower is better.
  `product` samples the fitted CRF’s token marginals independently.
- `low` and `high` mark the reported 95% interval bounds. The NELBO contrasts
  on page 11 use a Bonferroni correction across 24 comparisons.
- Page 4 uses one rank-64 ReLU head and the same trained adapters across all tasks.
  `math` and `code` report accuracy in percent, and `text` reports Qwen NLL.
  `tpc` is tokens per backbone call.
- On page 5, each `vs_` column gives the row method’s preference fraction against
  that opponent. Ties count as half a win. The overall score averages the five
  fractions equally. The CSV contains aggregate results only.
- On page 7, `selected` marks the points used for entropy matching. The same
  prompts were used to select temperatures and measure NLL.
- On page 14, revealing each token with probability `r` retains a fraction `r` of
  singleton information and `r²` of pair information. The CSV tracks the learned
  pair correlation at each reveal rate. The target is 0.8.
