# Paper figures

[Browse all 14 figures](figures.pdf) · [Generation frontiers](frontiers.png) · [Human preference](human_preference.png)

We trained a rank-16 directional ReLU head for each frozen backbone.
The [throughput comparison](data/throughput.csv) uses 16 calls for joint
sampling and 32 for Native on iLLaDA, Dream and MDLM. On Duo we used 64 and
128 calls, respectively. All timings use batches of eight continuations.

## Reproduce the first two figures

From the repository root, run

```bash
python -m pip install "matplotlib>=3.6"
python paper/plot.py
```

The script reads [frontiers.csv](data/frontiers.csv) and writes
`frontiers-qwen.png` and `frontiers-gpt2.png` using Matplotlib's default font.
No model weights or GPU are needed.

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
