"""Replot the Qwen and GPT-2 frontiers from the paper's aggregate measurements."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

MODELS = {
    "illada": "iLLaDA 8B",
    "dream": "Dream 7B",
    "mdlm": "SDLLM-MDLM 1.7B",
    "duo": "SDLLM-Duo 1.7B",
}
METHODS = {
    "native": ("Native", "#929995"),
    "product": ("CRF independent marginals", "#67818E"),
    "joint": ("Joint discrete diffusion", "#DE7835"),
}


def plot(rows, metric):
    fig = Figure(figsize=(5.5, 1.83))
    axes = fig.subplots(1, 4, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.089, right=0.989, bottom=0.213, top=0.743, wspace=0.163)
    legend = []
    for method, (label, color) in METHODS.items():
        product = method == "product"
        style = {
            "color": color,
            "marker": "s" if product else "o",
            "mfc": "white" if product else color,
            "ls": (0, (3, 2.2)) if product else "-",
            "dash_capstyle": "round",
            "solid_capstyle": "round",
        }
        legend.append(Line2D([], [], **style, label=label, lw=1.4, ms=3))
        for ax, model in zip(axes, MODELS):
            points = [r for r in rows if r["model"] == model and r["method"] == method]
            points.sort(key=lambda r: int(r["steps"]))
            keys = ("seconds", metric, metric + "_low", metric + "_high")
            x, y, low, high = np.array([[r[k] for k in keys] for r in points], dtype=float).T
            ax.fill_between(x, low, high, color=color, alpha=0.09, lw=0)
            ax.errorbar(
                x,
                y,
                yerr=(y - low, high - y),
                **style,
                elinewidth=0.5,
                lw=1.3 if product else 1.5,
                mec=color if product else "white",
                mew=0.65,
                ms=3.2,
                zorder=3,
            )

    for ax, letter, title in zip(axes, "ABCD", MODELS.values()):
        ax.set_title(f"{letter}  {title}", loc="left", fontsize=7, pad=5.5, color="#252B28")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set(color="#C8CCC4", linewidth=0.5)
        ax.tick_params(labelsize=7.6, colors="#454C46", length=0, pad=5)
        ax.tick_params(axis="x", length=2.7, width=0.5, color="#B5BAB2", pad=4.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E8E6", lw=0.35, ls=(0, (6, 8)))

    ax = axes[0]
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.125, 0.5, 2], ["0.125", "0.5", "2"])
    ax.set_xlim(0.072, 1.08 * max(float(r["seconds"]) for r in rows))
    if metric == "qwen":
        ax.set(ylim=(0.76, 1.69), yticks=[0.8, 1, 1.2, 1.4, 1.6])
        ylabel = "Qwen NLL / byte ↓"
    else:
        ax.set(ylim=(3.85, 7.65), yticks=[4, 5, 6, 7])
        ylabel = "GPT-2 NLL / token ↓"
    fig.supylabel(ylabel, x=0.006, y=0.478, fontsize=8, color="#252B28")
    fig.supxlabel(
        "Time per continuation (s, log scale)", x=0.539, y=0.005, fontsize=8, color="#252B28"
    )
    fig.legend(
        handles=legend,
        loc="center",
        bbox_to_anchor=(0.515, 0.929),
        ncol=3,
        fontsize=7.1,
        handlelength=1.7,
        columnspacing=1.15,
        frameon=False,
        labelcolor="#252B28",
    )
    fig.savefig(f"frontiers-{metric}.png", dpi=300)


if __name__ == "__main__":
    with (Path(__file__).parent / "data" / "frontiers.csv").open(newline="") as file:
        data = list(csv.DictReader(file))
    for metric in ("qwen", "gpt2"):
        plot(data, metric)
