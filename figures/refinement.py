"""Figure 1: refinement from the paired map round by round, and from starts on few pairs."""

import matplotlib.pyplot as plt
import numpy as np
from common import get_parser, load_runs, save_figure

DATASETS = {  # name: (label, color, marker)
    "flickr30k": ("Flickr30k", "#2a78d6", "o"),
    "cc12m_short": ("CC12M, short descriptions", "#eb6834", "s"),
    "coco": ("COCO", "#1baf7a", "^"),
    "cc12m_web": ("CC12M, web text", "#4a3aa7", "D"),
}
PAIRS = [3, 5, 10, 20, 30, 50, 100, 300, 1000]
STYLE = {
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}


def plot(ax, x, values, every, label, color, marker):
    """The mean over the seeds, with a band from the lowest to the highest seed."""
    ax.fill_between(x, values.min(0), values.max(0), color=color, alpha=0.15, lw=0)
    line = dict(lw=2, marker=marker, ms=4.5, markevery=every)
    ax.plot(x, values.mean(0), color=color, label=label, **line)


def main(config):
    plt.rcParams.update(STYLE)
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    for name, style in DATASETS.items():
        rounds = np.array([run["rounds"] for run in load_runs(config.output, "drift", name)])
        runs = load_runs(config.output, "pairs_needed", name)
        starts = np.array([[run["results"][f"{n} pairs, refined"] for n in PAIRS] for run in runs])
        plot(left, np.arange(rounds.shape[1]), rounds, 5, *style)
        plot(right, PAIRS, starts, 1, *style)

    left.set(xlabel="Refinement round, starting from the paired map", ylabel="Recall@5 (%)")
    left.set(ylim=(0, 92))
    right.set(xlabel="True pairs used to fit the start", xscale="log")
    right.set_xticks(PAIRS, PAIRS)
    right.minorticks_off()
    for ax in (left, right):
        ax.grid(axis="y", color="#e4e4e4", lw=0.7)
        ax.set_axisbelow(True)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_figure(fig, config.figures, "fig1_refinement", dpi=200)


if __name__ == "__main__":
    main(get_parser(__doc__).parse_args())
