"""Figure 5 and Figure B2: where ADE20K classes are found, by our map and by ClearCLIP.

The heatmaps come from experiments/localisation.py.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from common import get_parser, save_figure

RUN = "ade20k_regions_cc12m_short_30"
FIGURES = {  # positions in ade20k_regions.pt
    # Chosen: three found by both, two by ours and one by ClearCLIP
    "fig5_heatmaps": [692, 111, 275, 327, 241, 236],
    # Fixed positions
    "figB2_heatmaps": [0, 199, 399, 599, 799, 999],
}
METHODS = {"unpaired, rotation": "SinkSieve", "ClearCLIP": "ClearCLIP"}
INK, GREEN = "#1a1a19", "#12b552"
PANEL, GAP, MIDDLE, LABEL, HEADER = 1.17, 0.04, 0.24, 0.2, 0.2  # inches


def show_heatmap(ax, image, heatmap):
    """Colours run from the 5th to the 99th percentile of the heatmap."""
    grid = torch.tensor(heatmap.astype(np.float32))[None, None]
    grid = F.interpolate(grid, image.shape[:2], mode="bilinear")[0, 0].numpy()
    low, high = np.quantile(grid, (0.05, 0.99))
    ax.imshow(image)
    ax.imshow(grid, cmap="inferno", alpha=0.6, vmin=low, vmax=high)


def draw(regions, heatmaps, examples, blocks=2):
    """Every example is a block with the true region and one heatmap per method."""
    rows, columns = -(-len(examples) // blocks), 1 + len(METHODS)
    block_width = columns * (PANEL + GAP) - GAP
    width = blocks * (block_width + MIDDLE) - MIDDLE
    height = HEADER + rows * (PANEL + LABEL)
    fig = plt.figure(figsize=(width, height))
    for n, i in enumerate(examples):
        row, block = divmod(n, blocks)
        bottom = height - HEADER - (row + 1) * (PANEL + LABEL)
        image, mask = regions["images"][i].numpy(), regions["masks"][i].numpy()
        for j, name in enumerate([None, *METHODS]):
            x = block * (block_width + MIDDLE) + j * (PANEL + GAP)
            ax = fig.add_axes([x / width, bottom / height, PANEL / width, PANEL / height])
            ax.axis("off")
            if name:
                show_heatmap(ax, image, heatmaps[name][i])
            else:
                ax.imshow(image)
                ax.contour(mask, [0.5], colors=GREEN, linewidths=1.6)
                query = regions["queries"][i].removeprefix("a photo of a ").capitalize()
                ax.text(0, -8, query, fontsize=8, color=INK)
            if row == 0:
                position = (x + PANEL / 2) / width, 1 - 0.02 / height
                font = dict(ha="center", va="top", fontsize=8, weight="bold", color=INK)
                fig.text(*position, METHODS.get(name, "True region"), **font)
    return fig


def main(config):
    regions = torch.load(config.data / "ade20k_regions.pt")
    heatmaps = np.load(config.output / "localisation" / f"{RUN}.npz")
    for name, examples in FIGURES.items():
        save_figure(draw(regions, heatmaps, examples), config.figures, name, dpi=220)


if __name__ == "__main__":
    main(get_parser(__doc__).parse_args())
