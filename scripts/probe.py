"""Show what a fitted map sees in one photo: the best captions, and a heatmap for every query."""

import argparse
import logging
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image

from unpaired_align import Alignment, EmbeddingDataset, load_or_fit
from unpaired_align.model.encoders import encode_texts, get_transform, load_image_encoder


def find_captions(
    alignment: Alignment, data: EmbeddingDataset, image: torch.Tensor, encoders, k: int
) -> list[tuple[float, str]]:
    """The best matches among the test captions, which the map was not fitted on."""
    x, y = alignment.embed({encoders[0]: image}, data.get_texts(data.test), *encoders)
    scores, best = F.cosine_similarity(x, y).topk(k)
    return [(s.item(), data.captions[data.test[i]]) for s, i in zip(scores, best)]


def make_heatmaps(
    alignment: Alignment, patches: torch.Tensor, queries: torch.Tensor, encoders
) -> torch.Tensor:
    """Cosine similarity (Q, H, W) between every query and every image patch."""
    x, y = alignment.embed({encoders[0]: patches}, {encoders[1]: queries}, *encoders)
    size = int(len(patches) ** 0.5)
    return (F.normalize(y, dim=-1) @ F.normalize(x, dim=-1).T).view(-1, size, size)


def plot(image: Image.Image, captions: list, queries: list[str], heatmaps, path: Path):
    lines = [
        textwrap.shorten(f"{i}. ({s:.2f}) {c}", 110, placeholder=" ...")
        for i, (s, c) in enumerate(captions, 1)
    ]
    columns, height = 1 + len(queries), 3.2 * image.height / image.width
    text_height = 0.24 * (len(lines) + 1) if lines else 0
    fig = plt.figure(figsize=(max(3.4 * columns, 9 if lines else 0), height + 0.7 + text_height))
    grid = fig.add_gridspec(2, 1, height_ratios=[height + 0.7, text_height or 1e-3], hspace=0)
    axes = grid[0].subgridspec(1, columns, wspace=0.05).subplots(squeeze=False)[0]
    for ax in axes:
        ax.imshow(image)
        ax.axis("off")
        ax.set_anchor("W")
    axes[0].set_title("Photo", fontsize=11)
    for ax, query, heatmap in zip(axes[1:], queries, heatmaps):
        heatmap = F.interpolate(
            heatmap[None, None], (image.height, image.width), mode="bilinear"
        ).squeeze()
        # The colours show where the match is best, the number shows how good it is
        low, high = torch.quantile(heatmap.flatten()[::7], torch.tensor([0.05, 0.99]))
        ax.imshow(heatmap, cmap="inferno", alpha=0.55, vmin=low, vmax=high)
        ax.set_title(f"{textwrap.shorten(query, 32)}\nbest cosine {heatmap.max():.2f}", fontsize=11)
    if lines:
        ax = fig.add_subplot(grid[1])
        ax.axis("off")
        ax.text(
            0, 0.95, "Best captions\n" + "\n".join(lines), va="top", fontsize=10, linespacing=1.4
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.1)


def main(config: argparse.Namespace):
    data = EmbeddingDataset(config.data)
    path = Path(config.maps) / f"{data.name}_{config.seed}.pt"
    alignment = load_or_fit(path, data, config.seed, config.max_items)
    encoders = config.image_encoder, config.text_encoder
    device = "cuda" if torch.cuda.is_available() else "cpu"

    image = Image.open(config.image).convert("RGB")
    encoder = load_image_encoder(config.image_encoder, config.weights, device)
    dtype = next(encoder.parameters()).dtype

    @torch.inference_mode()
    def encode(size: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = get_transform(size)(image)[None].to(device, dtype)
        return tuple(z.float().cpu() for z in encoder(x, return_patches=True))

    captions, heatmaps = [], []
    if config.captions:
        embedding, _ = encode(224)  # The size the map was fitted with
        captions = find_captions(alignment, data, embedding, encoders, config.captions)
        logging.info("\n".join(f"{score:.2f}  {caption}" for score, caption in captions))
    if config.query:
        queries = encode_texts([[q] for q in config.query], config.text_encoder, device=device)
        _, patches = encode(448)  # More patches give a sharper heatmap
        heatmaps = make_heatmaps(alignment, patches[0], queries, encoders)

    path = Path(config.output) / f"{Path(config.image).stem}.png"
    plot(image, captions, config.query, heatmaps, path)
    logging.info(f"Saved {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=str, required=True, help="Any photo")
    parser.add_argument("--query", nargs="*", default=[], help="Words or phrases for the heatmaps")
    parser.add_argument("--captions", type=int, default=5, help="Number of captions, 0 for none")
    parser.add_argument("--data", type=str, default="data/flickr30k.pt", help="Data for the map")
    parser.add_argument("--image_encoder", type=str, default="dinov3_l")
    parser.add_argument("--text_encoder", type=str, default="mpnet")
    parser.add_argument("--weights", type=str, help="Weights of the image encoder, for DINOv3")
    parser.add_argument("--max_items", type=int, default=41000, help="Limit on images and texts")
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--maps", type=str, default="output/maps", help="Folder for fitted maps")
    parser.add_argument("--output", type=str, default="output/probe", help="Folder for the images")
    main(parser.parse_args())
