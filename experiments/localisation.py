"""Find the image patches that belong to a query, with a map that was fitted on whole images."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import get_parser, save_results, select
from torchvision.transforms.v2.functional import normalize

from unpaired_align import EmbeddingDataset, fit_paired, load_or_fit
from unpaired_align.model.clearclip import ClearCLIP
from unpaired_align.model.encoders import encode_texts, load_image_encoder

IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


@torch.inference_mode()
def encode_patches(images: torch.Tensor, statistics: tuple, encode) -> torch.Tensor:
    """Patch embeddings (N, P, D) of images (N, H, W, 3) with values up to 255."""
    batches = images.permute(0, 3, 1, 2).split(32)
    return torch.cat([encode(normalize(x / 255, *statistics)).float().cpu() for x in batches])


def make_heatmaps(patches: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Cosine similarity (N, H, W) between every image patch and the query of the image."""
    scores = torch.einsum("npd,nd->np", F.normalize(patches, dim=-1), F.normalize(queries, dim=-1))
    size = int(scores.shape[1] ** 0.5)
    return scores.view(-1, size, size)


def mask_auc(heatmaps: torch.Tensor, masks: torch.Tensor) -> float:
    """How often a pixel inside the mask scores higher than one outside, mean over the images."""
    scores = F.interpolate(heatmaps[:, None].cuda(), masks.shape[1:], mode="bilinear")[:, 0]
    total = 0.0
    for score, mask in zip(scores, masks.cuda()):
        inside, outside = score[mask], score[~mask].sort().values
        # Equal scores count for half
        below = torch.searchsorted(outside, inside)
        below_or_equal = torch.searchsorted(outside, inside, right=True)
        total += (below + below_or_equal).double().mean().item() / (2 * len(outside))
    return total / len(masks)


@torch.inference_mode()
def main(config):
    regions = torch.load(config.regions)
    images, masks, queries = regions["images"], regions["masks"], regions["queries"]
    image_encoder, text_encoder = encoders = config.image_encoder, config.text_encoder

    encoder = load_image_encoder(image_encoder, config.weights)
    dtype = next(encoder.parameters()).dtype

    def encode(x):
        return encoder(x.to("cuda", dtype), return_patches=True)[1]

    patches = encode_patches(images, IMAGENET, encode)
    clip = ClearCLIP(config.clip)
    clip_patches = encode_patches(images, CLIP, clip.encode_patches)
    names, idx = np.unique(queries, return_inverse=True)
    embeddings = encode_texts([[name] for name in names], text_encoder)[idx]

    data = EmbeddingDataset(config.data)
    path = Path(config.maps) / f"{data.name}_{config.seed}.pt"
    unpaired = load_or_fit(path, data, config.seed, config.max_items)
    image_idx, _ = data.unpaired_split(config.seed, config.max_items)
    paired = fit_paired(
        select(data.get_images(image_idx), image_encoder),
        select(data.get_texts(image_idx), text_encoder),
        device="cpu",
    )

    spaces = {"ClearCLIP": (clip_patches, clip.encode_texts(names.tolist())[idx].cpu())}
    for name, alignment in (("unpaired", unpaired), ("paired", paired)):
        for readout in ("rotation", "cca"):
            x, y = alignment.embed(
                {image_encoder: patches.flatten(0, 1)},
                {text_encoder: embeddings},
                *encoders,
                readout,
            )
            spaces[f"{name}, {readout}"] = x.view(*patches.shape[:2], -1), y

    results, heatmaps = {}, {}
    for name, (x, y) in spaces.items():
        heatmaps[name] = make_heatmaps(x, y)
        results[name] = mask_auc(heatmaps[name], masks)
        # The query of another image shows how far the usual place of objects gets
        other = make_heatmaps(x, y.roll(-137, dims=0))
        results[f"{name}, query of another image"] = mask_auc(other, masks)

    name = f"{Path(config.regions).stem}_{data.name}"
    save_results(config, "localisation", name, results)
    path = Path(config.output) / "localisation" / f"{name}_{config.seed}.npz"
    np.savez_compressed(path, **{k: v.numpy().astype(np.float16) for k, v in heatmaps.items()})


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument("--regions", type=str, required=True, help="From prepare_regions.py")
    parser.add_argument("--weights", type=str, help="Weights of the image encoder, for DINOv3")
    parser.add_argument("--clip", type=str, default="openai/clip-vit-base-patch16")
    parser.add_argument("--maps", type=str, default="output/maps", help="Folder for fitted maps")
    main(parser.parse_args())
