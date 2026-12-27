"""Collect the COCO embeddings that Schnaus et al. (2026) published into one file."""

import argparse
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

IMAGE_ENCODERS = {
    "dinov2_b": "dinov2_vit-b14@224_mean",
    "dinov2_g": "dinov2_vit-g14@224_mean",
    "dinov3_7b": "dinov3_vit-7b16@512_mean",
    "franca_cls": "franca_vit-g14@224_laion",
    "franca_mean": "franca_vit-g14@224_laion_mean",
    "ibot_swin": "ibot_swint_14@224_mean",
    "ibot_b": "ibot_vit-b16@224_mean",
}
TEXT_ENCODERS = {
    "mpnet": "mpnet",
    "qwen3": "qwen3-embedding-8b",
    "qwen3_generative": "qwen3-8b-gen_69445574b3021b8a2733e87d8603d769",
}
NUM_VAL, NUM_TEST = 40504, 5000


def load(path: Path, idx: torch.Tensor | None = None) -> torch.Tensor:
    z = torch.load(path, mmap=True)
    out = []
    for part in torch.arange(len(z)).split(4096) if idx is None else idx.split(4096):
        x = z[part].float()
        if x.ndim == 3:  # captions of one image, padded with NaN
            x = F.normalize(x, dim=-1).nanmean(dim=1)
        out.append(F.normalize(x, dim=-1))
    return torch.cat(out)


def prepare(config: argparse.Namespace):
    root = Path(config.root)
    if config.download:
        files = [f"embeddings/coco_*2014/vision/{name}.pt" for name in IMAGE_ENCODERS.values()]
        files += [f"embeddings/coco_*2014/language/{name}.pt" for name in TEXT_ENCODERS.values()]
        snapshot_download(
            "schnaus/unpaired-rosetta-embeddings",
            repo_type="dataset",
            allow_patterns=files,
            local_dir=root,
        )

    order = torch.randperm(NUM_VAL, generator=torch.Generator().manual_seed(42))
    test = order[15000 : 15000 + NUM_TEST].sort().values

    def collect(folder: str, encoders: dict[str, str]) -> dict[str, torch.Tensor]:
        out = {}
        for name, file in encoders.items():
            logging.info(f"Loading {name}")
            train, val = (
                root / "embeddings" / split / folder / f"{file}.pt"
                for split in ("coco_train2014", "coco_val2014")
            )
            out[name] = torch.cat([load(train), load(val, test)])
        return out

    images, texts = collect("vision", IMAGE_ENCODERS), collect("language", TEXT_ENCODERS)
    num_items = len(images["dinov2_g"])
    Path(config.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": images,
            "texts": texts,
            # The release has no captions, every image counts as unique
            "captions": [str(i) for i in range(num_items)],
            "splits": ["train"] * (num_items - NUM_TEST) + ["test"] * NUM_TEST,
        },
        config.output,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=str, default="data/raw/coco", help="Download folder")
    parser.add_argument("--output", type=str, default="data/coco.pt", help="Output file")
    parser.add_argument(
        "--download", action=argparse.BooleanOptionalAction, default=True, help="Download first"
    )
    prepare(parser.parse_args())
