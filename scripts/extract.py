"""Embed the images and captions of a dataset with frozen encoders."""

import argparse
import logging
from pathlib import Path

import torch

from unpaired_align.data import DATASETS
from unpaired_align.model.encoders import (
    IMAGE_ENCODERS,
    TEXT_ENCODERS,
    encode_images,
    encode_texts,
    get_transform,
)


def extract(config: argparse.Namespace):
    kwargs = {"text": config.text} if config.dataset == "cc12m" else {}
    dataset = DATASETS[config.dataset](Path(config.root), get_transform(), **kwargs)
    weights = dict(w.split("=", 1) for w in config.weights)

    images, texts = {}, {}
    for name in config.image_encoders:
        logging.info(f"Encoding images with {name}")
        images[name] = encode_images(dataset, name, weights.get(name))
    for name in config.text_encoders:
        logging.info(f"Encoding captions with {name}")
        texts[name] = encode_texts(dataset.captions, name)

    Path(config.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": images,
            "texts": texts,
            "captions": [" ".join(captions) for captions in dataset.captions],
            "splits": dataset.splits,
        },
        config.output,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, required=True, choices=DATASETS)
    parser.add_argument("--root", type=str, required=True, help="Folder with the raw files")
    parser.add_argument("--output", type=str, required=True, help="File for the embeddings")
    parser.add_argument(
        "--text", type=str, default="short", choices=["web", "short", "long"], help="Text of CC12M"
    )
    parser.add_argument(
        "--image_encoders", nargs="+", default=list(IMAGE_ENCODERS), choices=IMAGE_ENCODERS
    )
    parser.add_argument(
        "--text_encoders", nargs="+", default=list(TEXT_ENCODERS), choices=TEXT_ENCODERS
    )
    parser.add_argument(
        "--weights",
        nargs="*",
        default=[],
        help="DINOv3 weights as name=path, e.g. dinov3_l=weights/dinov3_vitl16.pth",
    )
    extract(parser.parse_args())
