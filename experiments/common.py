import argparse
import json
import logging
from pathlib import Path

import torch

from unpaired_align import Alignment, EmbeddingDataset, recall_at_k


def get_parser(description: str) -> argparse.ArgumentParser:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=str, required=True, help="Embeddings from scripts/")
    parser.add_argument("--image_encoder", type=str, default="dinov3_l", help="Encoder to test")
    parser.add_argument("--text_encoder", type=str, default="mpnet", help="Encoder to test")
    parser.add_argument("--max_items", type=int, default=41000, help="Limit on images and texts")
    parser.add_argument("--seed", type=int, default=30, help="Seed for the split and the solver")
    parser.add_argument("--output", type=str, default="output", help="Folder for the results")
    return parser


def evaluate(
    alignment: Alignment, data: EmbeddingDataset, image_encoder: str, text_encoder: str
) -> dict[str, float]:
    """Recall@5 on the test pairs with both readouts."""
    images, texts = data.get_images(data.test), data.get_texts(data.test)
    return {
        readout: recall_at_k(*alignment.embed(images, texts, image_encoder, text_encoder, readout))
        for readout in ("rotation", "cca")
    }


def select(features: dict[str, torch.Tensor], name: str) -> dict[str, torch.Tensor]:
    return {name: features[name]}


def save_results(config: argparse.Namespace, experiment: str, name: str, results: dict, **extra):
    """Write one file per run, `summarize.py` averages them over the seeds."""
    path = Path(config.output) / experiment / f"{name}_{config.seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {key: round(value, 4) for key, value in results.items()}
    path.write_text(json.dumps({"config": vars(config), "results": results, **extra}, indent=2))
    for key, value in results.items():
        logging.info(f"{key}: {value}")
