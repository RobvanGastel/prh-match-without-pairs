import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

SEEDS = range(30, 34)


def get_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default="data", help="Folder with the embeddings")
    parser.add_argument("--output", type=Path, default="output", help="Folder with the results")
    parser.add_argument("--figures", type=Path, default="output/figures", help="Where to save")
    return parser


def load_runs(output: Path, experiment: str, name: str) -> list[dict]:
    """The files that one experiment wrote for a dataset, one per seed."""
    return [json.loads((output / experiment / f"{name}_{s}.json").read_text()) for s in SEEDS]


def save_figure(fig, folder: Path, name: str, dpi: int):
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=dpi)
