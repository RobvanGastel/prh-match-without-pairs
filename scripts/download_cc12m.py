"""Download shards of CC12M and the descriptions that LLaVA-NeXT wrote for the same photos."""

import argparse
import gzip
import io
import json
import logging
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image


def is_readable(data: bytes) -> bool:
    try:
        image = Image.open(io.BytesIO(data))
        image.convert("RGB")
    except (OSError, Image.DecompressionBombError):
        return False
    return min(image.size) >= 32


def download(config: argparse.Namespace):
    root = Path(config.root)
    keys = set()
    for i in range(config.num_shards):
        path = hf_hub_download(
            "pixparse/cc12m-wds", f"cc12m-train-{i:04d}.tar", repo_type="dataset", local_dir=root
        )
        with tarfile.open(path) as f:
            for member in f:
                if member.name.endswith(".jpg") and is_readable(f.extractfile(member).read()):
                    keys.add(Path(member.name).stem)
        logging.info(f"Shard {i}: {len(keys)} photos so far")

    descriptions = hf_hub_download(
        "CaptionEmporium/conceptual-captions-cc12m-llavanext",
        "train.jsonl.gz",
        repo_type="dataset",
        local_dir=root,
    )
    captions = {}
    with gzip.open(descriptions, "rt") as f:
        for line in f:
            row = json.loads(line)
            if row["key"] in keys:
                fields = {"web": "caption", "short": "caption_llava_short", "long": "caption_llava"}
                captions[row["key"]] = {k: (row[v] or "").strip() for k, v in fields.items()}
            if len(captions) == len(keys):
                break
    (root / "captions.json").write_text(json.dumps(captions))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=str, default="data/raw/cc12m", help="Output folder")
    parser.add_argument("--num_shards", type=int, default=20)
    download(parser.parse_args())
