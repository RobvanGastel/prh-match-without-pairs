"""Download random Open Images photos with their spoken description (Localized Narratives)."""

import argparse
import io
import json
import logging
import random
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CAPTIONS = (
    "https://storage.googleapis.com/localized-narratives/annotations/"
    "open_images_train_v6_captions.jsonl"
)
IMAGES = "https://s3.amazonaws.com/open-images-dataset/train/{}.jpg"


def fetch(item: tuple[str, str]) -> tuple[str, str, bytes | None]:
    key, caption = item
    try:
        with urllib.request.urlopen(IMAGES.format(key), timeout=30) as response:
            return key, caption, response.read()
    except OSError:
        return key, caption, None


def download(config: argparse.Namespace):
    root = Path(config.root)
    root.mkdir(parents=True, exist_ok=True)
    captions = {}
    with urllib.request.urlopen(CAPTIONS) as lines:
        for line in lines:
            row = json.loads(line)
            captions.setdefault(row["image_id"], row["caption"].strip())
    keys = sorted(k for k, caption in captions.items() if len(caption.split()) >= 5)
    random.Random(0).shuffle(keys)

    # Some photos are no longer available, so every shard gets a few spare ones
    step = int(config.shard_size * 1.03)
    for i in range(config.num_shards):
        path = root / f"{i:04d}.tar"
        if path.exists():
            continue
        items = [(k, captions[k]) for k in keys[i * step : (i + 1) * step]]
        kept = []
        with ThreadPoolExecutor(16) as pool, tarfile.open(path.with_suffix(".tmp"), "w") as f:
            for key, caption, data in pool.map(fetch, items):
                if data is None or len(kept) == config.shard_size:
                    continue
                info = tarfile.TarInfo(f"{key}.jpg")
                info.size = len(data)
                f.addfile(info, io.BytesIO(data))
                kept.append((key, caption))
        path.with_suffix(".json").write_text(json.dumps(kept))
        path.with_suffix(".tmp").rename(path)
        logging.info(f"Shard {i}: {len(kept)} photos")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=str, default="data/raw/openimages", help="Output folder")
    parser.add_argument("--num_shards", type=int, default=23)
    parser.add_argument("--shard_size", type=int, default=4000)
    download(parser.parse_args())
