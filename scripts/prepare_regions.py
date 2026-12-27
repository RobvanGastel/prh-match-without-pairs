"""Collect images with the mask of one object class and a query for it, from ADE20K or VOC 2012."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

VOC_CLASSES = (
    "aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, dining table, dog, horse, "
    "motorbike, person, potted plant, sheep, sofa, train, tv monitor"
).split(", ")


def crop(image: Image.Image, resample: Image.Resampling) -> np.ndarray:
    """Resize the short side to 256 pixels and cut out the centre of 224 pixels."""
    width, height = image.size
    if width < height:
        size = 256, round(256 * height / width)
    else:
        size = round(256 * width / height), 256
    left, top = (size[0] - 224) // 2, (size[1] - 224) // 2
    return np.asarray(image.resize(size, resample).crop((left, top, left + 224, top + 224)))


def read_ade20k(root: Path):
    lines = (root / "objectInfo150.txt").read_text().splitlines()[1:]
    rows = [line.strip().split("\t") for line in lines]
    names = {int(row[0]): row[4].split(",")[0].strip() for row in rows}
    masks = sorted((root / "annotations/validation").glob("*.png"))
    return names, masks, root / "images/validation", (0.03, 0.55)


def read_voc(root: Path):
    names = dict(enumerate(VOC_CLASSES, 1))
    return (
        names,
        sorted((root / "SegmentationClass").glob("*.png")),
        root / "JPEGImages",
        (0.02, 0.6),
    )


def main(config: argparse.Namespace):
    names, paths, folder, (low, high) = {"ade20k": read_ade20k, "voc": read_voc}[config.dataset](
        config.root
    )
    rng = np.random.default_rng(config.seed)
    images, masks, queries = [], [], []
    for i in rng.permutation(len(paths)):
        labels = crop(Image.open(paths[i]), Image.Resampling.NEAREST)
        area = {c: (labels == c).mean() for c in np.unique(labels).tolist() if c in names}
        classes = [c for c, a in area.items() if low <= a <= high]
        if not classes:
            continue
        chosen = int(rng.choice(classes))
        image = Image.open(folder / f"{paths[i].stem}.jpg").convert("RGB")
        images.append(torch.tensor(crop(image, Image.Resampling.BICUBIC)))
        masks.append(torch.tensor(labels == chosen))
        queries.append(f"a photo of a {names[chosen]}")
        if len(images) == config.num_images:
            break
    config.output.parent.mkdir(parents=True, exist_ok=True)
    regions = {"images": torch.stack(images), "masks": torch.stack(masks), "queries": queries}
    torch.save(regions, config.output)
    print(f"Saved {len(images)} images to {config.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, required=True, choices=["ade20k", "voc"])
    parser.add_argument("--root", type=Path, required=True, help="Folder of the dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num_images", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
