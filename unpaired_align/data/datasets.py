import csv
import io
import json
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

MAX_CAPTIONS = 5


class CaptionDataset(Dataset):
    def __init__(self, transform=None):
        """Images with one or more captions. Subclasses fill the lists and read the images.

        Args:
            transform (callable, optional): Applied to every image. Defaults to None.
        """
        self.transform = transform
        self.keys: list = []
        self.captions: list[list[str]] = []
        self.splits: list[str] = []
        self.archives = {}

    def add(self, key, captions: list[str], split: str):
        self.keys.append(key)
        self.captions.append(captions[:MAX_CAPTIONS])
        self.splits.append(split)

    def read(self, key) -> bytes:
        raise NotImplementedError

    def read_zip(self, path: Path, name: str) -> bytes:
        if path not in self.archives:
            self.archives[path] = zipfile.ZipFile(path)
        return self.archives[path].read(name)

    def __getitem__(self, idx):
        image = Image.open(io.BytesIO(self.read(self.keys[idx]))).convert("RGB")
        return self.transform(image) if self.transform else image

    def __getstate__(self):
        # Open archives cannot be sent to a worker
        return self.__dict__ | {"archives": {}}

    def __len__(self):
        return len(self.keys)


class Flickr30k(CaptionDataset):
    def __init__(self, root: Path, transform=None):
        """Five captions per image, from https://huggingface.co/datasets/nlphuji/flickr30k."""
        super().__init__(transform)
        self.path = root / "flickr30k-images.zip"
        with open(root / "flickr_annotations_30k.csv") as f:
            for row in csv.DictReader(f):
                self.add(row["filename"], json.loads(row["raw"]), row["split"])

    def read(self, key):
        return self.read_zip(self.path, f"flickr30k-images/{key}")


class TextCaps(CaptionDataset):
    def __init__(self, root: Path, transform=None):
        """Photos with readable text in them, the validation set is used as test set."""
        super().__init__(transform)
        self.path = root / "train_val_images.zip"
        for name, split in (("train", "train"), ("val", "test")):
            captions = defaultdict(list)
            for row in json.loads((root / f"{name}.json").read_text())["data"]:
                captions[row["image_id"]].append(row["caption_str"].strip())
            for key in sorted(captions):
                self.add(key, captions[key], split)

    def read(self, key):
        return self.read_zip(self.path, f"train_images/{key}.jpg")


class VizWiz(CaptionDataset):
    def __init__(self, root: Path, transform=None):
        """Photos taken by blind people, the validation set is used as test set."""
        super().__init__(transform)
        self.root = root
        for name, split in (("train", "train"), ("val", "test")):
            with zipfile.ZipFile(root / "annotations.zip") as archive:
                data = json.loads(archive.read(f"annotations/{name}.json"))
            files = {image["id"]: image["file_name"] for image in data["images"]}
            captions = defaultdict(list)
            for row in data["annotations"]:
                caption = row["caption"].strip()
                if caption and not row["is_rejected"] and not row["is_precanned"]:
                    captions[files[row["image_id"]]].append(caption)
            for key in sorted(captions):
                self.add((name, key), captions[key], split)

    def read(self, key):
        name, file = key
        return self.read_zip(self.root / f"{name}.zip", f"{name}/{file}")


class TarDataset(CaptionDataset):
    def index_tar(self, path: Path) -> dict[str, tuple[Path, int, int]]:
        """Locate the images of an uncompressed tar file, for random access."""
        with tarfile.open(path) as f:
            members = [m for m in f if m.name.endswith(".jpg")]
        return {Path(m.name).stem: (path, m.offset_data, m.size) for m in members}

    def read(self, key):
        path, offset, size = key
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read(size)


class OpenImages(TarDataset):
    def __init__(self, root: Path, transform=None, num_test_shards: int = 2):
        """Spoken descriptions of Open Images, from `scripts/download_openimages.py`."""
        super().__init__(transform)
        shards = sorted(root.glob("*.tar"))
        for i, path in enumerate(shards):
            split = "train" if i < len(shards) - num_test_shards else "test"
            images = self.index_tar(path)
            for key, caption in json.loads(path.with_suffix(".json").read_text()):
                self.add(images[key], [caption], split)


class CC12M(TarDataset):
    def __init__(self, root: Path, transform=None, text: str = "short", num_test_shards: int = 3):
        """Web photos with their web text, or a short or long description by LLaVA-NeXT.

        Args:
            root (Path): Folder with the shards and `captions.json` from
                `scripts/download_cc12m.py`.
            transform (callable, optional): Applied to every image. Defaults to None.
            text (str, optional): "web", "short" or "long". Defaults to "short".
            num_test_shards (int, optional): The last shards are the test set. Defaults to 3.
        """
        super().__init__(transform)
        captions = json.loads((root / "captions.json").read_text())
        shards = sorted(root.glob("*.tar"))
        for i, path in enumerate(shards):
            split = "train" if i < len(shards) - num_test_shards else "test"
            for key, image in sorted(self.index_tar(path).items()):
                if all(captions.get(key, {}).get(kind) for kind in ("web", "short", "long")):
                    self.add(image, [captions[key][text]], split)


DATASETS = {
    "flickr30k": Flickr30k,
    "textcaps": TextCaps,
    "vizwiz": VizWiz,
    "openimages": OpenImages,
    "cc12m": CC12M,
}
