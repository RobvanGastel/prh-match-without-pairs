from pathlib import Path

import torch


class EmbeddingDataset:
    def __init__(self, path: str, max_test: int = 5000):
        """Images and texts of one dataset, embedded with frozen encoders.

        The file is written by the scripts in `scripts/` and holds a dictionary with

            images, texts (dict[str, torch.Tensor]): Embeddings (N, D) for every encoder.
            captions (list[str]): The captions of every image, joined into one text.
            splits (list[str]): "train", "test" or anything else for unused items.

        Args:
            path (str): The file to load.
            max_test (int, optional): Limit on the test pairs. Defaults to 5000.
        """
        self.name = Path(path).stem
        data = torch.load(path, mmap=True)
        self.images, self.texts, self.captions = data["images"], data["texts"], data["captions"]
        self.train, test = (
            torch.tensor([i for i, s in enumerate(data["splits"]) if s == split])
            for split in ("train", "test")
        )
        order = torch.randperm(len(test), generator=torch.Generator().manual_seed(42))
        self.test = test[order[:max_test].sort().values]

    def get_images(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: z[idx].float() for name, z in self.images.items()}

    def get_texts(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: z[idx].float() for name, z in self.texts.items()}

    def unpaired_split(self, seed: int, max_items: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Training images and texts of which no two belong together."""
        images, texts = make_unpaired_split([self.captions[i] for i in self.train], seed, max_items)
        return self.train[images], self.train[texts]


def make_unpaired_split(
    captions: list[str], seed: int, max_items: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split paired data into images and texts that do not belong together.

    Args:
        captions (list[str]): The caption of every image.
        seed (int): Seed for the split.
        max_items (int): Limit on the images and texts.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Indices of the images and indices of the texts.
    """
    order = torch.randperm(len(captions), generator=torch.Generator().manual_seed(seed))
    half = len(captions) // 2
    images, texts = order[:half][:max_items], order[half : 2 * half][:max_items]

    # The same caption can occur twice, drop texts that also belong to a selected image
    seen = {captions[i] for i in images}
    texts = texts[torch.tensor([captions[i] not in seen for i in texts])]
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))
    return images[order[: len(texts)].sort().values], texts
