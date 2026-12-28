import logging
from pathlib import Path

import torch

from ..data import EmbeddingDataset
from ..model import POOLED, EncoderPool
from ..ops import polar, principal_axes, sinkhorn
from .alignment import Alignment
from .config import AlignerConfig
from .refine import Refiner, draw_batch
from .search import geometric_init, reduce, search_rank, successive_halving


class UnpairedAligner:
    def __init__(self, config: AlignerConfig | None = None, device: str = "cuda"):
        """SinkSieve, fits a map between image and text embeddings without any pairs.

        Args:
            config (AlignerConfig, optional): The settings, defaults to those of the results.
            device (str, optional): Device for the computation. Defaults to "cuda".
        """
        self.config = config or AlignerConfig()
        self.device = device

    @torch.inference_mode()
    def fit(
        self,
        images: dict[str, torch.Tensor],
        texts: dict[str, torch.Tensor],
        seed: int = 0,
    ) -> Alignment:
        """Fit on images and texts that do not belong together.

        Args:
            images (dict[str, torch.Tensor]): Embeddings (N, D) of the same N images for every
                image encoder. One encoder works, several are more reliable.
            texts (dict[str, torch.Tensor]): Embeddings (M, D) of the same M texts for every
                text encoder.
            seed (int, optional): Seed for the solver. Defaults to 0.

        Returns:
            Alignment: The fitted map, usable with every encoder that was passed.
        """
        cfg = self.config
        image_pool = EncoderPool(images, cfg.dim, self.device)
        text_pool = EncoderPool(texts, cfg.dim, self.device)
        x, y = image_pool.latent, text_pool.latent

        # Hold out items to choose between maps
        generator = torch.Generator().manual_seed(seed)
        split_x, split_y = (self._split(len(z), generator) for z in (x, y))
        (train_x, held_x), (train_y, held_y) = split_x, split_y

        rank = min(cfg.dim, len(train_x) // 12)
        train = Refiner(x[train_x], y[train_y], rank, cfg.batch_size, seed)
        full = Refiner(x, y, rank, cfg.batch_size, seed)

        maps, features = self._search(x, y, split_x, split_y, seed)

        # The last stage refines in all directions, and the held-out items choose one map
        maps = [train(w, features, cfg.rounds, cfg.average)[1] for w in maps]
        scores = [train.score(w, x[held_x], y[held_y]) for w in maps]
        best = max(range(len(maps)), key=lambda i: scores[i])
        logging.info(f"Chose map {best + 1} of {len(maps)}, score {scores[best]:.3f}")

        # Refine the best map on all items
        w, features = maps[best], train.matching_space(x, y)
        for i in range(cfg.passes):
            w, _ = full(w, features, cfg.rounds, cfg.average, seed=seed + 1000 * i)
            features = None

        info = {"scores": scores, "chosen": best}
        covariances = self._match(full, w, images, texts, image_pool, text_pool)
        return Alignment(image_pool, text_pool, covariances, w, info)

    def _split(self, n: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        order = torch.randperm(n, generator=generator).to(self.device)
        num_held = int(self.config.holdout * n)
        return order[num_held:], order[:num_held]

    def _search(self, x, y, split_x, split_y, seed: int):
        """Find the maps for the last stage, in the leading directions of the training items.

        Returns:
            tuple: The maps, and the features of the training items that they connect.
        """
        cfg = self.config
        rank = search_rank(x, y)
        (train_x, held_x), (train_y, held_y) = split_x, split_y
        axes_x, axes_y = principal_axes(x[train_x], rank), principal_axes(y[train_y], rank)
        a, b = reduce(x[train_x], axes_x), reduce(y[train_y], axes_y)
        held_a, held_b = reduce(x[held_x], axes_x)[:5000], reduce(y[held_y], axes_y)[:5000]

        generator = torch.Generator(device=self.device).manual_seed(100 * seed)
        maps = geometric_init(a, b, cfg, generator)
        logging.info(f"Matched clusters {len(maps)} times")
        refiner = Refiner(a, b, rank, min(cfg.batch_size, 5000), seed)
        return successive_halving(maps, refiner, held_a, held_b, cfg), (a, b)

    def _match(
        self, refiner, w, images, texts, image_pool, text_pool, steps=5, eps=0.0042
    ) -> dict[tuple[str, str], torch.Tensor]:
        """Match the items once more and collect the covariance of every encoder pair."""
        x, y, a, b = refiner.x, refiner.y, refiner.a, refiner.b
        generator = torch.Generator(device=self.device).manual_seed(refiner.seed)
        i, j = draw_batch(x, y, refiner.batch_size, generator)
        w = polar(a[i].T @ (sinkhorn(x[i] @ w @ y[j].T, eps) @ b[j]))

        def batch(pool, features, idx):
            features = {name: z[idx.cpu()] for name, z in features.items()}
            return {name: pool(features, name) for name in [*features, POOLED]}

        covariances = {}
        for _ in range(steps):
            i, j = draw_batch(x, y, refiner.batch_size, generator)
            plan = sinkhorn(a[i] @ w @ b[j].T, eps)
            batch_x = batch(image_pool, images, i)
            for text_name, z_y in batch(text_pool, texts, j).items():
                matched = plan @ z_y / (steps * len(i))
                for image_name, z_x in batch_x.items():
                    key = image_name, text_name
                    covariances[key] = covariances.get(key, 0) + z_x.T @ matched
            del plan
        return covariances


def load_or_fit(path: Path, data: EmbeddingDataset, seed: int, max_items: int) -> Alignment:
    """Read a fitted map, or fit it on the unpaired split of a dataset and store it."""
    if not path.exists():
        logging.info(f"Fitting a map on {data.name}, this is only needed once")
        images, texts = data.unpaired_split(seed, max_items)
        images, texts = data.get_images(images), data.get_texts(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        UnpairedAligner().fit(images, texts, seed=seed).save(path)
    return Alignment.load(path)
