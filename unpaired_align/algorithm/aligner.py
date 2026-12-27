import logging
from pathlib import Path

import torch

from ..data import EmbeddingDataset
from ..model import POOLED, EncoderPool
from ..ops import polar, sinkhorn
from .alignment import Alignment
from .config import AlignerConfig
from .refine import Refiner, draw_batch
from .search import Candidate, consensus_search, item_search


class UnpairedAligner:
    def __init__(self, config: AlignerConfig | None = None, device: str = "cuda"):
        """Fits a map between image and text embeddings without any image-text pairs.

        Args:
            config (AlignerConfig, optional): The settings, defaults to those of the paper.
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
        start: Alignment | None = None,
    ) -> Alignment:
        """Fit on images and texts that do not belong together.

        Args:
            images (dict[str, torch.Tensor]): Embeddings (N, D) of the same N images for every
                image encoder. One encoder works, several are much more reliable.
            texts (dict[str, torch.Tensor]): Embeddings (M, D) of the same M texts for every
                text encoder.
            seed (int, optional): Seed for the solver. Defaults to 0.
            start (Alignment, optional): Refine this alignment instead of searching for one.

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

        if start is None:
            candidates, features = self._search(full, split_x, split_y, seed), None
        else:
            z_x, z_y = start.embed(images, texts, readout="rotation")
            features = z_x[train_x], z_y[train_y]
            candidates = [Candidate(torch.eye(z_x.shape[1], device=self.device), "start")]

        # Refine every candidate and choose one by its score on the held-out items
        maps = [train(c.weight, features, cfg.steps, cfg.average)[1] for c in candidates]
        scores = [train.score(w, x[held_x], y[held_y]) for w in maps]
        best = max(range(len(maps)), key=lambda i: scores[i])
        logging.info(f"Chose {candidates[best].search} candidate, score {scores[best]:.3f}")

        w, _ = full(maps[best], train.matching_space(x, y), cfg.steps, cfg.average)
        for i in range(1, cfg.passes):
            w, _ = full(w, None, cfg.steps, cfg.average, seed=seed + 1000 * i)

        info = {
            "candidates": [
                {"search": c.search, "whitening": c.whitening, "score": score}
                for c, score in zip(candidates, scores)
            ],
            "chosen": best,
        }
        covariances = self._match(full, w, images, texts, image_pool, text_pool)
        return Alignment(image_pool, text_pool, covariances, w, info)

    def _split(self, n: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        order = torch.randperm(n, generator=generator).to(self.device)
        num_held = int(self.config.holdout * n)
        return order[num_held:], order[:num_held]

    def _search(self, refiner: Refiner, split_x, split_y, seed: int) -> list[Candidate]:
        cfg = self.config
        candidates = []
        if cfg.num_separate or cfg.num_averaged:
            for whitening in cfg.search_whitening:
                candidates += item_search(refiner, split_x, split_y, whitening, cfg, seed)
        for i in range(cfg.num_consensus * len(cfg.search_whitening)):
            whitening = cfg.search_whitening[i % len(cfg.search_whitening)]
            candidates.append(
                consensus_search(refiner.x, refiner.y, whitening, cfg, seed=100 * seed + i)
            )
        logging.info(f"Search finished with {len(candidates)} candidates")
        return candidates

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
