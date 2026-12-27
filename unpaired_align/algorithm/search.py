import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..ops import center, effective_rank, polar, principal_axes, sinkhorn
from .clustering import kmeans
from .config import AlignerConfig
from .qap import solve_qap
from .refine import Refiner, draw_batch


@dataclass
class Candidate:
    """A map from images to texts that the refinement can start from."""

    weight: torch.Tensor
    search: str
    whitening: float = 0.0


def search_rank(x: torch.Tensor, y: torch.Tensor, options=(32, 64, 128, 256)) -> int:
    """Pick the number of principal directions from the effective rank of both sides."""
    target = max(16.0, math.sqrt(effective_rank(x) * effective_rank(y)))
    rank = min(options, key=lambda k: abs(math.log2(k / target)))
    return min(rank, x.shape[1], y.shape[1])


def centered_gram(centers: torch.Tensor) -> torch.Tensor:
    centers = centers - centers.mean(dim=1, keepdim=True)
    return centers @ centers.mT


def match_clusters(
    x: torch.Tensor, y: torch.Tensor, config: AlignerConfig, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cluster both sides and match the clusters by their similarity to each other.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Image centers and text centers in matched order,
            both (num_restarts, num_clusters, D).
    """
    centers_x, centers_y = (
        kmeans(z, config.num_clusters, config.num_restarts, config.batch_size, generator)
        for z in (x, y)
    )
    gram_x, gram_y = centered_gram(centers_x), centered_gram(centers_y)
    perm = solve_qap(-gram_x, gram_y, generator, config.num_chains)
    return centers_x, centers_y.gather(1, perm[..., None].expand_as(centers_y))


def average_matchings(centers_x: torch.Tensor, centers_y: torch.Tensor) -> torch.Tensor:
    """Combine matchings into one correspondence, weighted by how much they agree.

    The weights come from the leading eigenvector of the similarity between the matchings, so
    a matching that contradicts the others gets a weight close to zero.
    """
    gram = torch.stack(
        [
            ((cx @ centers_x.mT) * (cy @ centers_y.mT)).sum(dim=(1, 2))
            for cx, cy in zip(centers_x, centers_y)
        ]
    )
    norm = gram.diagonal().clamp_min(1e-12).sqrt()
    similarity = (gram / (norm[:, None] * norm)).clamp_min(0.0)
    vector = torch.linalg.eigh(similarity).eigenvectors[:, -1]
    weights = (vector * vector.sum().sign()).clamp_min(0.0) ** 2
    return torch.einsum("r,rci,rcj->ij", weights, centers_x, centers_y)


def reduce(x: torch.Tensor, axes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return center(F.normalize(x @ (axes * scale), dim=-1))


@torch.inference_mode()
def item_search(
    refiner: Refiner,
    split_x: tuple[torch.Tensor, torch.Tensor],
    split_y: tuple[torch.Tensor, torch.Tensor],
    whitening: float,
    config: AlignerConfig,
    seed: int,
) -> list[Candidate]:
    """Keep every cluster matching as its own candidate and judge the candidates on items.

    A wrong matching of clusters can score higher than the correct one. Every candidate is
    therefore refined briefly and ranked by its held-out score on single items.

    Args:
        refiner (Refiner): Holds all images and texts.
        split_x (tuple): Indices of the training images and the held-out images.
        split_y (tuple): Indices of the training texts and the held-out texts.
        whitening (float): Whitening of the search space.
        config (AlignerConfig): The settings.
        seed (int): Seed for the solver.

    Returns:
        list[Candidate]: The best separate matchings, followed by the best averages.
    """
    x, y = refiner.x, refiner.y
    generator = torch.Generator(device=x.device).manual_seed(100 * seed + int(100 * whitening))
    rank = search_rank(x, y)
    a = reduce(x, *principal_axes(x[split_x[0]], rank, whitening))
    b = reduce(y, *principal_axes(y[split_y[0]], rank, whitening))
    (train_a, held_a), (train_b, held_b) = (
        [z[idx] for idx in split] for z, split in ((a, split_x), (b, split_y))
    )
    centers_x, centers_y = match_clusters(train_a, train_b, config, generator)

    separate = [
        polar((cx - cx.mean(dim=0)).T @ (cy - cy.mean(dim=0)))
        for cx, cy in zip(centers_x, centers_y)
    ]
    averaged = [polar(average_matchings(centers_x, centers_y))]
    for _ in range(7):
        subset = torch.randperm(len(centers_x), generator=generator, device=x.device)
        subset = subset[: len(centers_x) // 4]
        averaged.append(polar(average_matchings(centers_x[subset], centers_y[subset])))

    brief = Refiner(train_a, train_b, rank, batch_size=4000, seed=seed)
    features = brief.matching_space(a, b)
    candidates = []
    for name, maps, keep in (
        ("separate", separate, config.num_separate),
        ("averaged", averaged, config.num_averaged),
    ):
        maps = [brief(w, steps=12, average=1)[1] for w in maps]
        maps.sort(key=lambda w: -brief.score(w, held_a[:4000], held_b[:4000]))
        # One step on all items lifts the best maps to the full space
        maps = [refiner(w, features, steps=1)[0] for w in maps[:keep]]
        candidates += [Candidate(w, name, whitening) for w in maps]
    return candidates


@torch.inference_mode()
def consensus_search(
    x: torch.Tensor, y: torch.Tensor, whitening: float, config: AlignerConfig, seed: int
) -> Candidate:
    """Average all cluster matchings into one map, then refine it in growing dimensions.

    This follows the search of Schnaus et al. (2026).
    """
    generator = torch.Generator(device=x.device).manual_seed(seed)
    size = config.batch_size
    rank = search_rank(x, y)
    (axes_x, scale_x), (axes_y, scale_y) = (principal_axes(z, rank, whitening) for z in (x, y))
    a, b = reduce(x, axes_x, scale_x), reduce(y, axes_y, scale_y)

    w = average_matchings(*match_clusters(a, b, config, generator))
    w = _refine_hard(a, b, w, 50, size, generator, rescale=True)
    w = axes_x @ w @ axes_y.T

    generator = torch.Generator(device=x.device).manual_seed(seed + 777)
    if rank < 256 < min(x.shape[1], y.shape[1]):
        axes_x, axes_y = principal_axes(x, 256)[0], principal_axes(y, 256)[0]
        a, b = F.normalize(x @ axes_x, dim=-1), F.normalize(y @ axes_y, dim=-1)
        w = _refine_hard(a, b, axes_x.T @ w @ axes_y, 15, size, generator)
        w = axes_x @ w @ axes_y.T
    w = _refine_hard(x, y, w, 25, size, generator)
    return Candidate(w, "consensus", whitening)


def _refine_hard(x, y, w, steps, batch_size, generator, rescale=False):
    """Refine with one text per image, after a first pass over all items."""

    def match(i, j, eps, rescale=False):
        scores = x[i] @ w @ y[j].T
        if rescale:
            scores *= 0.1 / scores.std()
        return x[i].T @ y[j][sinkhorn(scores, eps, steps=50).argmax(dim=1)]

    n = min(len(x), len(y))
    i, j = draw_batch(x, y, None, generator)
    batches = zip(i[:n].split(batch_size), j[:n].split(batch_size))
    w = polar(sum(match(i, j, 0.012, rescale) for i, j in batches))
    for step in range(steps):
        i, j = draw_batch(x, y, batch_size, generator)
        w = polar(match(i, j, 0.012 * (1 - 0.65 * step / (steps - 1))))
    return w
