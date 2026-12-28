import math

import torch
import torch.nn.functional as F

from ..ops import center, effective_rank, polar
from .clustering import kmeans
from .config import AlignerConfig
from .qap import solve_qap
from .refine import Refiner


def search_rank(x: torch.Tensor, y: torch.Tensor, options=(32, 64, 128, 256)) -> int:
    """Pick the number of principal directions from the effective rank of both sides."""
    target = max(16.0, math.sqrt(effective_rank(x) * effective_rank(y)))
    rank = min(options, key=lambda k: abs(math.log2(k / target)))
    return min(rank, x.shape[1], y.shape[1])


def reduce(x: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    return center(F.normalize(x @ axes, dim=-1))


def centered_gram(centers: torch.Tensor) -> torch.Tensor:
    centers = centers - centers.mean(dim=1, keepdim=True)
    return centers @ centers.mT


@torch.inference_mode()
def geometric_init(
    x: torch.Tensor,
    y: torch.Tensor,
    config: AlignerConfig,
    generator: torch.Generator,
    chunk: int = 256,
) -> list[torch.Tensor]:
    """GeometricInit*, matches clusters by their similarity to each other.

    Schnaus et al. (2026) average all matchings into one map. Here every matching becomes a
    rotation of its own, because the average can lose a correct matching.

    Args:
        x (torch.Tensor): Images (N, D) in the search space.
        y (torch.Tensor): Texts (M, D) in the search space, not paired with `x`.
        config (AlignerConfig): The settings.
        generator (torch.Generator): Source of the batches and the random starts.
        chunk (int, optional): Matchings made at the same time, bounds the memory use.

    Returns:
        list[torch.Tensor]: One rotation from images to texts for every matching.
    """
    rotations = []
    for start in range(0, config.num_restarts, chunk):
        num_restarts = min(chunk, config.num_restarts - start)
        centers_x, centers_y = (
            kmeans(z, config.num_clusters, num_restarts, config.batch_size, generator)
            for z in (x, y)
        )
        gram_x, gram_y = centered_gram(centers_x), centered_gram(centers_y)
        perm = solve_qap(-gram_x, gram_y, generator, config.num_chains)
        centers_y = centers_y.gather(1, perm[..., None].expand_as(centers_y))
        centers_x = centers_x - centers_x.mean(dim=1, keepdim=True)
        centers_y = centers_y - centers_y.mean(dim=1, keepdim=True)
        rotations += [polar(cov) for cov in centers_x.mT @ centers_y]
    return rotations


@torch.inference_mode()
def successive_halving(
    maps: list[torch.Tensor],
    refiner: Refiner,
    held_x: torch.Tensor,
    held_y: torch.Tensor,
    config: AlignerConfig,
) -> list[torch.Tensor]:
    """Refine all maps for a few rounds, keep the better half, and double the rounds.

    A wrong matching of clusters can score higher than the correct one. The maps are therefore
    judged on held-out single items. Every stage costs about the same (Jamieson and Talwalkar,
    2016).

    Args:
        maps (list[torch.Tensor]): Rotations between the spaces of the refiner.
        refiner (Refiner): Holds the images and texts to refine on.
        held_x (torch.Tensor): Held-out images.
        held_y (torch.Tensor): Held-out texts, not paired with `held_x`.
        config (AlignerConfig): The settings.

    Returns:
        list[torch.Tensor]: The refined maps that are left, at most `num_finalists`.
    """
    while len(maps) > config.num_finalists:
        # 2, 4, 8, 16 and 32 rounds with the default settings
        rounds = max(2, 2 * config.rounds * config.num_finalists // len(maps))
        refined, scores = [], []
        for w in maps:
            w, matching_w = refiner(w, None, rounds, config.average, seed=refiner.seed + rounds)
            refined.append(w)
            scores.append(refiner.score(matching_w, held_x, held_y))
        order = sorted(range(len(maps)), key=lambda i: -scores[i])
        maps = [refined[i] for i in order[: len(maps) // 2]]
    return maps
