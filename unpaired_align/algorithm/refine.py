from collections.abc import Callable

import torch
import torch.nn.functional as F

from ..ops import polar, principal_axes, sinkhorn


def draw_batch(
    x: torch.Tensor, y: torch.Tensor, size: int | None, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent random indices for both sides, all items when `size` is None."""
    i = torch.randperm(len(x), generator=generator, device=x.device)[:size]
    j = torch.randperm(len(y), generator=generator, device=y.device)[:size]
    return i, j


class Refiner:
    def __init__(
        self, x: torch.Tensor, y: torch.Tensor, rank: int = 768, batch_size: int = 10000, seed=0
    ):
        """Alternates between matching random batches and refitting the map to the matches.

        Items are matched on their leading principal directions, the matching space.

        Args:
            x (torch.Tensor): Centered image embeddings (N, D_x).
            y (torch.Tensor): Centered text embeddings (M, D_y), not paired with `x`.
            rank (int, optional): Directions in the matching space. Defaults to 768.
            batch_size (int, optional): Images and texts per step. Defaults to 10000.
            seed (int, optional): Seed for the batches. Defaults to 0.
        """
        self.x, self.y = x, y
        self.axes_x, self.axes_y = (principal_axes(z, rank) for z in (x, y))
        self.a, self.b = self.matching_space(x, y)
        self.batch_size = batch_size
        self.seed = seed

    def matching_space(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return F.normalize(x @ self.axes_x, dim=-1), F.normalize(y @ self.axes_y, dim=-1)

    @torch.inference_mode()
    def __call__(
        self,
        w: torch.Tensor,
        features: tuple[torch.Tensor, torch.Tensor] | None = None,
        rounds: int = 32,
        average: int = 20,
        eps: float = 0.012,
        seed: int | None = None,
        callback: Callable[[torch.Tensor], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine a map, the first round matches with `features`.

        Args:
            w (torch.Tensor): The map to start from.
            features (tuple, optional): Features of the same images and texts that `w`
                connects. Defaults to `x` and `y`.
            rounds (int, optional): Number of rounds, at least 2. Defaults to 32.
            average (int, optional): Fit the final map to the last `average` matchings, the
                first round does not count.
            eps (float, optional): Softness of the matching, annealed to 35% of this value.
            seed (int, optional): Replaces the seed of the refiner.
            callback (callable, optional): Receives the map from `x` to `y` after every round.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The map from `x` to `y`, and the map between
                the matching spaces.
        """
        generator = torch.Generator(device=self.x.device)
        generator.manual_seed(self.seed if seed is None else seed)
        x, y, a, b = self.x, self.y, self.a, self.b
        x0, y0 = features or (x, y)

        i, j = draw_batch(x, y, self.batch_size, generator)
        plan = sinkhorn(x0[i] @ w @ y0[j].T, eps)
        w = polar(a[i].T @ (plan @ b[j]))
        if callback:
            callback(polar(x[i].T @ (plan @ y[j])))
        total, steps = 0, rounds - 1
        for step in range(steps):
            i, j = draw_batch(x, y, self.batch_size, generator)
            plan = sinkhorn(a[i] @ w @ b[j].T, eps * (1 - 0.65 * step / max(1, steps - 1)))
            w = polar(a[i].T @ (plan @ b[j]))
            if step >= steps - average or callback:
                cov = x[i].T @ (plan @ y[j])
            if step >= steps - average:
                total = total + cov
            if callback:
                callback(polar(cov))
            del plan
        return polar(total), w

    @torch.inference_mode()
    def score(self, w: torch.Tensor, held_x: torch.Tensor, held_y: torch.Tensor) -> float:
        """Score a map between the matching spaces on held-out items, without pairs.

        For every image, the similarity to its matched texts is compared with the similarity
        to all texts, in standard deviations. A higher score is better.
        """
        a, b = self.matching_space(held_x, held_y)
        scores = a @ w @ b.T
        plan = sinkhorn(scores.clone(), eps=0.006, steps=40)
        matched = (plan * scores).sum(dim=1)
        return ((matched - scores.mean(dim=1)) / scores.std(dim=1)).mean().item()
