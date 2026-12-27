import math

import torch


def kmeans(
    x: torch.Tensor,
    num_clusters: int,
    num_restarts: int,
    batch_size: int,
    generator: torch.Generator,
    steps: int = 50,
    chunk: int = 32,
) -> torch.Tensor:
    """Independent k-means runs in parallel, each one on its own random batch.

    Returns:
        torch.Tensor: The cluster centers (num_restarts, num_clusters, D).
    """
    centers = []
    for start in range(0, num_restarts, chunk):
        runs = min(chunk, num_restarts - start)
        batch_size = min(batch_size, len(x))
        idx = torch.stack(
            [
                torch.randperm(len(x), generator=generator, device=x.device)[:batch_size]
                for _ in range(runs)
            ]
        )
        batch = x[idx]
        init = _greedy_init(batch, num_clusters, generator)
        centers.append(_lloyd(batch, init, steps))
    return torch.cat(centers)


def _greedy_init(x: torch.Tensor, num_clusters: int, generator: torch.Generator) -> torch.Tensor:
    """Greedy k-means++, picks the best of a few candidates for every new center."""
    runs, n, dim = x.shape
    run = torch.arange(runs, device=x.device)
    num_trials = 2 + int(math.log(num_clusters))
    sq_norm = (x * x).sum(dim=-1)

    centers = torch.empty(runs, num_clusters, dim, device=x.device)
    first = torch.randint(0, n, (runs,), generator=generator, device=x.device)
    centers[:, 0] = x[run, first]
    c = centers[:, :1]
    dist = sq_norm + (c * c).sum(dim=-1) - 2.0 * (x @ c.transpose(1, 2)).squeeze(-1)
    dist = dist.clamp_min(0.0)

    for j in range(1, num_clusters):
        prob = dist / dist.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        idx = torch.multinomial(prob, num_trials, replacement=True, generator=generator)
        trial = x[run[:, None], idx]
        trial_dist = (
            sq_norm[:, None]
            + (trial * trial).sum(dim=-1)[..., None]
            - 2.0 * torch.bmm(trial, x.transpose(1, 2))
        ).clamp_min(0.0)
        trial_dist = torch.minimum(dist[:, None], trial_dist)
        best = trial_dist.sum(dim=-1).argmin(dim=-1)
        centers[:, j] = trial[run, best]
        dist = trial_dist[run, best]
    return centers


def _lloyd(x: torch.Tensor, centers: torch.Tensor, steps: int, tol: float = 1e-4) -> torch.Tensor:
    runs, n, _ = x.shape
    sq_norm = (x * x).sum(dim=-1)
    for _ in range(steps):
        dist = (
            sq_norm[..., None]
            + (centers * centers).sum(dim=-1)[:, None]
            - 2.0 * torch.bmm(x, centers.transpose(1, 2))
        )
        one_hot = torch.zeros(runs, centers.shape[1], n, device=x.device)
        one_hot.scatter_(1, dist.argmin(dim=-1)[:, None], 1.0)
        counts = one_hot.sum(dim=-1, keepdim=True)
        # An empty cluster keeps its previous center
        new_centers = torch.where(
            counts < 0.5, centers, torch.bmm(one_hot, x) / counts.clamp_min(1.0)
        )
        shift = (new_centers - centers).norm(dim=-1).max()
        centers = new_centers
        if shift < tol:
            break
    return centers
