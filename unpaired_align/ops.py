import torch
import torch.nn.functional as F


def center(x: torch.Tensor, mean: torch.Tensor | None = None) -> torch.Tensor:
    """Subtract the mean and scale every row to unit length."""
    mean = x.mean(dim=0, keepdim=True) if mean is None else mean
    return F.normalize(x - mean, dim=-1)


def polar(mat: torch.Tensor, steps: int = 24) -> torch.Tensor:
    """The (semi-)orthogonal matrix closest to `mat`, the solution of the Procrustes problem.

    Small matrices use an SVD. Larger ones use Newton-Schulz iterations, which only need
    matrix products and are several times faster on a GPU.
    """
    a = mat.float()
    if min(a.shape) <= 512:
        u, _, vh = torch.linalg.svd(a, full_matrices=False)
        return u @ vh
    if a.shape[0] < a.shape[1]:
        return polar(mat.T, steps).T

    # Scale by the largest singular value, estimated with power iterations
    v = F.normalize(torch.ones(a.shape[1], 1, device=a.device), dim=0)
    for _ in range(8):
        v = a.T @ F.normalize(a @ v, dim=0)
        sigma = v.norm()
        v = v / sigma
    x = a / (sigma * 1.02)

    eye = torch.eye(a.shape[1], device=a.device)
    for step in range(steps):
        gram = x.T @ x
        if step < 14:
            x = x @ (1.875 * eye - 1.25 * gram + 0.375 * gram @ gram)
        else:
            x = 0.5 * (x @ (3.0 * eye - gram))
    return x


def sinkhorn(scores: torch.Tensor, eps: float, steps: int = 30, chunk: int = 2048) -> torch.Tensor:
    """Entropic matching between rows and columns with uniform marginals.

    Args:
        scores (torch.Tensor): Similarities (N, M). Overwritten in place to save memory.
        eps (float): Softness, a smaller value gives a harder matching.
        steps (int, optional): Number of row and column updates. Defaults to 30.
        chunk (int, optional): Rows or columns per update, bounds the memory use.

    Returns:
        torch.Tensor: The matching (N, M), every row sums to one.
    """
    log_k = scores.div_(eps)
    n, m = log_k.shape
    v = torch.zeros(m, device=log_k.device)

    def update_rows(v):
        rows = [torch.logsumexp(log_k[i : i + chunk] + v, dim=1) for i in range(0, n, chunk)]
        return -torch.cat(rows)

    def update_cols(u):
        cols = [
            torch.logsumexp(log_k[:, j : j + chunk] + u[:, None], dim=0) for j in range(0, m, chunk)
        ]
        return -torch.cat(cols)

    for _ in range(steps):
        u = update_rows(v)
        v = update_cols(u)
    log_k += update_rows(v)[:, None]
    log_k += v
    return log_k.exp_()


def principal_axes(
    x: torch.Tensor, rank: int, whitening: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top principal directions of `x` and a scale for each of them.

    Args:
        x (torch.Tensor): Centered embeddings (N, D).
        rank (int): Number of directions to keep.
        whitening (float, optional): Scale directions by variance^-whitening. 0 keeps the
            variance and 0.5 removes it completely. Defaults to 0.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The directions (D, rank) and scales (rank,).
    """
    variance, axes = torch.linalg.eigh((x.T @ x / len(x)).double())
    variance, axes = variance.clamp_min(1e-8).flip(0), axes.flip(1)
    scale = (variance[:rank] / variance.mean()) ** -whitening
    return axes[:, :rank].float(), scale.float()


def inverse_sqrt_covariance(x: torch.Tensor) -> torch.Tensor:
    """Regularised whitening matrix (D, D), the ridge equals the mean variance."""
    variance, axes = torch.linalg.eigh((x.T @ x / len(x)).double())
    variance = variance.clamp_min(0)
    return axes @ torch.diag((variance + variance.mean()).rsqrt()) @ axes.T


def effective_rank(x: torch.Tensor, max_samples: int = 8000) -> float:
    """Exponential of the entropy of the normalised PCA spectrum."""
    x = x[:max_samples]
    variance = torch.linalg.eigvalsh(x.T @ x / len(x)).clamp_min(1e-12)
    p = variance / variance.sum()
    return torch.exp(-(p * p.log()).sum()).item()
