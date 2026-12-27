import torch


def solve_qap(
    cost_x: torch.Tensor,
    cost_y: torch.Tensor,
    generator: torch.Generator,
    num_chains: int = 512,
    chunk: int = 16,
) -> torch.Tensor:
    """Quadratic assignment, finds the permutation p that minimises sum_ij X_ij * Y_p(i)p(j).

    Every problem gets `num_chains` random starts. Each start runs Frank-Wolfe, is rounded to
    a permutation, and is then improved with pairwise swaps and random kicks.

    Args:
        cost_x (torch.Tensor): Symmetric matrices (B, C, C).
        cost_y (torch.Tensor): Symmetric matrices (B, C, C).
        generator (torch.Generator): Source of the random starts.
        num_chains (int, optional): Random starts per problem. Defaults to 512.
        chunk (int, optional): Problems solved at the same time, bounds the memory use.

    Returns:
        torch.Tensor: The best permutation of every problem (B, C).
    """
    perms = [
        _solve_chunk(cost_x[i : i + chunk], cost_y[i : i + chunk], generator, num_chains)
        for i in range(0, len(cost_x), chunk)
    ]
    return torch.cat(perms)


def _solve_chunk(cost_x, cost_y, generator, num_chains, kicks=(3, 4, 5, 6, 4, 5)):
    b, c, _ = cost_x.shape
    device = cost_x.device
    x = cost_x.repeat_interleave(num_chains, dim=0)
    y = cost_y.repeat_interleave(num_chains, dim=0)

    perm = _greedy_round(_frank_wolfe(cost_x, cost_y, generator, num_chains))
    perm, energy = swap_search(x, y, perm, max_steps=45)

    for i, kick in enumerate(kicks):
        start = perm
        if i == 3:
            # Restart all chains from the best quarter
            top = energy.view(b, num_chains).topk(max(1, num_chains // 4), largest=False).indices
            top = top.repeat(1, 4)[:, :num_chains]
            problem = torch.arange(b, device=device)[:, None]
            start = perm.view(b, num_chains, c)[problem, top].reshape(-1, c)
        new_perm, new_energy = swap_search(x, y, _kick(start, kick, generator), max_steps=40)
        better = new_energy < energy
        energy = torch.where(better, new_energy, energy)
        perm = torch.where(better[:, None], new_perm, perm)

    best = energy.view(b, num_chains).argmin(dim=1)
    return perm.view(b, num_chains, c)[torch.arange(b, device=device), best]


def _doubly_stochastic(log_p: torch.Tensor, steps: int = 12) -> torch.Tensor:
    log_p = log_p - log_p.amax(dim=(1, 2), keepdim=True)
    for _ in range(steps):
        log_p = log_p - torch.logsumexp(log_p, dim=2, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
    return log_p.exp()


def _frank_wolfe(cost_x, cost_y, generator, num_chains, steps=35):
    """Frank-Wolfe with exact line search on the relaxed problem."""
    scale = cost_x.abs().amax(dim=(1, 2)) * cost_y.abs().amax(dim=(1, 2))
    scale = scale.clamp_min(1e-8).sqrt().view(-1, 1, 1)
    x = (cost_x / scale).repeat_interleave(num_chains, dim=0)
    y = (cost_y / scale).repeat_interleave(num_chains, dim=0)

    noise = torch.randn(x.shape, generator=generator, device=x.device)
    p = _doubly_stochastic(2.0 * noise)
    for step in range(steps):
        grad = 2.0 * torch.bmm(torch.bmm(x, p), y)
        temperature = 0.2 * 0.025 ** (step / (steps - 1))
        std = grad.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        d = _doubly_stochastic(-grad / (std * temperature)) - p

        quad = (torch.bmm(torch.bmm(x, d), y) * d).sum(dim=(1, 2))
        lin = (grad * d).sum(dim=(1, 2))
        convex = (-lin / (2.0 * quad.clamp_min(1e-9))).clamp(0.0, 1.0)
        concave = (quad + lin < 0.0).float()
        p = p + torch.where(quad > 1e-8, convex, concave).view(-1, 1, 1) * d
    return p


def _greedy_round(p: torch.Tensor) -> torch.Tensor:
    b, c, _ = p.shape
    scores = p.clone()
    batch = torch.arange(b, device=p.device)
    perm = torch.empty(b, c, dtype=torch.long, device=p.device)
    for _ in range(c):
        best = scores.view(b, -1).argmax(dim=1)
        row, col = best // c, best % c
        perm[batch, row] = col
        scores[batch, row] = -1e9
        scores[batch, :, col] = -1e9
    return perm


def swap_search(cost_x, cost_y, perm, max_steps):
    """Repeat the best swap of two elements until no swap lowers the energy."""
    b, c = perm.shape
    batch = torch.arange(b, device=perm.device)
    row = batch[:, None]
    u, v = torch.triu_indices(c, c, offset=1, device=perm.device)
    diag = torch.diagonal(cost_x, dim1=1, dim2=2)[..., None] * torch.diagonal(
        cost_y, dim1=1, dim2=2
    ).unsqueeze(1)
    eye = torch.eye(c, dtype=torch.bool, device=perm.device)
    x, y = cost_x.masked_fill(eye, 0.0), cost_y.masked_fill(eye, 0.0)

    for _ in range(max_steps):
        m = torch.bmm(x, torch.gather(y, 1, perm[..., None].expand(-1, -1, c)))
        pu, pv = perm[:, u], perm[:, v]
        delta = 2.0 * (
            m[row, u, pv]
            + m[row, v, pu]
            - m[row, u, pu]
            - m[row, v, pv]
            + 2.0 * x[row, u, v] * y[row, pu, pv]
        )
        delta = delta + (diag[row, u, pv] + diag[row, v, pu] - diag[row, u, pu] - diag[row, v, pv])
        best_delta, best = delta.min(dim=1)
        improved = best_delta < -1e-7
        if not improved.any():
            break
        i, a, z = batch[improved], u[best[improved]], v[best[improved]]
        perm[i, a], perm[i, z] = perm[i, z], perm[i, a]

    y_perm = torch.gather(y, 1, perm[..., None].expand(-1, -1, c))
    y_perm = torch.gather(y_perm, 2, perm[:, None].expand(-1, c, -1))
    energy = (x * y_perm).sum(dim=(1, 2)) + torch.gather(diag, 2, perm[..., None]).sum(dim=(1, 2))
    return perm, energy


def _kick(perm: torch.Tensor, size: int, generator: torch.Generator) -> torch.Tensor:
    """Rotate `size` random elements of every permutation."""
    perm = perm.clone()
    batch = torch.arange(len(perm), device=perm.device)[:, None]
    order = torch.rand(perm.shape, generator=generator, device=perm.device).argsort(dim=1)
    pos = order[:, :size]
    perm[batch, pos] = torch.roll(perm[batch, pos], shifts=1, dims=1)
    return perm
