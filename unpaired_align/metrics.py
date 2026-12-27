import torch
import torch.nn.functional as F


@torch.inference_mode()
def recall_at_k(images: torch.Tensor, texts: torch.Tensor, k: int = 5, chunk: int = 2048) -> float:
    """Recall@k in percent, averaged over image-to-text and text-to-image retrieval.

    Args:
        images (torch.Tensor): Image embeddings (N, D).
        texts (torch.Tensor): Text embeddings (N, D), row i belongs to image i.
        k (int, optional): Defaults to 5.
        chunk (int, optional): Queries per step, bounds the memory use.
    """
    images, texts = F.normalize(images, dim=-1), F.normalize(texts, dim=-1)
    # A NaN never ranks above the true match and would count as a perfect result
    assert images.isfinite().all() and texts.isfinite().all(), "Embeddings are not finite"

    ranks = []
    for queries, keys in ((images, texts), (texts, images)):
        for i in range(0, len(queries), chunk):
            scores = queries[i : i + chunk] @ keys.T
            true = scores.diagonal(offset=i)[:, None]
            ties = (scores == true).sum(dim=1) - 1
            ranks.append((scores > true).sum(dim=1) + 0.5 * ties + 1)
    return 100 * (torch.cat(ranks) <= k).float().mean().item()
