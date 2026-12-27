"""Remove photos that look like a photo on the text side, and count the starts that work."""

import logging

import torch
import torch.nn.functional as F
from common import get_parser, save_results

from unpaired_align import AlignerConfig, EmbeddingDataset, recall_at_k
from unpaired_align.algorithm.search import consensus_search
from unpaired_align.model import EncoderPool

ENCODERS = "dinov2_g", "dinov3_l"


def nearest_similarity(data, image_idx, text_idx, chunk=2000):
    """Cosine of every photo to its nearest photo on the text side, the lowest of two encoders."""
    photos = [F.normalize(data.images[k][text_idx].float(), dim=-1).cuda() for k in ENCODERS]
    nearest = []
    for idx in image_idx.split(chunk):
        x = [F.normalize(data.images[k][idx].float(), dim=-1).cuda() for k in ENCODERS]
        nearest.append(torch.minimum(*(a @ b.T for a, b in zip(x, photos))).amax(dim=1).cpu())
    return torch.cat(nearest)


def nearest_others(data, image_idx, look_alike):
    """For every look-alike the most similar photo that is not one itself, each used once."""
    x = F.normalize(data.images[ENCODERS[0]][image_idx].float(), dim=-1).cuda()
    free = ~look_alike.cuda()
    remove = torch.zeros_like(look_alike)
    for i in torch.where(look_alike)[0].tolist():
        j = (x @ x[i]).masked_fill(~free, -1.0).argmax()
        free[j], remove[j] = False, True
    return remove


@torch.inference_mode()
def main(config):
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    generator = torch.Generator().manual_seed(config.seed)

    remove = torch.zeros(len(image_idx), dtype=torch.bool)
    if config.remove != "none":
        remove = nearest_similarity(data, image_idx, text_idx) > config.threshold
        if config.remove == "random":
            remove = remove[torch.randperm(len(remove), generator=generator)]
        elif config.remove == "nearest":
            remove = nearest_others(data, image_idx, remove)
    logging.info(f"Removing {remove.sum()} of {len(remove)} photos")
    image_idx = image_idx[~remove]
    text_idx = text_idx[torch.randperm(len(text_idx), generator=generator)[: len(image_idx)]]

    cfg = AlignerConfig()
    image_pool = EncoderPool(data.get_images(image_idx), cfg.dim)
    text_pool = EncoderPool(data.get_texts(text_idx), cfg.dim)
    test_x = image_pool(data.get_images(data.test))
    test_y = text_pool(data.get_texts(data.test))

    recall = {whitening: [] for whitening in cfg.search_whitening}
    for i in range(cfg.num_consensus * len(recall)):
        whitening = cfg.search_whitening[i % len(recall)]
        start = consensus_search(
            image_pool.latent, text_pool.latent, whitening, cfg, seed=100 * config.seed + i
        )
        recall[whitening].append(recall_at_k(test_x @ start.weight, test_y))

    results = {
        f"working starts, whitening {whitening}": sum(r > 20 for r in values)
        for whitening, values in recall.items()
    }
    name = f"{data.name}_{config.remove}"
    if config.remove != "none":
        name += f"_{config.threshold}"
    save_results(config, "look_alikes", name, results, removed=int(remove.sum()), recall=recall)


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument(
        "--remove",
        type=str,
        default="none",
        choices=["none", "look_alikes", "random", "nearest"],
        help="Look-alikes, equally many random photos, or their nearest photo without look-alike",
    )
    parser.add_argument("--threshold", type=float, default=0.9, help="Cosine of a look-alike")
    main(parser.parse_args())
