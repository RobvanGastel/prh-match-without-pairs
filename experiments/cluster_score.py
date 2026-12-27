"""Compare the cluster score of the matching that the search selects with the correct one."""

import torch
from common import get_parser, save_results
from scipy.optimize import linear_sum_assignment

from unpaired_align import AlignerConfig, EmbeddingDataset
from unpaired_align.algorithm.clustering import kmeans
from unpaired_align.algorithm.qap import solve_qap, swap_search
from unpaired_align.algorithm.search import centered_gram, search_rank
from unpaired_align.ops import center, polar, principal_axes


@torch.inference_mode()
def main(config):
    cfg = AlignerConfig(num_restarts=32)
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    texts = data.texts[config.text_encoder]
    x = center(data.images[config.image_encoder][image_idx].float()).cuda()
    y = texts[text_idx].float()
    mean_y = y.mean(dim=0, keepdim=True)
    y, true_y = center(y, mean_y).cuda(), center(texts[image_idx].float(), mean_y).cuda()

    rank = search_rank(x, y)
    axes_x, axes_y = principal_axes(x, rank)[0], principal_axes(y, rank)[0]
    x, y, true_y = (center(z, 0.0) for z in (x @ axes_x, y @ axes_y, true_y @ axes_y))

    generator = torch.Generator(device="cuda").manual_seed(config.seed)
    centers_x, centers_y = (
        kmeans(z, cfg.num_clusters, cfg.num_restarts, cfg.batch_size, generator) for z in (x, y)
    )
    gram_x, gram_y = centered_gram(centers_x), centered_gram(centers_y)
    selected = solve_qap(-gram_x, gram_y, generator, cfg.num_chains)

    # The correct matching comes from true pairs, and gets the same local search
    w = polar(x.T @ true_y)
    similarity = center(centers_x - centers_x.mean(dim=1, keepdim=True), 0.0) @ w
    similarity = similarity @ center(centers_y - centers_y.mean(dim=1, keepdim=True), 0.0).mT
    correct = [linear_sum_assignment(-s)[1] for s in similarity.cpu().numpy()]
    correct = torch.stack([torch.from_numpy(p) for p in correct]).cuda()
    correct, _ = swap_search(-gram_x, gram_y, correct, max_steps=60)

    def score(perm):
        matched = torch.stack([g[p][:, p] for g, p in zip(gram_y, perm)])
        norm = gram_x.flatten(1).norm(dim=1) * gram_y.flatten(1).norm(dim=1)
        return ((gram_x * matched).sum(dim=(1, 2)) / norm).median().item()

    results = {"selected matching": score(selected), "correct matching": score(correct)}
    save_results(config, "cluster_score", data.name, results)


if __name__ == "__main__":
    main(get_parser(__doc__).parse_args())
