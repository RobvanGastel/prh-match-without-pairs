"""Fit a start on a few true pairs, and refine it on items without pairs."""

from common import get_parser, save_results

from unpaired_align import EmbeddingDataset, recall_at_k
from unpaired_align.algorithm import Refiner
from unpaired_align.ops import center, polar


def main(config):
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    images, texts = data.images[config.image_encoder], data.texts[config.text_encoder]
    x, y = images[image_idx].float(), texts[text_idx].float()
    mean_x, mean_y = x.mean(dim=0, keepdim=True), y.mean(dim=0, keepdim=True)

    x, y = center(x, mean_x).cuda(), center(y, mean_y).cuda()
    # The texts of these images are not among the texts of the refinement
    true_y = center(texts[image_idx].float(), mean_y).cuda()
    test_x = center(images[data.test].float(), mean_x).cuda()
    test_y = center(texts[data.test].float(), mean_y).cuda()

    refiner = Refiner(x, y, seed=config.seed)
    results = {}
    for n in config.num_pairs:
        start = polar(x[:n].T @ true_y[:n])
        results[f"{n} pairs"] = recall_at_k(test_x @ start, test_y)
        results[f"{n} pairs, refined"] = recall_at_k(test_x @ refiner(start, rounds=31)[0], test_y)
    save_results(config, "pairs_needed", data.name, results)


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument(
        "--num_pairs", type=int, nargs="+", default=[3, 5, 10, 20, 30, 50, 100, 300, 1000]
    )
    main(parser.parse_args())
