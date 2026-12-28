"""Refine the map that was fitted with true pairs, and follow it round by round."""

import torch
from common import get_parser, save_results

from unpaired_align import EmbeddingDataset, recall_at_k
from unpaired_align.algorithm import Refiner
from unpaired_align.ops import center, polar


def main(config):
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    images, all_texts = data.images[config.image_encoder], data.texts[config.text_encoder]
    mean_x = images[image_idx].float().mean(dim=0, keepdim=True)
    mean_y = all_texts[text_idx].float().mean(dim=0, keepdim=True)

    def get_images(idx):
        return center(images[idx].float(), mean_x).cuda()

    def get_texts(idx):
        return center(all_texts[idx].float(), mean_y).cuda()

    test_x, test_y = get_images(data.test), get_texts(data.test)
    recall = []

    def measure(w: torch.Tensor):
        recall.append(recall_at_k(test_x @ w, test_y))

    # The texts of these images are not among the texts of the refinement
    x = get_images(image_idx)
    start = polar(x.T @ get_texts(image_idx))
    measure(start)
    refiner = Refiner(x, get_texts(text_idx), seed=config.seed)
    w, _ = refiner(start, rounds=31, callback=measure)
    measure(w)

    results = {"paired": recall[0], "after refinement": recall[-1]}
    save_results(config, "drift", data.name, results, rounds=recall[:-1])


if __name__ == "__main__":
    main(get_parser(__doc__).parse_args())
