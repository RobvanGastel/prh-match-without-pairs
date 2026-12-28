"""Fit a rotation on the true pairs of one dataset, and test it on the pairs of another."""

import torch
from common import get_parser, save_results

from unpaired_align import EmbeddingDataset, recall_at_k
from unpaired_align.ops import center, polar


def main(config):
    data, pair_data = EmbeddingDataset(config.data), EmbeddingDataset(config.pair_data)
    image_idx, _ = data.unpaired_split(config.seed, config.max_items)
    generator = torch.Generator().manual_seed(config.seed)
    pair_idx = pair_data.train[torch.randperm(len(pair_data.train), generator=generator)]
    pair_idx = pair_idx[: len(image_idx)]

    def get(features, idx):
        return features[idx].float().cuda()

    x = get(pair_data.images[config.image_encoder], pair_idx)
    y = get(pair_data.texts[config.text_encoder], pair_idx)
    w = polar(center(x).T @ center(y))

    # The images are centered on their own dataset, which needs no pairs
    mean_x = get(data.images[config.image_encoder], image_idx).mean(dim=0, keepdim=True)
    test_x = center(get(data.images[config.image_encoder], data.test), mean_x)
    test_y = center(get(data.texts[config.text_encoder], data.test), y.mean(dim=0, keepdim=True))
    results = {"transferred": recall_at_k(test_x @ w, test_y)}
    save_results(config, "transfer", f"{data.name}_{pair_data.name}", results)


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument("--pair_data", type=str, required=True, help="Dataset with the true pairs")
    main(parser.parse_args())
