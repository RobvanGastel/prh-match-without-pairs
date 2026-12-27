"""Images from one dataset and texts from another, tested on pairs of the image dataset."""

import torch
from common import evaluate, get_parser, save_results, select

from unpaired_align import EmbeddingDataset, UnpairedAligner, fit_paired


def main(config):
    data, text_data = EmbeddingDataset(config.data), EmbeddingDataset(config.text_data)
    encoders = config.image_encoder, config.text_encoder
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)

    # Any training text of the other dataset can be used
    generator = torch.Generator().manual_seed(config.seed)
    text_idx = text_data.train[torch.randperm(len(text_data.train), generator=generator)]
    size = min(len(image_idx), len(text_idx), config.max_items)
    image_idx = image_idx[torch.randperm(len(image_idx), generator=generator)[:size]]
    text_idx = text_idx[:size]
    images, texts = data.get_images(image_idx), text_data.get_texts(text_idx)

    results, scores = {}, {}

    def record(name, alignment):
        results[name] = evaluate(alignment, data, *encoders)["rotation"]
        if alignment.info:
            chosen = alignment.info["candidates"][alignment.info["chosen"]]
            scores[name] = chosen["score"]

    if not config.skip_search:
        record("search", UnpairedAligner().fit(images, texts, seed=config.seed))

    # A map from the pairs of the text dataset, centered on the images it is applied to
    other_images = text_data.get_images(text_idx)
    transfer = fit_paired(other_images, texts).recenter(images, texts)
    refined = UnpairedAligner().fit(images, texts, seed=config.seed, start=transfer)
    record("transferred map, refined", refined)
    image_encoder, text_encoder = encoders
    transfer = fit_paired(select(other_images, image_encoder), select(texts, text_encoder))
    record("transferred map", transfer.recenter(images, texts))
    name = f"{data.name}_{text_data.name}"
    save_results(config, "cross_dataset", name, results, held_out_scores=scores)


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument("--text_data", type=str, required=True, help="Dataset of the texts")
    parser.add_argument("--skip_search", action="store_true", help="Only refine the good map")
    main(parser.parse_args())
