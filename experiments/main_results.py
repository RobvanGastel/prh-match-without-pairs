"""The full method against a map fitted with true pairs."""

from common import evaluate, get_parser, save_results, select

from unpaired_align import EmbeddingDataset, UnpairedAligner, fit_paired
from unpaired_align.model import POOLED


def main(config):
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    images, texts = data.get_images(image_idx), data.get_texts(text_idx)
    encoders = config.image_encoder, config.text_encoder

    alignment = UnpairedAligner().fit(images, texts, seed=config.seed)
    unpaired, pooled = (
        evaluate(alignment, data, *encoders),
        evaluate(alignment, data, POOLED, POOLED),
    )

    # Pairs are only used for the reference and to measure the result
    true_texts = data.get_texts(image_idx)
    paired = fit_paired(select(images, encoders[0]), select(true_texts, encoders[1]))
    paired = evaluate(paired, data, *encoders)

    results = {
        "unpaired": unpaired["rotation"],
        "unpaired, CCA": unpaired["cca"],
        "unpaired, all encoders at test time": pooled["rotation"],
        "unpaired, all encoders at test time, CCA": pooled["cca"],
        "paired": paired["rotation"],
        "paired, CCA": paired["cca"],
    }
    save_results(config, "main_results", data.name, results, **alignment.info)


if __name__ == "__main__":
    main(get_parser(__doc__).parse_args())
