"""SinkSieve against a map fitted with true pairs."""

from common import evaluate, get_parser, save_results, select

from unpaired_align import EmbeddingDataset, UnpairedAligner, fit_paired


def main(config):
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    images, texts = data.get_images(image_idx), data.get_texts(text_idx)
    encoders = config.image_encoder, config.text_encoder

    fit_images, fit_texts = images, texts
    if config.one_encoder:
        fit_images, fit_texts = select(images, encoders[0]), select(texts, encoders[1])
    alignment = UnpairedAligner().fit(fit_images, fit_texts, seed=config.seed)
    unpaired = evaluate(alignment, data, *encoders)

    # Pairs are only used for the reference and to measure the result
    true_texts = data.get_texts(image_idx)
    paired = fit_paired(select(images, encoders[0]), select(true_texts, encoders[1]))
    paired = evaluate(paired, data, *encoders)

    results = {
        "unpaired": unpaired["rotation"],
        "unpaired, CCA": unpaired["cca"],
        "paired": paired["rotation"],
        "paired, CCA": paired["cca"],
    }
    name = f"{data.name}_one_encoder" if config.one_encoder else data.name
    save_results(config, "main_results", name, results, **alignment.info)


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument("--one_encoder", action="store_true", help="Fit on the tested pair only")
    main(parser.parse_args())
