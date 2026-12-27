"""The full method with parts of the search or the refinement switched off."""

from common import evaluate, get_parser, save_results

from unpaired_align import AlignerConfig, EmbeddingDataset, UnpairedAligner

NO_ITEM_SEARCH = {"num_separate": 0, "num_averaged": 0}
VARIANTS = {
    "one_start": {**NO_ITEM_SEARCH, "search_whitening": (0.0,), "num_consensus": 1},
    "no_whitened_starts": {**NO_ITEM_SEARCH, "search_whitening": (0.0,), "num_consensus": 16},
    "consensus_search": NO_ITEM_SEARCH,
    "item_search": {"num_consensus": 0},
    "one_pass": {"passes": 1},
    "full": {},
}


def main(config):
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    aligner = UnpairedAligner(AlignerConfig(**VARIANTS[config.variant]))
    alignment = aligner.fit(data.get_images(image_idx), data.get_texts(text_idx), seed=config.seed)
    recall = evaluate(alignment, data, config.image_encoder, config.text_encoder)["rotation"]
    name = f"{data.name}_{config.variant}"
    save_results(config, "ablation", name, {config.variant: recall}, **alignment.info)


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument("--variant", type=str, default="full", choices=VARIANTS)
    main(parser.parse_args())
