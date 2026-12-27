"""The baseline of Yin et al. (2026) on the same split, with their own code (CPU).

Install it with `pip install git+https://github.com/xuanhuayin/ConsensusAlign`.
"""

from common import get_parser, save_results
from consensusalign import ConsensusAlign, WPConfig

from unpaired_align import EmbeddingDataset


def main(config):
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    wp = WPConfig(
        num_restarts=config.num_restarts,
        num_workers=config.num_workers,
        num_threads=config.num_workers,
    )
    model = ConsensusAlign.fit(
        data.get_images(image_idx), data.get_texts(text_idx), seed=config.seed, wp=wp
    )

    interface = model.interface(config.image_encoder, config.text_encoder)
    images, texts = data.get_images(data.test), data.get_texts(data.test)
    scores = interface.similarity(images[config.image_encoder], texts[config.text_encoder])
    true = scores.diagonal()
    ranks = [(s >= true[:, None]).sum(dim=1) for s in (scores, scores.T)]
    recall = 50 * sum((r <= 5).float().mean().item() for r in ranks)
    save_results(config, "consensus_align", data.name, {"ConsensusAlign": recall})


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--num_restarts", type=int, default=30, help="30 is their default")
    main(parser.parse_args())
