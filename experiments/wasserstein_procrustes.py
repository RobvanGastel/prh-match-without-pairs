"""The baseline of Schnaus et al. (2026) on the same split, with their own code (CPU).

It uses one encoder per side. Clone https://github.com/dominik-schnaus/unpaired-rosetta
and add the folder to PYTHONPATH.
"""

import time

from common import get_parser, save_results
from unpaired_rosetta import WassersteinProcrustes
from unpaired_rosetta.linalg import center_and_normalize

from unpaired_align import EmbeddingDataset, recall_at_k


def main(config):
    data = EmbeddingDataset(config.data)
    image_idx, text_idx = data.unpaired_split(config.seed, config.max_items)
    images, texts = data.images[config.image_encoder], data.texts[config.text_encoder]

    start = time.time()
    aligner = WassersteinProcrustes(num_workers=config.num_workers, num_threads=config.num_workers)
    aligner.fit(images[image_idx], texts[text_idx], randomness=config.seed)
    seconds = round(time.time() - start)

    mapped = aligner.transform(images[data.test])
    recall = recall_at_k(mapped, center_and_normalize(texts[data.test].float(), aligner.mean_y))
    results = {"Wasserstein Procrustes": recall}
    save_results(config, "wasserstein_procrustes", data.name, results, seconds=seconds)


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.add_argument("--num_workers", type=int, default=8)
    main(parser.parse_args())
