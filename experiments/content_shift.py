"""Change the mix of topics on both sides, to test if different content makes the search fail."""

import torch
import torch.nn.functional as F
from common import evaluate, get_parser, save_results, select

from unpaired_align import EmbeddingDataset, UnpairedAligner, fit_paired
from unpaired_align.ops import center


def find_topics(
    photos: list[torch.Tensor], num_topics: int, steps: int = 25, sample: int = 12000
) -> list[torch.Tensor]:
    """Cluster the photos of one or two datasets, the captions play no role."""
    generator = torch.Generator().manual_seed(0)
    x = torch.cat([z[torch.randperm(len(z), generator=generator)[:sample]] for z in photos])
    mean = x.mean(dim=0, keepdim=True)
    x = center(x, mean).cuda()
    centers = x[torch.randperm(len(x), generator=generator)[:num_topics]]
    for _ in range(steps):
        one_hot = F.one_hot((x @ centers.T).argmax(dim=1), num_topics).float()
        centers = F.normalize(one_hot.T @ x + 1e-6 * centers, dim=1)
    return [(center(z, mean).cuda() @ centers.T).argmax(dim=1).cpu() for z in photos]


def draw(topics, pool, counts, generator) -> torch.Tensor:
    """Random items from `pool`, with the given number of items for every topic."""
    pool = pool[torch.randperm(len(pool), generator=generator)]
    return torch.cat([pool[topics[pool] == k][: int(n)] for k, n in enumerate(counts)])


def random_round(x, generator) -> torch.Tensor:
    return torch.floor(x + torch.rand(len(x), generator=generator))


def shifted_split(topics, shift: float, size: int, generator):
    """Split one dataset, a share `shift` of the texts would have to change topic to match."""
    order = torch.randperm(len(topics), generator=generator)
    images, texts = order[: len(order) // 2], order[len(order) // 2 :]
    share = topics.bincount() / len(topics)

    # Two groups of topics with about half of the items each, one is favoured on every side
    favoured, total = torch.zeros(len(share), dtype=torch.bool), 0.0
    for k in torch.randperm(len(share), generator=generator):
        if total + share[k] / 2 < 0.5:
            favoured[k] = True
            total += share[k].item()

    def counts(weight):
        scaled = torch.where(favoured, share * weight / total, share * (1 - weight) / (1 - total))
        return random_round(scaled * size, generator)

    images = draw(topics, images, counts(total + shift / 2), generator)
    return images, draw(topics, texts, counts(total - shift / 2), generator)


def balanced_split(image_topics, text_topics, size: int, generator):
    """Items of two datasets with the same number of images and texts for every topic."""
    images = torch.randperm(len(image_topics), generator=generator)[: len(image_topics) // 2]
    num_topics = int(max(image_topics.max(), text_topics.max())) + 1
    shared = torch.minimum(
        image_topics[images].bincount(minlength=num_topics),
        text_topics.bincount(minlength=num_topics),
    ).float()
    size = min(size, int(shared.sum()))
    counts = torch.minimum(shared, random_round(shared / shared.sum() * size, generator))
    images = draw(image_topics, images, counts, generator)
    return images, draw(text_topics, torch.arange(len(text_topics)), counts, generator)


def make_split(config, data: EmbeddingDataset, text_data: EmbeddingDataset):
    generator = torch.Generator().manual_seed(config.seed)
    photos = [d.images[config.image_encoder][d.train].float() for d in (data, text_data)]
    if config.text_data is None:
        (topics,) = find_topics(photos[:1], config.topics)
        images, texts = shifted_split(topics, config.shift, config.max_items, generator)
    else:
        # The topic of a text is the topic of its own photo, so this is a test and not a method
        topics = find_topics(photos, config.topics)
        images, texts = balanced_split(*topics, config.max_items, generator)
    size = min(len(images), len(texts))
    images, texts = (z[torch.randperm(len(z), generator=generator)[:size]] for z in (images, texts))
    return data.train[images], text_data.train[texts]


def main(config):
    data = EmbeddingDataset(config.data)
    text_data = EmbeddingDataset(config.text_data) if config.text_data else data
    encoders = config.image_encoder, config.text_encoder
    image_idx, text_idx = make_split(config, data, text_data)
    images, texts = data.get_images(image_idx), text_data.get_texts(text_idx)

    alignment = UnpairedAligner().fit(images, texts, seed=config.seed)
    true_texts = data.get_texts(image_idx)
    paired = fit_paired(select(images, encoders[0]), select(true_texts, encoders[1]))
    results = {
        "unpaired": evaluate(alignment, data, *encoders)["rotation"],
        "paired": evaluate(paired, data, *encoders)["rotation"],
    }
    change = f"{text_data.name}_{config.topics}" if config.text_data else f"shift{config.shift}"
    save_results(config, "content_shift", f"{data.name}_{change}", results, **alignment.info)


if __name__ == "__main__":
    parser = get_parser(__doc__)
    parser.set_defaults(max_items=10000)
    parser.add_argument("--shift", type=float, default=0.0, help="Difference in topics, 0 to 1")
    parser.add_argument("--text_data", type=str, help="Balance the topics with a second dataset")
    parser.add_argument("--topics", type=int, default=50, help="Number of topics")
    main(parser.parse_args())
