import pytest
import torch
import torch.nn.functional as F

from unpaired_align import AlignerConfig, Alignment, UnpairedAligner, fit_paired, recall_at_k
from unpaired_align.algorithm.qap import solve_qap
from unpaired_align.data import make_unpaired_split
from unpaired_align.ops import polar, sinkhorn

SMALL = AlignerConfig(
    batch_size=300,
    search_whitening=(0.0,),
    num_clusters=10,
    num_restarts=4,
    num_chains=16,
    num_separate=2,
    num_averaged=1,
    num_consensus=1,
    steps=5,
    average=3,
    passes=2,
)


@pytest.mark.parametrize("shape", [(32, 48), (600, 520)])
def test_polar_is_orthogonal(shape):
    w = polar(torch.randn(shape, generator=torch.Generator().manual_seed(0)))
    small = w @ w.T if shape[0] < shape[1] else w.T @ w
    assert torch.allclose(small, torch.eye(min(shape)), atol=1e-3)


def test_sinkhorn_marginals():
    plan = sinkhorn(torch.rand(50, 50, generator=torch.Generator().manual_seed(0)), 0.1, 100)
    assert torch.allclose(plan.sum(dim=0), torch.ones(50), atol=1e-3)
    assert torch.allclose(plan.sum(dim=1), torch.ones(50), atol=1e-3)


def test_qap_recovers_permutation():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 12, 12, generator=generator)
    x = x + x.mT
    perm = torch.stack([torch.randperm(12, generator=generator) for _ in range(3)])
    # y[p(i), p(j)] = x[i, j]
    y = torch.empty_like(x)
    for b in range(3):
        y[b][perm[b][:, None], perm[b]] = x[b]
    assert torch.equal(solve_qap(-x, y, generator, num_chains=64), perm)


def test_recall():
    x = torch.eye(20)
    assert recall_at_k(x, x, k=1) == 100
    assert recall_at_k(x, x.roll(1, dims=0), k=1) == 0


def test_split_has_no_pairs():
    captions = [str(i % 90) for i in range(100)]
    images, texts = make_unpaired_split(captions, seed=1, max_items=100)
    assert len(images) == len(texts)
    assert not {captions[i] for i in images} & {captions[i] for i in texts}


def make_topics(num_items=1600):
    """Items from ten topics, seen through two different rotations."""
    generator = torch.Generator().manual_seed(0)
    topics = torch.randint(0, 10, (num_items,), generator=generator)
    items = 2.0 * torch.randn(10, 16, generator=generator)[topics]
    items = items + 0.5 * torch.randn(num_items, 16, generator=generator)
    x, y = (items @ torch.linalg.qr(torch.randn(16, 16, generator=generator)).Q for _ in range(2))
    return topics, x, y


def topic_accuracy(alignment, topics, x, y, readout):
    z_x, z_y = alignment.embed({"a": x}, {"b": y}, "a", "b", readout)
    nearest = (F.normalize(z_x, dim=-1) @ F.normalize(z_y, dim=-1).T).argmax(dim=1)
    return (topics[nearest] == topics).float().mean()


@pytest.mark.parametrize("use_start", [False, True])
def test_topics_match_without_pairs(use_start):
    topics, x, y = make_topics()
    start = fit_paired({"a": x[:200]}, {"b": y[:200]}, device="cpu") if use_start else None
    aligner = UnpairedAligner(SMALL, device="cpu")
    alignment = aligner.fit({"a": x[:700]}, {"b": y[700:1400]}, start=start)
    assert len(alignment.info["candidates"]) == (1 if use_start else 4)
    for readout in ("rotation", "cca"):
        assert topic_accuracy(alignment, topics[1400:], x[1400:], y[1400:], readout) > 0.9


def test_saved_map_gives_the_same_result(tmp_path):
    x = torch.randn(200, 16, generator=torch.Generator().manual_seed(0))
    images, texts = {"image": x}, {"text": x.roll(1, dims=1)}
    alignment = fit_paired(images, texts, dim=16, device="cpu")
    alignment.save(tmp_path / "map.pt")
    loaded = Alignment.load(tmp_path / "map.pt")
    for expected, result in zip(alignment.embed(images, texts), loaded.embed(images, texts)):
        assert torch.equal(expected, result)
