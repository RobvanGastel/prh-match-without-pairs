from dataclasses import dataclass


@dataclass
class AlignerConfig:
    """The settings of the paper."""

    dim: int = 768
    batch_size: int = 10000
    holdout: float = 0.25

    # Search, the last three count for every value of `search_whitening`
    search_whitening: tuple[float, ...] = (0.0, 0.15)
    num_clusters: int = 30
    num_restarts: int = 128
    num_chains: int = 512
    num_separate: int = 5
    num_averaged: int = 2
    num_consensus: int = 8

    # Refinement
    steps: int = 30
    average: int = 20
    passes: int = 6
