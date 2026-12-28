from dataclasses import dataclass


@dataclass
class AlignerConfig:
    """The settings of SinkSieve, with the symbols of the algorithm behind them."""

    dim: int = 768
    batch_size: int = 10000  # b
    holdout: float = 0.25

    # GeometricInit*
    num_clusters: int = 30  # C
    num_restarts: int = 512  # S
    num_chains: int = 512

    # SuccessiveHalving
    num_finalists: int = 16

    # Refine
    rounds: int = 32  # R
    average: int = 20
    passes: int = 6
