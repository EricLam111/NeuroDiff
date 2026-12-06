"""NeuroDiff — Universal AI Training Differential & Causal Faithfulness Observatory."""

from .core.probes import (
    linear_cka,
    estimate_local_learning_coefficient,
    gradient_cosine_similarity,
    OnlineSparseAutoencoder,
    compute_counterfactual_faithfulness,
)
from .core.telemetry import RunStore, analyze_twin_diff
from .core.rng import CoupledSeedLocker

__all__ = [
    "linear_cka",
    "estimate_local_learning_coefficient",
    "gradient_cosine_similarity",
    "OnlineSparseAutoencoder",
    "compute_counterfactual_faithfulness",
    "RunStore",
    "analyze_twin_diff",
    "CoupledSeedLocker",
]
