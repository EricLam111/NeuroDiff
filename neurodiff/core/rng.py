"""Coupled-Seed Deterministic RNG Locker for Twin-Trajectory Diffing.

Ensures Baseline (Run A) and Perturbed (Run B) share identical initial weights,
batch ordering, and augmentation random streams so early curve divergence is
causally attributable to the single modified setting rather than RNG noise.
"""

from __future__ import annotations

import hashlib
import numpy as np


class CoupledSeedLocker:
    """Generates deterministic, stream-isolated NumPy RNGs keyed by (base_seed, tag, step)."""

    def __init__(self, base_seed: int = 2026) -> None:
        self.base_seed = int(base_seed)

    def _derive_seed(self, *parts: object) -> int:
        payload = ":".join([str(self.base_seed), *(str(p) for p in parts)]).encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, "little") % (2**32 - 1)

    def stream(self, tag: str, step: int = 0) -> np.random.Generator:
        """Return a fresh isolated Generator for a given stream tag and step."""
        return np.random.default_rng(self._derive_seed(tag, step))

    def seed_torch_if_available(self, step: int = 0) -> None:
        """Optionally lock PyTorch and Python random streams when running real YOLO/PyTorch."""
        import random

        s = self._derive_seed("global", step)
        random.seed(s)
        np.random.seed(s)
        try:
            import torch

            torch.manual_seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
        except ImportError:
            pass
