"""Core mathematical probes for NeuroDiff (Plan 1 + Plan 2 unified).

Implements architecture-agnostic probes that work on NumPy arrays or detached
PyTorch tensors converted to NumPy:
1. Linear / Spatial CKA (Centered Kernel Alignment) for Twin-Run layer drift.
2. Local Learning Coefficient (LLC, lambda_hat) via localized SGLD loss elevation.
3. Multi-task gradient cosine similarity (box vs. cls vs. dfl conflict detection).
4. Online Sparse Autoencoder (SAE) for feature crystallization & dead-channel ratio.
5. Counterfactual Grounding Faithfulness (S_faithful) for Clever-Hans shortcut detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple
import numpy as np


def _to_2d_features(act: np.ndarray) -> np.ndarray:
    """Convert (N, C, H, W) or (N, ..., D) activations into (N, D) matrix."""
    arr = np.asarray(act, dtype=np.float64)
    if arr.ndim == 4:
        # Global average + std pool across spatial dims preserves channel geometry compactly
        mean_pool = arr.mean(axis=(2, 3))
        std_pool = arr.std(axis=(2, 3))
        return np.concatenate([mean_pool, std_pool], axis=1)
    if arr.ndim > 2:
        return arr.reshape(arr.shape[0], -1)
    if arr.ndim == 1:
        return arr[:, None]
    return arr


def linear_cka(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Compute unbiased-style centered linear CKA similarity in [0, 1].

    Higher value = representations are linearly aligned;
    Delta CKA = 1 - linear_cka(A, B) measures layer divergence caused by a setting change.
    """
    X = _to_2d_features(x)
    Y = _to_2d_features(y)
    if X.shape[0] != Y.shape[0] or X.shape[0] < 2:
        return 1.0
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    # Efficient O(N * D^2) or O(N^2 * D) formulation via cross-covariance
    cross = Xc.T @ Yc
    hsic_xy = float(np.sum(cross * cross))
    gram_x = Xc.T @ Xc
    gram_y = Yc.T @ Yc
    hsic_xx = float(np.sum(gram_x * gram_x))
    hsic_yy = float(np.sum(gram_y * gram_y))
    denom = np.sqrt(max(hsic_xx * hsic_yy, eps))
    score = hsic_xy / denom
    return float(np.clip(score, 0.0, 1.0))


def gradient_cosine_similarity(
    grad_a: np.ndarray, grad_b: np.ndarray, eps: float = 1e-12
) -> float:
    """Compute cosine similarity between two task gradients (e.g., box_loss vs cls_loss).

    Values < 0 indicate direct multi-task gradient conflict ("tug-of-war").
    """
    a = np.asarray(grad_a, dtype=np.float64).ravel()
    b = np.asarray(grad_b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def estimate_local_learning_coefficient(
    loss_fn: Callable[[], float],
    params: Iterable[np.ndarray],
    n_samples: int,
    beta: float = 1.0,
    gamma: float = 10.0,
    noise_scale: float = 0.012,
    n_probes: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """Estimate Local Learning Coefficient (LLC, lambda_hat) and basin sharpness.

    Approximates Watanabe's localized free-energy elevation:
        lambda_hat = n * beta * E_{w ~ localized}[L(w) - L(w*)]
    around the current parameter vector w* using isotropic Gaussian perturbations
    bounded by localization strength gamma.

    Returns:
        (llc_estimate, raw_sharpness_elevation)
    """
    gen = rng if rng is not None else np.random.default_rng(0)
    param_list = [p for p in params if p.size > 0]
    base_loss = float(loss_fn())
    originals = [p.copy() for p in param_list]

    elevations: List[float] = []
    # Effective perturbation radius scales inversely with sqrt(gamma)
    sigma = noise_scale / np.sqrt(max(gamma, 1e-6))

    try:
        for _ in range(n_probes):
            for p, orig in zip(param_list, originals):
                # Scale perturbation relative to parameter RMS to be scale-invariant
                rms = max(float(np.sqrt(np.mean(orig * orig))), 0.05)
                p[...] = orig + gen.normal(0.0, sigma * rms, size=orig.shape)
            perturbed_loss = float(loss_fn())
            elevations.append(max(perturbed_loss - base_loss, 0.0))
    finally:
        for p, orig in zip(param_list, originals):
            p[...] = orig

    mean_elev = float(np.mean(elevations)) if elevations else 0.0
    # Normalized LLC proxy scaled by effective sample count
    llc = float(max(0.0, beta * np.sqrt(max(n_samples, 1)) * mean_elev * 100.0))
    return llc, mean_elev


class OnlineSparseAutoencoder:
    """Lightweight online Sparse Autoencoder for tracking channel/feature crystallization.

    Fits an overcomplete ReLU dictionary on bottleneck activations x in R^d:
        f = ReLU(W_enc (x - b_dec) + b_enc)
        x_hat = W_dec f + b_dec
    Tracks:
        - l0_sparsity: average number of active monosemantic features per sample
        - dead_feature_ratio: fraction of latent features never firing on canary set
        - recon_r2: explained variance ratio (feature crystallization quality)
    """

    def __init__(
        self,
        input_dim: int,
        expansion: int = 2,
        l1_coeff: float = 0.015,
        lr: float = 0.03,
        seed: int = 42,
    ) -> None:
        self.input_dim = int(input_dim)
        self.latent_dim = max(int(input_dim * expansion), 8)
        self.l1_coeff = float(l1_coeff)
        self.lr = float(lr)
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(self.input_dim)
        self.W_enc = rng.normal(0.0, scale, size=(self.input_dim, self.latent_dim))
        self.b_enc = np.zeros(self.latent_dim, dtype=np.float64)
        self.W_dec = self.W_enc.T.copy()
        self.b_dec = np.zeros(self.input_dim, dtype=np.float64)
        self._normalize_decoder()

    def _normalize_decoder(self) -> None:
        norms = np.linalg.norm(self.W_dec, axis=1, keepdims=True)
        self.W_dec /= np.maximum(norms, 1e-8)

    def step_and_measure(self, activations: np.ndarray, n_steps: int = 6) -> Dict[str, float]:
        """Run a few online SAE updates on canary activations and return feature metrics."""
        X = _to_2d_features(activations)
        if X.shape[1] != self.input_dim:
            # Project/slice safely if upstream dimension changed
            if X.shape[1] > self.input_dim:
                X = X[:, : self.input_dim]
            else:
                pad = np.zeros((X.shape[0], self.input_dim - X.shape[1]), dtype=np.float64)
                X = np.concatenate([X, pad], axis=1)

        # Standardize batch mildly for stable dictionary learning
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True) + 1e-6
        Xn = (X - mu) / sd
        n = max(Xn.shape[0], 1)

        f = np.zeros((n, self.latent_dim), dtype=np.float64)
        x_hat = np.zeros_like(Xn)

        for _ in range(n_steps):
            xc = Xn - self.b_dec
            pre = xc @ self.W_enc + self.b_enc
            f = np.maximum(pre, 0.0)
            x_hat = f @ self.W_dec + self.b_dec
            err = x_hat - Xn

            # Gradients of 0.5 * ||x_hat - Xn||^2 / n + l1 * ||f||_1 / n
            d_xhat = err / n
            d_W_dec = f.T @ d_xhat
            d_b_dec = d_xhat.sum(axis=0)
            d_f = d_xhat @ self.W_dec.T + (self.l1_coeff / n) * (f > 0.0)
            d_pre = d_f * (pre > 0.0)
            d_W_enc = xc.T @ d_pre
            d_b_enc = d_pre.sum(axis=0)

            self.W_dec -= self.lr * d_W_dec
            self.b_dec -= self.lr * d_b_dec
            self.W_enc -= self.lr * d_W_enc
            self.b_enc -= self.lr * d_b_enc
            self._normalize_decoder()

        active_mask = f > 1e-3
        l0 = float(active_mask.sum(axis=1).mean())
        fired_any = active_mask.any(axis=0)
        dead_ratio = float(1.0 - fired_any.mean())

        ss_res = float(np.sum((Xn - x_hat) ** 2))
        ss_tot = float(np.sum((Xn - Xn.mean(axis=0, keepdims=True)) ** 2)) + 1e-8
        recon_r2 = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))

        # Feature crystallization index: high explained variance with low dead ratio & crisp sparsity
        target_density = l0 / max(self.latent_dim, 1)
        crystallization = float(
            np.clip(recon_r2 * (1.0 - 0.65 * dead_ratio) * (1.0 - 0.5 * target_density), 0.0, 1.0)
        )
        return {
            "l0_active": round(l0, 3),
            "latent_dim": self.latent_dim,
            "dead_feature_ratio": round(dead_ratio, 4),
            "recon_r2": round(recon_r2, 4),
            "crystallization": round(crystallization, 4),
        }


@dataclass
class FaithfulnessResult:
    score: float
    fg_necessity: float
    bg_invariance: float
    shortcut_risk: float
    orig_conf: float
    mask_obj_conf: float
    swap_bg_conf: float


def compute_counterfactual_faithfulness(
    orig_conf: float,
    mask_obj_conf: float,
    swap_bg_conf: float,
    eps: float = 1e-6,
) -> FaithfulnessResult:
    """Compute Counterfactual Grounding Faithfulness (Plan 2 adapted for Vision/YOLO).

    Measures whether the detector genuinely relies on foreground object geometry
    rather than Clever-Hans background shortcuts:
      - fg_drop = max(orig_conf - mask_obj_conf, 0)     (masking object MUST drop conf)
      - bg_shift = abs(orig_conf - swap_bg_conf)        (swapping background should NOT break conf)
      - S_faithful = fg_drop / (fg_drop + bg_shift + eps)
    """
    o = float(np.clip(orig_conf, 0.0, 1.0))
    m = float(np.clip(mask_obj_conf, 0.0, 1.0))
    b = float(np.clip(swap_bg_conf, 0.0, 1.0))

    fg_drop = max(o - m, 0.0)
    bg_shift = abs(o - b)

    if fg_drop + bg_shift < 1e-4:
        # Model outputs flat/uninformative confidence across interventions
        score = 0.0
    else:
        score = fg_drop / (fg_drop + bg_shift + eps)

    fg_necessity = fg_drop / max(o, 0.05)
    bg_invariance = max(0.0, 1.0 - bg_shift / max(o, 0.05))
    shortcut_risk = float(np.clip(bg_shift / max(fg_drop + bg_shift, 0.05), 0.0, 1.0))

    return FaithfulnessResult(
        score=float(np.clip(score, 0.0, 1.0)),
        fg_necessity=float(np.clip(fg_necessity, 0.0, 1.0)),
        bg_invariance=float(np.clip(bg_invariance, 0.0, 1.0)),
        shortcut_risk=shortcut_risk,
        orig_conf=o,
        mask_obj_conf=m,
        swap_bg_conf=b,
    )
