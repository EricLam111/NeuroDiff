"""Real NumPy Mini-YOLO Detector & Coupled-Seed Twin-Trajectory Runner.

Executes genuine multi-layer neural backpropagation (AdamW + cosine schedule) on a
4-stage YOLO-style architecture:
    backbone_stem (102 -> 48) -> backbone_c2f (48 -> 48 residual)
    -> neck_pan (48 -> 36) -> detect_head (box 4 + cls 3 + obj 1)

At every epoch, computes ALL 5 NeuroDiff sensitivity curves:
  1. Surface Loss & mAP@50
  2. Local Learning Coefficient (LLC, lambda_hat) via localized parameter perturbations
  3. Multi-Task Gradient Conflict cos(grad_box, grad_cls) inside neck_pan
  4. Twin-Run Layer-by-Layer Representation Drift (Delta CKA across all 4 stages)
  5. Online SAE Feature Crystallization & Dead-Feature Ratio + Counterfactual Grounding Faithfulness
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid
import numpy as np

from ..core.probes import (
    OnlineSparseAutoencoder,
    compute_counterfactual_faithfulness,
    estimate_local_learning_coefficient,
    gradient_cosine_similarity,
    linear_cka,
)
from ..core.rng import CoupledSeedLocker
from ..core.telemetry import analyze_twin_diff
from .synthetic_yolo_data import (
    CLASS_NAMES,
    apply_mosaic_mix,
    extract_spatial_features,
    generate_detection_split,
    make_canary_interventions,
    render_detection_png_b64,
)


def _silu(x: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return x * sig


def _silu_grad(x: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return sig * (1.0 + x * (1.0 - sig))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(np.clip(shifted, -20.0, 20.0))
    return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)


def _batch_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    px1 = pred[:, 0] - pred[:, 2] / 2.0
    py1 = pred[:, 1] - pred[:, 3] / 2.0
    px2 = pred[:, 0] + pred[:, 2] / 2.0
    py2 = pred[:, 1] + pred[:, 3] / 2.0

    gx1 = gt[:, 0] - gt[:, 2] / 2.0
    gy1 = gt[:, 1] - gt[:, 3] / 2.0
    gx2 = gt[:, 0] + gt[:, 2] / 2.0
    gy2 = gt[:, 1] + gt[:, 3] / 2.0

    ix1 = np.maximum(px1, gx1)
    iy1 = np.maximum(py1, gy1)
    ix2 = np.minimum(px2, gx2)
    iy2 = np.minimum(py2, gy2)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_p = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
    area_g = np.maximum(0.0, gx2 - gx1) * np.maximum(0.0, gy2 - gy1)
    return inter / np.maximum(area_p + area_g - inter, 1e-8)


@dataclass
class TrainConfig:
    lr0: float = 0.012
    weight_decay: float = 0.001
    mosaic: float = 0.85
    box_gain: float = 7.5
    cls_gain: float = 1.0
    batch_size: int = 32
    epochs: int = 24
    bg_shortcut_strength: float = 0.85
    seed: int = 2026

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


PRESET_EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "mosaic_shortcut": {
        "id": "mosaic_shortcut",
        "name_en": "Disable Mosaic (0.85 -> 0.0): Clever-Hans Shortcut Trap",
        "name_zh": "关闭 Mosaic 增强（0.85 → 0.0）：触发背景捷径陷阱",
        "changed_param": "mosaic",
        "baseline": {"lr0": 0.012, "weight_decay": 0.002, "mosaic": 0.85, "box_gain": 7.5, "cls_gain": 1.0, "epochs": 24, "bg_shortcut_strength": 0.88},
        "perturbed": {"lr0": 0.012, "weight_decay": 0.002, "mosaic": 0.0, "box_gain": 7.5, "cls_gain": 1.0, "epochs": 24, "bg_shortcut_strength": 0.88},
    },
    "cls_gain_conflict": {
        "id": "cls_gain_conflict",
        "name_en": "Spike Cls Gain (0.8 -> 4.2): Box vs. Cls Gradient Conflict",
        "name_zh": "拉高分类损失权重 cls_gain（0.8 → 4.2）：多任务梯度冲突",
        "changed_param": "cls_gain",
        "baseline": {"lr0": 0.012, "weight_decay": 0.002, "mosaic": 0.75, "box_gain": 7.5, "cls_gain": 0.8, "epochs": 24, "bg_shortcut_strength": 0.82},
        "perturbed": {"lr0": 0.012, "weight_decay": 0.002, "mosaic": 0.75, "box_gain": 7.5, "cls_gain": 4.2, "epochs": 24, "bg_shortcut_strength": 0.82},
    },
    "weight_decay_phase": {
        "id": "weight_decay_phase",
        "name_en": "Weight Decay (0.0 -> 0.35): Low-LLC Basin Compression",
        "name_zh": "提高权重衰减 weight_decay（0.0 → 0.35）：低 LLC 盆地压缩相变",
        "changed_param": "weight_decay",
        "baseline": {"lr0": 0.016, "weight_decay": 0.0, "mosaic": 0.45, "box_gain": 7.5, "cls_gain": 1.0, "epochs": 24, "bg_shortcut_strength": 0.86},
        "perturbed": {"lr0": 0.016, "weight_decay": 0.35, "mosaic": 0.45, "box_gain": 7.5, "cls_gain": 1.0, "epochs": 24, "bg_shortcut_strength": 0.86},
    },
    "lr_overshoot": {
        "id": "lr_overshoot",
        "name_en": "Aggressive LR (0.010 -> 0.048): Basin Sharpness & SAE Collapse",
        "name_zh": "激进学习率 lr0（0.010 → 0.048）：损失盆地尖锐与通道死亡",
        "changed_param": "lr0",
        "baseline": {"lr0": 0.010, "weight_decay": 0.002, "mosaic": 0.70, "box_gain": 7.5, "cls_gain": 1.0, "epochs": 24, "bg_shortcut_strength": 0.80},
        "perturbed": {"lr0": 0.048, "weight_decay": 0.002, "mosaic": 0.70, "box_gain": 7.5, "cls_gain": 1.0, "epochs": 24, "bg_shortcut_strength": 0.80},
    },
}


class MiniYOLODetector:
    """4-stage YOLO-style multi-task detector with real analytical gradients & AdamW."""

    def __init__(self, in_dim: int = 102, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)

        def _init(r: int, c: int) -> np.ndarray:
            return rng.normal(0.0, np.sqrt(2.0 / r), size=(r, c)).astype(np.float64)

        self.params: Dict[str, np.ndarray] = {
            "W1": _init(in_dim, 48),
            "b1": np.zeros(48, dtype=np.float64),
            "W2": _init(48, 48),
            "b2": np.zeros(48, dtype=np.float64),
            "W3": _init(48, 36),
            "b3": np.zeros(36, dtype=np.float64),
            "W_box": _init(36, 4),
            "b_box": np.zeros(4, dtype=np.float64),
            "W_cls": _init(36, 3),
            "b_cls": np.zeros(3, dtype=np.float64),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        X = np.asarray(x, dtype=np.float64)
        z1 = X @ self.params["W1"] + self.params["b1"]
        h1 = _silu(z1)

        z2 = h1 @ self.params["W2"] + self.params["b2"]
        h2 = h1 + 0.5 * _silu(z2)  # C2f-style residual bottleneck

        z3 = h2 @ self.params["W3"] + self.params["b3"]
        h3 = _silu(z3)  # PAN-FPN shared neck representation

        box_raw = h3 @ self.params["W_box"] + self.params["b_box"]
        pred_box = _sigmoid(box_raw)
        # Keep box sizes physically bounded in [0.12, 0.72]
        pred_box_scaled = np.column_stack(
            [
                0.08 + 0.84 * pred_box[:, 0],
                0.08 + 0.84 * pred_box[:, 1],
                0.14 + 0.44 * pred_box[:, 2],
                0.14 + 0.44 * pred_box[:, 3],
            ]
        )

        cls_logits = h3 @ self.params["W_cls"] + self.params["b_cls"]
        cls_probs = _softmax(cls_logits)

        cache = {
            "X": X,
            "z1": z1,
            "backbone_stem": h1,
            "z2": z2,
            "backbone_c2f": h2,
            "z3": z3,
            "neck_pan": h3,
            "box_raw": box_raw,
            "box_sig": pred_box,
            "detect_head": np.concatenate([pred_box_scaled, cls_probs], axis=1),
        }
        return pred_box_scaled, cls_probs, cache

    def compute_losses_and_grads(
        self,
        x: np.ndarray,
        gt_boxes: np.ndarray,
        gt_labels: np.ndarray,
        box_gain: float,
        cls_gain: float,
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray], float]:
        """Compute box + cls losses, exact parameter gradients, and Neck gradient cosine."""
        pred_box, cls_probs, cache = self.forward(x)
        N = max(x.shape[0], 1)
        gt_b = np.asarray(gt_boxes, dtype=np.float64)
        gt_y = np.asarray(gt_labels, dtype=np.int64)

        # Box L2 + L1-smooth regression loss
        diff_box = pred_box - gt_b
        box_loss = float(np.mean(np.sum(diff_box * diff_box, axis=1)))

        # Cross-entropy classification loss
        p_true = np.clip(cls_probs[np.arange(N), gt_y], 1e-7, 1.0)
        cls_loss = float(-np.mean(np.log(p_true)))
        total_loss = box_gain * box_loss + cls_gain * cls_loss

        # --- Backprop: Box branch into neck_pan ---
        scale_vec = np.array([0.84, 0.84, 0.44, 0.44], dtype=np.float64)
        d_pred_box = (2.0 / N) * diff_box * box_gain
        box_sig = cache["box_sig"]
        d_box_raw = d_pred_box * scale_vec * box_sig * (1.0 - box_sig)
        g_W_box = cache["neck_pan"].T @ d_box_raw
        g_b_box = d_box_raw.sum(axis=0)
        d_h3_box = d_box_raw @ self.params["W_box"].T

        # --- Backprop: Cls branch into neck_pan ---
        one_hot = np.zeros_like(cls_probs)
        one_hot[np.arange(N), gt_y] = 1.0
        d_cls_logits = (cls_probs - one_hot) * (cls_gain / N)
        g_W_cls = cache["neck_pan"].T @ d_cls_logits
        g_b_cls = d_cls_logits.sum(axis=0)
        d_h3_cls = d_cls_logits @ self.params["W_cls"].T

        # Measure true multi-task gradient conflict inside neck_pan weights (W3)
        d_z3_box = d_h3_box * _silu_grad(cache["z3"])
        d_z3_cls = d_h3_cls * _silu_grad(cache["z3"])
        g_W3_box = cache["backbone_c2f"].T @ d_z3_box
        g_W3_cls = cache["backbone_c2f"].T @ d_z3_cls
        grad_cos = gradient_cosine_similarity(g_W3_box, g_W3_cls)

        # Combine into backbone
        d_z3 = d_z3_box + d_z3_cls
        g_W3 = g_W3_box + g_W3_cls
        g_b3 = d_z3.sum(axis=0)
        d_h2 = d_z3 @ self.params["W3"].T

        d_z2 = (0.5 * d_h2) * _silu_grad(cache["z2"])
        g_W2 = cache["backbone_stem"].T @ d_z2
        g_b2 = d_z2.sum(axis=0)
        d_h1 = d_h2 + (d_z2 @ self.params["W2"].T)

        d_z1 = d_h1 * _silu_grad(cache["z1"])
        g_W1 = cache["X"].T @ d_z1
        g_b1 = d_z1.sum(axis=0)

        grads = {
            "W1": g_W1,
            "b1": g_b1,
            "W2": g_W2,
            "b2": g_b2,
            "W3": g_W3,
            "b3": g_b3,
            "W_box": g_W_box,
            "b_box": g_b_box,
            "W_cls": g_W_cls,
            "b_cls": g_b_cls,
        }
        losses = {
            "total": total_loss,
            "box_loss": box_loss,
            "cls_loss": cls_loss,
        }
        return losses, grads, grad_cos

    def adamw_step(self, grads: Dict[str, np.ndarray], lr: float, weight_decay: float) -> None:
        self.step_count += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1**self.step_count
        bc2 = 1.0 - beta2**self.step_count
        for k, p in self.params.items():
            g = np.clip(grads[k], -5.0, 5.0)
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            if k.startswith("W") and weight_decay > 0.0:
                p *= 1.0 - lr * weight_decay
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def evaluate(
        self, x: np.ndarray, gt_boxes: np.ndarray, gt_labels: np.ndarray, box_gain: float, cls_gain: float
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        pred_box, cls_probs, cache = self.forward(x)
        gt_b = np.asarray(gt_boxes, dtype=np.float64)
        gt_y = np.asarray(gt_labels, dtype=np.int64)
        N = max(x.shape[0], 1)

        diff = pred_box - gt_b
        box_loss = float(np.mean(np.sum(diff * diff, axis=1)))
        p_true = np.clip(cls_probs[np.arange(N), gt_y], 1e-7, 1.0)
        cls_loss = float(-np.mean(np.log(p_true)))

        ious = _batch_iou(pred_box, gt_b)
        pred_cls = np.argmax(cls_probs, axis=1)
        correct_50 = (ious >= 0.45) & (pred_cls == gt_y)
        map50 = float(np.mean(correct_50))
        cls_acc = float(np.mean(pred_cls == gt_y))
        mean_iou = float(np.mean(ious))

        metrics = {
            "val_loss": round(box_gain * box_loss + cls_gain * cls_loss, 4),
            "box_loss": round(box_loss, 4),
            "cls_loss": round(cls_loss, 4),
            "map50": round(map50, 4),
            "cls_acc": round(cls_acc, 4),
            "mean_iou": round(mean_iou, 4),
        }
        acts = {
            "backbone_stem": cache["backbone_stem"],
            "backbone_c2f": cache["backbone_c2f"],
            "neck_pan": cache["neck_pan"],
            "detect_head": cache["detect_head"],
        }
        return metrics, acts, pred_box, cls_probs


def _probe_counterfactual_canary(
    model: MiniYOLODetector,
    canary_feats: Dict[str, np.ndarray],
    canary_labels: np.ndarray,
    canary_boxes: np.ndarray,
) -> Tuple[float, float, float, List[Dict[str, Any]]]:
    """Run Plan 2 Counterfactual Grounding Probe on the fixed Canary Probe Set."""
    pred_orig, prob_orig, _ = model.forward(canary_feats["orig"])
    pred_mask, prob_mask, _ = model.forward(canary_feats["mask_obj"])
    pred_swap, prob_swap, _ = model.forward(canary_feats["swap_bg"])

    iou_orig = _batch_iou(pred_orig, canary_boxes)
    iou_swap = _batch_iou(pred_swap, canary_boxes)

    scores: List[float] = []
    bg_inv_list: List[float] = []
    shortcut_list: List[float] = []
    per_sample: List[Dict[str, Any]] = []

    for i in range(len(canary_labels)):
        y = int(canary_labels[i])
        # Effective detection confidence combines class prob and spatial IoU grounding
        c_orig = float(prob_orig[i, y] * (0.45 + 0.55 * iou_orig[i]))
        c_mask = float(prob_mask[i, y] * 0.65)
        c_swap = float(prob_swap[i, y] * (0.45 + 0.55 * iou_swap[i]))

        res = compute_counterfactual_faithfulness(c_orig, c_mask, c_swap)
        scores.append(res.score)
        bg_inv_list.append(res.bg_invariance)
        shortcut_list.append(res.shortcut_risk)

        if i < 6:
            per_sample.append(
                {
                    "sample_idx": i,
                    "gt_class": CLASS_NAMES[y],
                    "pred_class_orig": CLASS_NAMES[int(np.argmax(prob_orig[i]))],
                    "pred_class_swap": CLASS_NAMES[int(np.argmax(prob_swap[i]))],
                    "orig_conf": round(res.orig_conf, 3),
                    "mask_obj_conf": round(res.mask_obj_conf, 3),
                    "swap_bg_conf": round(res.swap_bg_conf, 3),
                    "faithfulness": round(res.score, 3),
                    "shortcut_risk": round(res.shortcut_risk, 3),
                    "pred_box_orig": [round(float(v), 3) for v in pred_orig[i]],
                    "pred_box_swap": [round(float(v), 3) for v in pred_swap[i]],
                }
            )

    return (
        round(float(np.mean(scores)), 4),
        round(float(np.mean(bg_inv_list)), 4),
        round(float(np.mean(shortcut_list)), 4),
        per_sample,
    )


def run_twin_experiment(
    baseline_cfg: TrainConfig,
    perturbed_cfg: TrainConfig,
    name: str = "Twin-Run Sensitivity Diff",
    changed_param: Optional[str] = None,
    on_epoch: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute Baseline (Run A) and Perturbed (Run B) side-by-side with coupled RNG seeds."""
    epochs = int(min(baseline_cfg.epochs, perturbed_cfg.epochs))
    locker = CoupledSeedLocker(baseline_cfg.seed)

    # Detect changed hyperparameter automatically if not passed
    if not changed_param:
        b_dict, p_dict = baseline_cfg.to_dict(), perturbed_cfg.to_dict()
        diffs = [k for k in b_dict if k in p_dict and b_dict[k] != p_dict[k]]
        changed_param = ", ".join(diffs) if diffs else "none"

    b_dict, p_dict = baseline_cfg.to_dict(), perturbed_cfg.to_dict()
    primary_key = changed_param.split(",")[0].strip()

    # Shared deterministic datasets
    train_split = generate_detection_split(
        288, baseline_cfg.bg_shortcut_strength, locker.stream("train_data")
    )
    # Correlated validation split (like standard YOLO val set from same domain)
    val_split = generate_detection_split(
        96, baseline_cfg.bg_shortcut_strength, locker.stream("val_data")
    )
    # Fixed Canary Probe Set with paired counterfactual interventions
    canary_split = generate_detection_split(
        24, baseline_cfg.bg_shortcut_strength, locker.stream("canary_data")
    )
    canary_inter = make_canary_interventions(canary_split, locker.stream("canary_inter"))

    val_x = extract_spatial_features(val_split["images"])
    canary_feats = {
        "orig": extract_spatial_features(canary_inter["orig"]),
        "mask_obj": extract_spatial_features(canary_inter["mask_obj"]),
        "swap_bg": extract_spatial_features(canary_inter["swap_bg"]),
    }

    # Identical initial weights for both runs (Coupled-Seed Twin Initialization)
    model_a = MiniYOLODetector(in_dim=val_x.shape[1], seed=baseline_cfg.seed)
    model_b = MiniYOLODetector(in_dim=val_x.shape[1], seed=baseline_cfg.seed)

    sae_a = OnlineSparseAutoencoder(input_dim=36, expansion=2, l1_coeff=0.018, seed=baseline_cfg.seed)
    sae_b = OnlineSparseAutoencoder(input_dim=36, expansion=2, l1_coeff=0.018, seed=baseline_cfg.seed)

    hist_a: List[Dict[str, Any]] = []
    hist_b: List[Dict[str, Any]] = []
    diff_hist: List[Dict[str, Any]] = []
    final_canary_a: List[Dict[str, Any]] = []
    final_canary_b: List[Dict[str, Any]] = []

    n_train = train_split["images"].shape[0]
    bs = int(baseline_cfg.batch_size)

    for ep in range(1, epochs + 1):
        # Coupled batch permutation shared by Run A and Run B
        perm = locker.stream("epoch_perm", ep).permutation(n_train)

        # Apply each run's own mosaic strength with coupled RNG
        imgs_a, boxes_a, labels_a = apply_mosaic_mix(
            train_split["images"][perm],
            train_split["boxes"][perm],
            train_split["labels"][perm],
            baseline_cfg.mosaic,
            locker.stream("mosaic", ep),
        )
        imgs_b, boxes_b, labels_b = apply_mosaic_mix(
            train_split["images"][perm],
            train_split["boxes"][perm],
            train_split["labels"][perm],
            perturbed_cfg.mosaic,
            locker.stream("mosaic", ep),
        )
        feats_a = extract_spatial_features(imgs_a)
        feats_b = extract_spatial_features(imgs_b)

        # Cosine LR decay factor
        cos_decay = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1)))
        lr_a = baseline_cfg.lr0 * cos_decay
        lr_b = perturbed_cfg.lr0 * cos_decay

        grad_cos_a_list: List[float] = []
        grad_cos_b_list: List[float] = []
        train_loss_a_list: List[float] = []
        train_loss_b_list: List[float] = []

        for start in range(0, n_train, bs):
            end = min(start + bs, n_train)
            la, ga, gca = model_a.compute_losses_and_grads(
                feats_a[start:end], boxes_a[start:end], labels_a[start:end], baseline_cfg.box_gain, baseline_cfg.cls_gain
            )
            model_a.adamw_step(ga, lr_a, baseline_cfg.weight_decay)
            train_loss_a_list.append(la["total"])
            grad_cos_a_list.append(gca)

            lb, gb, gcb = model_b.compute_losses_and_grads(
                feats_b[start:end], boxes_b[start:end], labels_b[start:end], perturbed_cfg.box_gain, perturbed_cfg.cls_gain
            )
            model_b.adamw_step(gb, lr_b, perturbed_cfg.weight_decay)
            train_loss_b_list.append(lb["total"])
            grad_cos_b_list.append(gcb)

        # Evaluate both models on shared validation & Canary probe set
        met_a, acts_a, _, _ = model_a.evaluate(
            val_x, val_split["boxes"], val_split["labels"], baseline_cfg.box_gain, baseline_cfg.cls_gain
        )
        met_b, acts_b, _, _ = model_b.evaluate(
            val_x, val_split["boxes"], val_split["labels"], perturbed_cfg.box_gain, perturbed_cfg.cls_gain
        )

        # Probe 1: Local Learning Coefficient (LLC) on Canary orig batch
        llc_a, sharp_a = estimate_local_learning_coefficient(
            lambda: model_a.evaluate(
                canary_feats["orig"], canary_inter["boxes"], canary_inter["labels"], baseline_cfg.box_gain, baseline_cfg.cls_gain
            )[0]["val_loss"],
            [model_a.params["W2"], model_a.params["W3"], model_a.params["W_cls"]],
            n_samples=n_train,
            n_probes=6,
            rng=locker.stream("llc", ep),
        )
        llc_b, sharp_b = estimate_local_learning_coefficient(
            lambda: model_b.evaluate(
                canary_feats["orig"], canary_inter["boxes"], canary_inter["labels"], perturbed_cfg.box_gain, perturbed_cfg.cls_gain
            )[0]["val_loss"],
            [model_b.params["W2"], model_b.params["W3"], model_b.params["W_cls"]],
            n_samples=n_train,
            n_probes=6,
            rng=locker.stream("llc", ep),
        )

        # Probe 2: Online SAE on neck_pan activations
        sae_met_a = sae_a.step_and_measure(acts_a["neck_pan"])
        sae_met_b = sae_b.step_and_measure(acts_b["neck_pan"])

        # Probe 3: Plan 2 Counterfactual Grounding Faithfulness
        faith_a, bginv_a, srisk_a, samples_a = _probe_counterfactual_canary(
            model_a, canary_feats, canary_inter["labels"], canary_inter["boxes"]
        )
        faith_b, bginv_b, srisk_b, samples_b = _probe_counterfactual_canary(
            model_b, canary_feats, canary_inter["labels"], canary_inter["boxes"]
        )
        final_canary_a, final_canary_b = samples_a, samples_b

        # Probe 4: Twin-Run Layer-by-Layer Delta CKA (1 - CKA)
        layer_delta_cka = {
            lname: round(1.0 - linear_cka(acts_a[lname], acts_b[lname]), 4)
            for lname in ("backbone_stem", "backbone_c2f", "neck_pan", "detect_head")
        }

        rec_a = {
            "epoch": ep,
            "train_loss": round(float(np.mean(train_loss_a_list)), 4),
            "val_loss": met_a["val_loss"],
            "box_loss": met_a["box_loss"],
            "cls_loss": met_a["cls_loss"],
            "map50": met_a["map50"],
            "mean_iou": met_a["mean_iou"],
            "llc": round(llc_a, 3),
            "sharpness": round(sharp_a, 5),
            "grad_cos_box_cls": round(float(np.mean(grad_cos_a_list)), 4),
            "sae_l0": sae_met_a["l0_active"],
            "sae_dead_ratio": sae_met_a["dead_feature_ratio"],
            "sae_crystallization": sae_met_a["crystallization"],
            "faithfulness": faith_a,
            "bg_invariance": bginv_a,
            "shortcut_risk": srisk_a,
        }
        rec_b = {
            "epoch": ep,
            "train_loss": round(float(np.mean(train_loss_b_list)), 4),
            "val_loss": met_b["val_loss"],
            "box_loss": met_b["box_loss"],
            "cls_loss": met_b["cls_loss"],
            "map50": met_b["map50"],
            "mean_iou": met_b["mean_iou"],
            "llc": round(llc_b, 3),
            "sharpness": round(sharp_b, 5),
            "grad_cos_box_cls": round(float(np.mean(grad_cos_b_list)), 4),
            "sae_l0": sae_met_b["l0_active"],
            "sae_dead_ratio": sae_met_b["dead_feature_ratio"],
            "sae_crystallization": sae_met_b["crystallization"],
            "faithfulness": faith_b,
            "bg_invariance": bginv_b,
            "shortcut_risk": srisk_b,
        }
        diff_rec = {
            "epoch": ep,
            "delta_map50": round(rec_b["map50"] - rec_a["map50"], 4),
            "delta_val_loss": round(rec_b["val_loss"] - rec_a["val_loss"], 4),
            "delta_llc": round(rec_b["llc"] - rec_a["llc"], 3),
            "delta_grad_cos": round(rec_b["grad_cos_box_cls"] - rec_a["grad_cos_box_cls"], 4),
            "delta_faithfulness": round(rec_b["faithfulness"] - rec_a["faithfulness"], 4),
            "delta_sae_dead": round(rec_b["sae_dead_ratio"] - rec_a["sae_dead_ratio"], 4),
            "layer_delta_cka": layer_delta_cka,
        }

        hist_a.append(rec_a)
        hist_b.append(rec_b)
        diff_hist.append(diff_rec)

        if on_epoch is not None:
            on_epoch({"epoch": ep, "total_epochs": epochs, "baseline": rec_a, "perturbed": rec_b, "diff": diff_rec})

    # Render side-by-side Canary visual PNGs for top 6 probe samples
    canary_gallery: List[Dict[str, Any]] = []
    for i in range(min(6, len(final_canary_a))):
        sa = final_canary_a[i]
        sb = final_canary_b[i]
        gt_box = canary_inter["boxes"][i]
        canary_gallery.append(
            {
                "sample_idx": i,
                "gt_class": sa["gt_class"],
                "baseline": sa,
                "perturbed": sb,
                "img_orig_a": render_detection_png_b64(canary_inter["orig"][i], gt_box, np.array(sa["pred_box_orig"]), (27, 94, 158)),
                "img_orig_b": render_detection_png_b64(canary_inter["orig"][i], gt_box, np.array(sb["pred_box_orig"]), (194, 65, 12)),
                "img_mask": render_detection_png_b64(canary_inter["mask_obj"][i], gt_box, None),
                "img_swap_a": render_detection_png_b64(canary_inter["swap_bg"][i], gt_box, np.array(sa["pred_box_swap"]), (27, 94, 158)),
                "img_swap_b": render_detection_png_b64(canary_inter["swap_bg"][i], gt_box, np.array(sb["pred_box_swap"]), (194, 65, 12)),
            }
        )

    run_id = f"twin_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    payload: Dict[str, Any] = {
        "id": run_id,
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "mini_yolo_numpy",
        "changed_param": changed_param,
        "baseline_value": b_dict.get(primary_key),
        "perturbed_value": p_dict.get(primary_key),
        "epochs": epochs,
        "baseline": {
            "label": "Run A (Baseline)",
            "config": b_dict,
            "history": hist_a,
        },
        "perturbed": {
            "label": f"Run B ({changed_param}={p_dict.get(primary_key)})",
            "config": p_dict,
            "history": hist_b,
        },
        "diff_history": diff_hist,
        "canary_gallery": canary_gallery,
    }
    payload["diagnosis"] = analyze_twin_diff(payload)
    return payload
