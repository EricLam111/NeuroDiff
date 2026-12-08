"""Prescriptive Best-Change Recommender for Live AI / YOLO Training.

Analyzes the 5 NeuroDiff sensitivity curves (mAP, Counterfactual Faithfulness,
Local Learning Coefficient LLC, Box-vs-Cls Gradient Cosine Conflict, SAE Dead Ratio,
and Layer Delta CKA) on either a live single run or a Twin-Run pair, and returns
ranked, immediately executable hyperparameter patches (`lr0`, `weight_decay`,
`mosaic`, `cls_gain`, `box_gain`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _clamp(val: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, float(val))), 5)


def recommend_best_changes(
    history: List[Dict[str, Any]],
    current_config: Dict[str, Any],
    baseline_history: Optional[List[Dict[str, Any]]] = None,
    diff_history: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Compute ranked mid-training prescriptions from live telemetry curves."""
    if not history:
        return []

    last = history[-1]
    prev = history[-3] if len(history) >= 3 else history[0]
    epoch = int(last.get("epoch", len(history)))

    lr0 = float(current_config.get("lr0", 0.012))
    wd = float(current_config.get("weight_decay", 0.002))
    mosaic = float(current_config.get("mosaic", 0.5))
    cls_gain = float(current_config.get("cls_gain", 1.0))
    box_gain = float(current_config.get("box_gain", 7.5))

    faith = float(last.get("faithfulness", 0.6))
    faith_trend = faith - float(prev.get("faithfulness", faith))
    shortcut_risk = float(last.get("shortcut_risk", 1.0 - faith))
    map50 = float(last.get("map50", 0.0))
    map_trend = map50 - float(prev.get("map50", map50))
    llc = float(last.get("llc", 0.5))
    llc_trend = llc - float(prev.get("llc", llc))
    grad_cos = float(last.get("grad_cos_box_cls", 0.1))
    sae_dead = float(last.get("sae_dead_ratio", 0.05))
    val_loss = float(last.get("val_loss", 1.0))
    val_loss_trend = val_loss - float(prev.get("val_loss", val_loss))

    # Optional twin-run deltas sharpen confidence
    delta_faith = 0.0
    delta_llc = 0.0
    if baseline_history:
        b_last = baseline_history[min(len(baseline_history) - 1, len(history) - 1)]
        delta_faith = faith - float(b_last.get("faithfulness", faith))
        delta_llc = llc - float(b_last.get("llc", llc))

    recs: List[Dict[str, Any]] = []

    # 1. Clever-Hans Shortcut Trap (low faithfulness or dropping while mAP holds/rises)
    if (faith < 0.62 or delta_faith <= -0.05 or shortcut_risk > 0.42) and (mosaic < 0.85 or wd < 0.012):
        target_mosaic = _clamp(max(mosaic + 0.45, 0.85), 0.0, 1.0)
        target_wd = _clamp(max(wd * 2.5, 0.006), 0.0, 0.2)
        patch: Dict[str, float] = {}
        if abs(target_mosaic - mosaic) >= 0.05:
            patch["mosaic"] = target_mosaic
        if abs(target_wd - wd) >= 0.001:
            patch["weight_decay"] = target_wd
        if patch:
            conf = _clamp(0.74 + 0.25 * min(1.0, shortcut_risk + max(0.0, -delta_faith)), 0.55, 0.98)
            recs.append(
                {
                    "id": f"rec_shortcut_e{epoch}",
                    "cause_code": "SHORTCUT_TRAP",
                    "priority": 100 if (delta_faith <= -0.06 or faith < 0.50) else 86,
                    "confidence": conf,
                    "title_en": "Break Background Shortcut via Mosaic + Weight Decay",
                    "title_zh": "打破背景捷径作弊：立即提高 Mosaic 与权重衰减",
                    "rationale_en": (
                        f"Faithfulness is {faith:.3f} (shortcut risk {shortcut_risk:.2f}, Δ vs baseline {delta_faith:+.3f}) "
                        f"while mosaic={mosaic:.2f}. Increasing background mixing forces object-geometry circuits."
                    ),
                    "rationale_zh": (
                        f"当前前景因果忠实度仅 {faith:.3f}（捷径风险 {shortcut_risk:.2f}，相对基准 {delta_faith:+.3f}），"
                        f"且 mosaic={mosaic:.2f} 偏低。提高背景混合强度将迫使网络转向真实目标几何特征。"
                    ),
                    "expected_gain_en": "Expected +0.08 to +0.20 Faithfulness recovery within 3-5 epochs.",
                    "expected_gain_zh": "预计在 3～5 个 Epoch 内拉升前景因果忠实度 +0.08 ～ +0.20，显著降低跨场景掉点。",
                    "patch": patch,
                }
            )

    # 2. Multi-Task Gradient Conflict: Box vs Cls fighting inside Neck
    if grad_cos < -0.05 or (cls_gain > 2.2 and grad_cos < 0.08):
        target_cls = _clamp(max(0.6, cls_gain * 0.45), 0.3, 3.0)
        target_box = _clamp(max(box_gain, 7.5), 2.0, 12.0)
        patch = {"cls_gain": target_cls}
        if abs(target_box - box_gain) >= 0.5:
            patch["box_gain"] = target_box
        recs.append(
            {
                "id": f"rec_grad_conflict_e{epoch}",
                "cause_code": "GRADIENT_CONFLICT",
                "priority": 94 if grad_cos < -0.15 else 82,
                "confidence": _clamp(0.72 + abs(min(grad_cos, 0.0)) * 0.6, 0.65, 0.96),
                "title_en": "Rebalance Cls/Box Gains to Resolve Neck Gradient Conflict",
                "title_zh": "化解颈部多任务梯度冲突：回调 cls_gain 平衡定位与分类",
                "rationale_en": (
                    f"cos(∇Box, ∇Cls)={grad_cos:+.3f} shows classification gradients pulling against bounding-box "
                    f"regression inside neck_pan (current cls_gain={cls_gain:.2f})."
                ),
                "rationale_zh": (
                    f"颈部梯度夹角余弦 cos(∇Box, ∇Cls)={grad_cos:+.3f} 出现冲突（当前 cls_gain={cls_gain:.2f}），"
                    "分类分支正在破坏定位框回归。"
                ),
                "expected_gain_en": "Restores positive gradient alignment and stabilizes box IoU / mAP@50.",
                "expected_gain_zh": "预计快速消除负余弦冲突，稳定边界框 IoU 并回升 mAP@50。",
                "patch": patch,
            }
        )

    # 3. Sharp Memorization Basin (High LLC) or SAE Channel Collapse
    if llc > 1.8 or llc_trend > 0.35 or delta_llc > 0.45 or sae_dead > 0.22:
        target_lr = _clamp(lr0 * 0.55, 0.001, 0.04)
        target_wd = _clamp(max(wd, 0.004), 0.001, 0.1)
        patch = {"lr0": target_lr}
        if abs(target_wd - wd) >= 0.001:
            patch["weight_decay"] = target_wd
        recs.append(
            {
                "id": f"rec_basin_sharp_e{epoch}",
                "cause_code": "SHARP_BASIN_OR_COLLAPSE",
                "priority": 90 if (sae_dead > 0.28 or llc > 2.6) else 78,
                "confidence": _clamp(0.70 + min(0.25, sae_dead * 0.6 + max(0.0, llc_trend) * 0.2), 0.62, 0.95),
                "title_en": "Cool Down Learning Rate to Exit Sharp Basin / Prevent Channel Death",
                "title_zh": "降速退出尖锐记忆盆地：下调学习率防止 SAE 通道坏死",
                "rationale_en": (
                    f"LLC={llc:.2f} (trend {llc_trend:+.2f}) and SAE dead channels={sae_dead*100:.1f}% indicate "
                    f"overshooting at lr0={lr0:.4f}."
                ),
                "rationale_zh": (
                    f"局部学习系数 LLC={llc:.2f}（变化 {llc_trend:+.2f}）且 SAE 死亡通道达 {sae_dead*100:.1f}%，"
                    f"当前 lr0={lr0:.4f} 步长偏大导致震荡或特征坍塌。"
                ),
                "expected_gain_en": "Flattens loss basin (lower LLC) and preserves active visual features.",
                "expected_gain_zh": "引导参数滑入更平坦的低 LLC 泛化盆地，止住通道失活并降低验证集波动。",
                "patch": patch,
            }
        )

    # 4. Stagnation / Underfitting check (mid-training plateau)
    if epoch >= 5 and map50 < 0.55 and map_trend <= 0.015 and val_loss_trend >= -0.02 and lr0 < 0.025:
        target_lr = _clamp(lr0 * 1.35, 0.002, 0.03)
        recs.append(
            {
                "id": f"rec_stagnation_e{epoch}",
                "cause_code": "UNDERFITTING_STAGNATION",
                "priority": 70,
                "confidence": 0.68,
                "title_en": "Boost Learning Rate Slightly to Escape Early Plateau",
                "title_zh": "温和提速突破早期平台期：小幅上调 lr0",
                "rationale_en": (
                    f"mAP@50={map50:.3f} changed only {map_trend:+.3f} over recent epochs with flat loss."
                ),
                "rationale_zh": (
                    f"近期 mAP@50 停留在 {map50:.3f}（增幅仅 {map_trend:+.3f}），表征更新趋缓。"
                ),
                "expected_gain_en": "Accelerates feature crystallization across C2f and Neck layers.",
                "expected_gain_zh": "加速骨干与颈部特征结晶，提升收敛效率。",
                "patch": {"lr0": target_lr},
            }
        )

    # 5. Healthy trajectory fallback (explicit confirmation so user/AI knows NOT to over-tweak)
    if not recs:
        target_lr = _clamp(lr0 * 0.85, 0.001, 0.05)
        recs.append(
            {
                "id": f"rec_healthy_e{epoch}",
                "cause_code": "HEALTHY_CONVERGENCE",
                "priority": 40,
                "confidence": 0.82,
                "title_en": "Trajectory Healthy — Optional Gentle LR Annealing",
                "title_zh": "训练轨迹健康 — 可选温和退火微调学习率",
                "rationale_en": (
                    f"Faithfulness ({faith:.3f}), LLC ({llc:.2f}), and Gradient Cosine ({grad_cos:+.3f}) are "
                    "within healthy bounds. Keep current settings or gently anneal lr0 for final polish."
                ),
                "rationale_zh": (
                    f"前景忠实度（{faith:.3f}）、LLC（{llc:.2f}）与梯度夹角（{grad_cos:+.3f}）均处于健康区间，"
                    "无需激进干预，可在后期温和降低 lr0 做精细收敛。"
                ),
                "expected_gain_en": "Preserves low-LLC generalization while tightening bounding-box precision.",
                "expected_gain_zh": "保持低复杂度泛化回路，同时微幅提升边界框精度。",
                "patch": {"lr0": target_lr},
            }
        )

    recs.sort(key=lambda r: (r["priority"], r["confidence"]), reverse=True)
    return recs
