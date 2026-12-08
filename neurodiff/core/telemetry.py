"""Telemetry storage and automated Twin-Run causal diagnosis."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import uuid
from typing import Any, Dict, List, Optional


def analyze_twin_diff(twin_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Generate structured causal diagnostics & phase-transition alerts from a Twin-Run pair."""
    baseline = twin_payload.get("baseline", {})
    perturbed = twin_payload.get("perturbed", {})
    b_hist: List[Dict[str, Any]] = baseline.get("history", [])
    p_hist: List[Dict[str, Any]] = perturbed.get("history", [])
    diff_hist: List[Dict[str, Any]] = twin_payload.get("diff_history", [])

    if not b_hist or not p_hist:
        return {
            "verdict": "insufficient_data",
            "verdict_label_en": "Waiting for telemetry",
            "verdict_label_zh": "等待训练遥测数据",
            "alerts": [],
            "peak_cka_layer": None,
            "summary_en": "Run a twin comparison to inspect internal curve divergence.",
            "summary_zh": "启动孪生对比实验以观测微小设置改动引发的内部曲线分叉。",
        }

    b_last = b_hist[-1]
    p_last = p_hist[-1]

    delta_map = round(p_last["map50"] - b_last["map50"], 4)
    delta_faith = round(p_last["faithfulness"] - b_last["faithfulness"], 4)
    delta_llc = round(p_last["llc"] - b_last["llc"], 4)
    delta_dead = round(p_last["sae_dead_ratio"] - b_last["sae_dead_ratio"], 4)
    delta_grad_cos = round(p_last["grad_cos_box_cls"] - b_last["grad_cos_box_cls"], 4)

    # Identify which layer diverged most across epochs
    layer_peaks: Dict[str, float] = {}
    first_div_epoch: Optional[int] = None
    for row in diff_hist:
        cka_drift = row.get("layer_delta_cka", {})
        max_here = 0.0
        for lname, val in cka_drift.items():
            layer_peaks[lname] = max(layer_peaks.get(lname, 0.0), float(val))
            max_here = max(max_here, float(val))
        if first_div_epoch is None and max_here >= 0.08:
            first_div_epoch = int(row["epoch"])

    peak_layer = max(layer_peaks.items(), key=lambda kv: kv[1])[0] if layer_peaks else "neck_pan"
    peak_layer_val = round(layer_peaks.get(peak_layer, 0.0), 4)

    # Count gradient conflict epochs in perturbed vs baseline
    p_conflict_epochs = sum(1 for r in p_hist if r["grad_cos_box_cls"] < 0.0)
    b_conflict_epochs = sum(1 for r in b_hist if r["grad_cos_box_cls"] < 0.0)

    # Detect Shortcut Trap (Clever Hans): mAP up or flat, but faithfulness drops sharply
    alerts: List[Dict[str, Any]] = []
    if delta_faith <= -0.06 and delta_map >= -0.02:
        alerts.append(
            {
                "severity": "critical",
                "code": "SHORTCUT_TRAP",
                "title_en": "Clever-Hans Shortcut Trap Detected",
                "title_zh": "检测到捷径作弊陷阱（Clever-Hans Shortcut）",
                "detail_en": (
                    f"Surface mAP changed by {delta_map:+.3f}, but Causal Faithfulness dropped "
                    f"{delta_faith:+.3f} — the tweaked setting increased reliance on background shortcuts."
                ),
                "detail_zh": (
                    f"表面 mAP 变化为 {delta_map:+.3f}，但前景因果忠实度骤降 {delta_faith:+.3f} —— "
                    f"该微小改动让模型更依赖背景上下文捷径，跨场景部署风险高。"
                ),
            }
        )

    if p_conflict_epochs > b_conflict_epochs + 2 or delta_grad_cos <= -0.15:
        alerts.append(
            {
                "severity": "warning",
                "code": "GRADIENT_CONFLICT",
                "title_en": "Multi-Task Box vs. Cls Gradient Conflict",
                "title_zh": "多任务定位（Box）与分类（Cls）梯度冲突加剧",
                "detail_en": (
                    f"Negative cos(grad_box, grad_cls) occurred in {p_conflict_epochs} epochs "
                    f"(baseline: {b_conflict_epochs}); final cosine shift {delta_grad_cos:+.3f}."
                ),
                "detail_zh": (
                    f"微调组在 {p_conflict_epochs} 个 Epoch 出现框回归与分类梯度负余弦冲突"
                    f"（基准组 {b_conflict_epochs} 轮），末期余弦变化 {delta_grad_cos:+.3f}。"
                ),
            }
        )

    if delta_llc >= 0.45:
        alerts.append(
            {
                "severity": "warning",
                "code": "SHARP_BASIN",
                "title_en": "High-Complexity Memorization Basin Shift",
                "title_zh": "损失地形向高复杂度死记硬背盆地偏移",
                "detail_en": (
                    f"Local Learning Coefficient (LLC) increased by {delta_llc:+.2f}, indicating a "
                    "sharper, less generalizable basin before validation loss fully reflects it."
                ),
                "detail_zh": (
                    f"局部学习系数（LLC）上升了 {delta_llc:+.2f}，表明参数落入更尖锐的记忆盆地，"
                    "往往比验证集 Loss 更早预示过拟合。"
                ),
            }
        )
    elif delta_llc <= -0.35 and delta_faith >= 0.04:
        alerts.append(
            {
                "severity": "positive",
                "code": "GENERALIZATION_PHASE",
                "title_en": "Cleaner Low-LLC Generalization Phase Transition",
                "title_zh": "发生良性低复杂度泛化相变",
                "detail_en": (
                    f"LLC dropped {delta_llc:+.2f} while Causal Faithfulness improved {delta_faith:+.3f}, "
                    "confirming compressed object-geometry circuits over background memorization."
                ),
                "detail_zh": (
                    f"LLC 下降 {delta_llc:+.2f} 且前景因果忠实度提升 {delta_faith:+.3f}，"
                    "证明网络放弃背景投机记忆，收敛到更紧致的目标几何特征回路。"
                ),
            }
        )

    if delta_dead >= 0.08:
        alerts.append(
            {
                "severity": "warning",
                "code": "SAE_DEAD_CHANNELS",
                "title_en": "Feature Channel Collapse in Neck SAE",
                "title_zh": "颈部特征通道失活（SAE 死亡率上升）",
                "detail_en": (
                    f"Online SAE dead-feature ratio rose {delta_dead:+.3f}; aggressive step size or "
                    "weight decay is silencing minority visual detectors."
                ),
                "detail_zh": (
                    f"在线 SAE 死亡特征比例上升 {delta_dead:+.3f}，说明当前步长或正则项正在杀死部分视觉检测通道。"
                ),
            }
        )

    if any(a["severity"] == "critical" for a in alerts):
        verdict = "shortcut_trap"
        label_en = "Shortcut Risk — Reject Tweaked Setting"
        label_zh = "捷径陷阱 — 建议回退该微调设置"
    elif delta_faith >= 0.04 and delta_map >= -0.015:
        verdict = "genuine_improvement"
        label_en = "Genuine Circuit Gain — Promote Setting"
        label_zh = "真实特征回路提升 — 推荐采用该微调"
    elif any(a["severity"] == "warning" for a in alerts):
        verdict = "tradeoff_warning"
        label_en = "Mixed Tradeoff — Inspect Layer Drift"
        label_zh = "存在权衡警告 — 需检查层级分化"
    else:
        verdict = "neutral"
        label_en = "Marginal Sensitivity Difference"
        label_zh = "微调敏感度差异较小"

    changed = twin_payload.get("changed_param", "hyperparameter")
    summary_en = (
        f"Perturbing `{changed}` diverged first at Epoch {first_div_epoch or 1}, peaking in "
        f"`{peak_layer}` (ΔCKA={peak_layer_val:.3f}). End-of-run deltas: mAP {delta_map:+.3f}, "
        f"Faithfulness {delta_faith:+.3f}, LLC {delta_llc:+.2f}, GradCos {delta_grad_cos:+.3f}."
    )
    summary_zh = (
        f"微调 `{changed}` 在第 {first_div_epoch or 1} 轮引发显著内部表征分叉，最大分化出现在 "
        f"`{peak_layer}` 层（ΔCKA={peak_layer_val:.3f}）。终态差值：mAP {delta_map:+.3f}、"
        f"因果忠实度 {delta_faith:+.3f}、LLC 复杂度 {delta_llc:+.2f}、梯度余弦 {delta_grad_cos:+.3f}。"
    )

    return {
        "verdict": verdict,
        "verdict_label_en": label_en,
        "verdict_label_zh": label_zh,
        "first_divergence_epoch": first_div_epoch,
        "peak_cka_layer": peak_layer,
        "peak_cka_value": peak_layer_val,
        "deltas": {
            "map50": delta_map,
            "faithfulness": delta_faith,
            "llc": delta_llc,
            "sae_dead_ratio": delta_dead,
            "grad_cos_box_cls": delta_grad_cos,
            "val_loss": round(p_last["val_loss"] - b_last["val_loss"], 4),
        },
        "alerts": alerts,
        "summary_en": summary_en,
        "summary_zh": summary_zh,
    }


class RunStore:
    """Thread-safe atomic file-backed store for Twin-Run telemetry JSON artifacts."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def save_twin_run(self, payload: Dict[str, Any]) -> Path:
        run_id = payload["id"]
        path = self.root / f"{run_id}.json"
        raw = json.dumps(payload, ensure_ascii=False, indent=2)
        with self._lock:
            tmp = self.root / f".{run_id}.{uuid.uuid4().hex[:6]}.tmp"
            tmp.write_text(raw, encoding="utf-8")
            os.replace(tmp, path)
        return path

    def load_twin_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        safe_id = "".join(ch for ch in run_id if ch.isalnum() or ch in ("-", "_"))
        path = self.root / f"{safe_id}.json"
        with self._lock:
            if not path.exists():
                return None
            return json.loads(path.read_text(encoding="utf-8"))

    def list_runs(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        with self._lock:
            paths = sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths:
            try:
                with self._lock:
                    data = json.loads(path.read_text(encoding="utf-8"))
                diag = data.get("diagnosis", {})
                items.append(
                    {
                        "id": data["id"],
                        "name": data.get("name", data["id"]),
                        "created_at": data.get("created_at", ""),
                        "source": data.get("source", "mini_yolo_numpy"),
                        "changed_param": data.get("changed_param", ""),
                        "baseline_value": data.get("baseline_value"),
                        "perturbed_value": data.get("perturbed_value"),
                        "epochs": data.get("epochs", 0),
                        "verdict": diag.get("verdict", "neutral"),
                        "verdict_label_en": diag.get("verdict_label_en", ""),
                        "verdict_label_zh": diag.get("verdict_label_zh", ""),
                        "peak_cka_layer": diag.get("peak_cka_layer", ""),
                        "peak_cka_value": diag.get("peak_cka_value", 0.0),
                        "deltas": diag.get("deltas", {}),
                    }
                )
            except Exception:
                continue
        return items
