"""Real Background-Threaded Live Steerable Training Session with Snapshot Rollback.

Lets the user (via Web UI or Chrome MV3 Side Panel) OR an AI Agent (via MCP tools)
watch a real coupled-seed Twin-Run train epoch-by-epoch, hot-swap hyperparameters
mid-training (`mosaic`, `lr0`, `weight_decay`, `cls_gain`, `box_gain`), pause/resume,
enable StageGate Auto-Pilot, and roll back to any pre-intervention weight snapshot.
"""

from __future__ import annotations

from datetime import datetime, timezone
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from ..core.advisor import recommend_best_changes
from ..core.controller import TrainingControlPlane
from ..core.probes import (
    OnlineSparseAutoencoder,
    estimate_local_learning_coefficient,
    linear_cka,
)
from ..core.rng import CoupledSeedLocker
from ..core.telemetry import RunStore, analyze_twin_diff
from .mini_yolo_trainer import MiniYOLODetector, TrainConfig, _probe_counterfactual_canary
from .synthetic_yolo_data import (
    apply_mosaic_mix,
    extract_spatial_features,
    generate_detection_split,
    make_canary_interventions,
    render_detection_png_b64,
)


def _snapshot_detector(model: MiniYOLODetector) -> Dict[str, Any]:
    return {
        "params": {k: v.copy() for k, v in model.params.items()},
        "m": {k: v.copy() for k, v in model.m.items()},
        "v": {k: v.copy() for k, v in model.v.items()},
        "step_count": int(model.step_count),
    }


def _restore_detector(model: MiniYOLODetector, snap: Dict[str, Any]) -> None:
    for k, v in snap["params"].items():
        model.params[k] = v.copy()
    for k, v in snap["m"].items():
        model.m[k] = v.copy()
    for k, v in snap["v"].items():
        model.v[k] = v.copy()
    model.step_count = int(snap["step_count"])


class LiveSteerableSession:
    """Executes a steerable real Twin-Run in a background thread with live hot-swapping."""

    def __init__(
        self,
        baseline_cfg: TrainConfig,
        perturbed_cfg: TrainConfig,
        store: RunStore,
        control_plane: TrainingControlPlane,
        publish_event: Callable[[str, Dict[str, Any]], None],
        name: str = "Live Steerable Twin Session",
        changed_param: str = "mosaic",
        mode: str = "advisor",
        epoch_delay_ms: int = 450,
    ) -> None:
        self.run_id = f"live_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
        self.baseline_cfg = baseline_cfg
        self.active_cfg_b = TrainConfig(**perturbed_cfg.to_dict())
        self.initial_cfg_b = TrainConfig(**perturbed_cfg.to_dict())
        self.store = store
        self.control = control_plane
        self.publish = publish_event
        self.name = name
        self.changed_param = changed_param
        self.mode = mode
        self.epoch_delay_s = max(0.0, float(epoch_delay_ms) / 1000.0)
        self._thread: Optional[threading.Thread] = None

    def start(self) -> str:
        self.control.register_session(
            self.run_id,
            mode=self.mode,
            meta={
                "name": self.name,
                "changed_param": self.changed_param,
                "total_epochs": int(self.active_cfg_b.epochs),
                "current_config": self.active_cfg_b.to_dict(),
                "snapshots": [],
            },
        )
        self._thread = threading.Thread(target=self._run_loop, name=f"neurodiff-{self.run_id}", daemon=True)
        self._thread.start()
        return self.run_id

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        total_epochs = int(max(6, min(self.active_cfg_b.epochs, 60)))
        locker = CoupledSeedLocker(self.baseline_cfg.seed)

        train_split = generate_detection_split(
            288, self.baseline_cfg.bg_shortcut_strength, locker.stream("train_data")
        )
        val_split = generate_detection_split(
            96, self.baseline_cfg.bg_shortcut_strength, locker.stream("val_data")
        )
        canary_split = generate_detection_split(
            24, self.baseline_cfg.bg_shortcut_strength, locker.stream("canary_data")
        )
        canary_inter = make_canary_interventions(canary_split, locker.stream("canary_inter"))

        val_x = extract_spatial_features(val_split["images"])
        canary_feats = {
            "orig": extract_spatial_features(canary_inter["orig"]),
            "mask_obj": extract_spatial_features(canary_inter["mask_obj"]),
            "swap_bg": extract_spatial_features(canary_inter["swap_bg"]),
        }

        model_a = MiniYOLODetector(in_dim=val_x.shape[1], seed=self.baseline_cfg.seed)
        model_b = MiniYOLODetector(in_dim=val_x.shape[1], seed=self.baseline_cfg.seed)

        sae_a = OnlineSparseAutoencoder(input_dim=36, expansion=2, l1_coeff=0.018, seed=self.baseline_cfg.seed)
        sae_b = OnlineSparseAutoencoder(input_dim=36, expansion=2, l1_coeff=0.018, seed=self.baseline_cfg.seed)

        hist_a: List[Dict[str, Any]] = []
        hist_b: List[Dict[str, Any]] = []
        diff_hist: List[Dict[str, Any]] = []
        interventions: List[Dict[str, Any]] = []
        snapshots: Dict[str, Dict[str, Any]] = {}
        snapshot_ids: List[str] = []

        # Auto-Pilot safety gate tracker: verifies whether an autopilot tweak improved faithfulness within 3 epochs
        pending_autopilot_gate: Optional[Dict[str, Any]] = None
        last_autopilot_epoch = -99

        n_train = train_split["images"].shape[0]
        bs = int(self.baseline_cfg.batch_size)
        final_canary_a: List[Dict[str, Any]] = []
        final_canary_b: List[Dict[str, Any]] = []

        def _persist_current(status_label: str) -> Dict[str, Any]:
            b_dict = self.baseline_cfg.to_dict()
            p_dict = self.active_cfg_b.to_dict()
            primary_key = self.changed_param.split(",")[0].strip()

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

            recs = recommend_best_changes(hist_b, p_dict, hist_a, diff_hist)
            self.control.set_recommendations(self.run_id, recs)

            payload: Dict[str, Any] = {
                "id": self.run_id,
                "name": self.name,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source": "live_steerable_mini_yolo",
                "status": status_label,
                "mode": self.control.get_mode(self.run_id),
                "changed_param": self.changed_param,
                "baseline_value": b_dict.get(primary_key),
                "perturbed_value": p_dict.get(primary_key),
                "epochs": len(hist_b),
                "total_epochs": total_epochs,
                "baseline": {
                    "label": "Run A (Baseline Frozen)",
                    "config": b_dict,
                    "history": hist_a,
                },
                "perturbed": {
                    "label": f"Run B (Live Steered · {self.changed_param}={p_dict.get(primary_key)})",
                    "config": p_dict,
                    "history": hist_b,
                },
                "diff_history": diff_hist,
                "interventions": interventions,
                "snapshots": snapshot_ids,
                "recommendations": recs,
                "canary_gallery": canary_gallery,
            }
            payload["diagnosis"] = analyze_twin_diff(payload)
            self.store.save_twin_run(payload)
            return payload

        def _apply_patch(
            ep: int, changes: Dict[str, Any], actor: str, reason: str, create_snapshot: bool = True
        ) -> Optional[str]:
            snap_id = None
            if create_snapshot:
                snap_id = f"snap_e{ep}_{len(snapshot_ids) + 1}"
                snapshots[snap_id] = {
                    "epoch": ep,
                    "model_b": _snapshot_detector(model_b),
                    "cfg_b": self.active_cfg_b.to_dict(),
                }
                snapshot_ids.append(snap_id)

            applied: Dict[str, Dict[str, Any]] = {}
            allowed_bounds = {
                "lr0": (0.0005, 0.1),
                "weight_decay": (0.0, 0.5),
                "mosaic": (0.0, 1.0),
                "box_gain": (0.5, 20.0),
                "cls_gain": (0.1, 10.0),
            }
            for k, new_val in changes.items():
                if k not in allowed_bounds:
                    continue
                lo, hi = allowed_bounds[k]
                old_val = getattr(self.active_cfg_b, k)
                clamped = round(max(lo, min(hi, float(new_val))), 5)
                setattr(self.active_cfg_b, k, clamped)
                applied[k] = {"from": old_val, "to": clamped}

            if applied:
                event = {
                    "epoch": ep,
                    "actor": actor,
                    "type": "patch_hyperparams",
                    "reason": reason,
                    "changes": applied,
                    "snapshot_id": snap_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                interventions.append(event)
                self.control.record_intervention(self.run_id, event)
                self.publish("live_intervention", {"run_id": self.run_id, "intervention": event})
            return snap_id

        ep = 0
        while ep < total_epochs:
            # Handle pause & stop cleanly between epochs
            while self.control.is_paused(self.run_id) and not self.control.is_stopped(self.run_id):
                # Still drain non-blocking commands (like patch or rollback while paused)
                for cmd in self.control.drain_commands(self.run_id):
                    op = cmd["op"]
                    if op == "patch_hyperparams":
                        _apply_patch(max(ep, 1), cmd["payload"], cmd["actor"], cmd["reason"] or "Live manual adjustment")
                    elif op == "rollback":
                        target_snap = cmd["payload"].get("snapshot_id") or (snapshot_ids[-1] if snapshot_ids else None)
                        if target_snap and target_snap in snapshots:
                            snap = snapshots[target_snap]
                            _restore_detector(model_b, snap["model_b"])
                            self.active_cfg_b = TrainConfig(**snap["cfg_b"])
                            ev = {
                                "epoch": max(ep, 1),
                                "actor": cmd["actor"],
                                "type": "rollback",
                                "reason": f"Rolled back to {target_snap} (Epoch {snap['epoch']})",
                                "changes": {},
                                "snapshot_id": target_snap,
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                            }
                            interventions.append(ev)
                            self.control.record_intervention(self.run_id, ev)
                            self.publish("live_intervention", {"run_id": self.run_id, "intervention": ev})
                self.control.update_session_meta(
                    self.run_id,
                    {
                        "status": "paused",
                        "epoch": ep,
                        "current_config": self.active_cfg_b.to_dict(),
                        "snapshots": list(snapshot_ids),
                    },
                )
                time.sleep(0.12)

            if self.control.is_stopped(self.run_id):
                break

            # Drain pending live commands right before stepping the next epoch
            for cmd in self.control.drain_commands(self.run_id):
                op = cmd["op"]
                if op == "patch_hyperparams":
                    _apply_patch(max(ep, 1), cmd["payload"], cmd["actor"], cmd["reason"] or "Live mid-training edit")
                elif op == "apply_recommendation":
                    recs = self.control.get_recommendations(self.run_id)
                    rec_id = cmd["payload"].get("rec_id")
                    chosen = next((r for r in recs if r["id"] == rec_id), recs[0] if recs else None)
                    if chosen and chosen.get("patch"):
                        _apply_patch(
                            max(ep, 1),
                            chosen["patch"],
                            cmd["actor"],
                            chosen.get("title_zh") or chosen.get("title_en") or "Applied AI recommendation",
                        )
                elif op == "rollback":
                    target_snap = cmd["payload"].get("snapshot_id") or (snapshot_ids[-1] if snapshot_ids else None)
                    if target_snap and target_snap in snapshots:
                        snap = snapshots[target_snap]
                        _restore_detector(model_b, snap["model_b"])
                        self.active_cfg_b = TrainConfig(**snap["cfg_b"])
                        ev = {
                            "epoch": max(ep, 1),
                            "actor": cmd["actor"],
                            "type": "rollback",
                            "reason": f"Rolled back weights & config to {target_snap} (Epoch {snap['epoch']})",
                            "changes": {},
                            "snapshot_id": target_snap,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                        interventions.append(ev)
                        self.control.record_intervention(self.run_id, ev)
                        self.publish("live_intervention", {"run_id": self.run_id, "intervention": ev})

            ep += 1
            perm = locker.stream("epoch_perm", ep).permutation(n_train)
            imgs_a, boxes_a, labels_a = apply_mosaic_mix(
                train_split["images"][perm],
                train_split["boxes"][perm],
                train_split["labels"][perm],
                self.baseline_cfg.mosaic,
                locker.stream("mosaic", ep),
            )
            imgs_b, boxes_b, labels_b = apply_mosaic_mix(
                train_split["images"][perm],
                train_split["boxes"][perm],
                train_split["labels"][perm],
                self.active_cfg_b.mosaic,
                locker.stream("mosaic", ep),
            )
            feats_a = extract_spatial_features(imgs_a)
            feats_b = extract_spatial_features(imgs_b)

            cos_decay = 0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(total_epochs, 1)))
            lr_a = self.baseline_cfg.lr0 * cos_decay
            lr_b = self.active_cfg_b.lr0 * cos_decay

            grad_cos_a_list: List[float] = []
            grad_cos_b_list: List[float] = []
            train_loss_a_list: List[float] = []
            train_loss_b_list: List[float] = []

            for start in range(0, n_train, bs):
                end = min(start + bs, n_train)
                la, ga, gca = model_a.compute_losses_and_grads(
                    feats_a[start:end], boxes_a[start:end], labels_a[start:end],
                    self.baseline_cfg.box_gain, self.baseline_cfg.cls_gain,
                )
                model_a.adamw_step(ga, lr_a, self.baseline_cfg.weight_decay)
                train_loss_a_list.append(la["total"])
                grad_cos_a_list.append(gca)

                lb, gb, gcb = model_b.compute_losses_and_grads(
                    feats_b[start:end], boxes_b[start:end], labels_b[start:end],
                    self.active_cfg_b.box_gain, self.active_cfg_b.cls_gain,
                )
                model_b.adamw_step(gb, lr_b, self.active_cfg_b.weight_decay)
                train_loss_b_list.append(lb["total"])
                grad_cos_b_list.append(gcb)

            met_a, acts_a, _, _ = model_a.evaluate(
                val_x, val_split["boxes"], val_split["labels"], self.baseline_cfg.box_gain, self.baseline_cfg.cls_gain
            )
            met_b, acts_b, _, _ = model_b.evaluate(
                val_x, val_split["boxes"], val_split["labels"], self.active_cfg_b.box_gain, self.active_cfg_b.cls_gain
            )

            llc_a, sharp_a = estimate_local_learning_coefficient(
                lambda: model_a.evaluate(
                    canary_feats["orig"], canary_inter["boxes"], canary_inter["labels"],
                    self.baseline_cfg.box_gain, self.baseline_cfg.cls_gain,
                )[0]["val_loss"],
                [model_a.params["W2"], model_a.params["W3"], model_a.params["W_cls"]],
                n_samples=n_train,
                n_probes=5,
                rng=locker.stream("llc", ep),
            )
            llc_b, sharp_b = estimate_local_learning_coefficient(
                lambda: model_b.evaluate(
                    canary_feats["orig"], canary_inter["boxes"], canary_inter["labels"],
                    self.active_cfg_b.box_gain, self.active_cfg_b.cls_gain,
                )[0]["val_loss"],
                [model_b.params["W2"], model_b.params["W3"], model_b.params["W_cls"]],
                n_samples=n_train,
                n_probes=5,
                rng=locker.stream("llc", ep),
            )

            sae_met_a = sae_a.step_and_measure(acts_a["neck_pan"])
            sae_met_b = sae_b.step_and_measure(acts_b["neck_pan"])

            faith_a, bginv_a, srisk_a, final_canary_a = _probe_counterfactual_canary(
                model_a, canary_feats, canary_inter["labels"], canary_inter["boxes"]
            )
            faith_b, bginv_b, srisk_b, final_canary_b = _probe_counterfactual_canary(
                model_b, canary_feats, canary_inter["labels"], canary_inter["boxes"]
            )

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

            # StageGate Auto-Pilot verification & triggering
            if pending_autopilot_gate is not None and ep >= pending_autopilot_gate["check_epoch"]:
                # Check if faithfulness + map combined improved; otherwise auto-rollback!
                before_score = pending_autopilot_gate["before_score"]
                now_score = 0.65 * rec_b["faithfulness"] + 0.35 * rec_b["map50"]
                if now_score < before_score - 0.03:
                    sid = pending_autopilot_gate["snapshot_id"]
                    if sid in snapshots:
                        _restore_detector(model_b, snapshots[sid]["model_b"])
                        self.active_cfg_b = TrainConfig(**snapshots[sid]["cfg_b"])
                        ev = {
                            "epoch": ep,
                            "actor": "autopilot",
                            "type": "auto_rollback",
                            "reason": f"StageGate rejected tweak (score {now_score:.3f} < {before_score:.3f}); restored {sid}",
                            "changes": {},
                            "snapshot_id": sid,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                        interventions.append(ev)
                        self.control.record_intervention(self.run_id, ev)
                        self.publish("live_intervention", {"run_id": self.run_id, "intervention": ev})
                pending_autopilot_gate = None

            payload = _persist_current("running")

            if (
                self.control.get_mode(self.run_id) == "autopilot"
                and ep >= 5
                and ep - last_autopilot_epoch >= 5
                and pending_autopilot_gate is None
            ):
                top_rec = (payload.get("recommendations") or [None])[0]
                if top_rec and top_rec.get("priority", 0) >= 85 and top_rec.get("patch"):
                    snap_id = _apply_patch(
                        ep,
                        top_rec["patch"],
                        actor="autopilot",
                        reason=f"Auto-Pilot ({top_rec['cause_code']}): {top_rec['title_zh']}",
                        create_snapshot=True,
                    )
                    last_autopilot_epoch = ep
                    pending_autopilot_gate = {
                        "snapshot_id": snap_id,
                        "check_epoch": ep + 3,
                        "before_score": 0.65 * rec_b["faithfulness"] + 0.35 * rec_b["map50"],
                    }

            self.control.update_session_meta(
                self.run_id,
                {
                    "status": "running",
                    "epoch": ep,
                    "total_epochs": total_epochs,
                    "current_config": self.active_cfg_b.to_dict(),
                    "snapshots": list(snapshot_ids),
                    "latest_metrics": rec_b,
                },
            )
            self.publish(
                "live_epoch",
                {
                    "run_id": self.run_id,
                    "epoch": ep,
                    "total_epochs": total_epochs,
                    "status": "running",
                    "mode": self.control.get_mode(self.run_id),
                    "current_config": self.active_cfg_b.to_dict(),
                    "baseline": rec_a,
                    "perturbed": rec_b,
                    "diff": diff_rec,
                    "top_recommendation": (payload.get("recommendations") or [None])[0],
                    "interventions_count": len(interventions),
                },
            )

            if self.epoch_delay_s > 0.0 and ep < total_epochs:
                time.sleep(self.epoch_delay_s)

        final_status = "stopped" if self.control.is_stopped(self.run_id) else "completed"
        _persist_current(final_status)
        self.control.update_session_meta(
            self.run_id,
            {
                "status": final_status,
                "epoch": ep,
                "total_epochs": total_epochs,
                "current_config": self.active_cfg_b.to_dict(),
                "snapshots": list(snapshot_ids),
            },
        )
        self.publish("run_complete", {"id": self.run_id, "name": self.name, "status": final_status})
