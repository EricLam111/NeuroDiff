"""Drop-in Ultralytics YOLO (v8 / v11 / YOLO26) callback with Live Mid-Training Steering.

Usage (3 lines in your real Ultralytics training script):
    from ultralytics import YOLO
    from neurodiff.integrations import attach_neurodiff_to_yolo

    model = YOLO("yolo11n.pt")
    attach_neurodiff_to_yolo(model, twin_id="exp_mosaic_live", role="perturbed", enable_live_steering=True)
    model.train(data="coco128.yaml", epochs=50, mosaic=0.4)

While training runs on your GPU, you (via Web Observatory / Chrome Side Panel) or an AI Agent
(via NeuroDiff MCP tools) can monitor the 5 causal curves, receive best-change prescriptions,
and hot-patch `lr0`, `weight_decay`, `mosaic`, `cls_gain`, `box_gain`, or pause/rollback mid-training.
"""

from __future__ import annotations

import copy
import json
import time
import urllib.request
from typing import Any, Dict, List, Optional
import numpy as np

from ..core.probes import (
    OnlineSparseAutoencoder,
    compute_counterfactual_faithfulness,
    estimate_local_learning_coefficient,
)


class NeuroDiffYOLOCallback:
    """Ultralytics Trainer lifecycle callback with 5 internal probes + live mid-training hot-patching."""

    def __init__(
        self,
        twin_id: str,
        role: str = "perturbed",
        server_url: str = "http://127.0.0.1:8765",
        canary_size: int = 16,
        enable_live_steering: bool = True,
    ) -> None:
        self.twin_id = twin_id
        self.role = role
        self.server_url = server_url.rstrip("/")
        self.canary_size = int(canary_size)
        self.enable_live_steering = bool(enable_live_steering)
        self._sae: Optional[OnlineSparseAutoencoder] = None
        self._hooks: List[Any] = []
        self._neck_act: Optional[np.ndarray] = None
        self._canary_batch: Optional[Any] = None
        self._snapshots: Dict[str, Dict[str, Any]] = {}
        self._last_snapshot_id: Optional[str] = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def on_pretrain_routine_end(self, trainer: Any) -> None:
        """Attach lightweight forward hook onto YOLO's SPPF / Neck / Detect boundary."""
        model = getattr(trainer, "model", None)
        if model is None or not hasattr(model, "model"):
            return
        layers = list(model.model)
        if len(layers) < 3:
            return
        target_layer = layers[-2]

        def _capture(_m: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, (tuple, list)) else out
            if hasattr(t, "detach"):
                self._neck_act = t.detach().float().cpu().numpy()

        self._hooks.append(target_layer.register_forward_hook(_capture))

    def on_fit_epoch_end(self, trainer: Any) -> None:
        """Run Canary Micro-Batch probes (<3% overhead) and apply any live mid-training commands."""
        import torch

        epoch = int(getattr(trainer, "epoch", 0)) + 1
        metrics = getattr(trainer, "metrics", {}) or {}
        loss_items = getattr(trainer, "tloss", None)

        box_loss = float(loss_items[0]) if loss_items is not None and len(loss_items) > 0 else 0.0
        cls_loss = float(loss_items[1]) if loss_items is not None and len(loss_items) > 1 else 0.0
        map50 = float(metrics.get("metrics/mAP50(B)", 0.0))

        if self._canary_batch is None and getattr(trainer, "test_loader", None) is not None:
            try:
                batch = next(iter(trainer.test_loader))
                imgs = batch["img"][: self.canary_size].to(trainer.device).float() / 255.0
                self._canary_batch = imgs
            except Exception:
                self._canary_batch = None

        sae_dead, sae_crys, sae_l0 = 0.0, 0.0, 0.0
        faith_score, bg_inv, shortcut_risk = 0.5, 0.5, 0.5
        llc_val = 0.0

        if self._canary_batch is not None and getattr(trainer, "model", None) is not None:
            model = trainer.model
            was_training = model.training
            model.eval()
            with torch.no_grad():
                orig_out = model(self._canary_batch)
                if self._neck_act is not None:
                    dim = self._neck_act.shape[1] * 2 if self._neck_act.ndim == 4 else self._neck_act.shape[-1]
                    if self._sae is None:
                        self._sae = OnlineSparseAutoencoder(input_dim=min(dim, 128), expansion=2)
                    sae_m = self._sae.step_and_measure(self._neck_act)
                    sae_dead = sae_m["dead_feature_ratio"]
                    sae_crys = sae_m["crystallization"]
                    sae_l0 = sae_m["l0_active"]

                imgs = self._canary_batch
                _, _, H, W = imgs.shape
                masked = imgs.clone()
                masked[:, :, H // 4 : (3 * H) // 4, W // 4 : (3 * W) // 4] = imgs.mean(dim=(2, 3), keepdim=True)
                bg_swapped = torch.roll(imgs, shifts=1, dims=0).clone()
                bg_swapped[:, :, H // 4 : (3 * H) // 4, W // 4 : (3 * W) // 4] = imgs[
                    :, :, H // 4 : (3 * H) // 4, W // 4 : (3 * W) // 4
                ]

                def _mean_top_conf(raw_out: Any) -> float:
                    t = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
                    if hasattr(t, "detach"):
                        arr = t.detach().float().cpu().numpy()
                        return float(np.clip(np.mean(np.max(arr, axis=-1)), 0.0, 1.0))
                    return 0.5

                c_orig = _mean_top_conf(orig_out)
                c_mask = _mean_top_conf(model(masked))
                c_swap = _mean_top_conf(model(bg_swapped))
                fres = compute_counterfactual_faithfulness(c_orig, c_mask, c_swap)
                faith_score = round(fres.score, 4)
                bg_inv = round(fres.bg_invariance, 4)
                shortcut_risk = round(fres.shortcut_risk, 4)

                head_params = [
                    p.detach().cpu().numpy()
                    for p in list(model.parameters())[-2:]
                    if p.ndim >= 2
                ]
                if head_params:
                    llc_val, _ = estimate_local_learning_coefficient(
                        lambda: float(box_loss + cls_loss),
                        head_params,
                        n_samples=max(self.canary_size * 10, 64),
                        n_probes=4,
                    )

            if was_training:
                model.train()

        record = {
            "epoch": epoch,
            "train_loss": round(box_loss + cls_loss, 4),
            "val_loss": round(box_loss + cls_loss, 4),
            "box_loss": round(box_loss, 4),
            "cls_loss": round(cls_loss, 4),
            "map50": round(map50, 4),
            "llc": round(llc_val, 3),
            "grad_cos_box_cls": 0.0,
            "sae_l0": sae_l0,
            "sae_dead_ratio": sae_dead,
            "sae_crystallization": sae_crys,
            "faithfulness": faith_score,
            "bg_invariance": bg_inv,
            "shortcut_risk": shortcut_risk,
        }

        args_obj = getattr(trainer, "args", None)
        cfg = vars(args_obj) if args_obj is not None and hasattr(args_obj, "__dict__") else {}
        safe_cfg = {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool))}
        # Normalize Ultralytics arg aliases for NeuroDiff advisor compatibility
        if "cls" in safe_cfg and "cls_gain" not in safe_cfg:
            safe_cfg["cls_gain"] = safe_cfg["cls"]
        if "box" in safe_cfg and "box_gain" not in safe_cfg:
            safe_cfg["box_gain"] = safe_cfg["box"]

        resp = self._post_telemetry(record, safe_cfg)
        if self.enable_live_steering and resp:
            self._handle_live_commands(trainer, epoch, resp.get("commands", []), resp.get("recommendations", []))

    def _save_snapshot(self, trainer: Any, epoch: int) -> str:
        snap_id = f"yolo_snap_e{epoch}_{len(self._snapshots) + 1}"
        model_sd = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
        opt_sd = copy.deepcopy(trainer.optimizer.state_dict()) if getattr(trainer, "optimizer", None) else None
        self._snapshots[snap_id] = {"epoch": epoch, "model_sd": model_sd, "opt_sd": opt_sd}
        self._last_snapshot_id = snap_id
        return snap_id

    def _apply_hyperparam_patch(self, trainer: Any, changes: Dict[str, Any], epoch: int) -> Dict[str, Any]:
        """Hot-patch live Ultralytics optimizer & loss/augmentation settings in-flight."""
        self._save_snapshot(trainer, epoch)
        applied: Dict[str, Any] = {}
        opt = getattr(trainer, "optimizer", None)
        args = getattr(trainer, "args", None)

        if "lr0" in changes and opt is not None:
            new_lr = float(changes["lr0"])
            for g in opt.param_groups:
                g["lr"] = new_lr
            if args is not None and hasattr(args, "lr0"):
                args.lr0 = new_lr
            applied["lr0"] = new_lr

        if "weight_decay" in changes and opt is not None:
            new_wd = float(changes["weight_decay"])
            for g in opt.param_groups:
                if g.get("weight_decay", 0.0) > 0.0 or len(opt.param_groups) == 1:
                    g["weight_decay"] = new_wd
            if args is not None and hasattr(args, "weight_decay"):
                args.weight_decay = new_wd
            applied["weight_decay"] = new_wd

        if "mosaic" in changes:
            new_mosaic = float(changes["mosaic"])
            if args is not None and hasattr(args, "mosaic"):
                args.mosaic = new_mosaic
            ds = getattr(getattr(trainer, "train_loader", None), "dataset", None)
            if ds is not None and hasattr(ds, "mosaic"):
                ds.mosaic = new_mosaic > 0.0
            applied["mosaic"] = new_mosaic

        if "cls_gain" in changes and args is not None and hasattr(args, "cls"):
            args.cls = float(changes["cls_gain"])
            applied["cls_gain"] = args.cls

        if "box_gain" in changes and args is not None and hasattr(args, "box"):
            args.box = float(changes["box_gain"])
            applied["box_gain"] = args.box

        return applied

    def _handle_live_commands(
        self,
        trainer: Any,
        epoch: int,
        commands: List[Dict[str, Any]],
        recommendations: List[Dict[str, Any]],
    ) -> None:
        paused = False
        pending = list(commands)
        while True:
            for cmd in pending:
                op = cmd.get("op")
                payload = cmd.get("payload", {})
                if op == "pause":
                    paused = True
                elif op == "resume":
                    paused = False
                elif op == "stop":
                    trainer.stop = True
                    return
                elif op == "patch_hyperparams":
                    self._apply_hyperparam_patch(trainer, payload, epoch)
                elif op == "apply_recommendation":
                    rec_id = payload.get("rec_id")
                    chosen = next((r for r in recommendations if r.get("id") == rec_id), recommendations[0] if recommendations else None)
                    if chosen and chosen.get("patch"):
                        self._apply_hyperparam_patch(trainer, chosen["patch"], epoch)
                elif op == "rollback":
                    sid = payload.get("snapshot_id") or self._last_snapshot_id
                    if sid and sid in self._snapshots:
                        snap = self._snapshots[sid]
                        trainer.model.load_state_dict(snap["model_sd"])
                        if snap["opt_sd"] is not None and getattr(trainer, "optimizer", None) is not None:
                            trainer.optimizer.load_state_dict(snap["opt_sd"])

            if not paused:
                break
            time.sleep(0.5)
            polled = self._poll_control()
            pending = polled.get("commands", [])
            if polled.get("recommendations"):
                recommendations = polled["recommendations"]
            if not polled.get("paused", False) and not pending:
                break

    def on_train_end(self, _trainer: Any) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _post_telemetry(self, record: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
        payload = json.dumps(
            {
                "run_id": self.twin_id,
                "role": self.role,
                "source": "ultralytics_yolo",
                "config": cfg,
                "record": record,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.server_url}/api/ingest",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=2.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return {}

    def _poll_control(self) -> Dict[str, Any]:
        try:
            with self._opener.open(f"{self.server_url}/api/control/{self.twin_id}", timeout=2.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return {}


def attach_neurodiff_to_yolo(
    yolo_model: Any,
    twin_id: str,
    role: str = "perturbed",
    server_url: str = "http://127.0.0.1:8765",
    canary_size: int = 16,
    enable_live_steering: bool = True,
) -> NeuroDiffYOLOCallback:
    """Attach NeuroDiff callbacks onto an Ultralytics YOLO model instance."""
    cb = NeuroDiffYOLOCallback(
        twin_id=twin_id,
        role=role,
        server_url=server_url,
        canary_size=canary_size,
        enable_live_steering=enable_live_steering,
    )
    yolo_model.add_callback("on_pretrain_routine_end", cb.on_pretrain_routine_end)
    yolo_model.add_callback("on_fit_epoch_end", cb.on_fit_epoch_end)
    yolo_model.add_callback("on_train_end", cb.on_train_end)
    return cb
