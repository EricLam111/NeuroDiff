"""Generic PyTorch Probe with Live Mid-Training Steering & Snapshot Rollback.

Works with ResNets, ViTs, Transformers, Diffusion UNets, and custom PyTorch detectors.
Captures bottleneck activations via `register_forward_hook`, runs online SAE + LLC +
multi-task gradient cosine + twin-run CKA diffing, pushes live telemetry to NeuroDiff,
and hot-patches `optimizer.param_groups` / `hyperparams` mid-training on demand.
"""

from __future__ import annotations

import copy
import json
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np

from ..core.probes import (
    OnlineSparseAutoencoder,
    compute_counterfactual_faithfulness,
    gradient_cosine_similarity,
    linear_cka,
)


class NeuroDiffPyTorchProbe:
    """Architecture-agnostic PyTorch hook probe with <3% overhead & live steering."""

    def __init__(
        self,
        model: Any,
        layer_names: Sequence[str],
        run_id: str,
        role: str = "perturbed",
        server_url: str = "http://127.0.0.1:8765",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.layer_names = list(layer_names)
        self.run_id = run_id
        self.role = role
        self.server_url = server_url.rstrip("/")
        self.config = dict(config or {})
        self._handles: List[Any] = []
        self._captured: Dict[str, np.ndarray] = {}
        self._sae: Optional[OnlineSparseAutoencoder] = None
        self._snapshots: Dict[str, Dict[str, Any]] = {}
        self._last_snapshot_id: Optional[str] = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._attach_hooks()

    def _attach_hooks(self) -> None:
        modules = dict(self.model.named_modules())
        for name in self.layer_names:
            if name not in modules:
                continue

            def _make_hook(lname: str) -> Callable[..., None]:
                def _hook(_mod: Any, _inp: Any, output: Any) -> None:
                    tensor = output[0] if isinstance(output, (tuple, list)) else output
                    if hasattr(tensor, "detach"):
                        self._captured[lname] = tensor.detach().float().cpu().numpy()

                return _hook

            self._handles.append(modules[name].register_forward_hook(_make_hook(name)))

    def capture_canary_activations(self, canary_inputs: Any) -> Dict[str, np.ndarray]:
        """Run a lightweight no_grad forward pass on the fixed Canary Micro-Batch."""
        import torch

        self._captured.clear()
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            _ = self.model(canary_inputs)
        if was_training:
            self.model.train()
        return dict(self._captured)

    def measure_multitask_grad_conflict(
        self,
        shared_param: Any,
        loss_a: Any,
        loss_b: Any,
    ) -> float:
        """Compute exact cos(grad_loss_a, grad_loss_b) on a shared bottleneck parameter."""
        import torch

        ga = torch.autograd.grad(loss_a, shared_param, retain_graph=True, allow_unused=True)[0]
        gb = torch.autograd.grad(loss_b, shared_param, retain_graph=True, allow_unused=True)[0]
        if ga is None or gb is None:
            return 0.0
        return gradient_cosine_similarity(ga.detach().cpu().numpy(), gb.detach().cpu().numpy())

    def log_epoch(
        self,
        epoch: int,
        metrics: Dict[str, float],
        canary_acts: Optional[Dict[str, np.ndarray]] = None,
        peer_acts: Optional[Dict[str, np.ndarray]] = None,
        faithfulness_triplet: Optional[tuple[float, float, float]] = None,
        optimizer: Optional[Any] = None,
        hyperparams: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Log epoch telemetry and optionally hot-apply pending live steering commands."""
        record: Dict[str, Any] = {"epoch": int(epoch), **metrics}

        if canary_acts:
            neck_key = self.layer_names[-2] if len(self.layer_names) >= 2 else self.layer_names[0]
            if neck_key in canary_acts:
                act = canary_acts[neck_key]
                flat_dim = act.shape[1] * 2 if act.ndim == 4 else act.reshape(act.shape[0], -1).shape[1]
                if self._sae is None:
                    self._sae = OnlineSparseAutoencoder(input_dim=min(flat_dim, 128), expansion=2)
                sae_m = self._sae.step_and_measure(act)
                record["sae_l0"] = sae_m["l0_active"]
                record["sae_dead_ratio"] = sae_m["dead_feature_ratio"]
                record["sae_crystallization"] = sae_m["crystallization"]

            if peer_acts:
                record["layer_delta_cka"] = {
                    k: round(1.0 - linear_cka(canary_acts[k], peer_acts[k]), 4)
                    for k in canary_acts
                    if k in peer_acts
                }

        if faithfulness_triplet is not None:
            fres = compute_counterfactual_faithfulness(*faithfulness_triplet)
            record["faithfulness"] = round(fres.score, 4)
            record["bg_invariance"] = round(fres.bg_invariance, 4)
            record["shortcut_risk"] = round(fres.shortcut_risk, 4)

        if hyperparams:
            self.config.update(hyperparams)

        resp = self._push_to_server(record)
        applied = self.apply_live_commands(
            resp.get("commands", []),
            resp.get("recommendations", []),
            epoch=epoch,
            optimizer=optimizer,
            hyperparams=hyperparams,
        )
        return {
            "record": record,
            "recommendations": resp.get("recommendations", []),
            "applied_changes": applied,
            "should_stop": bool(applied.get("_stop", False)),
        }

    def apply_live_commands(
        self,
        commands: List[Dict[str, Any]],
        recommendations: List[Dict[str, Any]],
        epoch: int,
        optimizer: Optional[Any] = None,
        hyperparams: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Apply hot-patched hyperparams, pause/resume, or snapshot rollback to a PyTorch loop."""
        applied: Dict[str, Any] = {}
        paused = False
        pending = list(commands)

        def _patch(changes: Dict[str, Any]) -> None:
            if hasattr(self.model, "state_dict"):
                sid = f"pt_snap_e{epoch}_{len(self._snapshots) + 1}"
                self._snapshots[sid] = {
                    "model_sd": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                    "opt_sd": copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None,
                    "cfg": dict(self.config),
                }
                self._last_snapshot_id = sid

            for k, v in changes.items():
                val = float(v)
                self.config[k] = val
                if hyperparams is not None:
                    hyperparams[k] = val
                if optimizer is not None:
                    if k in ("lr0", "lr"):
                        for g in optimizer.param_groups:
                            g["lr"] = val
                    elif k == "weight_decay":
                        for g in optimizer.param_groups:
                            g["weight_decay"] = val
                applied[k] = val

        while True:
            for cmd in pending:
                op = cmd.get("op")
                payload = cmd.get("payload", {})
                if op == "pause":
                    paused = True
                elif op == "resume":
                    paused = False
                elif op == "stop":
                    applied["_stop"] = True
                    return applied
                elif op == "patch_hyperparams":
                    _patch(payload)
                elif op == "apply_recommendation":
                    rec_id = payload.get("rec_id")
                    chosen = next((r for r in recommendations if r.get("id") == rec_id), recommendations[0] if recommendations else None)
                    if chosen and chosen.get("patch"):
                        _patch(chosen["patch"])
                elif op == "rollback":
                    sid = payload.get("snapshot_id") or self._last_snapshot_id
                    if sid and sid in self._snapshots:
                        snap = self._snapshots[sid]
                        self.model.load_state_dict(snap["model_sd"])
                        if snap["opt_sd"] is not None and optimizer is not None:
                            optimizer.load_state_dict(snap["opt_sd"])
                        self.config.update(snap["cfg"])
                        if hyperparams is not None:
                            hyperparams.update(snap["cfg"])
                        applied["_rolled_back_to"] = sid

            if not paused:
                break
            time.sleep(0.4)
            polled = self._poll_control()
            pending = polled.get("commands", [])
            if polled.get("recommendations"):
                recommendations = polled["recommendations"]
            if not polled.get("paused", False) and not pending:
                break

        return applied

    def _push_to_server(self, record: Dict[str, Any]) -> Dict[str, Any]:
        payload = json.dumps(
            {
                "run_id": self.run_id,
                "role": self.role,
                "config": self.config,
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
            with self._opener.open(f"{self.server_url}/api/control/{self.run_id}", timeout=2.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return {}

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
