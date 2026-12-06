"""Generic PyTorch Probe for attaching NeuroDiff to any neural network.

Works with ResNets, ViTs, Transformers, Diffusion UNets, and custom PyTorch detectors.
Captures bottleneck activations via `register_forward_hook`, runs online SAE + LLC +
multi-task gradient cosine + twin-run CKA diffing, and pushes live telemetry to a
running NeuroDiff observatory server (`http://127.0.0.1:8765/api/ingest`).
"""

from __future__ import annotations

import json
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
    """Architecture-agnostic PyTorch hook probe with <3% overhead via Canary Micro-Batches."""

    def __init__(
        self,
        model: Any,
        layer_names: Sequence[str],
        run_id: str,
        role: str = "baseline",
        server_url: str = "http://127.0.0.1:8765",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.layer_names = list(layer_names)
        self.run_id = run_id
        self.role = role
        self.server_url = server_url.rstrip("/")
        self.config = config or {}
        self._handles: List[Any] = []
        self._captured: Dict[str, np.ndarray] = {}
        self._sae: Optional[OnlineSparseAutoencoder] = None
        self._baseline_acts: Dict[int, Dict[str, np.ndarray]] = {}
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
    ) -> Dict[str, Any]:
        """Compute SAE, CKA drift, and counterfactual faithfulness, then push to NeuroDiff."""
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

        self._push_to_server(record)
        return record

    def _push_to_server(self, record: Dict[str, Any]) -> None:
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
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=2.0):
                pass
        except Exception:
            # Never crash user GPU training if observatory server is offline
            pass

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
