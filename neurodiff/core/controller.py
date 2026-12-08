"""Thread-safe Bi-Directional Live Steering Control Plane.

Bridges external YOLO/PyTorch training callbacks, built-in LiveSteerableTrainer,
Web Observatory UI, Chrome MV3 Side Panel, and AI-Agent MCP tools.
Supports:
  - patch_hyperparams (hot-swap lr0, weight_decay, mosaic, box_gain, cls_gain)
  - pause / resume / stop
  - rollback (revert to pre-intervention checkpoint snapshot)
  - set_mode (advisor | autopilot)
"""

from __future__ import annotations

from datetime import datetime, timezone
import threading
import uuid
from typing import Any, Dict, List, Optional


class TrainingControlPlane:
    """Manages pending live steering commands, intervention logs, and mode state per run_id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: Dict[str, List[Dict[str, Any]]] = {}
        self._modes: Dict[str, str] = {}
        self._paused: Dict[str, bool] = {}
        self._stopped: Dict[str, bool] = {}
        self._interventions: Dict[str, List[Dict[str, Any]]] = {}
        self._latest_recs: Dict[str, List[Dict[str, Any]]] = {}
        self._active_meta: Dict[str, Dict[str, Any]] = {}

    def register_session(
        self,
        run_id: str,
        mode: str = "advisor",
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self._modes[run_id] = mode if mode in ("advisor", "autopilot") else "advisor"
            self._paused[run_id] = False
            self._stopped[run_id] = False
            self._queues.setdefault(run_id, [])
            self._interventions.setdefault(run_id, [])
            self._active_meta[run_id] = {
                "run_id": run_id,
                "status": "running",
                "mode": self._modes[run_id],
                "paused": False,
                "epoch": 0,
                "total_epochs": 0,
                **(meta or {}),
            }

    def update_session_meta(self, run_id: str, updates: Dict[str, Any]) -> None:
        with self._lock:
            entry = self._active_meta.setdefault(
                run_id, {"run_id": run_id, "status": "running", "mode": self._modes.get(run_id, "advisor")}
            )
            entry.update(updates)
            entry["paused"] = self._paused.get(run_id, False)
            entry["mode"] = self._modes.get(run_id, "advisor")

    def enqueue_command(
        self,
        run_id: str,
        op: str,
        payload: Optional[Dict[str, Any]] = None,
        actor: str = "user",
        reason: str = "",
    ) -> Dict[str, Any]:
        """Enqueue a live mid-training command from Web UI, Chrome Extension, or AI Agent."""
        cmd = {
            "cmd_id": uuid.uuid4().hex[:8],
            "op": str(op),
            "payload": dict(payload or {}),
            "actor": str(actor),
            "reason": str(reason),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            if op == "pause":
                self._paused[run_id] = True
                if run_id in self._active_meta:
                    self._active_meta[run_id]["paused"] = True
            elif op == "resume":
                self._paused[run_id] = False
                if run_id in self._active_meta:
                    self._active_meta[run_id]["paused"] = False
            elif op == "stop":
                self._stopped[run_id] = True
                self._paused[run_id] = False
            elif op == "set_mode":
                mode = str(cmd["payload"].get("mode", "advisor"))
                if mode in ("advisor", "autopilot"):
                    self._modes[run_id] = mode
                    if run_id in self._active_meta:
                        self._active_meta[run_id]["mode"] = mode

            self._queues.setdefault(run_id, []).append(cmd)
        return cmd

    def drain_commands(self, run_id: str) -> List[Dict[str, Any]]:
        """Atomically pop all pending commands for a running trainer to execute."""
        with self._lock:
            cmds = list(self._queues.get(run_id, []))
            self._queues[run_id] = []
            return cmds

    def is_paused(self, run_id: str) -> bool:
        with self._lock:
            return self._paused.get(run_id, False)

    def is_stopped(self, run_id: str) -> bool:
        with self._lock:
            return self._stopped.get(run_id, False)

    def get_mode(self, run_id: str) -> str:
        with self._lock:
            return self._modes.get(run_id, "advisor")

    def record_intervention(self, run_id: str, item: Dict[str, Any]) -> None:
        with self._lock:
            self._interventions.setdefault(run_id, []).append(item)

    def get_interventions(self, run_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._interventions.get(run_id, []))

    def set_recommendations(self, run_id: str, recs: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._latest_recs[run_id] = list(recs)

    def get_recommendations(self, run_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._latest_recs.get(run_id, []))

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for run_id, meta in self._active_meta.items():
                out.append(
                    {
                        **meta,
                        "interventions_count": len(self._interventions.get(run_id, [])),
                        "top_recommendation": (self._latest_recs.get(run_id) or [None])[0],
                    }
                )
            return out
