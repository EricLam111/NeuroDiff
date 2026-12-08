"""Zero-dependency HTTP + SSE Control-Plane Server for NeuroDiff.

Serves:
  - Static Modern Web Observatory UI from `web/`
  - GET  /api/health                    -> Server status, runs count, active live sessions
  - GET  /api/presets                   -> Curated YOLO/detector twin-run presets
  - GET  /api/runs                      -> List all saved twin-run experiments
  - GET  /api/runs/<id>                 -> Full twin-run payload (+ fresh recommendations & interventions)
  - POST /api/run-twin                  -> Execute a synchronous coupled-seed Twin-Run & persist it
  - POST /api/live/start                -> Launch a background steerable live training session
  - GET  /api/live/status               -> Active live sessions, current epoch, mode, snapshots & top advice
  - GET  /api/recommendations/<id>      -> Ranked best-change prescriptions for any run
  - GET  /api/control/<id>              -> Poll pending mid-training commands (for external YOLO/PyTorch hooks)
  - POST /api/control/<id>              -> Enqueue live mid-training command (patch_hyperparams / apply_recommendation / pause / resume / stop / rollback / set_mode)
  - POST /api/ingest                    -> Ingest live epoch telemetry from YOLO/PyTorch & return pending steering commands
  - GET  /api/events                    -> Server-Sent Events (SSE) stream for Web UI & Chrome Extension
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import queue
import threading
from typing import Any, Dict, List
from urllib.parse import urlparse

from .core.advisor import recommend_best_changes
from .core.controller import TrainingControlPlane
from .core.telemetry import RunStore, analyze_twin_diff
from .engine.live_session import LiveSteerableSession
from .engine.mini_yolo_trainer import PRESET_EXPERIMENTS, TrainConfig, run_twin_experiment


class SSEBroker:
    """Thread-safe pub/sub broker for Server-Sent Events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: List[queue.Queue[str]] = []

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=128)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def publish(self, event: str, data: Dict[str, Any]) -> None:
        msg = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        with self._lock:
            dead: List[queue.Queue[str]] = []
            for q in self._clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._clients.remove(q)


def _build_train_cfg(raw: Dict[str, Any]) -> TrainConfig:
    defaults = TrainConfig().to_dict()
    merged = {k: raw.get(k, defaults[k]) for k in defaults}
    merged["epochs"] = int(max(6, min(int(merged["epochs"]), 60)))
    merged["batch_size"] = int(max(8, min(int(merged["batch_size"]), 64)))
    merged["seed"] = int(merged["seed"])
    for fk in ("lr0", "weight_decay", "mosaic", "box_gain", "cls_gain", "bg_shortcut_strength"):
        merged[fk] = float(merged[fk])
    return TrainConfig(**merged)


def _enrich_recommendations(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure any loaded run always carries up-to-date best-change prescriptions."""
    p_hist = payload.get("perturbed", {}).get("history", [])
    b_hist = payload.get("baseline", {}).get("history", [])
    hist = p_hist if p_hist else b_hist
    cfg = payload.get("perturbed", {}).get("config", {}) or payload.get("baseline", {}).get("config", {})
    payload["recommendations"] = recommend_best_changes(
        hist,
        cfg,
        baseline_history=b_hist if p_hist else None,
        diff_history=payload.get("diff_history", []),
    )
    payload.setdefault("interventions", [])
    payload.setdefault("snapshots", [])
    return payload


def create_server(host: str, port: int, project_root: Path) -> ThreadingHTTPServer:
    web_dir = project_root / "web"
    store = RunStore(project_root / "runs")
    broker = SSEBroker()
    control = TrainingControlPlane()
    live_sessions: Dict[str, LiveSteerableSession] = {}
    ingest_lock = threading.Lock()

    class NeuroDiffHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                sessions = control.list_sessions()
                active_live = [s for s in sessions if s.get("status") in ("running", "paused")]
                self._send_json(
                    {
                        "status": "ok",
                        "runs_count": len(store.list_runs()),
                        "active_live_count": len(active_live),
                        "live_sessions": sessions,
                    }
                )
                return

            if path == "/api/presets":
                self._send_json({"presets": list(PRESET_EXPERIMENTS.values())})
                return

            if path == "/api/live/status":
                self._send_json({"sessions": control.list_sessions()})
                return

            if path == "/api/runs":
                self._send_json({"runs": store.list_runs()})
                return

            if path.startswith("/api/runs/"):
                run_id = path.split("/api/runs/", 1)[1].strip("/")
                data = store.load_twin_run(run_id)
                if data is None:
                    self._send_json({"error": f"Run '{run_id}' not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(_enrich_recommendations(data))
                return

            if path.startswith("/api/recommendations/"):
                run_id = path.split("/api/recommendations/", 1)[1].strip("/")
                data = store.load_twin_run(run_id)
                if data is None:
                    self._send_json({"error": f"Run '{run_id}' not found"}, HTTPStatus.NOT_FOUND)
                else:
                    enriched = _enrich_recommendations(data)
                    self._send_json(
                        {
                            "run_id": run_id,
                            "recommendations": enriched["recommendations"],
                            "diagnosis": enriched.get("diagnosis", {}),
                        }
                    )
                return

            if path.startswith("/api/control/"):
                run_id = path.split("/api/control/", 1)[1].strip("/")
                cmds = control.drain_commands(run_id)
                self._send_json(
                    {
                        "run_id": run_id,
                        "commands": cmds,
                        "paused": control.is_paused(run_id),
                        "stopped": control.is_stopped(run_id),
                        "mode": control.get_mode(run_id),
                        "recommendations": control.get_recommendations(run_id),
                        "interventions": control.get_interventions(run_id),
                    }
                )
                return

            if path == "/api/events":
                self.send_response(HTTPStatus.OK)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = broker.subscribe()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    while True:
                        try:
                            chunk = q.get(timeout=15.0)
                            self.wfile.write(chunk.encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    broker.unsubscribe(q)
                return

            # Serve static files from web/
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            target = (web_dir / rel).resolve()
            if not str(target).startswith(str(web_dir.resolve())) or not target.is_file():
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return

            mime, _ = mimetypes.guess_type(str(target))
            content = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/run-twin":
                try:
                    body = self._read_json_body()
                    b_cfg = _build_train_cfg(body.get("baseline", {}))
                    p_cfg = _build_train_cfg(body.get("perturbed", {}))
                    name = str(body.get("name") or "Custom Twin-Run Sensitivity Diff")
                    changed_param = body.get("changed_param")

                    def _on_epoch(ev: Dict[str, Any]) -> None:
                        broker.publish("epoch_progress", ev)

                    payload = run_twin_experiment(
                        b_cfg, p_cfg, name=name, changed_param=changed_param, on_epoch=_on_epoch
                    )
                    payload = _enrich_recommendations(payload)
                    store.save_twin_run(payload)
                    broker.publish("run_complete", {"id": payload["id"], "name": payload["name"]})
                    self._send_json(payload, HTTPStatus.OK)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/live/start":
                try:
                    body = self._read_json_body()
                    preset_id = body.get("preset_id")
                    if preset_id and preset_id in PRESET_EXPERIMENTS:
                        pr = PRESET_EXPERIMENTS[preset_id]
                        b_raw = {**pr["baseline"], **body.get("baseline", {})}
                        p_raw = {**pr["perturbed"], **body.get("perturbed", {})}
                        changed_param = str(body.get("changed_param") or pr["changed_param"])
                        name = str(body.get("name") or f"Live · {pr['name_zh']}")
                    else:
                        b_raw = body.get("baseline", {})
                        p_raw = body.get("perturbed", {})
                        changed_param = str(body.get("changed_param") or "mosaic")
                        name = str(body.get("name") or f"Live Steerable ({changed_param})")

                    # Default to 32 epochs for rich live steering window unless caller overrides
                    if "epochs" not in body.get("baseline", {}) and "epochs" not in body.get("perturbed", {}):
                        b_raw.setdefault("epochs", 32)
                        p_raw.setdefault("epochs", 32)

                    b_cfg = _build_train_cfg(b_raw)
                    p_cfg = _build_train_cfg(p_raw)
                    mode = str(body.get("mode") or "advisor")
                    delay_ms = int(body.get("epoch_delay_ms", 420))

                    sess = LiveSteerableSession(
                        baseline_cfg=b_cfg,
                        perturbed_cfg=p_cfg,
                        store=store,
                        control_plane=control,
                        publish_event=broker.publish,
                        name=name,
                        changed_param=changed_param,
                        mode=mode,
                        epoch_delay_ms=delay_ms,
                    )
                    run_id = sess.start()
                    live_sessions[run_id] = sess
                    broker.publish("live_started", {"run_id": run_id, "name": name, "mode": mode})
                    self._send_json(
                        {
                            "ok": True,
                            "run_id": run_id,
                            "name": name,
                            "mode": mode,
                            "total_epochs": p_cfg.epochs,
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path.startswith("/api/control/"):
                try:
                    run_id = path.split("/api/control/", 1)[1].strip("/")
                    body = self._read_json_body()
                    op = str(body.get("op") or "").strip()
                    if op not in (
                        "patch_hyperparams",
                        "apply_recommendation",
                        "pause",
                        "resume",
                        "stop",
                        "rollback",
                        "set_mode",
                    ):
                        self._send_json({"error": f"Unsupported control op '{op}'"}, HTTPStatus.BAD_REQUEST)
                        return

                    payload = body.get("payload")
                    if payload is None:
                        # Convenience: accept top-level `changes`, `mode`, `rec_id`, `snapshot_id`
                        payload = body.get("changes") or {
                            k: body[k] for k in ("mode", "rec_id", "snapshot_id") if k in body
                        }

                    cmd = control.enqueue_command(
                        run_id=run_id,
                        op=op,
                        payload=payload,
                        actor=str(body.get("actor") or "user"),
                        reason=str(body.get("reason") or ""),
                    )
                    broker.publish("control_enqueued", {"run_id": run_id, "command": cmd})
                    self._send_json(
                        {
                            "ok": True,
                            "run_id": run_id,
                            "command": cmd,
                            "paused": control.is_paused(run_id),
                            "mode": control.get_mode(run_id),
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/ingest":
                try:
                    body = self._read_json_body()
                    run_id = "".join(
                        ch for ch in str(body.get("run_id", "external_yolo")) if ch.isalnum() or ch in ("-", "_")
                    )
                    role = "perturbed" if body.get("role") == "perturbed" else "baseline"
                    record = body.get("record", {})
                    cfg = body.get("config", {})
                    source = str(body.get("source", "pytorch_external"))

                    with ingest_lock:
                        existing = store.load_twin_run(run_id)
                        if existing is None:
                            control.register_session(run_id, mode="advisor", meta={"source": source, "name": f"Live External ({run_id})"})
                            existing = {
                                "id": run_id,
                                "name": f"Live External ({run_id})",
                                "created_at": datetime.now(timezone.utc).isoformat(),
                                "source": source,
                                "status": "running",
                                "changed_param": "external_diff",
                                "baseline_value": None,
                                "perturbed_value": None,
                                "epochs": 0,
                                "baseline": {"label": "Run A (Baseline)", "config": {}, "history": []},
                                "perturbed": {"label": "Run B (Perturbed)", "config": {}, "history": []},
                                "diff_history": [],
                                "interventions": [],
                                "snapshots": [],
                                "recommendations": [],
                                "canary_gallery": [],
                            }

                        if cfg:
                            existing[role]["config"].update(cfg)
                        hist: List[Dict[str, Any]] = existing[role]["history"]
                        ep = int(record.get("epoch", len(hist) + 1))
                        hist = [r for r in hist if int(r.get("epoch", -1)) != ep]
                        hist.append(record)
                        hist.sort(key=lambda r: int(r.get("epoch", 0)))
                        existing[role]["history"] = hist

                        b_map = {int(r["epoch"]): r for r in existing["baseline"]["history"]}
                        p_map = {int(r["epoch"]): r for r in existing["perturbed"]["history"]}
                        common = sorted(set(b_map).intersection(p_map))
                        existing["epochs"] = max(len(b_map), len(p_map))
                        existing["diff_history"] = [
                            {
                                "epoch": e,
                                "delta_map50": round(p_map[e].get("map50", 0) - b_map[e].get("map50", 0), 4),
                                "delta_val_loss": round(p_map[e].get("val_loss", 0) - b_map[e].get("val_loss", 0), 4),
                                "delta_llc": round(p_map[e].get("llc", 0) - b_map[e].get("llc", 0), 3),
                                "delta_grad_cos": round(
                                    p_map[e].get("grad_cos_box_cls", 0) - b_map[e].get("grad_cos_box_cls", 0), 4
                                ),
                                "delta_faithfulness": round(
                                    p_map[e].get("faithfulness", 0) - b_map[e].get("faithfulness", 0), 4
                                ),
                                "delta_sae_dead": round(
                                    p_map[e].get("sae_dead_ratio", 0) - b_map[e].get("sae_dead_ratio", 0), 4
                                ),
                                "layer_delta_cka": p_map[e].get("layer_delta_cka", {}),
                            }
                            for e in common
                        ]
                        existing["diagnosis"] = analyze_twin_diff(existing)
                        existing = _enrich_recommendations(existing)
                        existing["interventions"] = control.get_interventions(run_id)
                        store.save_twin_run(existing)

                        control.set_recommendations(run_id, existing["recommendations"])
                        control.update_session_meta(
                            run_id,
                            {
                                "status": "running",
                                "epoch": ep,
                                "current_config": existing[role]["config"],
                                "latest_metrics": record,
                            },
                        )

                    pending_cmds = control.drain_commands(run_id)
                    # Record intervention markers for external patches pushed back to trainer
                    for c in pending_cmds:
                        if c["op"] in ("patch_hyperparams", "apply_recommendation", "rollback"):
                            control.record_intervention(
                                run_id,
                                {
                                    "epoch": ep,
                                    "actor": c["actor"],
                                    "type": c["op"],
                                    "reason": c.get("reason") or f"Dispatched {c['op']} to external trainer",
                                    "changes": c.get("payload", {}),
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                },
                            )

                    broker.publish(
                        "ingest_update",
                        {
                            "id": run_id,
                            "role": role,
                            "epoch": ep,
                            "top_recommendation": (existing["recommendations"] or [None])[0],
                        },
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "run_id": run_id,
                            "epoch": ep,
                            "paused": control.is_paused(run_id),
                            "mode": control.get_mode(run_id),
                            "commands": pending_cmds,
                            "recommendations": existing["recommendations"],
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), NeuroDiffHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroDiff Differential Training Observatory & Control Plane")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    srv = create_server(args.host, args.port, project_root)
    print(f"NeuroDiff Observatory & Live Control Plane running at http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
