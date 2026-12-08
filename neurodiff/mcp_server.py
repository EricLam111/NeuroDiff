"""Zero-dependency stdio MCP (Model Context Protocol) Server for NeuroDiff.

Allows AI Coding / ML Agents (Antigravity, Claude Code, Cursor, etc.) that are
training AI models to automatically:
  1. Check observatory health & active live training jobs
  2. Read 5-curve telemetry + causal diagnosis reports for the user
  3. Request ranked best-change hyperparameter prescriptions
  4. Apply live mid-training hyperparameter hot-patches, pause/resume, or snapshot rollbacks
  5. Launch live steerable twin-run sessions
  6. Generate drop-in Ultralytics YOLO / PyTorch callback code snippets

Run via:
    python -m neurodiff.mcp_server
Optional env var:
    NEURODIFF_SERVER_URL=http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from typing import Any, Dict, List, Optional

SERVER_URL = os.environ.get("NEURODIFF_SERVER_URL", "http://127.0.0.1:8765").rstrip("/")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "neurodiff_health",
        "description": "Check whether the local NeuroDiff training observatory and control plane is running, and list active live training sessions.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "neurodiff_get_training_report",
        "description": "Fetch a structured live progress and 5-curve causal report (mAP, Counterfactual Faithfulness, LLC, Box-vs-Cls Gradient Conflict, Layer Delta CKA, interventions) for a running or saved training run.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {
                    "type": "string",
                    "description": "Run ID to inspect. Omit to inspect the latest active or most recent saved run.",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "neurodiff_recommend_best_change",
        "description": "Compute ranked best-change hyperparameter prescriptions (mosaic, lr0, weight_decay, cls_gain, box_gain) with causal rationale and executable patch payloads.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {
                    "type": "string",
                    "description": "Run ID to analyze. Omit to target the latest active or most recent run.",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "neurodiff_steer_training",
        "description": "Send a live mid-training steering command to an active NeuroDiff/YOLO/PyTorch training run without restarting from Epoch 0.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Active training run ID."},
                "op": {
                    "type": "string",
                    "enum": [
                        "patch_hyperparams",
                        "apply_recommendation",
                        "pause",
                        "resume",
                        "stop",
                        "rollback",
                        "set_mode",
                    ],
                    "description": "Live control operation to execute on the next epoch boundary.",
                },
                "changes": {
                    "type": "object",
                    "description": "Hyperparameter patch dictionary for patch_hyperparams (keys: lr0, weight_decay, mosaic, cls_gain, box_gain).",
                },
                "rec_id": {"type": "string", "description": "Optional recommendation ID for apply_recommendation."},
                "snapshot_id": {"type": "string", "description": "Optional snapshot ID for rollback."},
                "mode": {"type": "string", "enum": ["advisor", "autopilot"], "description": "Target mode for set_mode."},
                "reason": {"type": "string", "description": "Plain-language explanation logged alongside the intervention pin."},
            },
            "required": ["run_id", "op"],
            "additionalProperties": False,
        },
    },
    {
        "name": "neurodiff_start_live_session",
        "description": "Start a live steerable coupled-seed Twin-Run session in NeuroDiff so the user and agent can test mid-training interventions in real time.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset_id": {
                    "type": "string",
                    "enum": ["mosaic_shortcut", "cls_gain_conflict", "lr_overshoot", "weight_decay_phase"],
                    "description": "Built-in diagnostic trap scenario to launch.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["advisor", "autopilot"],
                    "description": "advisor (human approves tweaks) or autopilot (StageGate auto-applies & auto-rolls back if unhelpful).",
                },
                "epoch_delay_ms": {"type": "integer", "description": "Delay per epoch in ms (default 450)."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "neurodiff_get_integration_snippet",
        "description": "Return a ready-to-insert 3-line Python snippet to auto-attach NeuroDiff live telemetry and mid-training steering to an Ultralytics YOLO or PyTorch training script.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "framework": {"type": "string", "enum": ["ultralytics_yolo", "pytorch"]},
                "run_id": {"type": "string", "description": "Experiment ID to use in NeuroDiff."},
            },
            "required": ["framework"],
            "additionalProperties": False,
        },
    },
]


def _http_json(path: str, method: str = "GET", body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{SERVER_URL}{path}", data=data, headers=headers, method=method)
    with _OPENER.open(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_run_id(run_id: Optional[str]) -> str:
    if run_id:
        return run_id
    live = _http_json("/api/live/status").get("sessions", [])
    active = next((s for s in live if s.get("status") in ("running", "paused")), None)
    if active:
        return active["run_id"]
    runs = _http_json("/api/runs").get("runs", [])
    if runs:
        return runs[0]["id"]
    raise RuntimeError("No active or saved NeuroDiff runs found.")


def execute_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "neurodiff_health":
        return _http_json("/api/health")

    if name == "neurodiff_get_training_report":
        rid = _resolve_run_id(args.get("run_id"))
        run = _http_json(f"/api/runs/{rid}")
        p_hist = run.get("perturbed", {}).get("history", [])
        b_hist = run.get("baseline", {}).get("history", [])
        latest = p_hist[-1] if p_hist else (b_hist[-1] if b_hist else {})
        return {
            "run_id": rid,
            "name": run.get("name"),
            "status": run.get("status", "completed"),
            "mode": run.get("mode", "advisor"),
            "epoch": run.get("epochs", 0),
            "total_epochs": run.get("total_epochs", run.get("epochs", 0)),
            "changed_param": run.get("changed_param"),
            "current_config": run.get("perturbed", {}).get("config", {}),
            "latest_metrics": latest,
            "diagnosis": run.get("diagnosis", {}),
            "top_recommendations": (run.get("recommendations") or [])[:2],
            "interventions": run.get("interventions", []),
            "observatory_url": SERVER_URL,
        }

    if name == "neurodiff_recommend_best_change":
        rid = _resolve_run_id(args.get("run_id"))
        return _http_json(f"/api/recommendations/{rid}")

    if name == "neurodiff_steer_training":
        rid = args["run_id"]
        op = args["op"]
        payload: Dict[str, Any] = {}
        if op == "patch_hyperparams":
            payload = dict(args.get("changes") or {})
        elif op == "apply_recommendation" and args.get("rec_id"):
            payload["rec_id"] = args["rec_id"]
        elif op == "rollback" and args.get("snapshot_id"):
            payload["snapshot_id"] = args["snapshot_id"]
        elif op == "set_mode" and args.get("mode"):
            payload["mode"] = args["mode"]

        return _http_json(
            f"/api/control/{rid}",
            method="POST",
            body={
                "op": op,
                "payload": payload,
                "actor": "ai_agent_mcp",
                "reason": args.get("reason") or f"AI agent invoked {op}",
            },
        )

    if name == "neurodiff_start_live_session":
        return _http_json(
            "/api/live/start",
            method="POST",
            body={
                "preset_id": args.get("preset_id", "mosaic_shortcut"),
                "mode": args.get("mode", "advisor"),
                "epoch_delay_ms": int(args.get("epoch_delay_ms", 450)),
            },
        )

    if name == "neurodiff_get_integration_snippet":
        fw = args.get("framework", "ultralytics_yolo")
        rid = args.get("run_id", "ai_agent_live_run")
        if fw == "ultralytics_yolo":
            snippet = (
                "from ultralytics import YOLO\n"
                "from neurodiff.integrations import attach_neurodiff_to_yolo\n\n"
                "model = YOLO('yolo11n.pt')\n"
                f"attach_neurodiff_to_yolo(model, twin_id='{rid}', role='perturbed', server_url='{SERVER_URL}', enable_live_steering=True)\n"
                "model.train(data='coco128.yaml', epochs=50, seed=2026)\n"
            )
        else:
            snippet = (
                "from neurodiff.integrations import NeuroDiffPyTorchProbe\n\n"
                f"probe = NeuroDiffPyTorchProbe(model, layer_names=['layer2', 'layer3', 'layer4', 'head'], run_id='{rid}', server_url='{SERVER_URL}')\n"
                "# Inside epoch loop:\n"
                "acts = probe.capture_canary_activations(canary_images)\n"
                "ctrl = probe.log_epoch(epoch, {'map50': val_metric, 'val_loss': val_loss}, canary_acts=acts, optimizer=optimizer, hyperparams=hyperparams)\n"
                "if ctrl['should_stop']: break\n"
            )
        return {"framework": fw, "run_id": rid, "server_url": SERVER_URL, "snippet": snippet}

    raise ValueError(f"Unknown tool: {name}")


def handle_rpc_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "neurodiff-training-mcp", "version": "1.1.0"},
            },
        }

    if method in ("notifications/initialized", "notifications/cancelled"):
        return None

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            out = execute_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"NeuroDiff MCP error: {exc}"}],
                    "isError": True,
                },
            }

    if req_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    return None


def main() -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
