"""End-to-end unit and integration tests for NeuroDiff v1.1.0 (Live Steering + Advisor + MCP)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neurodiff.core.advisor import recommend_best_changes
from neurodiff.core.probes import (
    OnlineSparseAutoencoder,
    compute_counterfactual_faithfulness,
    estimate_local_learning_coefficient,
    gradient_cosine_similarity,
    linear_cka,
)
from neurodiff.engine.mini_yolo_trainer import TrainConfig, run_twin_experiment
from neurodiff.mcp_server import handle_rpc_message
import neurodiff.mcp_server as mcp_mod
from neurodiff.server import create_server


class TestNeuroDiffCore(unittest.TestCase):
    def test_linear_cka_invariance_and_drift(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(32, 16))
        q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        y_rot = 2.5 * (x @ q)
        self.assertGreater(linear_cka(x, y_rot), 0.999)
        y_noise = rng.normal(size=(32, 16))
        self.assertLess(linear_cka(x, y_noise), 0.65)

    def test_gradient_cosine_conflict(self) -> None:
        a = np.array([1.0, 2.0, -1.0])
        self.assertAlmostEqual(gradient_cosine_similarity(a, a), 1.0, places=5)
        self.assertAlmostEqual(gradient_cosine_similarity(a, -a), -1.0, places=5)

    def test_llc_distinguishes_flat_vs_sharp_basin(self) -> None:
        w_flat = [np.zeros((16, 16))]
        w_sharp = [np.zeros((16, 16))]
        llc_flat, _ = estimate_local_learning_coefficient(
            lambda: float(0.1 * np.sum(w_flat[0] ** 2)), w_flat, n_samples=200, rng=np.random.default_rng(1)
        )
        llc_sharp, _ = estimate_local_learning_coefficient(
            lambda: float(25.0 * np.sum(w_sharp[0] ** 2)), w_sharp, n_samples=200, rng=np.random.default_rng(1)
        )
        self.assertGreater(llc_sharp, llc_flat * 5.0)

    def test_online_sae_returns_valid_metrics(self) -> None:
        rng = np.random.default_rng(3)
        acts = rng.normal(size=(32, 24))
        sae = OnlineSparseAutoencoder(input_dim=24, expansion=2, seed=3)
        m = sae.step_and_measure(acts, n_steps=10)
        self.assertGreaterEqual(m["dead_feature_ratio"], 0.0)
        self.assertLessEqual(m["dead_feature_ratio"], 1.0)
        self.assertGreater(m["recon_r2"], 0.0)

    def test_counterfactual_faithfulness_catches_shortcut(self) -> None:
        faithful = compute_counterfactual_faithfulness(orig_conf=0.92, mask_obj_conf=0.08, swap_bg_conf=0.89)
        shortcut = compute_counterfactual_faithfulness(orig_conf=0.92, mask_obj_conf=0.86, swap_bg_conf=0.14)
        self.assertGreater(faithful.score, 0.90)
        self.assertLess(shortcut.score, 0.15)
        self.assertGreater(shortcut.shortcut_risk, 0.85)

    def test_prescriptive_advisor_recommends_exact_fixes(self) -> None:
        # Shortcut trap -> must recommend higher mosaic
        hist_shortcut = [
            {"epoch": 1, "map50": 0.6, "faithfulness": 0.6, "shortcut_risk": 0.4, "llc": 0.8, "grad_cos_box_cls": 0.2, "sae_dead_ratio": 0.05, "val_loss": 0.9},
            {"epoch": 6, "map50": 0.82, "faithfulness": 0.42, "shortcut_risk": 0.58, "llc": 0.9, "grad_cos_box_cls": 0.15, "sae_dead_ratio": 0.06, "val_loss": 0.6},
        ]
        recs = recommend_best_changes(hist_shortcut, {"lr0": 0.012, "weight_decay": 0.001, "mosaic": 0.0, "cls_gain": 1.0, "box_gain": 7.5})
        self.assertEqual(recs[0]["cause_code"], "SHORTCUT_TRAP")
        self.assertGreater(recs[0]["patch"]["mosaic"], 0.5)

        # Gradient conflict -> must recommend lowering cls_gain
        hist_grad = [
            {"epoch": 5, "map50": 0.55, "faithfulness": 0.78, "shortcut_risk": 0.18, "llc": 0.7, "grad_cos_box_cls": -0.28, "sae_dead_ratio": 0.04, "val_loss": 0.8}
        ]
        recs_g = recommend_best_changes(hist_grad, {"lr0": 0.012, "weight_decay": 0.002, "mosaic": 0.85, "cls_gain": 4.2, "box_gain": 7.5})
        self.assertEqual(recs_g[0]["cause_code"], "GRADIENT_CONFLICT")
        self.assertLess(recs_g[0]["patch"]["cls_gain"], 4.2)

    def test_coupled_seed_identical_config_has_zero_drift(self) -> None:
        cfg = TrainConfig(epochs=6, seed=123, mosaic=0.5)
        res = run_twin_experiment(cfg, cfg, name="Identity Check")
        last_diff = res["diff_history"][-1]
        self.assertAlmostEqual(last_diff["delta_map50"], 0.0, places=4)
        self.assertAlmostEqual(last_diff["delta_faithfulness"], 0.0, places=4)
        for v in last_diff["layer_delta_cka"].values():
            self.assertLess(v, 1e-4)

    def test_mosaic_ablation_causes_measurable_faithfulness_shift(self) -> None:
        b_cfg = TrainConfig(epochs=14, mosaic=0.9, bg_shortcut_strength=0.92, seed=2026)
        p_cfg = TrainConfig(epochs=14, mosaic=0.0, bg_shortcut_strength=0.92, seed=2026)
        res = run_twin_experiment(b_cfg, p_cfg, name="Mosaic Test", changed_param="mosaic")
        self.assertEqual(len(res["baseline"]["history"]), 14)
        self.assertGreater(len(res["canary_gallery"]), 0)
        self.assertLess(res["diagnosis"]["deltas"]["faithfulness"], 0.0)

    def test_extension_icons_exist_with_exact_dimensions(self) -> None:
        icons_dir = ROOT / "chrome-extension" / "icons"
        for size in (16, 48, 128):
            p = icons_dir / f"icon-{size}.png"
            self.assertTrue(p.exists(), f"Missing icon {p}")
            with Image.open(p) as im:
                self.assertEqual(im.size, (size, size))

    def test_live_steering_hotpatch_rollback_ingest_and_mcp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "web").mkdir()
            (tmp_root / "web" / "index.html").write_text("<h1>NeuroDiff Test</h1>", encoding="utf-8")

            srv = create_server("127.0.0.1", 0, tmp_root)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            base_url = f"http://127.0.0.1:{port}"

            def _post(path: str, obj: dict) -> dict:
                req = urllib.request.Request(
                    f"{base_url}{path}",
                    data=json.dumps(obj).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=4) as r:
                    return json.loads(r.read().decode("utf-8"))

            def _get(path: str) -> dict:
                with opener.open(f"{base_url}{path}", timeout=4) as r:
                    return json.loads(r.read().decode("utf-8"))

            try:
                # 1. Start a real live steerable session (fast 10 epochs)
                started = _post(
                    "/api/live/start",
                    {
                        "preset_id": "mosaic_shortcut",
                        "mode": "advisor",
                        "epoch_delay_ms": 80,
                        "baseline": {"epochs": 10},
                        "perturbed": {"epochs": 10},
                    },
                )
                self.assertTrue(started["ok"])
                live_id = started["run_id"]
                time.sleep(0.25)

                # 2. Hot-patch mosaic mid-training & then verify intervention + snapshot recorded
                ctrl_res = _post(
                    f"/api/control/{live_id}",
                    {"op": "patch_hyperparams", "payload": {"mosaic": 0.9}, "actor": "test_user", "reason": "Mid-flight rescue"},
                )
                self.assertTrue(ctrl_res["ok"])

                # Wait for completion
                deadline = time.time() + 12.0
                run_data = {}
                while time.time() < deadline:
                    try:
                        run_data = _get(f"/api/runs/{live_id}")
                        if run_data.get("status") == "completed":
                            break
                    except Exception:
                        pass
                    time.sleep(0.15)

                self.assertEqual(run_data.get("status"), "completed")
                self.assertGreaterEqual(len(run_data.get("interventions", [])), 1)
                self.assertGreaterEqual(len(run_data.get("snapshots", [])), 1)
                self.assertAlmostEqual(run_data["perturbed"]["config"]["mosaic"], 0.9, places=3)

                # 3. External YOLO ingest + pending command dispatch
                _post("/api/control/yolo_live_ext", {"op": "patch_hyperparams", "payload": {"lr0": 0.005}})
                ingest_resp = _post(
                    "/api/ingest",
                    {
                        "run_id": "yolo_live_ext",
                        "role": "perturbed",
                        "source": "ultralytics_yolo",
                        "config": {"mosaic": 0.0, "lr0": 0.01},
                        "record": {"epoch": 1, "val_loss": 0.5, "map50": 0.72, "llc": 1.1, "grad_cos_box_cls": 0.1, "sae_dead_ratio": 0.05, "faithfulness": 0.41},
                    },
                )
                self.assertTrue(ingest_resp["ok"])
                self.assertEqual(len(ingest_resp["commands"]), 1)
                self.assertEqual(ingest_resp["commands"][0]["payload"]["lr0"], 0.005)
                self.assertGreaterEqual(len(ingest_resp["recommendations"]), 1)

                # 4. MCP stdio JSON-RPC handler verification
                prev_url = mcp_mod.SERVER_URL
                mcp_mod.SERVER_URL = base_url
                try:
                    init_resp = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                    self.assertEqual(init_resp["result"]["serverInfo"]["name"], "neurodiff-training-mcp")

                    list_resp = handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
                    tool_names = [tool["name"] for tool in list_resp["result"]["tools"]]
                    self.assertIn("neurodiff_steer_training", tool_names)
                    self.assertIn("neurodiff_recommend_best_change", tool_names)

                    call_resp = handle_rpc_message(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {"name": "neurodiff_recommend_best_change", "arguments": {"run_id": "yolo_live_ext"}},
                        }
                    )
                    self.assertFalse(call_resp["result"]["isError"])
                    parsed = json.loads(call_resp["result"]["content"][0]["text"])
                    self.assertEqual(parsed["recommendations"][0]["cause_code"], "SHORTCUT_TRAP")
                finally:
                    mcp_mod.SERVER_URL = prev_url
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
