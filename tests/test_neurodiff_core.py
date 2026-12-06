"""End-to-end unit and integration tests for NeuroDiff."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neurodiff.core.probes import (
    OnlineSparseAutoencoder,
    compute_counterfactual_faithfulness,
    estimate_local_learning_coefficient,
    gradient_cosine_similarity,
    linear_cka,
)
from neurodiff.core.rng import CoupledSeedLocker
from neurodiff.engine.mini_yolo_trainer import TrainConfig, run_twin_experiment
from neurodiff.server import create_server


class TestNeuroDiffCore(unittest.TestCase):
    def test_linear_cka_invariance_and_drift(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(32, 16))
        # Isotropic scaling and orthogonal rotation preserve linear CKA = 1.0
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
        # Disabling mosaic under high shortcut bias must lower faithfulness vs baseline
        self.assertLess(res["diagnosis"]["deltas"]["faithfulness"], 0.0)

    def test_extension_icons_exist_with_exact_dimensions(self) -> None:
        icons_dir = ROOT / "chrome-extension" / "icons"
        for size in (16, 48, 128):
            p = icons_dir / f"icon-{size}.png"
            self.assertTrue(p.exists(), f"Missing icon {p}")
            with Image.open(p) as im:
                self.assertEqual(im.size, (size, size))

    def test_http_server_routes_and_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # Symlink or copy minimal web/index.html for static test
            (tmp_root / "web").mkdir()
            (tmp_root / "web" / "index.html").write_text("<h1>NeuroDiff Test</h1>", encoding="utf-8")

            srv = create_server("127.0.0.1", 0, tmp_root)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=3) as r:
                    health = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                # Simulate external YOLO callback ingestion for baseline + perturbed
                for role, faith in (("baseline", 0.82), ("perturbed", 0.44)):
                    body = json.dumps(
                        {
                            "run_id": "yolo_live_test",
                            "role": role,
                            "source": "ultralytics_yolo",
                            "config": {"mosaic": 1.0 if role == "baseline" else 0.0},
                            "record": {
                                "epoch": 1,
                                "val_loss": 0.4,
                                "map50": 0.78,
                                "llc": 1.2,
                                "grad_cos_box_cls": 0.2,
                                "sae_dead_ratio": 0.1,
                                "faithfulness": faith,
                                "layer_delta_cka": {"neck_pan": 0.22},
                            },
                        }
                    ).encode("utf-8")
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/ingest",
                        data=body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with opener.open(req, timeout=3) as r:
                        self.assertEqual(r.status, 200)

                with opener.open(f"http://127.0.0.1:{port}/api/runs/yolo_live_test", timeout=3) as r:
                    run = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(run["diagnosis"]["verdict"], "shortcut_trap")
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
