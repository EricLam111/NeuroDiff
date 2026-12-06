"""Run curated coupled-seed Twin-Run sensitivity benchmarks and save them into runs/."""

from __future__ import annotations

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neurodiff.core.telemetry import RunStore
from neurodiff.engine.mini_yolo_trainer import PRESET_EXPERIMENTS, TrainConfig, run_twin_experiment


def main() -> None:
    store = RunStore(ROOT / "runs")
    for key in ("mosaic_shortcut", "cls_gain_conflict", "weight_decay_phase"):
        preset = PRESET_EXPERIMENTS[key]
        t0 = time.perf_counter()
        b_cfg = TrainConfig(**preset["baseline"])
        p_cfg = TrainConfig(**preset["perturbed"])
        payload = run_twin_experiment(
            b_cfg,
            p_cfg,
            name=preset["name_zh"],
            changed_param=preset["changed_param"],
        )
        # Use stable preset-prefixed ID so demo data stays clean on re-runs
        payload["id"] = f"demo_{key}"
        store.save_twin_run(payload)
        elapsed = time.perf_counter() - t0
        diag = payload["diagnosis"]
        print(
            f"[{key}] done in {elapsed:.2f}s | verdict={diag['verdict']} | "
            f"d_mAP={diag['deltas']['map50']:+.3f} d_Faith={diag['deltas']['faithfulness']:+.3f} "
            f"d_LLC={diag['deltas']['llc']:+.2f} peak_CKA={diag['peak_cka_layer']}({diag['peak_cka_value']:.3f})"
        )


if __name__ == "__main__":
    main()
