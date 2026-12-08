# NeuroDiff

**Universal AI / YOLO Training Differential Microscope, Causal Faithfulness Auditor & Live Mid-Training Steering Control Plane.**

> **中文简介：** NeuroDiff 是一个面向 YOLO 目标检测与通用 PyTorch 模型训练的**微调敏感度观测、反事实因果测谎与中途实时热控系统**。它不仅展示表面的 `Loss / mAP`，还实时监测局部学习系数（LLC）、多任务梯度冲突、逐层表征分化（ΔCKA）、在线 SAE 通道结晶与前景反事实忠实度，自动给出“最佳参数改动处方”，并支持在训练中途不重启直接热更新超参或快照回滚。`main` 分支保持纯净核心代码，**DeepSeek-Harness (`dsh`)** 与 **OpenAI Codex** 官方插件包随 **GitHub Releases** 发布。

---

## Why NeuroDiff?

Standard training dashboards (TensorBoard, W&B) show *surface outcomes* (`val_loss`, `mAP`), but hide **why** a small hyperparameter tweak (`mosaic`, `lr0`, `weight_decay`, `cls_gain`, `box_gain`) changed model behavior:

- **Clever-Hans Shortcut Traps:** Turning off `mosaic` can push correlated validation `mAP@50` *up* while the detector silently memorizes background textures instead of object geometry.
- **Multi-Task Gradient Tug-of-War:** Raising `cls_gain` can create negative gradient cosine similarity between bounding-box regression and classification inside the shared Neck (`neck_pan`).
- **Sharp Memorization Basins & Channel Collapse:** Aggressive learning rates push weights into sharp basins (high Local Learning Coefficient) and kill visual detector channels long before validation loss reveals the collapse.
- **Blind Training Loops:** When humans or AI coding agents train models, they typically wait for a full run to finish before guessing the next hyperparameter change.

**NeuroDiff closes the loop** by pairing **Coupled-Seed Twin-Trajectory Diffing** with **5 internal causal curves**, a **Prescriptive Best-Change Advisor**, and **Bi-Directional Mid-Training Hot-Steering** (with automatic pre-intervention snapshots and rollback).

---

## Architecture

```text
  Real Ultralytics YOLO / PyTorch Loop          Built-in NumPy Mini-YOLO Engine
  (ultralytics_callback.py / pytorch_hook.py)   (live_session.py / mini_yolo_trainer.py)
                        \                                    /
                         v   POST /api/ingest & live SSE    v
                 +--------------------------------------------------+
                 |     NeuroDiff Control Plane (neurodiff/server)   |
                 |  • 5-Curve Probes (CKA, LLC, SAE, GradCos, CF)   |
                 |  • Prescriptive Best-Change Advisor              |
                 |  • Bi-Directional Command Queue & Snapshots      |
                 |  • Stdio MCP Server (neurodiff/mcp_server.py)    |
                 +--------------------------------------------------+
                   /                      |                       \
                  v                       v                        v
     Modern Web Observatory     Chrome MV3 Side Panel      AI-Agent Release Plugins
       (web/ · port 8765)        (chrome-extension/)       • DeepSeek-Harness (dsh)
     5-Ch Oscilloscope + ⚡     Live steering beside       • OpenAI Codex (CLI/App)
     Intervention Pins          W&B / Colab / TB / HUB
```

---

## The 5 Internal Sensitivity & Causal Curves

| # | Curve | What It Measures | What It Catches Early |
| :-: | :--- | :--- | :--- |
| **1** | **Surface `mAP@50` & `val_loss`** | Standard validation performance | Baseline reference to contrast against internal health |
| **2** | **Counterfactual Faithfulness ($S_{\text{faithful}}$)** | Confidence drop when masking foreground vs. invariance when swapping background on a fixed Canary Probe Set | **Clever-Hans Shortcut Traps** (high `mAP` driven by background correlation) |
| **3** | **Local Learning Coefficient ($\hat{\lambda}$ / LLC)** | Localized loss-elevation basin complexity (Singular Learning Theory proxy) | Sharp memorization basins vs. flat, compressed generalization basins |
| **4** | **Multi-Task Gradient Conflict ($\cos(\nabla L_{\text{box}}, \nabla L_{\text{cls}})$)** | Cosine similarity between box and class gradients in shared Neck weights | Localization vs. classification tug-of-war ($\cos < 0$) |
| **5** | **Layer-by-Layer Drift ($\Delta\text{CKA}$) + Online SAE** | $1 - \text{CKA}(\text{Run A}, \text{Run B})$ across `Stem / C2f / Neck / Head` + sparse channel crystallization & dead ratio | Exact epoch & layer where a small setting tweak triggers divergence or feature collapse |

---

## Live Mid-Training Steering & Safety Rollback

During an active training run (built-in live session or external YOLO/PyTorch callback), you—or an AI agent—can steer training **without restarting from Epoch 0**:

- **Hot-Patch Hyperparameters:** Update `mosaic`, `lr0`, `weight_decay`, `cls_gain`, and `box_gain` cleanly at the next epoch boundary (`optimizer.param_groups`, loss gains, and augmentation settings).
- **1-Click Best-Change Prescriptions:** The **Advisor** ranks actionable fixes (`SHORTCUT_TRAP`, `GRADIENT_CONFLICT`, `SHARP_BASIN_OR_COLLAPSE`, `UNDERFITTING_STAGNATION`) with confidence scores and executable JSON patches.
- **Automatic Pre-Intervention Snapshots & Rollback:** Every live tweak snapshots model weights + optimizer moments first. If metrics regress, roll back cleanly in one click.
- **Advisor vs. StageGate Auto-Pilot:** Run human-in-the-loop (`advisor`) or enable `autopilot`, which applies high-priority prescriptions and automatically rolls back if combined Faithfulness + mAP does not hold after 3 epochs.
- **`⚡` Intervention Pins:** Every mid-training patch and rollback is plotted directly on all 5 oscilloscope curves.

---

## Repository Layout (`main` vs. Releases)

The **`main` branch** intentionally stays focused on the original core NeuroDiff codebase:

```text
NeuroDiff/
├── neurodiff/
│   ├── core/
│   │   ├── probes.py              # CKA, LLC, Online SAE, Gradient Cosine, Counterfactual Faithfulness
│   │   ├── advisor.py             # Prescriptive Best-Change Recommender
│   │   ├── controller.py          # Bi-directional live control plane & intervention log
│   │   ├── telemetry.py           # Atomic RunStore & automated causal diagnosis
│   │   └── rng.py                 # Coupled-Seed deterministic RNG locker
│   ├── engine/
│   │   ├── synthetic_yolo_data.py # Controllable Clever-Hans detection dataset & PNG Canary renderer
│   │   ├── mini_yolo_trainer.py   # Zero-extra-dependency NumPy multi-layer detector trainer
│   │   └── live_session.py        # Background steerable live trainer with snapshot rollback
│   ├── integrations/
│   │   ├── ultralytics_callback.py # Drop-in Ultralytics YOLO (v8/v11/YOLO26) callback + hot-steering
│   │   └── pytorch_hook.py        # Generic PyTorch forward-hook probe + live optimizer hot-patching
│   ├── server.py                  # Zero-dependency HTTP + SSE observatory & control-plane server
│   └── mcp_server.py              # Zero-dependency stdio MCP (JSON-RPC 2.0) server for AI agents
├── web/                           # Modern Web 5-channel oscilloscope, Canary visual lab & steering UI
├── chrome-extension/              # Chrome Manifest V3 Live Steering Side Panel companion (v1.1.0)
├── scripts/
│   ├── run_demo_twins.py          # Generates 3 coupled-seed twin-run benchmarks in ~3.5s
│   ├── generate_icons.py          # Generates exact 16/48/128 PNG icons for the extension
│   └── build_release_assets.py    # Packages Release zips + SHA256SUMS.txt into dist/releases/
├── tests/
│   └── test_neurodiff_core.py     # 10 unit & end-to-end integration tests (probes, live steer, MCP)
└── requirements.txt               # Core: numpy, Pillow (optional: torch, ultralytics)
```

Prebuilt ecosystem plugin bundles are distributed via **GitHub Releases** (and excluded from `main` via `.gitignore`):
- `neurodiff-dsh-plugin-v1.1.0.zip` — **DeepSeek-Harness (`dsh`)** Cordis plugin
- `neurodiff-codex-plugin-v1.1.0.zip` — **OpenAI Codex** portable plugin (CLI / IDE / Desktop)
- `neurodiff-chrome-extension-v1.1.0.zip` — **Chrome Manifest V3** Side Panel extension
- `SHA256SUMS.txt` — Release archive checksums

---

## Quick Start

### 1. Run the Local Observatory & Live Demo
Requires Python 3.10+ with `numpy` and `Pillow` (`pip install -r requirements.txt`).

```bash
python scripts/run_demo_twins.py
python -m neurodiff.server --port 8765
```

Open **`http://127.0.0.1:8765`**:
- Inspect the 3 pre-generated coupled-seed twin runs (`mosaic` shortcut trap, `cls_gain` gradient conflict, `weight_decay` basin shift).
- Click **Start Live Steerable Run** in the left bench to watch curves stream epoch-by-epoch, pause, click **Hot-Apply Best Change** or tweak sliders mid-training, and watch `⚡` intervention pins bend the curves live.

### 2. Attach to Real Ultralytics YOLO Training (3 Lines)
With `neurodiff.server` running locally and `ultralytics` / `torch` installed in your training environment:

```python
from ultralytics import YOLO
from neurodiff.integrations import attach_neurodiff_to_yolo

model = YOLO("yolo11n.pt")
attach_neurodiff_to_yolo(
    model,
    twin_id="yolo_mosaic_live",
    role="perturbed",
    server_url="http://127.0.0.1:8765",
    enable_live_steering=True,
)
model.train(data="coco128.yaml", epochs=50, seed=2026, mosaic=0.4)
```

### 3. Attach to Any PyTorch Training Loop
```python
from neurodiff.integrations import NeuroDiffPyTorchProbe

probe = NeuroDiffPyTorchProbe(
    model,
    layer_names=["layer2", "layer3", "layer4", "head"],
    run_id="vit_live_steering",
    server_url="http://127.0.0.1:8765",
)

for epoch in range(1, 51):
    # ... train_one_epoch(model, optimizer, hyperparams) ...
    acts = probe.capture_canary_activations(canary_images)
    ctrl = probe.log_epoch(
        epoch,
        {"map50": val_metric, "val_loss": val_loss},
        canary_acts=acts,
        optimizer=optimizer,
        hyperparams=hyperparams,
    )
    if ctrl["should_stop"]:
        break
```

### 4. Load the Chrome MV3 Side Panel Companion
1. Open `chrome://extensions/` and enable **Developer mode**.
2. Click **Load unpacked** and select the `chrome-extension/` directory (or unzip `neurodiff-chrome-extension-v1.1.0.zip` from Releases).
3. Click the NeuroDiff toolbar icon next to TensorBoard, Weights & Biases, Ultralytics HUB, Colab, or Kaggle to monitor live runs, scan page hyperparameters, and steer training in-flight.

### 5. Install the DeepSeek-Harness (`dsh`) & OpenAI Codex Plugins (from Releases)
- **DeepSeek-Harness (`dsh`)**: Download & unzip `neurodiff-dsh-plugin-v1.1.0.zip`, then run:
  ```bash
  dsh plugin add ./dsh-plugin-neurodiff
  ```
- **OpenAI Codex (CLI / Desktop)**: Download & unzip `neurodiff-codex-plugin-v1.1.0.zip`, then run:
  - Windows PowerShell:
    ```powershell
    powershell -ExecutionPolicy Bypass -File .\codex-plugin-neurodiff\install.ps1 -NeuroDiffRepo "<path-to-NeuroDiff>"
    ```
  - macOS / Linux:
    ```bash
    bash ./codex-plugin-neurodiff/install.sh "<path-to-NeuroDiff>"
    ```

---

## Control Plane API & MCP Tools

### HTTP / SSE Endpoints (`http://127.0.0.1:8765`)
- `GET  /api/health` — Observatory health & active live sessions
- `GET  /api/presets` — Curated hyperparameter trap presets
- `GET  /api/runs` / `GET /api/runs/<id>` — List or fetch full twin-run telemetry + Canary gallery + diagnosis
- `POST /api/run-twin` — Run a synchronous coupled-seed Twin-Run comparison
- `POST /api/live/start` & `GET /api/live/status` — Launch or query live steerable sessions
- `GET  /api/recommendations/<id>` — Fetch ranked best-change prescriptions
- `GET  /api/control/<id>` & `POST /api/control/<id>` — Poll or enqueue `patch_hyperparams`, `apply_recommendation`, `pause`, `resume`, `stop`, `rollback`, `set_mode`
- `POST /api/ingest` — Ingest live epoch telemetry from external YOLO/PyTorch hooks and return pending steering commands
- `GET  /api/events` — Server-Sent Events stream (`live_epoch`, `live_intervention`, `ingest_update`, `run_complete`)

### Built-in MCP Server (`python -m neurodiff.mcp_server`)
Exposes 6 tools over stdio JSON-RPC 2.0:
`neurodiff_health`, `neurodiff_get_training_report`, `neurodiff_recommend_best_change`, `neurodiff_steer_training`, `neurodiff_start_live_session`, `neurodiff_get_integration_snippet`.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

Verifies all 5 mathematical probes, coupled-seed zero-drift invariants, mosaic shortcut detection, prescriptive advisor accuracy, live mid-training hot-patching & snapshot creation, external YOLO ingest command dispatch, Chrome icon dimensions, and MCP JSON-RPC tool calls.
