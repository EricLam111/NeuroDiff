# Chrome Web Store Listing — NeuroDiff Companion

**Last Updated:** 2026-12-06
**Version:** 1.1.0

## Store Metadata
- **Name:** NeuroDiff — AI & YOLO Training Companion
- **Short Description:** Monitor live AI training, get best hyperparameter recommendations, and adjust settings mid-training right beside your ML dashboards.
- **Category:** Developer Tools

## Detailed Description
NeuroDiff Companion opens a side-by-side training diagnostics and live steering panel next to your machine learning dashboards so you can see why settings change model behavior and adjust training while it runs.

Key benefits:
- **Live training reports and recommendations:** Track accuracy, generalization health, and shortcut risks as each epoch completes, with ranked recommendations for the next best setting change.
- **Adjust settings without restarting:** Pause training, apply recommended hyperparameter tweaks in one click, or roll back to the previous checkpoint snapshot if a change does not help.
- **Spot shortcut learning early:** See whether an accuracy bump comes from true object understanding or background context shortcuts.
- **Scan visible training settings:** Automatically highlight and extract key settings such as learning rate, weight decay, and mosaic augmentation on supported experiment pages.

## Permissions Justification
| Permission / Host | Plain-English Justification |
| :--- | :--- |
| `sidePanel` | Displays the NeuroDiff diagnostic workspace alongside the user's open ML dashboard tab. |
| `tabs` | Reads the active tab ID and URL when the user clicks "Scan Current Page" so the extension only inspects supported ML dashboards. |
| `scripting` | Injects the on-demand page scanner script when the user clicks "Scan Current Page" to extract visible training hyperparameters and apply subtle highlights. |
| `storage` | Saves the user's preferred local NeuroDiff server URL and display language across browser sessions. |
| `http://127.0.0.1/*`, `http://localhost/*` | Connects to the user's locally running NeuroDiff training observatory and local TensorBoard/Jupyter tabs. |
| `https://wandb.ai/*`, `https://hub.ultralytics.com/*`, `https://colab.research.google.com/*`, `https://www.kaggle.com/*`, `https://huggingface.co/*` | Enables on-demand hyperparameter extraction and diagnostic overlays strictly on supported ML experiment platforms. |

## Privacy & Data Use
- **No external telemetry or analytics:** All scanned page text stays strictly inside the user's local browser session and communicates only with the user's own locally configured NeuroDiff server (`127.0.0.1` by default).
- **No user data sold or shared with third parties.**

## Version History
- **1.1.0 (2026-12-06):** Added live training steering controls (pause/resume, mid-training hyperparameter hot-patching, checkpoint rollback, Advisor/Auto-Pilot mode switch) and one-click adoption of ranked best-change recommendations.
- **1.0.0 (2026-12-06):** Initial Manifest V3 Side Panel release with local NeuroDiff server sync, quick twin-run presets, and on-demand ML dashboard hyperparameter scanner.
