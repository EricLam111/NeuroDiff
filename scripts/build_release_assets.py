"""Build GitHub Release plugin bundles (DeepSeek-Harness, OpenAI Codex, Chrome MV3) + SHA256SUMS.

Keeps `main` focused strictly on core NeuroDiff source code while packaging
ready-to-upload Release artifacts into `dist/releases/v<version>/`.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent.parent


def _zip_directory(src_dir: Path, out_zip: Path, prefix: str = "", exclude_names: set[str] | None = None) -> None:
    exclude = exclude_names or set()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src_dir.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(src_dir)
            if any(part in exclude for part in rel.parts) or rel.name in exclude:
                continue
            arcname = f"{prefix}/{rel.as_posix()}" if prefix else rel.as_posix()
            zf.write(path, arcname)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Package NeuroDiff Release plugins")
    parser.add_argument("--version", default="1.1.0")
    args = parser.parse_args()
    ver = args.version.lstrip("v")

    out_dir = ROOT / "dist" / "releases" / f"v{ver}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure Codex plugin has the exact 128x128 PNG icon synced from chrome-extension
    codex_icon = ROOT / "release-plugins" / "codex-plugin-neurodiff" / "assets" / "icon.png"
    codex_icon.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "chrome-extension" / "icons" / "icon-128.png", codex_icon)

    dsh_zip = out_dir / f"neurodiff-dsh-plugin-v{ver}.zip"
    codex_zip = out_dir / f"neurodiff-codex-plugin-v{ver}.zip"
    chrome_zip = out_dir / f"neurodiff-chrome-extension-v{ver}.zip"

    common_exclude = {"__pycache__", ".git", "node_modules", ".env", ".DS_Store"}

    _zip_directory(
        ROOT / "release-plugins" / "dsh-plugin-neurodiff",
        dsh_zip,
        prefix="dsh-plugin-neurodiff",
        exclude_names=common_exclude,
    )
    _zip_directory(
        ROOT / "release-plugins" / "codex-plugin-neurodiff",
        codex_zip,
        prefix="codex-plugin-neurodiff",
        exclude_names=common_exclude,
    )
    _zip_directory(
        ROOT / "chrome-extension",
        chrome_zip,
        prefix="",
        exclude_names=common_exclude | {"CHROMEWEBSTORE.md"},
    )

    sums_lines = []
    for artifact in (dsh_zip, codex_zip, chrome_zip):
        digest = _sha256(artifact)
        sums_lines.append(f"{digest}  {artifact.name}")
        print(f"[PACKAGED] {artifact.name} ({artifact.stat().st_size} bytes) sha256={digest[:16]}...")

    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    notes_path = out_dir / "RELEASE_NOTES.md"
    notes_path.write_text(
        f"""# NeuroDiff v{ver} — Live Mid-Training Steering & AI-Agent Plugins

The `main` branch contains the clean core **NeuroDiff** observatory (`neurodiff/`, `web/`, `chrome-extension/`, `tests/`). Ready-to-install ecosystem plugins are attached to this Release:

## Release Assets
- **`neurodiff-dsh-plugin-v{ver}.zip`** — **DeepSeek-Harness (`dsh`)** Cordis plugin (`package.json`, `cordis.patch.yml`, Format-1 `index.json`, bilingual `locale/`, precompiled `lib/index.js`).
  - Install: unzip and run `dsh plugin add ./dsh-plugin-neurodiff`
- **`neurodiff-codex-plugin-v{ver}.zip`** — **OpenAI Codex (CLI / Desktop)** portable plugin (`plugin.json`, `.codex-plugin/plugin.json`, `.mcp.json`, `skills/neurodiff-training-autopilot/SKILL.md`, `.agents/plugins/marketplace.json`, `install.ps1` / `install.sh`).
  - Install (Windows): unzip and run `powershell -ExecutionPolicy Bypass -File .\\codex-plugin-neurodiff\\install.ps1`
- **`neurodiff-chrome-extension-v{ver}.zip`** — **Chrome Manifest V3** Live Steering Side Panel companion (`v{ver}`).
- **`SHA256SUMS.txt`** — SHA-256 verification checksums for all release archives.

## Highlights
- 5-curve causal diagnostics (`mAP@50`, Counterfactual Faithfulness `S_faithful`, Local Learning Coefficient `LLC`, Box-vs-Cls Gradient Conflict, Layer `ΔCKA`) + Online SAE crystallization.
- Prescriptive Best-Change Advisor & Live Mid-Training Steering (`patch_hyperparams`, `apply_recommendation`, `pause/resume`, `rollback` snapshots, `Advisor` vs `StageGate Auto-Pilot`).
""",
        encoding="utf-8",
    )
    print(f"[OK] Wrote {sums_path} and {notes_path}")


if __name__ == "__main__":
    main()
