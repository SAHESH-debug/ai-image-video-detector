"""Export a clean, code-only folder and zip bundle (excluding data/, weights/, runs/, .venv/).

Usage:
    python scripts/export_code_bundle.py
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


ROOT_FILES = ["VERIFIED.md", "app.py", "README.md", "requirements.txt", "pytest.ini", ".gitignore"]
CODE_DIRS = [
    ("spai_mini", ("*.py",)),
    ("scripts", ("*.py",)),
    ("tests", ("*.py",)),
    ("configs", ("*.yaml", "*.yml")),
    ("notebooks", ("*.ipynb",)),
]
SMALL_RESULT_FILES = [
    "verified/v2/metrics.csv",
    "verified/v2/breakdown.csv",
    "verified/v2/strict_shortcuts.md",
    "results/metrics.csv",
    "results/mcnemar_clean.csv",
    "results/ablation_table.md",
    "results/diagnose_frequency.md",
    "results/results_summary.md",
    "results/shortcut_report.md",
]


def _gather_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for rel in ROOT_FILES:
        p = root / rel
        if p.is_file():
            files.append(p)
    for dname, patterns in CODE_DIRS:
        base = root / dname
        if not base.exists():
            continue
        for pat in patterns:
            for p in sorted(base.rglob(pat)):
                if "__pycache__" in p.parts:
                    continue
                if p.is_file():
                    files.append(p)
    for rel in SMALL_RESULT_FILES:
        p = root / rel
        if p.is_file():
            files.append(p)
    # Deduplicate preserving deterministic order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in sorted(files, key=lambda x: x.relative_to(root).as_posix()):
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _build_map_doc(root: Path, exported: list[Path]) -> str:
    lines = [
        "# Mini-SPAI Project Structure (Code vs. Datasets)\n",
        "This bundle contains **only source code, configs, tests, notebooks, and text result tables**.",
        "Large binary datasets, pretrained checkpoints, and virtual environments remain in the main workspace:\n",
        "## Workspace Separation",
        "- The export contains source files and a combined Markdown copy. Use the separate model archive for inference.",
        "- **Datasets folder (excluded from this bundle)**: `data/`",
        "  - `data/raw/cifake/` — original 32x32 CIFAKE images",
        "  - `data/csv/` — v1 CIFAKE train/val/test/corruption split CSVs",
        "  - `data/processed/` — cached 32x32 feature/spectrum caches",
        "  - `data/realworld/` — user-uploaded YouTube reference frames (`youtube_01.jpg`, `youtube_02.jpg`)",
        "  - `data/raw_v2/` — multi-source pool of original images and associated manifests",
        "- **Checkpoints / Logs / Envs (excluded)**: `weights/`, `runs/`, `.venv/`, `.venv_spai/`, `official_spai_repo/`\n",
        f"## Included Files ({len(exported)} total)",
    ]
    for p in exported:
        rel = p.relative_to(root).as_posix()
        lines.append(f"- `{rel}` ({p.stat().st_size:,} bytes)")
    lines.append("")
    return "\n".join(lines)


def _write_single_text_bundle(root: Path, exported: list[Path], out_path: Path) -> None:
    ext_to_lang = {
        ".py": "python",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".md": "markdown",
        ".csv": "csv",
        ".txt": "text",
        ".ini": "ini",
        ".ipynb": "json",
    }
    chunks = [
        "# Mini-SPAI Complete Code Bundle (for debugging)\n",
        "> Excludes `data/`, `weights/`, `runs/`, `.venv/`, `.png`/`.jpg`/`.npz`/`.pt`.\n",
    ]
    for p in exported:
        rel = p.relative_to(root).as_posix()
        lang = ext_to_lang.get(p.suffix.lower(), "text")
        content = p.read_text(encoding="utf-8", errors="replace")
        chunks.append(f"\n---\n## File: `{rel}`\n\n````{lang}\n{content.rstrip()}\n````\n")
    out_path.write_text("\n".join(chunks), encoding="utf-8")


def export_bundle(
    root: Path,
    export_dir: Path,
    zip_path: Path,
) -> tuple[int, int, int]:
    files = _gather_files(root)
    root = root.resolve()
    export_dir = export_dir.resolve()
    if export_dir == root or export_dir in root.parents or export_dir.is_symlink():
        raise ValueError("Export requires a separate empty folder")
    if export_dir.exists() and any(export_dir.iterdir()):
        raise FileExistsError("Choose a fresh output folder to protect existing files")
    if zip_path.exists():
        raise FileExistsError("Choose a new archive name")
    export_dir.mkdir(parents=True, exist_ok=True)

    total_raw_bytes = 0
    for src in files:
        rel = src.relative_to(root)
        dst = export_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        total_raw_bytes += src.stat().st_size

    map_path = export_dir / "PROJECT_AND_DATA_MAP.md"
    map_path.write_text(_build_map_doc(root, files), encoding="utf-8")

    bundle_path = export_dir / "ALL_CODE_BUNDLE.md"
    _write_single_text_bundle(root, files, bundle_path)

    zip_tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(zip_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src in files:
            zf.write(src, arcname=src.relative_to(root).as_posix())
        zf.write(map_path, arcname="PROJECT_AND_DATA_MAP.md")
    zip_tmp.replace(zip_path)

    return len(files), total_raw_bytes, zip_path.stat().st_size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create code-only folder and zip bundle for uploading.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("code_for_claude"))
    parser.add_argument("--zip", type=Path, default=Path("spai_mini_code_for_claude.zip"))
    args = parser.parse_args(argv)

    root = args.root.resolve()
    out_dir = (root / args.out_dir) if not args.out_dir.is_absolute() else args.out_dir
    zip_path = (root / args.zip) if not args.zip.is_absolute() else args.zip

    n_files, raw_bytes, zip_bytes = export_bundle(root, out_dir, zip_path)
    print(f"Exported {n_files} files ({raw_bytes / 1024:.1f} KB) to {out_dir}")
    print(f"Single-file markdown bundle: {out_dir / 'ALL_CODE_BUNDLE.md'} ({(out_dir / 'ALL_CODE_BUNDLE.md').stat().st_size / 1024:.1f} KB)")
    print(f"Zip archive: {zip_path} ({zip_bytes / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
