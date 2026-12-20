"""AST scanner verifying that no forbidden built-in math/layer/metric/optim calls remain.

Scans `spai_mini/` (excluding `baselines.py`), `scripts/` (excluding this checker),
and `app.py` (excluding `tests/` and `official_spai_repo/`). Exits non-zero if any
forbidden built-in import, attribute, or call is found.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_IMPORT_PREFIXES = (
    "torch.fft",
    "numpy.fft",
    "scipy.fft",
    "scipy.stats",
    "sklearn.metrics",
    "sklearn.model_selection",
    "torch.optim",
)

FORBIDDEN_FROM_MODULES_NAMES: dict[str, set[str]] = {
    "torch": {"optim"},
    "torch.fft": {"*"},
    "numpy.fft": {"*"},
    "scipy.fft": {"*"},
    "scipy.stats": {"*"},
    "sklearn.metrics": {"*"},
    "sklearn.model_selection": {"*"},
    "torch.optim": {"*"},
    "torch.optim.lr_scheduler": {"*"},
    "torch.nn": {
        "TransformerEncoder",
        "MultiheadAttention",
        "LayerNorm",
        "GELU",
        "Softmax",
        "Linear",
        "Conv2d",
        "Dropout",
        "BCEWithLogitsLoss",
    },
    "torch.nn.functional": {
        "scaled_dot_product_attention",
        "gelu",
        "softmax",
        "dropout",
        "cosine_similarity",
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
    },
    "PIL.ImageFilter": {"GaussianBlur"},
    "torchvision.transforms": {"GaussianBlur"},
    "torchvision.transforms.v2": {"GaussianBlur"},
    "torchvision.transforms.functional": {"gaussian_blur"},
    "scipy.ndimage": {"gaussian_filter", "gaussian_filter1d"},
}

FORBIDDEN_ATTR_CHAINS = {
    "torch.fft",
    "np.fft",
    "numpy.fft",
    "scipy.fft",
    "torch.optim",
    "optim.lr_scheduler",
    "sklearn.metrics",
    "sklearn.model_selection",
    "scipy.stats",
}

FORBIDDEN_ATTR_LEAVES = {
    "fftshift",
    "ifftshift",
    "TransformerEncoder",
    "MultiheadAttention",
    "scaled_dot_product_attention",
    "LayerNorm",
    "GELU",
    "gelu",
    "Softmax",
    "softmax",
    "Linear",
    "Conv2d",
    "Dropout",
    "cosine_similarity",
    "BCEWithLogitsLoss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "lr_scheduler",
    "GaussianBlur",
    "gaussian_blur",
    "gaussian_filter",
}

FORBIDDEN_CALL_NAMES = {
    "TransformerEncoder",
    "MultiheadAttention",
    "scaled_dot_product_attention",
    "LayerNorm",
    "GELU",
    "gelu",
    "Softmax",
    "softmax",
    "Linear",
    "Conv2d",
    "Dropout",
    "dropout",
    "cosine_similarity",
    "BCEWithLogitsLoss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "GaussianBlur",
    "gaussian_blur",
    "gaussian_filter",
    "train_test_split",
    "fftshift",
    "ifftshift",
}


def _attr_chain(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def scan_source(source: str, filename: str = "<string>") -> list[tuple[int, str, str]]:
    """Return list of (line_no, category, detail) for any forbidden built-in found in AST."""
    tree = ast.parse(source, filename=filename)
    findings: list[tuple[int, str, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == p or name.startswith(p + ".") for p in FORBIDDEN_IMPORT_PREFIXES):
                    findings.append((node.lineno, "import", name))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_IMPORT_PREFIXES):
                findings.append((node.lineno, "from-import", mod))
            elif mod in FORBIDDEN_FROM_MODULES_NAMES:
                bad = FORBIDDEN_FROM_MODULES_NAMES[mod]
                for alias in node.names:
                    if "*" in bad or alias.name in bad:
                        findings.append((node.lineno, "from-import", f"{mod}.{alias.name}"))
            elif mod == "PIL":
                # Catch `from PIL import ImageFilter` only if ImageFilter.GaussianBlur appears below;
                # attr check handles exact ImageFilter.GaussianBlur.
                pass
        elif isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if chain:
                if any(chain == p or chain.startswith(p + ".") for p in FORBIDDEN_ATTR_CHAINS):
                    findings.append((node.lineno, "attribute", chain))
                    continue
            if node.attr in FORBIDDEN_ATTR_LEAVES:
                findings.append((node.lineno, "attribute", chain or f"*.{node.attr}"))
            elif node.attr == "dropout" and chain and chain.endswith(".dropout"):
                findings.append((node.lineno, "attribute", chain))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                findings.append((node.lineno, "call", node.func.id))

    # Deduplicate same-line nested attribute chains (e.g. `torch.fft.fft2` + `torch.fft`)
    seen: set[tuple[int, str]] = set()
    unique: list[tuple[int, str, str]] = []
    for line, cat, detail in sorted(findings):
        key = (line, detail)
        if key not in seen:
            seen.add(key)
            unique.append((line, cat, detail))
    return unique


def iter_target_files(paths: list[Path], root: Path) -> list[Path]:
    """Collect Python files under `paths`, skipping baselines.py, tests/, and this script."""
    self_path = Path(__file__).resolve()
    files: list[Path] = []
    for p in paths:
        full = p if p.is_absolute() else root / p
        if not full.exists():
            continue
        candidates = [full] if full.is_file() else sorted(full.rglob("*.py"))
        for cand in candidates:
            resolved = cand.resolve()
            rel_parts = resolved.relative_to(root.resolve()).parts if root.resolve() in resolved.parents else resolved.parts
            if resolved == self_path:
                continue
            if cand.name == "baselines.py" or "tests" in rel_parts or "official_spai_repo" in rel_parts:
                continue
            files.append(cand)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify no forbidden built-in library calls remain.")
    parser.add_argument(
        "--paths",
        nargs="*",
        type=Path,
        default=[Path("spai_mini"), Path("scripts"), Path("app.py")],
        help="Paths to scan (default: spai_mini scripts app.py).",
    )
    args = parser.parse_args(argv)

    files = iter_target_files(args.paths, ROOT)
    all_hits: list[tuple[Path, int, str, str]] = []
    for fpath in files:
        text = fpath.read_text(encoding="utf-8")
        for lineno, cat, detail in scan_source(text, filename=str(fpath)):
            all_hits.append((fpath, lineno, cat, detail))

    if all_hits:
        print(f"FAILED: found {len(all_hits)} forbidden built-in usage(s):")
        for fpath, lineno, cat, detail in all_hits:
            rel = fpath.relative_to(ROOT) if ROOT in fpath.parents else fpath
            print(f"  {rel}:{lineno} [{cat}] {detail}")
        return 1

    print(f"OK: scanned {len(files)} files (excluding baselines.py and tests/); 0 forbidden built-ins found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
