"""Verification tests for scripts/check_no_builtins.py."""

from __future__ import annotations

from pathlib import Path

from scripts.check_no_builtins import main as check_main, scan_source


def test_repo_passes_check_no_builtins() -> None:
    """Repository main package, scripts, and app.py must pass with zero forbidden built-ins."""
    exit_code = check_main(["--paths", "spai_mini", "scripts", "app.py"])
    assert exit_code == 0


def test_check_no_builtins_catches_forbidden_calls(tmp_path: Path) -> None:
    """Scanner must catch every category of forbidden built-in and ignore docstrings/comments."""
    clean_code = '''"""Mentions torch.fft.fft2 and nn.Linear in docstring only."""
# nn.LayerNorm in a comment
def foo(dropout: float = 0.3):
    return dropout
'''
    assert scan_source(clean_code) == []

    bad_snippets = [
        "import torch\nx = torch.fft.fft2(y)\n",
        "import numpy as np\nx = np.fft.fftshift(y)\n",
        "from torch import nn\nm = nn.Linear(4, 2)\n",
        "import torch.nn as nn\nm = nn.LayerNorm(4)\n",
        "import torch.nn.functional as F\ny = F.softmax(x, dim=-1)\n",
        "import torch.nn.functional as F\ny = F.cosine_similarity(a, b, dim=-1)\n",
        "import torch.nn as nn\nloss = nn.BCEWithLogitsLoss()\n",
        "import torch\nopt = torch.optim.AdamW([])\n",
        "from sklearn.metrics import roc_auc_score\n",
        "from sklearn.model_selection import train_test_split\n",
        "from scipy.stats import binomtest\n",
        "from PIL import ImageFilter\nim.filter(ImageFilter.GaussianBlur(1.0))\n",
    ]
    for idx, snippet in enumerate(bad_snippets):
        hits = scan_source(snippet, filename=f"bad_{idx}.py")
        assert len(hits) >= 1, f"Failed to flag snippet {idx}: {snippet!r}"

    bad_file = tmp_path / "bad_mod.py"
    bad_file.write_text("import torch\nm = torch.nn.Conv2d(3, 8, 4)\n", encoding="utf-8")
    assert check_main(["--paths", str(bad_file)]) == 1
