"""Stage 7 unit tests for eval.py McNemar, ROC hypothesis-test plots, and summary output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eval import plot_corruption_bars, plot_roc_hypothesis_test, run_mcnemar_comparisons, write_markdown_summary
from spai_mini.metrics import METRICS_COLUMNS, compute_binary_metrics, upsert_metrics_row


def test_mcnemar_and_plots_smoke(tmp_path: Path) -> None:
    """Verify McNemar CSV, ROC plots, corruption bar charts, and Markdown summary generation."""
    pred_dir = tmp_path / "predictions"
    results_dir = tmp_path / "results"
    fig_dir = results_dir / "figures"
    pred_dir.mkdir(parents=True)
    fig_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    y_true = np.array([0] * 100 + [1] * 100)
    p_clean = np.concatenate([rng.uniform(0.0, 0.3, 100), rng.uniform(0.7, 1.0, 100)])
    p_other = np.concatenate([rng.uniform(0.2, 0.6, 100), rng.uniform(0.4, 0.8, 100)])

    np.savez(pred_dir / "detector_clean_clean.npz", y_true=y_true, y_prob=p_clean)
    np.savez(pred_dir / "baseline_vit_sup_clean.npz", y_true=y_true, y_prob=p_other)

    mc_df = run_mcnemar_comparisons(pred_dir, results_dir, ref_model="detector_clean")
    assert len(mc_df) == 1
    assert (results_dir / "mcnemar_clean.csv").exists()
    assert float(mc_df.iloc[0]["p_value"]) < 0.01

    metrics_csv = results_dir / "metrics.csv"
    for name, probs in [("detector_clean", p_clean), ("baseline_vit_sup", p_other)]:
        m = compute_binary_metrics(y_true, probs)
        row = {col: 0.0 for col in METRICS_COLUMNS}
        row.update({"model": name, "test_set": "clean", **m})
        upsert_metrics_row(metrics_csv, row)

    df = pd.read_csv(metrics_csv)
    plot_roc_hypothesis_test(pred_dir, "clean", ["detector_clean", "baseline_vit_sup"], fig_dir / "roc.png", "Test ROC")
    plot_corruption_bars(df, fig_dir)
    write_markdown_summary(df, mc_df, results_dir / "results_summary.md")

    assert (fig_dir / "roc.png").exists()
    assert (fig_dir / "corruption_robustness_auc.png").exists()
    assert (results_dir / "results_summary.md").exists()
