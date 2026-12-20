"""Evaluation metrics, hypothesis-testing thresholds, bootstrap CIs, and McNemar's test.

All statistical and ranking metrics are hand-written in NumPy / Python math with no
sklearn.metrics or scipy.stats dependencies.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Callable

import numpy as np

METRICS_COLUMNS = [
    "model",
    "test_set",
    "n_samples",
    "roc_auc",
    "auc_ci_low",
    "auc_ci_high",
    "ap",
    "acc_05",
    "acc_05_ci_low",
    "acc_05_ci_high",
    "tuned_threshold",
    "acc_tuned",
    "precision_tuned",
    "recall_tuned",
    "f1_tuned",
    "fpr5_threshold",
    "tpr_at_fpr5",
    "actual_fpr",
    "tn",
    "fp",
    "fn",
    "tp",
]


def confusion_counts_manual(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Compute binary confusion matrix counts (tn, fp, fn, tp).

    Formula:
        TN = sum((y == 0) & (y_hat == 0)), FP = sum((y == 0) & (y_hat == 1)),
        FN = sum((y == 1) & (y_hat == 0)), TP = sum((y == 1) & (y_hat == 1)).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    return tn, fp, fn, tp


def accuracy_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute binary classification accuracy.

    Formula:
        Acc = (TP + TN) / N
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.size == 0:
        return 0.0
    return float(np.mean(yt == yp))


def precision_recall_f1_manual(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Compute binary (precision, recall, f1) with zero-division returning 0.0.

    Formula:
        P = TP / (TP + FP),   R = TP / (TP + FN),   F1 = 2 * P * R / (P + R)
    """
    _, fp, fn, tp = confusion_counts_manual(y_true, y_pred)
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


def _binary_clf_curve_manual(
    y_true: np.ndarray, y_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (fps, tps, thresholds) sorted descending by score with tie grouping."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    desc_idx = np.argsort(ys, kind="mergesort")[::-1]
    ys_sorted = ys[desc_idx]
    yt_sorted = yt[desc_idx]

    distinct_idx = np.flatnonzero(np.diff(ys_sorted))
    threshold_idxs = np.r_[distinct_idx, yt_sorted.size - 1]
    tps = np.cumsum(yt_sorted, dtype=np.float64)[threshold_idxs]
    fps = (1.0 + threshold_idxs.astype(np.float64)) - tps
    thresholds = ys_sorted[threshold_idxs]
    return fps, tps, thresholds


def roc_curve_manual(
    y_true: np.ndarray,
    y_score: np.ndarray,
    drop_intermediate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve (fpr, tpr, thresholds) by descending score sort with tie handling.

    Formula:
        For each distinct threshold tau:
            TPR(tau) = TP(score >= tau) / P,   FPR(tau) = FP(score >= tau) / N
        All samples sharing identical scores are accumulated before emitting a point.
    """
    fps, tps, thresholds = _binary_clf_curve_manual(y_true, y_score)
    if drop_intermediate and fps.size > 2:
        optimal_idxs = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        fps = fps[optimal_idxs]
        tps = tps[optimal_idxs]
        thresholds = thresholds[optimal_idxs]

    if fps.size == 0 or fps[0] != 0.0 or tps[0] != 0.0:
        fps = np.r_[0.0, fps]
        tps = np.r_[0.0, tps]
        thresholds = np.r_[np.inf, thresholds]

    if fps[-1] <= 0.0 or tps[-1] <= 0.0:
        raise ValueError("ROC curve requires both positive and negative samples in y_true.")
    fpr = fps / fps[-1]
    tpr = tps / tps[-1]
    return fpr, tpr, thresholds


def roc_auc_score_manual(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC via the Mann-Whitney / Wilcoxon rank-sum formula with average tie ranks.

    Formula:
        Sort scores ascending; assign 1-based average ranks r_i across tied scores.
        n1 = sum(y_i == 1),  n0 = sum(y_i == 0),  R1 = sum_{y_i == 1} r_i
        AUC = (R1 - n1 * (n1 + 1) / 2) / (n1 * n0)
    """
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC is undefined when only one class is present in y_true.")

    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]

    edges = np.flatnonzero(np.r_[True, ys_s[1:] != ys_s[:-1], True])
    counts = np.diff(edges)
    avg_ranks = 0.5 * (edges[:-1].astype(np.float64) + 1.0 + edges[1:].astype(np.float64))
    ranks = np.repeat(avg_ranks, counts)

    rank_sum_pos = float(np.sum(ranks[yt_s == 1]))
    auc = (rank_sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(auc)


def average_precision_score_manual(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute step-wise Average Precision from sorted precision-recall points.

    Formula:
        AP = sum_k (R_k - R_{k-1}) * P_k
    where R_k = TP_k / P and P_k = TP_k / (TP_k + FP_k) at distinct thresholds.
    """
    fps, tps, _ = _binary_clf_curve_manual(y_true, y_score)
    n_pos = float(tps[-1]) if tps.size > 0 else 0.0
    if n_pos <= 0.0:
        return 0.0

    precision = tps / np.maximum(tps + fps, 1.0)
    recall = np.r_[0.0, tps / n_pos]
    return float(np.sum(np.diff(recall) * precision))


def find_val_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fpr_target: float = 0.05,
) -> tuple[float, float]:
    """Select validation thresholds: (best_f1_threshold, fpr_target_threshold).

    Hypothesis-testing view (Probability & Statistics-4):
        H0: image is real (label=0).
        Threshold tau controls Type I error alpha = P(reject H0 | H0 true) = FPR <= fpr_target.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    # 1. Best F1 threshold over candidate quantiles
    candidates = np.unique(np.quantile(y_prob, np.linspace(0.02, 0.98, 97)))
    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        preds = (y_prob >= thr).astype(np.int64)
        _, _, f1 = precision_recall_f1_manual(y_true, preds)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_thr = float(thr)

    # 2. Threshold achieving FPR <= fpr_target on negative (H0) validation samples
    neg_scores = y_prob[y_true == 0]
    if len(neg_scores) == 0:
        fpr_thr = 0.5
    else:
        # Strict quantile so P(score >= thr | H0) <= fpr_target
        from spai_mini.decisions import strict_cutoff
        fpr_thr = strict_cutoff(neg_scores, fpr_target)

    return best_thr, fpr_thr


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tuned_threshold: float | None = None,
    fpr5_threshold: float | None = None,
) -> dict[str, float | int]:
    """Compute ROC-AUC, AP, Acc@0.5, val-thresholded metrics, TPR@FPR<=5%, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if tuned_threshold is None or fpr5_threshold is None:
        val_best, val_fpr5 = find_val_thresholds(y_true, y_prob, fpr_target=0.05)
        if tuned_threshold is None:
            tuned_threshold = val_best
        if fpr5_threshold is None:
            fpr5_threshold = val_fpr5

    auc = roc_auc_score_manual(y_true, y_prob)
    ap = average_precision_score_manual(y_true, y_prob)

    pred_05 = (y_prob >= 0.5).astype(np.int64)
    acc_05 = accuracy_score_manual(y_true, pred_05)

    pred_tuned = (y_prob >= tuned_threshold).astype(np.int64)
    acc_tuned = accuracy_score_manual(y_true, pred_tuned)
    prec, rec, f1 = precision_recall_f1_manual(y_true, pred_tuned)
    tn, fp, fn, tp = confusion_counts_manual(y_true, pred_tuned)

    # Hypothesis-test operating point (alpha <= 5% from validation threshold)
    pred_fpr5 = (y_prob >= fpr5_threshold).astype(np.int64)
    tn_f, fp_f, fn_f, tp_f = confusion_counts_manual(y_true, pred_fpr5)
    tpr_at_fpr5 = float(tp_f / max(1, tp_f + fn_f))
    actual_fpr = float(fp_f / max(1, fp_f + tn_f))

    return {
        "n_samples": int(len(y_true)),
        "roc_auc": auc,
        "ap": ap,
        "acc_05": acc_05,
        "tuned_threshold": float(tuned_threshold),
        "acc_tuned": acc_tuned,
        "precision_tuned": float(prec),
        "recall_tuned": float(rec),
        "f1_tuned": float(f1),
        "fpr5_threshold": float(fpr5_threshold),
        "tpr_at_fpr5": tpr_at_fpr5,
        "actual_fpr": actual_fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Nonparametric percentile bootstrap (1 - alpha) confidence interval for a scalar metric.

    Formula:
        Resample (y_true, y_prob) with replacement n_boot times -> replicates theta*_b.
        CI = [quantile(theta*, alpha / 2), quantile(theta*, 1 - alpha / 2)].
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        stats.append(float(metric_fn(yt, y_prob[idx])))

    if not stats:
        raise ValueError("No valid bootstrap samples. Check class counts and n_boot.")
    arr = np.asarray(stats, dtype=np.float64)
    low = float(np.quantile(arr, alpha / 2.0))
    high = float(np.quantile(arr, 1.0 - alpha / 2.0))
    return float(arr.mean()), low, high


def mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, float]:
    """Paired McNemar's test comparing binary predictions of model A and model B.

    Counts discordant pairs:
        b = A correct & B wrong
        c = A wrong   & B correct
    Exact binomial test for n = b + c < 25:
        p = min(1, 2 * sum_{i=0}^{min(b, c)} C(n, i) * 0.5^n)
    Else continuity-corrected chi-squared (df=1):
        chi2 = (|b - c| - 1)^2 / (b + c),   p = erfc(sqrt(chi2 / 2))
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    correct_a = np.asarray(pred_a, dtype=np.int64) == y_true
    correct_b = np.asarray(pred_b, dtype=np.int64) == y_true

    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n_disc = b + c
    if n_disc == 0:
        return {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0}
    if n_disc < 25:
        k = min(b, c)
        tail_sum = sum(math.comb(n_disc, i) for i in range(k + 1))
        pval = min(1.0, math.ldexp(float(tail_sum), 1 - n_disc))
        return {"b": b, "c": c, "statistic": float(abs(b - c)), "p_value": float(pval)}

    stat = float((abs(b - c) - 1.0) ** 2 / n_disc)
    pval = float(math.erfc(math.sqrt(stat / 2.0)))
    return {"b": b, "c": c, "statistic": stat, "p_value": pval}


def upsert_metrics_row(csv_path: str | Path, row: dict[str, object]) -> None:
    """Insert or update a (model, test_set) row in results/metrics.csv."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, object]] = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))

    key = (str(row["model"]), str(row["test_set"]))
    updated = False
    for idx, r in enumerate(existing):
        if (str(r.get("model")), str(r.get("test_set"))) == key:
            existing[idx] = {col: row.get(col, "") for col in METRICS_COLUMNS}
            updated = True
            break
    if not updated:
        existing.append({col: row.get(col, "") for col in METRICS_COLUMNS})

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_COLUMNS)
        writer.writeheader()
        writer.writerows(existing)
