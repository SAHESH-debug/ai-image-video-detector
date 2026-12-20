"""Shared decision policy. Scores are model outputs, not calibrated probabilities."""
import numpy as np


def strict_cutoff(negative, target=0.05):
    """Smallest representable cutoff above the first disallowed negative score."""
    a = np.sort(np.asarray(negative, dtype=np.float64))
    if not len(a) or not np.isfinite(a).all() or not 0 <= target < 1:
        raise ValueError("Need finite real scores and 0 <= target < 1")
    return float(np.nextafter(a[-1-int(len(a)*target)], np.inf))


def calibrate(y, scores, fraction=0.10):
    """Maximize balanced accuracy on calibration images, then abstain near the boundary."""
    y = np.asarray(y)
    p = np.asarray(scores, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1 or set(y.tolist()) != {0, 1}:
        raise ValueError("Calibration requires both real and generated images")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1 or not 0 <= fraction < 1:
        raise ValueError("Invalid scores or uncertainty fraction")
    real, fake = np.sort(p[y == 0]), np.sort(p[y == 1])
    distinct = np.unique(p)
    if len(distinct) < 2:
        raise ValueError("No variation in calibration scores")
    mid = (distinct[1:] + distinct[:-1]) / 2
    tnr = np.searchsorted(real, mid) / len(real)
    tpr = 1 - np.searchsorted(fake, mid) / len(fake)
    # Prefer closer class recalls when balanced accuracy is tied.
    k = np.lexsort((abs(tnr-tpr), -np.round(tnr+tpr, 12)))[0]
    threshold = float(mid[k])
    margin = float(np.quantile(abs(p-threshold), fraction))
    return dict(decision_threshold=threshold, uncertainty_margin=margin,
                uncertain_low=max(threshold-margin, 0.), uncertain_high=min(threshold+margin, 1.),
                recommended_fpr5_threshold=strict_cutoff(real), n_real=len(real), n_fake=len(fake),
                calibration_balanced_accuracy=float((tnr[k]+tpr[k])/2))


def outcomes(p, low, high):
    if not 0 <= low <= high <= 1:
        raise ValueError("Invalid uncertainty limits")
    p = np.asarray(p)
    if not np.isfinite(p).all():
        raise ValueError("Non-finite model output")
    return np.where(p < low, "real", np.where(p > high, "fake", "uncertain"))


def report(y, p, meta):
    y, p = np.asarray(y), np.asarray(p)
    calls = outcomes(p, meta["uncertain_low"], meta["uncertain_high"])
    counts = [[int(((y == c) & (calls == tag)).sum()) for tag in ("real","uncertain","fake")] for c in (0,1)]
    a,b = counts
    decided = len(y)-a[1]-b[1]
    result = dict(n=len(y), real_row=a, ai_row=b, uncertain=(a[1]+b[1])/len(y),
                  decided_accuracy=(a[0]+b[2])/decided if decided else None)
    for name,key in [("balanced","decision_threshold"),("conservative","recommended_fpr5_threshold")]:
        pred = p >= meta[key]
        result[name] = dict(threshold=meta[key], accuracy=float((pred==y).mean()),
                            false_alarm=float(pred[y==0].mean()) if (y==0).any() else None,
                            recall=float(pred[y==1].mean()) if (y==1).any() else None)
    return result
