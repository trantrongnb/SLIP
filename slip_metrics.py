"""Spoof is the positive class; scores >= threshold predict spoof."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def validate_scores(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Labels and scores must be equal-length one-dimensional arrays")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Metrics require live (0) and spoof (1) samples")
    if not np.isfinite(scores).all():
        raise ValueError("Model returned non-finite scores")
    return labels, scores


def select_threshold(labels, scores):
    labels, scores = validate_scores(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1, drop_intermediate=False)
    threshold = thresholds[np.argmax(tpr - fpr)]
    if not np.isfinite(threshold):
        threshold = np.nextafter(scores.max(), np.inf)
    return float(threshold)


def compute_metrics(labels, scores, threshold):
    labels, scores = validate_scores(labels, scores)
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    prediction = scores >= threshold
    tn = int(np.sum((labels == 0) & ~prediction))
    fp = int(np.sum((labels == 0) & prediction))
    fn = int(np.sum((labels == 1) & ~prediction))
    tp = int(np.sum((labels == 1) & prediction))
    apcer = fn / (tp + fn)
    bpcer = fp / (tn + fp)
    return {
        "APCER": apcer, "BPCER": bpcer, "ACER": (apcer + bpcer) / 2,
        "AUC": float(roc_auc_score(labels, scores)), "threshold": float(threshold),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "samples": len(labels),
    }
