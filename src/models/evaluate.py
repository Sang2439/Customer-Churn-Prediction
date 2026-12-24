"""Metrics for churn=1. Only validation scores may be passed to select_threshold."""

import math

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)


def select_threshold(y_val, scores):
    """Maximize validation F1, preferring the highest threshold on ties."""
    precision, recall, thresholds = precision_recall_curve(y_val, scores)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[np.flatnonzero(f1[:-1] == f1[:-1].max())[-1]])


def recall_at_top_k(y, scores, percent):
    """Expected recall if ties at the budget boundary are broken uniformly."""
    y, scores = np.asarray(y), np.asarray(scores)
    if not 0 < percent <= 100:
        raise ValueError("percent must be in (0, 100]")
    k = math.ceil(len(scores) * percent / 100)
    cutoff = np.partition(scores, -k)[-k] 
    above = scores > cutoff
    hits = y[above].sum() + (k - above.sum()) * y[scores == cutoff].mean()
    return float(hits / y.sum()) if y.sum() else 0.0


def evaluate(y, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "n": len(y), "churn_rate": y.mean(), "threshold": threshold,
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted), "f1": f1_score(y, predicted),
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        **{f"recall_top_{k}pct": recall_at_top_k(y, scores, k) for k in (5, 10, 20)},
    }

## sử dựng permutation importance để đánh giá feature
def feature_importance(pipeline, X, y):
    """Permute raw columns so imputed values and missing flags move together."""
    result = permutation_importance(
        pipeline, X, y, scoring="average_precision", n_repeats=10, random_state=42,
    )
    return pd.DataFrame({
        "feature": X.columns, "mean_ap_drop": result.importances_mean,
        "std_ap_drop": result.importances_std,
    }).sort_values("mean_ap_drop", ascending=False)
