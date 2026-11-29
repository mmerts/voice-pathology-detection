"""Binary classification metrics (1 = pathological = positive class).

Check with:  pytest tests/test_metrics.py
"""
import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Return (TP, FN, FP, TN)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fn, fp, tn


def sensitivity(y_true, y_pred) -> float:
    """Recall of the pathological class: TP / (TP + FN)."""
    tp, fn, _, _ = confusion(y_true, y_pred)
    return tp / (tp + fn) if tp + fn else 0.0


def specificity(y_true, y_pred) -> float:
    """Recall of the healthy class: TN / (TN + FP)."""
    _, _, fp, tn = confusion(y_true, y_pred)
    return tn / (tn + fp) if tn + fp else 0.0


def uar(y_true, y_pred) -> float:
    """Unweighted average recall: mean of sensitivity and specificity (primary metric)."""
    return (sensitivity(y_true, y_pred) + specificity(y_true, y_pred)) / 2


def f1(y_true, y_pred) -> float:
    """F1 score of the pathological class: 2TP / (2TP + FP + FN)."""
    tp, fn, fp, _ = confusion(y_true, y_pred)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def roc_auc(y_true, score) -> float:
    """Area under the ROC curve: probability that a random pathological recording scores higher
    than a random healthy one (Mann-Whitney statistic, ties count one half)."""
    y_true, score = np.asarray(y_true), np.asarray(score, dtype=float)
    pos, neg = score[y_true == 1], score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))
