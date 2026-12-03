"""Binary-classification metrics implemented in numpy (no scikit-learn needed)."""
from __future__ import annotations

import numpy as np


def roc_auc(y, s):
    """AUC via the rank-sum (Mann-Whitney U) statistic with average ranks for ties."""
    y = np.asarray(y).astype(bool); s = np.asarray(s, dtype=np.float64)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort"); ss = s[order]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_auc(y, s):
    """Average precision (step-wise area under the precision-recall curve)."""
    y = np.asarray(y).astype(bool); order = np.argsort(-np.asarray(s), kind="mergesort")
    yy = y[order]; tp = np.cumsum(yy); k = np.arange(1, len(yy) + 1)
    prec = tp / k; return float((prec * yy).sum() / max(yy.sum(), 1))


def confusion(y, pred):
    y = np.asarray(y).astype(bool); pred = np.asarray(pred).astype(bool)
    return int((y & pred).sum()), int((~y & ~pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())


def prf(y, pred):
    tp, tn, fp, fn = confusion(y, pred)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12); fpr = fp / max(fp + tn, 1)
    return dict(precision=p, recall=r, f1=f1, fpr=fpr)


def low_fpr_threshold(y, s, max_fpr=0.03):
    """Threshold chosen on validation data: best F1 subject to FPR <= max_fpr."""
    best_t, best_f1 = 1.0, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0, 1, 801))):
        m = prf(y, s >= t)
        if m["fpr"] <= max_fpr and m["f1"] > best_f1:
            best_t, best_f1 = float(t), m["f1"]
    return best_t


def evaluate(y, s, op_threshold=None, threshold=0.5):
    out = prf(y, s >= threshold)
    out.update(roc_auc=roc_auc(y, s), pr_auc=pr_auc(y, s))
    if op_threshold is not None:
        m = prf(y, s >= op_threshold)
        out.update(op_f1=m["f1"], op_fpr=m["fpr"])
    return out
