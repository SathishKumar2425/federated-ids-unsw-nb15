"""Loss-threshold membership-inference attack (Yeom et al.), scored by ROC-AUC."""
import numpy as np

from .metrics import roc_auc


def mia_auc(model, w, members, nonmembers, n=5000, seed=0):
    """Members: training records seen by clients. Non-members: held-out records.
    Attack score = negative per-sample loss (lower loss => more likely a member)."""
    rng = np.random.default_rng(seed)
    xm, ym = members; xn, yn = nonmembers
    im = rng.permutation(len(ym))[:n]; inn = rng.permutation(len(yn))[:n]
    k = min(len(im), len(inn)); im, inn = im[:k], inn[:k]
    sm = -model.per_sample_loss(w, xm[im], ym[im]); sn = -model.per_sample_loss(w, xn[inn], yn[inn])
    return roc_auc(np.r_[np.ones(k), np.zeros(k)], np.r_[sm, sn])
