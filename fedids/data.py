"""UNSW-NB15 loading, train-only preprocessing and non-IID client partitioning."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "UNSW_NB15_training-set.csv"
CATEGORICAL = ["proto", "service", "state"]
DROP = ["id", "attack_cat", "label"]

# Table I of the paper: (samples, attack prevalence) for the eight clients.
PAPER_CLIENTS = [
    (15639, 0.3849), (2733, 0.9930), (1938, 0.6935), (5724, 0.3922),
    (6503, 0.7664), (3824, 0.8726), (8650, 0.4689), (5989, 0.5645),
]


@dataclass
class Preprocessor:
    """Fitted on the training fold only (no leakage into validation/test)."""
    num_cols: list
    log_cols: list
    cats: dict
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Preprocessor":
        num_cols = [c for c in df.columns if c not in DROP + CATEGORICAL]
        log_cols = []
        for c in num_cols:
            v = df[c].to_numpy(dtype=float)
            if v.min() >= 0 and v.max() / (np.median(v) + 1.0) > 100:
                log_cols.append(c)
        cats = {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL}
        x = cls._numeric(df, num_cols, log_cols)
        return cls(num_cols, log_cols, cats, x.mean(0), x.std(0) + 1e-8)

    @staticmethod
    def _numeric(df, num_cols, log_cols):
        x = df[num_cols].to_numpy(dtype=np.float64).copy()
        for j, c in enumerate(num_cols):
            if c in log_cols:
                x[:, j] = np.log1p(np.maximum(x[:, j], 0))
        return x

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = (self._numeric(df, self.num_cols, self.log_cols) - self.mean) / self.std
        parts = [x]
        for c in CATEGORICAL:
            vals = df[c].astype(str).to_numpy()
            oh = np.zeros((len(df), len(self.cats[c])))
            for j, v in enumerate(self.cats[c]):
                oh[:, j] = vals == v   # unseen categories become all-zero rows
            parts.append(oh)
        return np.hstack(parts).astype(np.float32)


def load_raw(path: Path = DATA_FILE) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def _take(rng, idx_pool: np.ndarray, n: int) -> np.ndarray:
    if n > len(idx_pool):
        raise ValueError("pool too small for requested partition")
    return idx_pool[rng.permutation(len(idx_pool))[:n]]


def build_federated_dataset(seed: int = 42, n_val: int = 9000, n_test: int = 20000,
                            clients=PAPER_CLIENTS, scale: float = 1.0):
    """Create disjoint test / validation / client-train sets from the pool.

    Test and validation are stratified random draws that keep the natural class
    ratio. Each client then receives exactly round(n_k * scale) records with attack
    prevalence p_k (sampled without replacement from the remaining pool), which
    reproduces the label-skewed, size-skewed non-IID layout of Table I.
    """
    rng = np.random.default_rng(seed)
    df = load_raw()
    y_all = df["label"].to_numpy()
    pos = np.flatnonzero(y_all == 1)
    neg = np.flatnonzero(y_all == 0)
    prev = y_all.mean()

    def strat(n):
        npos = int(round(n * prev))
        return np.concatenate([_take(rng, pos, npos), _take(rng, neg, n - npos)])

    test_idx = strat(n_test)
    pos = np.setdiff1d(pos, test_idx); neg = np.setdiff1d(neg, test_idx)
    val_idx = strat(n_val)
    pos = np.setdiff1d(pos, val_idx); neg = np.setdiff1d(neg, val_idx)

    client_idx = []
    for n_k, p_k in clients:
        n_k = int(round(n_k * scale)); n_pos = int(round(n_k * p_k))
        sel_pos = _take(rng, pos, n_pos); sel_neg = _take(rng, neg, n_k - n_pos)
        pos = np.setdiff1d(pos, sel_pos); neg = np.setdiff1d(neg, sel_neg)
        client_idx.append(np.concatenate([sel_pos, sel_neg]))

    train_idx = np.concatenate(client_idx)
    pre = Preprocessor.fit(df.iloc[train_idx])          # train-only fit
    f = lambda idx: (pre.transform(df.iloc[idx]), y_all[idx].astype(np.float32))
    clients_xy = [f(i) for i in client_idx]
    xv, yv = f(val_idx); xt, yt = f(test_idx)
    fam = df["attack_cat"].to_numpy()[test_idx]
    assert not (set(train_idx) & set(val_idx)) and not (set(train_idx) & set(test_idx)) \
        and not (set(val_idx) & set(test_idx)), "split overlap"
    return dict(clients=clients_xy, val=(xv, yv), test=(xt, yt), test_family=fam,
                n_features=xv.shape[1])
