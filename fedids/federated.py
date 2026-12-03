"""Federated training loop: sample-weighted FedAvg + optional clipping, DP noise, SecAgg."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import metrics as M
from .model import MLP, local_sgd
from .privacy import PairwiseMasker, clip_update, epsilon


@dataclass
class FedConfig:
    rounds: int = 12
    local_epochs: int = 2
    lr: float = 0.05
    batch: int = 64
    clip: float | None = None          # C; None = no clipping
    noise_multiplier: float = 0.0      # sigma; 0 = no DP noise
    secagg: bool = False
    delta: float = 1e-5
    seed: int = 0


@dataclass
class FedResult:
    weights: np.ndarray                # weights of the best-validation-F1 round
    history: list = field(default_factory=list)
    comm_mb: float = 0.0
    secagg_overhead_mb: float = 0.0
    secagg_max_residual: float = 0.0
    agg_latency_ms: float = 0.0
    epsilon: float = 0.0
    best_round: int = 0


def run_federated(model: MLP, clients, val, cfg: FedConfig) -> FedResult:
    rng = np.random.default_rng(cfg.seed)
    w = model.init(np.random.default_rng(cfg.seed + 1000))
    n_k = np.array([len(y) for _, y in clients], dtype=np.float64)
    weights = n_k / n_k.sum()                       # Eq. (1): sample-weighted FedAvg
    K, D = len(clients), model.n_params
    use_dp = cfg.noise_multiplier > 0
    # Weighted-sum sensitivity w.r.t. one client: max_k weight_k * C  (needs clipping).
    if use_dp and cfg.clip is None:
        raise ValueError("DP noise requires update clipping (bounded sensitivity)")
    masker = PairwiseMasker(K, D, cfg.seed) if cfg.secagg else None
    res = FedResult(weights=w.copy()); best_f1 = -1.0; lat = []
    xv, yv = val
    for r in range(1, cfg.rounds + 1):
        deltas, norms = [], []
        for k, (x, y) in enumerate(clients):
            wk = local_sgd(model, w, x, y, cfg.local_epochs, cfg.lr, cfg.batch, rng)
            d = (wk - w).astype(np.float64)
            if cfg.clip is not None:
                d, n = clip_update(d, cfg.clip)
            else:
                n = float(np.linalg.norm(d))
            deltas.append(d); norms.append(n)
        t0 = time.perf_counter()
        if masker is not None:
            sent = [masker.mask(k, weights[k] * deltas[k], r) for k in range(K)]
            agg = np.sum(sent, axis=0)
            res.secagg_max_residual = max(res.secagg_max_residual,
                                          float(np.abs(agg - sum(weights[k] * deltas[k] for k in range(K))).max()))
            res.secagg_overhead_mb += masker.key_exchange_bytes / 1e6
        else:
            agg = sum(weights[k] * deltas[k] for k in range(K))
        if use_dp:
            std = cfg.noise_multiplier * cfg.clip * weights.max()
            agg = agg + rng_noise(cfg, r, D) * std
        lat.append((time.perf_counter() - t0) * 1e3)
        w = (w + agg).astype(np.float32)
        res.comm_mb += 2 * K * D * 4 / 1e6          # float32 download + upload per client
        s = model.predict_proba(w, xv)
        f1 = M.prf(yv, s >= 0.5)["f1"]
        eps = epsilon(cfg.noise_multiplier, r, cfg.delta) if use_dp else 0.0
        res.history.append(dict(round=r, val_f1=f1, val_pr_auc=M.pr_auc(yv, s), epsilon=eps,
                                mean_update_norm=float(np.mean(norms))))
        if f1 > best_f1:
            best_f1, res.weights, res.best_round = f1, w.copy(), r
    res.agg_latency_ms = float(np.mean(lat)); res.epsilon = res.history[-1]["epsilon"]
    return res


def rng_noise(cfg: FedConfig, r: int, d: int) -> np.ndarray:
    # Independent noise stream per round, reproducible from the seed.
    return np.random.default_rng([cfg.seed, 7777, r]).standard_normal(d)


def run_centralized(model: MLP, clients, val, cfg: FedConfig) -> np.ndarray:
    """Non-federated reference trained on the pooled client data, same epoch budget."""
    x = np.concatenate([c[0] for c in clients]); y = np.concatenate([c[1] for c in clients])
    rng = np.random.default_rng(cfg.seed)
    w = model.init(np.random.default_rng(cfg.seed + 1000))
    best, best_f1 = w, -1.0
    for r in range(cfg.rounds):
        w = local_sgd(model, w, x, y, cfg.local_epochs, cfg.lr, cfg.batch, rng)
        f1 = M.prf(val[1], model.predict_proba(w, val[0]) >= 0.5)["f1"]
        if f1 > best_f1:
            best, best_f1 = w.copy(), f1
    return best


def run_isolated(model: MLP, clients, val, cfg: FedConfig):
    """Each client trains alone (same epoch budget); returns the list of per-client weights."""
    out = []
    for k, (x, y) in enumerate(clients):
        sub = FedConfig(**{**cfg.__dict__, "seed": cfg.seed + 100 + k})
        out.append(run_centralized(model, [(x, y)], val, sub))
    return out
