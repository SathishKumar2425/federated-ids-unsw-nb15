"""One full experiment (all six methods) for a single seed."""
from __future__ import annotations

import numpy as np

from . import metrics as M
from .data import build_federated_dataset
from .federated import FedConfig, run_centralized, run_federated, run_isolated
from .mia import mia_auc
from .model import MLP
from .privacy import sigma_for_epsilon

METHODS = ["Centralized-Upper-Bound", "Isolated-Edge-Macro", "Weighted-FedAvg",
           "Clipped-Weighted-FedAvg", "DP-Weighted-FedAvg", "Proposed-DP-SecAgg-FedAvg"]


def _score(model, w, ds, op_thr):
    xt, yt = ds["test"]
    s = model.predict_proba(w, xt)
    return M.evaluate(yt, s, op_thr), s


def run_seed(seed: int, rounds=12, local_epochs=2, lr=0.05, clip=0.5, target_eps=8.816,
             sigmas=None, scale=1.0, hidden=(64, 32), delta=1e-5, ds=None, verbose=True):
    """Returns dict(method -> metrics) plus a convergence history. The test set is
    scored exactly once per trained model, using the validation-selected round and
    thresholds."""
    ds = ds or build_federated_dataset(seed=seed, scale=scale)
    model = MLP(ds["n_features"], hidden)
    clients, val = ds["clients"], ds["val"]
    base = dict(rounds=rounds, local_epochs=local_epochs, lr=lr, seed=seed, delta=delta)
    sigma = sigma_for_epsilon(target_eps, rounds, delta)
    members = (np.concatenate([c[0] for c in clients]), np.concatenate([c[1] for c in clients]))
    out, hist = {}, {}

    def finish(name, w, **extra):
        sv = model.predict_proba(w, val[0])
        thr = M.low_fpr_threshold(val[1], sv)
        m, _ = _score(model, w, ds, thr)
        m["mia_auc"] = mia_auc(model, w, members, val, seed=seed)
        m.update(extra); out[name] = m
        if verbose:
            print(f"  seed {seed} {name:28s} F1={m['f1']:.4f} ROC={m['roc_auc']:.4f} "
                  f"FPR={m['fpr']:.4f} opF1={m['op_f1']:.4f} MIA={m['mia_auc']:.4f}", flush=True)

    cfg = FedConfig(**base)
    finish(METHODS[0], run_centralized(model, clients, val, cfg), comm_mb=0.0)
    # Isolated: macro average over per-client models (each scored on the shared test set).
    per = []
    for w in run_isolated(model, clients, val, cfg):
        thr = M.low_fpr_threshold(val[1], model.predict_proba(w, val[0]))
        per.append(_score(model, w, ds, thr)[0])
    out[METHODS[1]] = {k: float(np.mean([p[k] for p in per])) for k in per[0]}; out[METHODS[1]]["comm_mb"] = 0.0
    if verbose:
        m = out[METHODS[1]]; print(f"  seed {seed} {METHODS[1]:28s} F1={m['f1']:.4f} ROC={m['roc_auc']:.4f}", flush=True)

    runs = {
        METHODS[2]: FedConfig(**base),
        METHODS[3]: FedConfig(**base, clip=clip),
        METHODS[4]: FedConfig(**base, clip=clip, noise_multiplier=sigma),
        METHODS[5]: FedConfig(**base, clip=clip, noise_multiplier=sigma, secagg=True),
    }
    for name, c in runs.items():
        r = run_federated(model, clients, val, c)
        hist[name] = r.history
        finish(name, r.weights, comm_mb=r.comm_mb + r.secagg_overhead_mb, epsilon=r.epsilon,
               agg_latency_ms=r.agg_latency_ms, best_round=r.best_round,
               secagg_overhead_mb=r.secagg_overhead_mb, secagg_max_residual=r.secagg_max_residual)

    # Privacy-utility sweep (the paper lists "3+ noise levels" as NOT satisfied).
    sweep = []
    for s in (sigmas if sigmas is not None else [0.0, 0.05, 0.1, 0.3, 0.6, 1.0, sigma]):
        r = run_federated(model, clients, val, FedConfig(**base, clip=clip, noise_multiplier=s))
        thr = M.low_fpr_threshold(val[1], model.predict_proba(r.weights, val[0]))
        m, _ = _score(model, r.weights, ds, thr)
        sweep.append(dict(sigma=s, epsilon=r.epsilon, f1=m["f1"], roc_auc=m["roc_auc"], pr_auc=m["pr_auc"],
                          mia_auc=mia_auc(model, r.weights, members, val, seed=seed)))
        if verbose:
            print(f"  seed {seed} sweep sigma={s:.3f} eps={r.epsilon:.2f} F1={m['f1']:.4f}", flush=True)
    return dict(seed=seed, sigma=sigma, n_params=model.n_params, n_features=ds["n_features"],
                results=out, history=hist, sweep=sweep)
