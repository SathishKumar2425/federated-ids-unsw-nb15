"""Run all experiments, then write results/*.json|csv|md and figures.

    python scripts/run_experiments.py --seeds 5            # full fast-profile (paper scale)
    python scripts/run_experiments.py --seeds 1 --rounds 3 --scale 0.2 --out results_smoke
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fedids.experiment import METHODS, run_seed  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--rounds", type=int, default=12)
ap.add_argument("--local-epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--clip", type=float, default=0.5)
ap.add_argument("--target-eps", type=float, default=8.816)
ap.add_argument("--scale", type=float, default=1.0, help="fraction of the paper's client sizes")
ap.add_argument("--out", default="results")
a = ap.parse_args()
out = Path(__file__).resolve().parent.parent / a.out; out.mkdir(exist_ok=True)

runs = []
for s in range(a.seeds):
    print(f"=== seed {s} ===", flush=True)
    runs.append(run_seed(s, rounds=a.rounds, local_epochs=a.local_epochs, lr=a.lr, clip=a.clip,
                         target_eps=a.target_eps, scale=a.scale))
    (out / "raw_results.json").write_text(json.dumps(runs, indent=1))

def agg(key, method):
    v = np.array([r["results"][method][key] for r in runs if key in r["results"][method]], float)
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0) if len(v) else (float("nan"), 0.0)

cols = ["f1", "roc_auc", "pr_auc", "fpr", "op_f1", "op_fpr", "mia_auc", "comm_mb", "agg_latency_ms", "epsilon"]
lines = ["| Method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
csv = ["method," + ",".join(f"{c}_mean,{c}_std" for c in cols)]
for m in METHODS:
    cells, crow = [], [m]
    for c in cols:
        mu, sd = agg(c, m)
        cells.append("-" if np.isnan(mu) else (f"{mu:.4f} ± {sd:.4f}" if c not in ("comm_mb",) else f"{mu:.2f}"))
        crow += [f"{mu:.5f}", f"{sd:.5f}"]
    lines.append(f"| {m} | " + " | ".join(cells) + " |"); csv.append(",".join(crow))
(out / "summary_table.md").write_text("\n".join(lines) + "\n")
(out / "summary_table.csv").write_text("\n".join(csv) + "\n")

sw = {}
for r in runs:
    for p in r["sweep"]:
        sw.setdefault(round(p["sigma"], 4), []).append(p)
sl = ["| noise multiplier | epsilon (delta=1e-5) | test F1 | ROC-AUC | PR-AUC | MIA AUC |", "|---|---|---|---|---|---|"]
for s in sorted(sw):
    ps = sw[s]; g = lambda k: (np.mean([p[k] for p in ps]), np.std([p[k] for p in ps], ddof=1) if len(ps) > 1 else 0)
    f = lambda k: "%.4f ± %.4f" % g(k)
    e = ps[0]["epsilon"]
    sl.append(f"| {s:.3f} | {'inf (no noise)' if e == float('inf') or e == 0 and s == 0 else '%.2f' % e} | {f('f1')} | {f('roc_auc')} | {f('pr_auc')} | {f('mia_auc')} |")
(out / "privacy_utility_sweep.md").write_text("\n".join(sl) + "\n")

# Paired sign/Wilcoxon-style check: how many seeds clipped > plain FedAvg in F1.
if len(runs) > 1:
    d = [r["results"]["Clipped-Weighted-FedAvg"]["f1"] - r["results"]["Weighted-FedAvg"]["f1"] for r in runs]
    (out / "paired_clipped_vs_weighted.json").write_text(json.dumps(
        dict(f1_diffs=d, seeds_clipped_better=int(sum(x > 0 for x in d)), n=len(d)), indent=1))

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    h = runs[0]["history"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for m, hist in h.items():
        ax[0].plot([x["round"] for x in hist], [x["val_f1"] for x in hist], marker="o", ms=3, label=m)
    ax[0].set_xlabel("communication round"); ax[0].set_ylabel("validation F1"); ax[0].legend(fontsize=6); ax[0].set_title("Convergence (seed 0)")
    hh = h["DP-Weighted-FedAvg"]
    ax[1].plot([x["round"] for x in hh], [x["epsilon"] for x in hh], marker="o", ms=3)
    ax[1].set_xlabel("communication round"); ax[1].set_ylabel("cumulative epsilon"); ax[1].set_title("Privacy budget")
    fig.tight_layout(); fig.savefig(out / "convergence_and_budget.png", dpi=150)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    xs = sorted(s for s in sw if s > 0)
    ax.errorbar(xs, [np.mean([p["f1"] for p in sw[s]]) for s in xs],
                yerr=[np.std([p["f1"] for p in sw[s]]) for s in xs], marker="o")
    ax.set_xscale("log"); ax.set_xlabel("noise multiplier sigma"); ax.set_ylabel("test F1"); ax.set_title("Privacy-utility sweep")
    fig.tight_layout(); fig.savefig(out / "privacy_utility_sweep.png", dpi=150)
except Exception as e:  # plotting is optional
    print("plot skipped:", e)
print((out / "summary_table.md").read_text()); print((out / "privacy_utility_sweep.md").read_text())
