# Privacy-Preserving Federated Intrusion Detection on UNSW-NB15

A from-scratch, numpy-only implementation of the framework described in *"To Develop a Privacy-Preserving Federated Intrusion Detection Framework for Edge Intelligence"*. It covers sample-weighted FedAvg, client-update clipping, Gaussian differential privacy with an RDP accountant, a numerical pairwise-mask secure-aggregation simulation, eight label- and size-skewed non-IID clients, and a membership-inference evaluation, all run on the real UNSW-NB15 data. Every number reported below was produced by the code in this repository (`results/raw_results.json`, `results/run_log.txt`).

## What is implemented

| Component | File | Notes |
|---|---|---|
| Data, train-only preprocessing, non-IID partition | `fedids/data.py` | One-hot protocol, service and state; log transform of heavy-tailed fields; standardisation fitted on training records only. 193 features (the paper reports 189). Client sizes and attack prevalences follow Table I of the paper exactly (51,000 training records). |
| Model | `fedids/model.py` | MLP 193-64-32-1 (14,529 parameters) with hand-written back-propagation, checked against finite differences. |
| Weighted FedAvg, clipping, DP noise, SecAgg | `fedids/federated.py`, `fedids/privacy.py` | Eq. (1) weights n_k/N; Eq. (2) clipping to norm C; Gaussian noise with standard deviation sigma·C·max_k(n_k/N) added to the aggregate; RDP accountant with the Balle et al. conversion; Bonawitz-style pairwise masks with a residual check. |
| Baselines | `fedids/experiment.py` | Centralized upper bound, Isolated-Edge-Macro (macro average of eight local-only models), Weighted-FedAvg, Clipped-Weighted-FedAvg, DP-Weighted-FedAvg, Proposed-DP-SecAgg-FedAvg. |
| Membership inference | `fedids/mia.py` | Loss-threshold attack (Yeom et al.): 5,000 training members against 5,000 held-out validation records, scored by ROC-AUC. |
| Metrics | `fedids/metrics.py` | F1, precision, recall, FPR, ROC-AUC, PR-AUC, and a low-FPR operating point (best validation F1 subject to FPR <= 3%). |

Protocol: the test set is touched once per trained model. The communication round, the low-FPR threshold and all hyper-parameters are chosen on the validation fold only. Test, validation and client-training records are disjoint (asserted in code). The headline F1 and FPR use the standard 0.5 threshold.

## Reproducing the results

```bash
pip install -r requirements.txt            # numpy, pandas, matplotlib; no GPU, no PyTorch
python scripts/download_data.py            # fetches the real UNSW-NB15 CSV and checks its SHA-256
python -m unittest tests/test_core.py      # unit tests: clipping, mask cancellation, accountant, gradients, AUC
python scripts/run_experiments.py --seeds 5            # full profile, about 7 minutes on one CPU core
python scripts/run_experiments.py --seeds 1 --rounds 3 --scale 0.2 --out results_smoke   # 10-second smoke test
```

Outputs land in `results/`: `summary_table.md|csv`, `privacy_utility_sweep.md`, `paired_clipped_vs_weighted.json`, `raw_results.json` (per-seed metrics and per-round histories), `convergence_and_budget.png` and `privacy_utility_sweep.png`.

Defaults: 12 rounds, 2 local epochs, SGD with learning rate 0.05 and batch size 64, clipping norm C = 0.5, delta = 1e-5, five seeds (0 to 4). The noise multiplier of the DP methods is calibrated by bisection so that the cumulative epsilon after 12 rounds equals the paper's 8.816, which gives sigma = 2.047. The dataset partition is re-drawn for every seed.

## Data

UNSW-NB15 was downloaded from the public Hugging Face mirror `Mouwiya/UNSW-NB15`: the file `UNSW_NB15_training-set.csv` has 175,341 records (68.06% attack) and is the official training partition of the benchmark. From it each seed draws 20,000 test records and 9,000 validation records (stratified, natural class ratio) and then the eight client partitions of Table I. The official testing partition could not be found on that mirror, so all three roles are drawn from the single official training file. This follows the paper, which also used a Kaggle mirror and a capped subset, but it is not the official train/test split.

## Results

Five seeds, mean ± standard deviation, held-out test set of 20,000 records. The paper column is the single-seed value from Table II of the manuscript.

| Method | F1 (ours) | F1 (paper) | ROC-AUC (ours) | ROC-AUC (paper) | FPR (ours) | FPR (paper) | Low-FPR F1 (ours) | Low-FPR F1 (paper) |
|---|---|---|---|---|---|---|---|---|
| Centralized-Upper-Bound | 0.9587 ± 0.0013 | 0.8995 | 0.9890 ± 0.0005 | 0.9808 | 0.1074 | 0.0249 | 0.9355 ± 0.0016 | 0.8995 |
| Isolated-Edge-Macro | 0.9405 ± 0.0030 | 0.8890 | 0.9745 ± 0.0020 | 0.9503 | 0.2184 | 0.1243 | 0.8564 ± 0.0158 | 0.8380 |
| Weighted-FedAvg | 0.9553 ± 0.0019 | 0.9011 | 0.9867 ± 0.0007 | 0.9811 | 0.1152 | 0.0315 | 0.9246 ± 0.0045 | 0.9011 |
| Clipped-Weighted-FedAvg | 0.9558 ± 0.0022 | 0.9134 | 0.9870 ± 0.0006 | 0.9805 | 0.1116 | 0.0447 | 0.9265 ± 0.0044 | 0.8969 |
| DP-Weighted-FedAvg (eps = 8.816) | 0.7973 ± 0.0820 | 0.9018 | 0.7302 ± 0.1195 | 0.9655 | 0.3847 | 0.0806 | 0.7410 ± 0.1227 | 0.8186 |
| Proposed-DP-SecAgg-FedAvg | 0.7973 ± 0.0820 | 0.9018 | 0.7302 ± 0.1195 | 0.9655 | 0.3847 | 0.0806 | 0.7410 ± 0.1227 | 0.8186 |

Privacy leakage and cost (ours, five seeds; paper in brackets):

| Method | MIA AUC | Communication (MB) | Aggregation latency (ms) |
|---|---|---|---|
| Centralized-Upper-Bound | 0.5166 ± 0.0056 [0.5011] | 0 [0] | n/a |
| Weighted-FedAvg | 0.5201 ± 0.0043 [0.5298] | 11.10 [18.14] | 0.22 [0.22] |
| Clipped-Weighted-FedAvg | 0.5207 ± 0.0037 [0.5195] | 11.10 [18.14] | 0.21 [0.11] |
| DP-Weighted-FedAvg | 0.4799 ± 0.0322 [0.5039] | 11.10 [18.14] | 0.59 [0.10] |
| Proposed-DP-SecAgg-FedAvg | 0.4799 ± 0.0322 [0.5059] | 11.14 [18.17] | 12.25 [0.11] |

Communication scales with model size (ours: 14,529 float32 parameters, 8 clients, 12 rounds, up and down), so it differs from the paper's model. Latency is measured server-side in numpy on a shared single core and is not an edge-hardware benchmark.

Privacy-utility sweep (clipping on, 12 rounds, five seeds; `results/privacy_utility_sweep.md`):

| Noise multiplier | Epsilon (delta = 1e-5) | Test F1 | ROC-AUC |
|---|---|---|---|
| 0 (clipping only) | no DP | 0.9558 ± 0.0022 | 0.9870 ± 0.0006 |
| 0.3 | 121.1 | 0.9529 ± 0.0016 | 0.9809 ± 0.0016 |
| 0.6 | 42.9 | 0.9404 ± 0.0051 | 0.9487 ± 0.0218 |
| 1.0 | 21.6 | 0.8855 ± 0.0511 | 0.8422 ± 0.0867 |
| 2.047 | 8.82 | 0.7973 ± 0.0820 | 0.7302 ± 0.1195 |

## Reading the results honestly

* **Non-private federated learning works as the paper claims.** Weighted FedAvg (F1 0.955) is within 0.4 points of the centralized bound and clearly above isolated local training (0.941). Absolute numbers are higher than the paper's, most likely because the data are drawn from the official training file with a different model and split, so they should not be compared as like for like.
* **Clipping is neutral here.** Clipped FedAvg beats plain FedAvg in F1 by 0.0006 on average and in 4 of 5 seeds, but the differences are of the order of the seed-to-seed spread, so no real gain can be claimed. The paper's +0.012 advantage for clipping was not reproduced.
* **The paper's DP result was not reproduced.** With a correctly calibrated client-level Gaussian mechanism (noise standard deviation sigma·C·max weight on the aggregate, eight clients, 12 rounds, epsilon = 8.816) the model degrades sharply: F1 0.797 and ROC-AUC 0.730. The F1 is close to that of a classifier that labels everything as attack (about 0.81 given 68% attack prevalence), so it should not be read as useful detection. The paper reports DP F1 0.902 at the same epsilon; with only eight clients, a 14.5k-parameter model and a standard accountant, this implementation cannot match that, and the manuscript does not give enough detail (noise scale, sensitivity, delta, accountant) to tell whether its accounting is equivalent.
* **Membership inference is near 0.5 everywhere.** A loss-threshold attack gives AUC 0.52 against the non-private models and 0.48 against the DP models (values below 0.5 reflect noise-induced miscalibration, not protection that can be measured at this resolution). With a small model that generalises well, the attack has little to exploit, so the experiment cannot show that DP reduced leakage; it only agrees with the paper that the measured leakage is small.
* **Secure aggregation is arithmetic only.** Pairwise masks cancel to a maximum residual of about 6e-15 (threshold 1e-8), so DP-SecAgg-FedAvg produces bit-identical models and metrics to DP-Weighted-FedAvg, as in the paper. Its server-side cost is about 21 times higher in latency (12.2 ms against 0.6 ms) because the simulation generates 28 pairwise masks per round. There is no key agreement, dropout handling or protection against malicious parties.

## Gaps and deviations from the paper

1. The paper does not specify the model, optimiser, clipping norm, noise scale, delta or MIA procedure. These are my choices (see the defaults above) and are not tuned for the DP methods.
2. The official UNSW-NB15 testing partition was not used (see Data). The paper's validation size is stated both as 8,000 and 9,000; 9,000 is used.
3. The paper's per-round privacy-budget values (starting at 3.585) and its plateaus in rounds 5, 7 and 11 are not reproduced: the accountant here composes the Gaussian mechanism every round, so epsilon rises smoothly to 8.816.
4. Attack-family metrics (Table 5 in the paper) are not reported.
5. Not done, as in the paper: cryptographic secure aggregation, a secure random number generator, edge-hardware measurement, and any statistical test beyond the simple five-seed paired comparison.

## Project layout

```
fedids/        library: data, model, federated, privacy, mia, metrics, experiment
scripts/       download_data.py, run_experiments.py
tests/         unit tests (python -m unittest tests/test_core.py)
results/       outputs of the reported run (tables, raw JSON, log, figures)
data/          UNSW-NB15 CSV (not in the repo; fetched by scripts/download_data.py, 32 MB)
```
