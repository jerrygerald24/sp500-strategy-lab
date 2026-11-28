# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 01:30:44
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 530
- **#1 Anomaly-Proof Champion:** Sim #416 — **Evo-W17.7: #336 [D, k=2, Stale=0m]** (Score `103.562`, Val Ex-Top2 `126.15%` [Raw `189.72%`], Vault Ex-Top2 `44.6%` [Raw `84.23%`], 5-Yr Win `86.4%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #416 | Evo-W17.7: #336 [D, k=2, Stale=0m] | `neural_grn` | **103.56** | **126.15%** (189.72%) | **44.6%** (84.23%) | -29.2% | 86.4% |
| 2 | #376 | PIT-NeuralGRN W15.4: d=32 [downside_safe_60d, k=6, Stale=12m] | `neural_grn` | **79.54** | **83.84%** (112.63%) | **42.69%** (74.7%) | -37.9% | 77.3% |
| 3 | #451 | PIT-NeuralGRN W18.4: d=32 [fwd_60d_rank, k=8, Stale=12m] | `neural_grn` | **64.80** | **82.8%** (112.96%) | **35.28%** (49.83%) | -37.6% | 54.5% |
| 4 | #501 | PIT-NeuralGRN W20.4: d=48 [fwd_60d_rank, k=10, Stale=9m] | `neural_grn` | **60.01** | **67.74%** (84.35%) | **25.24%** (36.16%) | -36.0% | 68.2% |
| 5 | #488 | Evo-W20.4: #342 [W, k=8, Stale=12m] | `neural_grn` | **59.05** | **109.57%** (149.42%) | **-12.82%** (14.29%) | -40.9% | 81.8% |
| 6 | #471 | PIT-ML W19.4: LIGHTGBM [fwd_60d_rank, k=10, Stale=0m] | `gbdt_ml` | **58.26** | **51.31%** (75.11%) | **12.1%** (23.7%) | -43.8% | 95.5% |
| 7 | #298 | PIT-NeuralGRN W12.1: d=16 [downside_safe_60d, k=12, Stale=12m] | `neural_grn` | **57.76** | **35.5%** (53.59%) | **24.77%** (47.98%) | -29.2% | 68.2% |
| 8 | #323 | PIT-NeuralGRN W13.1: d=24 [downside_safe_60d, k=6, Stale=12m] | `neural_grn` | **56.21** | **20.86%** (35.16%) | **34.99%** (55.03%) | -36.1% | 86.4% |
| 9 | #415 | Evo-W17.6: #267 [M, k=4, Stale=18m] | `gbdt_ml` | **53.50** | **11.67%** (30.56%) | **16.22%** (31.4%) | -23.3% | 77.3% |
| 10 | #336 | Evo-W14.2: #323 [W, k=3, Stale=12m] | `neural_grn` | **53.39** | **21.13%** (56.41%) | **24.89%** (65.79%) | -27.6% | 86.4% |
| 11 | #364 | Evo-W15.5: #322 [M, k=3, Stale=18m] | `gbdt_ml` | **53.21** | **13.85%** (28.43%) | **27.58%** (33.98%) | -31.0% | 95.5% |
| 12 | #256 | Active PyTorch VSN-GRN Conviction [Semi-Annual 126d, d=32, fwd_60d_rank, k=6] | `neural_grn` | **53.19** | **70.8%** (98.98%) | **21.84%** (33.26%) | -37.6% | 59.1% |
| 13 | #219 | PIT-ML W9.3: LIGHTGBM [fwd_60d_rank, k=8, Stale=0m] | `gbdt_ml` | **52.75** | **24.08%** (29.8%) | **30.09%** (39.34%) | -34.0% | 95.5% |
| 14 | #520 | PIT02 Buffered Super-Ensemble [LGBM+2xGRN, k=8, 63d, KeepTop20, Diversified] | `ensemble` | **52.19** | **30.56%** (49.3%) | **31.72%** (50.7%) | -34.4% | 59.1% |
| 15 | #470 | PIT-ML W19.3: LIGHTGBM [downside_safe_60d, k=12, Stale=0m] | `gbdt_ml` | **51.04** | **32.08%** (44.93%) | **11.8%** (20.73%) | -34.1% | 90.9% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #358 | 💀 Capital Destroyer W14: Active Weekly Wild-20% Chaser (k=3, 1.5x) | **-120.75** | -74.67% (-37.68%) | -89.02% (-17.36%) | -63.5% | 0.0% |
| #231 | 💀 Leveraged 1.6x Weekly Wild-20% FOMO Chaser (k=2) | **-119.51** | -100.0% (32.4%) | -76.67% (-54.39%) | -69.3% | 27.3% |
| #233 | 💀 Leveraged 1.5x Falling-Knife Catcher (k=3, >20% Below SMA200) | **-106.15** | -72.07% (-28.73%) | -37.79% (-11.82%) | -94.6% | 59.1% |
| #433 | 💀 Capital Destroyer W17: Active Weekly Wild-20% Chaser (k=1, 1.0x) | **-104.72** | -74.81% (-1.84%) | -73.87% (-29.99%) | -82.2% | 45.5% |
| #283 | 💀 Capital Destroyer W11: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-103.92** | -77.11% (-39.1%) | -30.89% (19.98%) | -88.7% | 45.5% |
