# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 01:15:48
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 334
- **#1 Anomaly-Proof Champion:** Sim #298 — **PIT-NeuralGRN W12.1: d=16 [downside_safe_60d, k=12, Stale=12m]** (Score `57.761`, Val Ex-Top2 `35.5%` [Raw `53.59%`], Vault Ex-Top2 `24.77%` [Raw `47.98%`], 5-Yr Win `68.2%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #298 | PIT-NeuralGRN W12.1: d=16 [downside_safe_60d, k=12, Stale=12m] | `neural_grn` | **57.76** | **35.5%** (53.59%) | **24.77%** (47.98%) | -29.2% | 68.2% |
| 2 | #323 | PIT-NeuralGRN W13.1: d=24 [downside_safe_60d, k=6, Stale=12m] | `neural_grn` | **56.21** | **20.86%** (35.16%) | **34.99%** (55.03%) | -36.1% | 86.4% |
| 3 | #256 | Active PyTorch VSN-GRN Conviction [Semi-Annual 126d, d=32, fwd_60d_rank, k=6] | `neural_grn` | **53.19** | **70.8%** (98.98%) | **21.84%** (33.26%) | -37.6% | 59.1% |
| 4 | #219 | PIT-ML W9.3: LIGHTGBM [fwd_60d_rank, k=8, Stale=0m] | `gbdt_ml` | **52.75** | **24.08%** (29.8%) | **30.09%** (39.34%) | -34.0% | 95.5% |
| 5 | #25 | Calm-50% 12-1 Momentum Top-8 | `heuristic` | **50.02** | **21.26%** (27.42%) | **27.5%** (38.58%) | -34.0% | 95.5% |
| 6 | #120 | HISTGB PIT-Ranker v12 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **49.79** | **23.48%** (28.13%) | **27.72%** (36.94%) | -33.5% | 90.9% |
| 7 | #140 | PyTorch PIT-VSN/GRN v7 [d=48, sharpe_20d, k=12, Stale=0m] | `neural_grn` | **49.43** | **24.25%** (28.49%) | **26.53%** (34.36%) | -34.0% | 90.9% |
| 8 | #313 | Evo-W13.4: #250 [M, k=10, Stale=18m] | `gbdt_ml` | **48.64** | **34.6%** (47.87%) | **2.91%** (12.03%) | -31.2% | 90.9% |
| 9 | #170 | PIT-ML W7.4: LIGHTGBM [downside_safe_60d, k=12, Stale=0m] | `gbdt_ml` | **48.58** | **22.12%** (27.06%) | **28.36%** (36.16%) | -35.9% | 95.5% |
| 10 | #289 | Evo-W12.5: #139 [D, k=4, Stale=0m] | `neural_grn` | **48.37** | **45.92%** (81.53%) | **7.44%** (16.85%) | -30.4% | 68.2% |
| 11 | #139 | PyTorch PIT-VSN/GRN v6 [d=32, downside_safe_60d, k=10, Stale=0m] | `neural_grn` | **47.34** | **24.82%** (28.19%) | **23.27%** (28.56%) | -36.7% | 100.0% |
| 12 | #217 | PIT-ML W9.1: HISTGB [downside_safe_60d, k=12, Stale=0m] | `gbdt_ml` | **46.77** | **24.1%** (28.51%) | **27.14%** (33.28%) | -33.9% | 81.8% |
| 13 | #146 | PyTorch PIT-VSN/GRN v13 [d=16, cascade_sharpe, k=10, Stale=0m] | `neural_grn` | **46.24** | **23.47%** (28.16%) | **24.93%** (33.43%) | -33.8% | 86.4% |
| 14 | #272 | PIT-ML W11.5: LIGHTGBM [fwd_60d_rank, k=12, Stale=12m] | `gbdt_ml` | **45.49** | **12.83%** (18.5%) | **23.89%** (29.92%) | -31.6% | 81.8% |
| 15 | #137 | PyTorch PIT-VSN/GRN v4 [d=16, fwd_60d_rank, k=7, Stale=12m] | `neural_grn` | **45.09** | **22.08%** (28.1%) | **15.57%** (21.5%) | -34.8% | 100.0% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #231 | 💀 Leveraged 1.6x Weekly Wild-20% FOMO Chaser (k=2) | **-119.51** | -100.0% (32.4%) | -76.67% (-54.39%) | -69.3% | 27.3% |
| #233 | 💀 Leveraged 1.5x Falling-Knife Catcher (k=3, >20% Below SMA200) | **-106.15** | -72.07% (-28.73%) | -37.79% (-11.82%) | -94.6% | 59.1% |
| #283 | 💀 Capital Destroyer W11: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-103.92** | -77.11% (-39.1%) | -30.89% (19.98%) | -88.7% | 45.5% |
| #333 | 💀 Capital Destroyer W13: Active Weekly Wild-20% Chaser (k=3, 1.0x) | **-100.97** | -71.88% (-51.86%) | -62.83% (-31.85%) | -52.4% | 0.0% |
| #237 | 💀 Leveraged 1.75x Unhedged High-Vol Momentum Through Crashes (k=3) | **-74.12** | -11.33% (83.18%) | -100.0% (15.05%) | -65.6% | 45.5% |
