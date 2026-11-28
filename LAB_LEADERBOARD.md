# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 01:10:33
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 260
- **#1 Anomaly-Proof Champion:** Sim #256 — **Active PyTorch VSN-GRN Conviction [Semi-Annual 126d, d=32, fwd_60d_rank, k=6]** (Score `53.191`, Val Ex-Top2 `70.8%` [Raw `98.98%`], Vault Ex-Top2 `21.84%` [Raw `33.26%`], 5-Yr Win `59.1%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #256 | Active PyTorch VSN-GRN Conviction [Semi-Annual 126d, d=32, fwd_60d_rank, k=6] | `neural_grn` | **53.19** | **70.8%** (98.98%) | **21.84%** (33.26%) | -37.6% | 59.1% |
| 2 | #219 | PIT-ML W9.3: LIGHTGBM [fwd_60d_rank, k=8, Stale=0m] | `gbdt_ml` | **52.75** | **24.08%** (29.8%) | **30.09%** (39.34%) | -34.0% | 95.5% |
| 3 | #25 | Calm-50% 12-1 Momentum Top-8 | `heuristic` | **50.02** | **21.26%** (27.42%) | **27.5%** (38.58%) | -34.0% | 95.5% |
| 4 | #120 | HISTGB PIT-Ranker v12 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **49.79** | **23.48%** (28.13%) | **27.72%** (36.94%) | -33.5% | 90.9% |
| 5 | #140 | PyTorch PIT-VSN/GRN v7 [d=48, sharpe_20d, k=12, Stale=0m] | `neural_grn` | **49.43** | **24.25%** (28.49%) | **26.53%** (34.36%) | -34.0% | 90.9% |
| 6 | #170 | PIT-ML W7.4: LIGHTGBM [downside_safe_60d, k=12, Stale=0m] | `gbdt_ml` | **48.58** | **22.12%** (27.06%) | **28.36%** (36.16%) | -35.9% | 95.5% |
| 7 | #139 | PyTorch PIT-VSN/GRN v6 [d=32, downside_safe_60d, k=10, Stale=0m] | `neural_grn` | **47.34** | **24.82%** (28.19%) | **23.27%** (28.56%) | -36.7% | 100.0% |
| 8 | #217 | PIT-ML W9.1: HISTGB [downside_safe_60d, k=12, Stale=0m] | `gbdt_ml` | **46.77** | **24.1%** (28.51%) | **27.14%** (33.28%) | -33.9% | 81.8% |
| 9 | #146 | PyTorch PIT-VSN/GRN v13 [d=16, cascade_sharpe, k=10, Stale=0m] | `neural_grn` | **46.24** | **23.47%** (28.16%) | **24.93%** (33.43%) | -33.8% | 86.4% |
| 10 | #137 | PyTorch PIT-VSN/GRN v4 [d=16, fwd_60d_rank, k=7, Stale=12m] | `neural_grn` | **45.09** | **22.08%** (28.1%) | **15.57%** (21.5%) | -34.8% | 100.0% |
| 11 | #110 | LIGHTGBM PIT-Ranker v2 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **44.79** | **23.96%** (28.6%) | **24.68%** (29.89%) | -35.1% | 86.4% |
| 12 | #188 | Evo-W8.5: #137 [W, k=5, Stale=18m] | `neural_grn` | **43.99** | **23.12%** (28.33%) | **21.13%** (24.5%) | -35.6% | 95.5% |
| 13 | #221 | PIT-ML W9.5: LIGHTGBM [cascade_sharpe, k=6, Stale=0m] | `gbdt_ml` | **43.90** | **23.85%** (31.01%) | **21.74%** (28.34%) | -36.9% | 90.9% |
| 14 | #148 | PyTorch PIT-VSN/GRN v15 [d=48, sharpe_20d, k=8, Stale=0m] | `neural_grn` | **43.26** | **24.8%** (28.25%) | **22.82%** (29.51%) | -34.6% | 81.8% |
| 15 | #132 | HISTGB PIT-Ranker v24 [fwd_60d_rank, k=5, W, Stale=12m] | `gbdt_ml` | **43.17** | **14.02%** (24.73%) | **23.1%** (32.78%) | -30.9% | 90.9% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #231 | 💀 Leveraged 1.6x Weekly Wild-20% FOMO Chaser (k=2) | **-119.51** | -100.0% (32.4%) | -76.67% (-54.39%) | -69.3% | 27.3% |
| #233 | 💀 Leveraged 1.5x Falling-Knife Catcher (k=3, >20% Below SMA200) | **-106.15** | -72.07% (-28.73%) | -37.79% (-11.82%) | -94.6% | 59.1% |
| #237 | 💀 Leveraged 1.75x Unhedged High-Vol Momentum Through Crashes (k=3) | **-74.12** | -11.33% (83.18%) | -100.0% (15.05%) | -65.6% | 45.5% |
| #247 | Active 1.3x Bull / 85% Cash Bear Router [Monthly 21d, k=5] | **-69.16** | -14.69% (0.24%) | -31.37% (32.36%) | -71.0% | 18.2% |
| #235 | 💀 Daily High-Turnover Churn: Rebalance 100% Every 2 Days on 1d Spikes (k=2) | **-68.02** | -49.41% (-26.62%) | -13.62% (12.69%) | -56.7% | 0.0% |
