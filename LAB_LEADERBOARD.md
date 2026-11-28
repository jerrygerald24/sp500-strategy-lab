# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 00:58:49
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 158
- **#1 Anomaly-Proof Champion:** Sim #25 — **Calm-50% 12-1 Momentum Top-8** (Score `50.023`, Val Ex-Top2 `21.26%` [Raw `27.42%`], Vault Ex-Top2 `27.5%` [Raw `38.58%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #25 | Calm-50% 12-1 Momentum Top-8 | `heuristic` | **50.02** | **21.26%** (27.42%) | **27.5%** (38.58%) | -34.0% | 95.5% |
| 2 | #120 | HISTGB PIT-Ranker v12 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **49.79** | **23.48%** (28.13%) | **27.72%** (36.94%) | -33.5% | 90.9% |
| 3 | #140 | PyTorch PIT-VSN/GRN v7 [d=48, sharpe_20d, k=12, Stale=0m] | `neural_grn` | **49.43** | **24.25%** (28.49%) | **26.53%** (34.36%) | -34.0% | 90.9% |
| 4 | #139 | PyTorch PIT-VSN/GRN v6 [d=32, downside_safe_60d, k=10, Stale=0m] | `neural_grn` | **47.34** | **24.82%** (28.19%) | **23.27%** (28.56%) | -36.7% | 100.0% |
| 5 | #146 | PyTorch PIT-VSN/GRN v13 [d=16, cascade_sharpe, k=10, Stale=0m] | `neural_grn` | **46.24** | **23.47%** (28.16%) | **24.93%** (33.43%) | -33.8% | 86.4% |
| 6 | #137 | PyTorch PIT-VSN/GRN v4 [d=16, fwd_60d_rank, k=7, Stale=12m] | `neural_grn` | **45.09** | **22.08%** (28.1%) | **15.57%** (21.5%) | -34.8% | 100.0% |
| 7 | #110 | LIGHTGBM PIT-Ranker v2 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **44.79** | **23.96%** (28.6%) | **24.68%** (29.89%) | -35.1% | 86.4% |
| 8 | #148 | PyTorch PIT-VSN/GRN v15 [d=48, sharpe_20d, k=8, Stale=0m] | `neural_grn` | **43.26** | **24.8%** (28.25%) | **22.82%** (29.51%) | -34.6% | 81.8% |
| 9 | #132 | HISTGB PIT-Ranker v24 [fwd_60d_rank, k=5, W, Stale=12m] | `gbdt_ml` | **43.17** | **14.02%** (24.73%) | **23.1%** (32.78%) | -30.9% | 90.9% |
| 10 | #136 | PyTorch PIT-VSN/GRN v3 [d=24, sharpe_20d, k=8, Stale=12m] | `neural_grn` | **42.84** | **19.89%** (26.85%) | **14.82%** (18.97%) | -32.7% | 86.4% |
| 11 | #143 | PyTorch PIT-VSN/GRN v10 [d=32, downside_safe_60d, k=10, Stale=12m] | `neural_grn` | **42.67** | **24.36%** (29.99%) | **13.0%** (16.4%) | -34.1% | 90.9% |
| 12 | #7 | Weekly (Thu) Dip-Buying Top-5 (5d Losers) | `heuristic` | **42.62** | **25.87%** (29.56%) | **23.08%** (28.85%) | -38.4% | 95.5% |
| 13 | #118 | LIGHTGBM PIT-Ranker v10 [fwd_20d_rank, k=10, W, Stale=12m] | `gbdt_ml` | **42.29** | **17.33%** (24.81%) | **15.4%** (26.48%) | -32.0% | 86.4% |
| 14 | #121 | LIGHTGBM PIT-Ranker v13 [sharpe_20d, k=8, W, Stale=12m] | `gbdt_ml` | **42.01** | **17.37%** (24.03%) | **16.69%** (27.19%) | -32.3% | 90.9% |
| 15 | #124 | LIGHTGBM PIT-Ranker v16 [cascade_sharpe, k=8, W, Stale=12m] | `gbdt_ml` | **41.95** | **17.97%** (25.58%) | **11.53%** (19.27%) | -33.1% | 90.9% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #38 | Premature Sell: Dump All Red Lots (<=0%) After 1 Month (Dip-8) | **-2.76** | 4.77% (14.96%) | 11.67% (25.0%) | -33.0% | 40.9% |
| #19 | 12-1 Momentum Top-1 Single Stock (k=1) | **-0.50** | 7.88% (19.12%) | 12.07% (61.78%) | -41.9% | 54.5% |
| #52 | TSL-15% WITH Never-Sell Compounders [AAPL,MSFT,COST,LLY,BRK-B,LIN,ORLY] | **-0.34** | 8.78% (12.12%) | 4.17% (8.23%) | -11.5% | 9.1% |
| #36 | TSL-18% -> Reinvest into Quality-Mom (12-1 Mom Top-8) | **12.37** | 0.19% (19.92%) | 2.17% (12.3%) | -31.3% | 45.5% |
| #39 | Premature Sell: Dump All Red Lots (<=0%) After 2 Months (Dip-8) | **12.70** | 9.04% (19.31%) | 14.12% (25.66%) | -32.6% | 50.0% |
