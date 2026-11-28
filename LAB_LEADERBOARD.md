# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 01:08:52
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 230
- **#1 Anomaly-Proof Champion:** Sim #219 — **PIT-ML W9.3: LIGHTGBM [fwd_60d_rank, k=8, Stale=0m]** (Score `52.751`, Val Ex-Top2 `24.08%` [Raw `29.8%`], Vault Ex-Top2 `30.09%` [Raw `39.34%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #219 | PIT-ML W9.3: LIGHTGBM [fwd_60d_rank, k=8, Stale=0m] | `gbdt_ml` | **52.75** | **24.08%** (29.8%) | **30.09%** (39.34%) | -34.0% | 95.5% |
| 2 | #25 | Calm-50% 12-1 Momentum Top-8 | `heuristic` | **50.02** | **21.26%** (27.42%) | **27.5%** (38.58%) | -34.0% | 95.5% |
| 3 | #120 | HISTGB PIT-Ranker v12 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **49.79** | **23.48%** (28.13%) | **27.72%** (36.94%) | -33.5% | 90.9% |
| 4 | #140 | PyTorch PIT-VSN/GRN v7 [d=48, sharpe_20d, k=12, Stale=0m] | `neural_grn` | **49.43** | **24.25%** (28.49%) | **26.53%** (34.36%) | -34.0% | 90.9% |
| 5 | #170 | PIT-ML W7.4: LIGHTGBM [downside_safe_60d, k=12, Stale=0m] | `gbdt_ml` | **48.58** | **22.12%** (27.06%) | **28.36%** (36.16%) | -35.9% | 95.5% |
| 6 | #139 | PyTorch PIT-VSN/GRN v6 [d=32, downside_safe_60d, k=10, Stale=0m] | `neural_grn` | **47.34** | **24.82%** (28.19%) | **23.27%** (28.56%) | -36.7% | 100.0% |
| 7 | #217 | PIT-ML W9.1: HISTGB [downside_safe_60d, k=12, Stale=0m] | `gbdt_ml` | **46.77** | **24.1%** (28.51%) | **27.14%** (33.28%) | -33.9% | 81.8% |
| 8 | #146 | PyTorch PIT-VSN/GRN v13 [d=16, cascade_sharpe, k=10, Stale=0m] | `neural_grn` | **46.24** | **23.47%** (28.16%) | **24.93%** (33.43%) | -33.8% | 86.4% |
| 9 | #137 | PyTorch PIT-VSN/GRN v4 [d=16, fwd_60d_rank, k=7, Stale=12m] | `neural_grn` | **45.09** | **22.08%** (28.1%) | **15.57%** (21.5%) | -34.8% | 100.0% |
| 10 | #110 | LIGHTGBM PIT-Ranker v2 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **44.79** | **23.96%** (28.6%) | **24.68%** (29.89%) | -35.1% | 86.4% |
| 11 | #188 | Evo-W8.5: #137 [W, k=5, Stale=18m] | `neural_grn` | **43.99** | **23.12%** (28.33%) | **21.13%** (24.5%) | -35.6% | 95.5% |
| 12 | #221 | PIT-ML W9.5: LIGHTGBM [cascade_sharpe, k=6, Stale=0m] | `gbdt_ml` | **43.90** | **23.85%** (31.01%) | **21.74%** (28.34%) | -36.9% | 90.9% |
| 13 | #148 | PyTorch PIT-VSN/GRN v15 [d=48, sharpe_20d, k=8, Stale=0m] | `neural_grn` | **43.26** | **24.8%** (28.25%) | **22.82%** (29.51%) | -34.6% | 81.8% |
| 14 | #132 | HISTGB PIT-Ranker v24 [fwd_60d_rank, k=5, W, Stale=12m] | `gbdt_ml` | **43.17** | **14.02%** (24.73%) | **23.1%** (32.78%) | -30.9% | 90.9% |
| 15 | #136 | PyTorch PIT-VSN/GRN v3 [d=24, sharpe_20d, k=8, Stale=12m] | `neural_grn` | **42.84** | **19.89%** (26.85%) | **14.82%** (18.97%) | -32.7% | 86.4% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #230 | 💀 Active Weekly Wild-20% 1d FOMO Chaser (k=2, Full Weekly Rebal) | **-54.69** | -38.28% (55.21%) | -51.2% (-33.6%) | -47.4% | 31.8% |
| #166 | Evo-W7.8: #156 [W, k=12, Stale=6m] | **-3.23** | 7.32% (26.88%) | 1.16% (37.61%) | -33.9% | 45.5% |
| #38 | Premature Sell: Dump All Red Lots (<=0%) After 1 Month (Dip-8) | **-2.76** | 4.77% (14.96%) | 11.67% (25.0%) | -33.0% | 40.9% |
| #19 | 12-1 Momentum Top-1 Single Stock (k=1) | **-0.50** | 7.88% (19.12%) | 12.07% (61.78%) | -41.9% | 54.5% |
| #52 | TSL-15% WITH Never-Sell Compounders [AAPL,MSFT,COST,LLY,BRK-B,LIN,ORLY] | **-0.34** | 8.78% (12.12%) | 4.17% (8.23%) | -11.5% | 9.1% |
