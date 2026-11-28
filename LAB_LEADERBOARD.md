# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 00:54:19
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 130
- **#1 Anomaly-Proof Champion:** Sim #25 — **Calm-50% 12-1 Momentum Top-8** (Score `50.023`, Val Ex-Top2 `21.26%` [Raw `27.42%`], Vault Ex-Top2 `27.5%` [Raw `38.58%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #25 | Calm-50% 12-1 Momentum Top-8 | `heuristic` | **50.02** | **21.26%** (27.42%) | **27.5%** (38.58%) | -34.0% | 95.5% |
| 2 | #120 | HISTGB PIT-Ranker v12 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **49.79** | **23.48%** (28.13%) | **27.72%** (36.94%) | -33.5% | 90.9% |
| 3 | #110 | LIGHTGBM PIT-Ranker v2 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **44.79** | **23.96%** (28.6%) | **24.68%** (29.89%) | -35.1% | 86.4% |
| 4 | #7 | Weekly (Thu) Dip-Buying Top-5 (5d Losers) | `heuristic` | **42.62** | **25.87%** (29.56%) | **23.08%** (28.85%) | -38.4% | 95.5% |
| 5 | #118 | LIGHTGBM PIT-Ranker v10 [fwd_20d_rank, k=10, W, Stale=12m] | `gbdt_ml` | **42.29** | **17.33%** (24.81%) | **15.4%** (26.48%) | -32.0% | 86.4% |
| 6 | #121 | LIGHTGBM PIT-Ranker v13 [sharpe_20d, k=8, W, Stale=12m] | `gbdt_ml` | **42.01** | **17.37%** (24.03%) | **16.69%** (27.19%) | -32.3% | 90.9% |
| 7 | #124 | LIGHTGBM PIT-Ranker v16 [cascade_sharpe, k=8, W, Stale=12m] | `gbdt_ml` | **41.95** | **17.97%** (25.58%) | **11.53%** (19.27%) | -33.1% | 90.9% |
| 8 | #116 | LIGHTGBM PIT-Ranker v8 [sharpe_20d, k=5, W, Stale=12m] | `gbdt_ml` | **41.94** | **18.97%** (25.32%) | **10.7%** (14.93%) | -34.4% | 95.5% |
| 9 | #127 | LIGHTGBM PIT-Ranker v19 [fwd_60d_rank, k=12, W, Stale=9m] | `gbdt_ml` | **41.76** | **13.88%** (23.54%) | **26.78%** (36.51%) | -31.5% | 86.4% |
| 10 | #129 | HISTGB PIT-Ranker v21 [cascade_sharpe, k=5, M, Stale=9m] | `gbdt_ml` | **41.64** | **12.05%** (20.28%) | **16.62%** (27.29%) | -32.8% | 90.9% |
| 11 | #18 | Single-Stock Gamble: Bottom-1 Weekly Loser (k=1) | `anti_pattern` | **40.38** | **30.64%** (39.32%) | **15.19%** (19.56%) | -37.3% | 90.9% |
| 12 | #125 | LIGHTGBM PIT-Ranker v17 [downside_safe_60d, k=7, W, Stale=0m] | `gbdt_ml` | **40.16** | **23.36%** (32.35%) | **13.7%** (19.74%) | -38.8% | 95.5% |
| 13 | #128 | LIGHTGBM PIT-Ranker v20 [fwd_20d_rank, k=12, W, Stale=12m] | `gbdt_ml` | **39.89** | **18.01%** (24.84%) | **16.68%** (26.43%) | -31.8% | 86.4% |
| 14 | #89 | RegimeRouter v6 [VIX<23/B200>40%, k=5, Stale=12m] | `regime_switch` | **39.85** | **16.32%** (24.11%) | **14.07%** (27.22%) | -31.7% | 81.8% |
| 15 | #119 | LIGHTGBM PIT-Ranker v11 [cascade_sharpe, k=5, M, Stale=0m] | `gbdt_ml` | **39.54** | **21.94%** (30.26%) | **19.41%** (25.93%) | -40.9% | 95.5% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #38 | Premature Sell: Dump All Red Lots (<=0%) After 1 Month (Dip-8) | **-2.76** | 4.77% (14.96%) | 11.67% (25.0%) | -33.0% | 40.9% |
| #19 | 12-1 Momentum Top-1 Single Stock (k=1) | **-0.50** | 7.88% (19.12%) | 12.07% (61.78%) | -41.9% | 54.5% |
| #52 | TSL-15% WITH Never-Sell Compounders [AAPL,MSFT,COST,LLY,BRK-B,LIN,ORLY] | **-0.34** | 8.78% (12.12%) | 4.17% (8.23%) | -11.5% | 9.1% |
| #36 | TSL-18% -> Reinvest into Quality-Mom (12-1 Mom Top-8) | **12.37** | 0.19% (19.92%) | 2.17% (12.3%) | -31.3% | 45.5% |
| #39 | Premature Sell: Dump All Red Lots (<=0%) After 2 Months (Dip-8) | **12.70** | 9.04% (19.31%) | 14.12% (25.66%) | -32.6% | 50.0% |
