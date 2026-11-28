# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 00:53:17
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 120
- **#1 Anomaly-Proof Champion:** Sim #25 — **Calm-50% 12-1 Momentum Top-8** (Score `50.023`, Val Ex-Top2 `21.26%` [Raw `27.42%`], Vault Ex-Top2 `27.5%` [Raw `38.58%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #25 | Calm-50% 12-1 Momentum Top-8 | `heuristic` | **50.02** | **21.26%** (27.42%) | **27.5%** (38.58%) | -34.0% | 95.5% |
| 2 | #120 | HISTGB PIT-Ranker v12 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **49.79** | **23.48%** (28.13%) | **27.72%** (36.94%) | -33.5% | 90.9% |
| 3 | #110 | LIGHTGBM PIT-Ranker v2 [downside_safe_60d, k=12, W, Stale=0m] | `gbdt_ml` | **44.79** | **23.96%** (28.6%) | **24.68%** (29.89%) | -35.1% | 86.4% |
| 4 | #7 | Weekly (Thu) Dip-Buying Top-5 (5d Losers) | `heuristic` | **42.62** | **25.87%** (29.56%) | **23.08%** (28.85%) | -38.4% | 95.5% |
| 5 | #118 | LIGHTGBM PIT-Ranker v10 [fwd_20d_rank, k=10, W, Stale=12m] | `gbdt_ml` | **42.29** | **17.33%** (24.81%) | **15.4%** (26.48%) | -32.0% | 86.4% |
| 6 | #116 | LIGHTGBM PIT-Ranker v8 [sharpe_20d, k=5, W, Stale=12m] | `gbdt_ml` | **41.94** | **18.97%** (25.32%) | **10.7%** (14.93%) | -34.4% | 95.5% |
| 7 | #18 | Single-Stock Gamble: Bottom-1 Weekly Loser (k=1) | `anti_pattern` | **40.38** | **30.64%** (39.32%) | **15.19%** (19.56%) | -37.3% | 90.9% |
| 8 | #89 | RegimeRouter v6 [VIX<23/B200>40%, k=5, Stale=12m] | `regime_switch` | **39.85** | **16.32%** (24.11%) | **14.07%** (27.22%) | -31.7% | 81.8% |
| 9 | #119 | LIGHTGBM PIT-Ranker v11 [cascade_sharpe, k=5, M, Stale=0m] | `gbdt_ml` | **39.54** | **21.94%** (30.26%) | **19.41%** (25.93%) | -40.9% | 95.5% |
| 10 | #79 | WIC Factor Blend v5 (k=6, Stale=0m ±15%) | `wic_macro` | **39.43** | **20.06%** (26.91%) | **23.69%** (32.23%) | -33.3% | 68.2% |
| 11 | #117 | HISTGB PIT-Ranker v9 [fwd_60d_rank, k=8, W, Stale=9m] | `gbdt_ml` | **39.28** | **10.73%** (17.31%) | **16.7%** (21.66%) | -33.3% | 86.4% |
| 12 | #58 | Friday Dip-8 + 12m Stale(±15%) | `sell_science` | **39.09** | **21.39%** (27.16%) | **15.05%** (20.35%) | -35.9% | 90.9% |
| 13 | #114 | HISTGB PIT-Ranker v6 [cascade_sharpe, k=8, W, Stale=0m] | `gbdt_ml` | **38.91** | **23.51%** (27.21%) | **20.94%** (30.57%) | -34.2% | 72.7% |
| 14 | #12 | Daily ($100/d) 1d Dip-Buying Top-5 | `heuristic` | **38.78** | **23.66%** (26.78%) | **25.45%** (29.15%) | -37.5% | 81.8% |
| 15 | #98 | RegimeRouter v15 [VIX<23/B200>45%, k=5, Stale=12m] | `regime_switch` | **38.15** | **17.69%** (24.7%) | **15.67%** (23.98%) | -32.2% | 86.4% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #38 | Premature Sell: Dump All Red Lots (<=0%) After 1 Month (Dip-8) | **-2.76** | 4.77% (14.96%) | 11.67% (25.0%) | -33.0% | 40.9% |
| #19 | 12-1 Momentum Top-1 Single Stock (k=1) | **-0.50** | 7.88% (19.12%) | 12.07% (61.78%) | -41.9% | 54.5% |
| #52 | TSL-15% WITH Never-Sell Compounders [AAPL,MSFT,COST,LLY,BRK-B,LIN,ORLY] | **-0.34** | 8.78% (12.12%) | 4.17% (8.23%) | -11.5% | 9.1% |
| #36 | TSL-18% -> Reinvest into Quality-Mom (12-1 Mom Top-8) | **12.37** | 0.19% (19.92%) | 2.17% (12.3%) | -31.3% | 45.5% |
| #39 | Premature Sell: Dump All Red Lots (<=0%) After 2 Months (Dip-8) | **12.70** | 9.04% (19.31%) | 14.12% (25.66%) | -32.6% | 50.0% |
