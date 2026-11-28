# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 00:51:30
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 90
- **#1 Anomaly-Proof Champion:** Sim #25 — **Calm-50% 12-1 Momentum Top-8** (Score `50.023`, Val Ex-Top2 `21.26%` [Raw `27.42%`], Vault Ex-Top2 `27.5%` [Raw `38.58%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #25 | Calm-50% 12-1 Momentum Top-8 | `heuristic` | **50.02** | **21.26%** (27.42%) | **27.5%** (38.58%) | -34.0% | 95.5% |
| 2 | #7 | Weekly (Thu) Dip-Buying Top-5 (5d Losers) | `heuristic` | **42.62** | **25.87%** (29.56%) | **23.08%** (28.85%) | -38.4% | 95.5% |
| 3 | #18 | Single-Stock Gamble: Bottom-1 Weekly Loser (k=1) | `anti_pattern` | **40.38** | **30.64%** (39.32%) | **15.19%** (19.56%) | -37.3% | 90.9% |
| 4 | #89 | RegimeRouter v6 [VIX<23/B200>40%, k=5, Stale=12m] | `regime_switch` | **39.85** | **16.32%** (24.11%) | **14.07%** (27.22%) | -31.7% | 81.8% |
| 5 | #79 | WIC Factor Blend v5 (k=6, Stale=0m ±15%) | `wic_macro` | **39.43** | **20.06%** (26.91%) | **23.69%** (32.23%) | -33.3% | 68.2% |
| 6 | #58 | Friday Dip-8 + 12m Stale(±15%) | `sell_science` | **39.09** | **21.39%** (27.16%) | **15.05%** (20.35%) | -35.9% | 90.9% |
| 7 | #12 | Daily ($100/d) 1d Dip-Buying Top-5 | `heuristic` | **38.78** | **23.66%** (26.78%) | **25.45%** (29.15%) | -37.5% | 81.8% |
| 8 | #13 | Daily ($100/d) 1d Momentum Top-5 | `heuristic` | **38.14** | **22.91%** (25.99%) | **26.33%** (32.49%) | -36.8% | 77.3% |
| 9 | #48 | Stale Flat Rotation: 12m (±20%) on Mom Top-8 | `sell_science` | **38.01** | **16.99%** (25.02%) | **10.22%** (24.84%) | -31.8% | 81.8% |
| 10 | #4 | Weekly (Mon) Dip-Buying Top-5 (5d Losers) | `heuristic` | **37.99** | **25.44%** (29.64%) | **22.95%** (26.15%) | -38.2% | 81.8% |
| 11 | #9 | Weekly (Mon) Momentum Top-5 (5d Gainers) | `heuristic` | **37.91** | **23.58%** (27.25%) | **26.99%** (36.76%) | -36.3% | 72.7% |
| 12 | #8 | Weekly (Fri) Dip-Buying Top-5 (5d Losers) | `heuristic` | **37.51** | **25.27%** (29.42%) | **22.02%** (27.32%) | -39.4% | 86.4% |
| 13 | #23 | Quality Sharpe-6m Top-8 (k=8) | `heuristic` | **37.35** | **20.2%** (25.4%) | **25.2%** (36.02%) | -32.9% | 63.6% |
| 14 | #72 | WIC Compounder Momentum + Durability (k=10, Monthly) + 12m Stale(±18%) | `wic_macro` | **36.93** | **17.14%** (23.9%) | **13.0%** (23.5%) | -31.9% | 77.3% |
| 15 | #66 | 💀 Overextended Blow-Off Chaser (>30% Above SMA200 + Top 5d Surge, k=3) | `anti_pattern` | **36.82** | **19.59%** (23.93%) | **27.96%** (44.1%) | -36.7% | 72.7% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #38 | Premature Sell: Dump All Red Lots (<=0%) After 1 Month (Dip-8) | **-2.76** | 4.77% (14.96%) | 11.67% (25.0%) | -33.0% | 40.9% |
| #19 | 12-1 Momentum Top-1 Single Stock (k=1) | **-0.50** | 7.88% (19.12%) | 12.07% (61.78%) | -41.9% | 54.5% |
| #52 | TSL-15% WITH Never-Sell Compounders [AAPL,MSFT,COST,LLY,BRK-B,LIN,ORLY] | **-0.34** | 8.78% (12.12%) | 4.17% (8.23%) | -11.5% | 9.1% |
| #36 | TSL-18% -> Reinvest into Quality-Mom (12-1 Mom Top-8) | **12.37** | 0.19% (19.92%) | 2.17% (12.3%) | -31.3% | 45.5% |
| #39 | Premature Sell: Dump All Red Lots (<=0%) After 2 Months (Dip-8) | **12.70** | 9.04% (19.31%) | 14.12% (25.66%) | -32.6% | 50.0% |
