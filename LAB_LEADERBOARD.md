# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 00:49:14
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 30
- **#1 Anomaly-Proof Champion:** Sim #25 — **Calm-50% 12-1 Momentum Top-8** (Score `50.023`, Val Ex-Top2 `21.26%` [Raw `27.42%`], Vault Ex-Top2 `27.5%` [Raw `38.58%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #25 | Calm-50% 12-1 Momentum Top-8 | `heuristic` | **50.02** | **21.26%** (27.42%) | **27.5%** (38.58%) | -34.0% | 95.5% |
| 2 | #7 | Weekly (Thu) Dip-Buying Top-5 (5d Losers) | `heuristic` | **42.62** | **25.87%** (29.56%) | **23.08%** (28.85%) | -38.4% | 95.5% |
| 3 | #18 | Single-Stock Gamble: Bottom-1 Weekly Loser (k=1) | `anti_pattern` | **40.38** | **30.64%** (39.32%) | **15.19%** (19.56%) | -37.3% | 90.9% |
| 4 | #12 | Daily ($100/d) 1d Dip-Buying Top-5 | `heuristic` | **38.78** | **23.66%** (26.78%) | **25.45%** (29.15%) | -37.5% | 81.8% |
| 5 | #13 | Daily ($100/d) 1d Momentum Top-5 | `heuristic` | **38.14** | **22.91%** (25.99%) | **26.33%** (32.49%) | -36.8% | 77.3% |
| 6 | #4 | Weekly (Mon) Dip-Buying Top-5 (5d Losers) | `heuristic` | **37.99** | **25.44%** (29.64%) | **22.95%** (26.15%) | -38.2% | 81.8% |
| 7 | #9 | Weekly (Mon) Momentum Top-5 (5d Gainers) | `heuristic` | **37.91** | **23.58%** (27.25%) | **26.99%** (36.76%) | -36.3% | 72.7% |
| 8 | #8 | Weekly (Fri) Dip-Buying Top-5 (5d Losers) | `heuristic` | **37.51** | **25.27%** (29.42%) | **22.02%** (27.32%) | -39.4% | 86.4% |
| 9 | #23 | Quality Sharpe-6m Top-8 (k=8) | `heuristic` | **37.35** | **20.2%** (25.4%) | **25.2%** (36.02%) | -32.9% | 63.6% |
| 10 | #11 | Weekly (Fri) Momentum Top-5 (5d Gainers) | `heuristic` | **36.67** | **22.09%** (26.03%) | **25.77%** (33.76%) | -36.5% | 72.7% |
| 11 | #6 | Weekly (Wed) Dip-Buying Top-5 (5d Losers) | `heuristic` | **36.59** | **23.58%** (27.35%) | **22.24%** (25.95%) | -38.2% | 81.8% |
| 12 | #5 | Weekly (Tue) Dip-Buying Top-5 (5d Losers) | `heuristic` | **35.02** | **23.21%** (26.4%) | **21.1%** (23.72%) | -38.8% | 81.8% |
| 13 | #3 | PIT S&P 500 Equal-Weight (Monthly $2094/mo) | `baseline` | **34.36** | **22.89%** (24.11%) | **26.61%** (28.49%) | -36.4% | 63.6% |
| 14 | #27 | Weekly Dip Top-8 [Excl: NVDA, AMD, AVGO, LLY, TSLA] | `heuristic` | **34.02** | **23.44%** (26.85%) | **21.75%** (26.25%) | -38.0% | 72.7% |
| 15 | #10 | Weekly (Wed) Momentum Top-5 (5d Gainers) | `heuristic` | **33.66** | **19.86%** (23.36%) | **26.6%** (35.85%) | -37.2% | 68.2% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #19 | 12-1 Momentum Top-1 Single Stock (k=1) | **-0.50** | 7.88% (19.12%) | 12.07% (61.78%) | -41.9% | 54.5% |
| #1 | PIT S&P 500 Equal-Weight Benchmark (Weekly Mon) | **14.72** | 22.49% (23.7%) | 26.5% (28.37%) | -35.7% | 0.0% |
| #30 | TSL-8% -> Park in Cash (12-1 Mom Top-8) | **17.76** | 7.85% (8.36%) | 4.74% (5.38%) | -3.7% | 9.1% |
| #20 | 12-1 Momentum Top-5 (k=5) | **19.82** | 16.53% (24.65%) | 14.35% (40.92%) | -35.7% | 63.6% |
| #2 | PIT S&P 500 Equal-Weight (Daily $100/d) | **20.12** | 22.32% (23.52%) | 26.39% (28.25%) | -35.9% | 18.2% |
