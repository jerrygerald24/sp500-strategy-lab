# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 03:48:44
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 1474
- **#1 Anomaly-Proof Champion:** Sim #1117 — **Evo-W46.7: #632 [W, k=3, Stale=6m]** (Score `116.713`, Val Ex-Top2 `82.94%` [Raw `114.68%`], Vault Ex-Top2 `50.53%` [Raw `110.42%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #1117 | Evo-W46.7: #632 [W, k=3, Stale=6m] | `gbdt_ml` | **116.71** | **82.94%** (114.68%) | **50.53%** (110.42%) | -35.4% | 95.5% |
| 2 | #1468 | PIT09 Hexa-Consensus Sweet-Spot [Mean-0.30*Std, 0-Lag Mon 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **110.11** | **51.71%** (84.27%) | **59.11%** (140.61%) | -25.0% | 100.0% |
| 3 | #632 | Evo-W26.3: #565 [W, k=3, Stale=6m] | `gbdt_ml` | **109.06** | **37.4%** (113.16%) | **57.37%** (161.85%) | -41.2% | 95.5% |
| 4 | #416 | Evo-W17.7: #336 [D, k=2, Stale=0m] | `neural_grn` | **103.56** | **126.15%** (189.72%) | **44.6%** (84.23%) | -29.2% | 86.4% |
| 5 | #1277 | PIT07 Hexa-Consensus [6 WIC Champs, Mean-0.30*Std, Fri, k=3, 21d, Keep2.0x, TSL25%] | `ensemble` | **102.35** | **49.95%** (104.08%) | **80.29%** (161.36%) | -43.5% | 100.0% |
| 6 | #1281 | PIT07 Hexa-Consensus [6 WIC Champs, Mean-0.30*Std, Fri, k=6, 42d, Keep2.2x, TSL25%] | `ensemble` | **102.05** | **49.18%** (74.36%) | **52.3%** (114.46%) | -21.3% | 95.5% |
| 7 | #1287 | PIT07 Buffered #1117 Upgrade [Golden-7 WIC LGBM, Fri, k=4, 21d, Keep2.0x, TSL25%] | `gbdt_ml` | **99.39** | **46.29%** (69.3%) | **45.63%** (127.66%) | -37.6% | 95.5% |
| 8 | #1465 | PIT09 Hybrid PoE+Consensus Hexa [0-Lag Mon 31d, k=4, Keep2.0x, TSL25%] | `ensemble` | **98.57** | **26.29%** (63.9%) | **73.28%** (131.93%) | -30.9% | 95.5% |
| 9 | #1464 | PIT09 Hybrid PoE+Consensus Hexa [0-Lag Mon 21d, k=3, Keep1.8x, TSL25%] | `ensemble` | **98.18** | **33.46%** (75.89%) | **79.24%** (151.79%) | -38.9% | 100.0% |
| 10 | #1257 | Evo-W52.6: #830 [W, k=8, Stale=6m] | `neural_grn` | **97.39** | **126.49%** (187.01%) | **34.84%** (58.24%) | -38.5% | 77.3% |
| 11 | #1378 | PIT08 Exact-4w-Fri #1117 [Golden-7 WIC LGBM, True 4w-Fri 19d, k=3, Keep1.8x, TSL25%] | `gbdt_ml` | **95.37** | **90.95%** (141.75%) | **13.46%** (55.04%) | -41.3% | 95.5% |
| 12 | #757 | PIT03 Golden-7 Tri-Ensemble [k=6, 42d Bi-Monthly, Keep2.2x, TSL25%] | `ensemble` | **95.35** | **80.82%** (116.09%) | **19.3%** (77.63%) | -26.6% | 86.4% |
| 13 | #1095 | PIT05 Penta-Consensus [Mean-0.30*Std, k=4, 21d Monthly, Keep2.2x, TSL25%] | `ensemble` | **90.06** | **58.7%** (101.28%) | **41.16%** (116.02%) | -43.8% | 95.5% |
| 14 | #1469 | PIT09 Hexa-Consensus Sweet-Spot [Mean-0.30*Std, 0-Lag Mon 31d, k=5, Keep2.2x, TSL25%] | `ensemble` | **89.54** | **48.02%** (80.41%) | **44.57%** (89.65%) | -28.5% | 86.4% |
| 15 | #1288 | PIT07 Buffered #1117 Diversified [Golden-7 WIC LGBM, Fri, k=6, 21d, Keep2.2x, TSL25%] | `gbdt_ml` | **89.52** | **49.54%** (65.89%) | **39.85%** (92.12%) | -36.8% | 90.9% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #1134 | 💀 Capital Destroyer W46: Active Weekly Wild-20% Chaser (k=1, 1.0x) | **-158.72** | -100.0% (-59.56%) | -100.0% (-50.35%) | -72.1% | 13.6% |
| #1093 | 💀 Capital Destroyer W44: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-147.42** | -94.2% (-71.45%) | -89.17% (-51.29%) | -69.9% | 0.0% |
| #1366 | 💀 Capital Destroyer W56: Active Weekly Wild-20% Chaser (k=3, 1.5x) | **-147.42** | -94.2% (-71.45%) | -89.17% (-51.29%) | -69.9% | 0.0% |
| #653 | 💀 Capital Destroyer W26: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-145.78** | -100.0% (-22.72%) | -77.14% (-52.98%) | -76.7% | 9.1% |
| #1159 | 💀 Capital Destroyer W47: Active Weekly Wild-20% Chaser (k=1, 1.5x) | **-145.78** | -100.0% (-22.72%) | -77.14% (-52.98%) | -76.7% | 9.1% |
