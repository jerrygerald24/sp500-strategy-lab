# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 05:13:55
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 1870
- **#1 Anomaly-Proof Champion:** Sim #1766 — **PIT12 #1641 TSL-22% Sensitivity [Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL22%]** (Score `122.971`, Val Ex-Top2 `38.24%` [Raw `73.93%`], Vault Ex-Top2 `75.79%` [Raw `159.19%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #1766 | PIT12 #1641 TSL-22% Sensitivity [Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL22%] | `ensemble` | **122.97** | **38.24%** (73.93%) | **75.79%** (159.19%) | -21.5% | 95.5% |
| 2 | #1117 | Evo-W46.7: #632 [W, k=3, Stale=6m] | `gbdt_ml` | **116.71** | **82.94%** (114.68%) | **50.53%** (110.42%) | -35.4% | 95.5% |
| 3 | #1641 | PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **114.73** | **53.02%** (90.04%) | **64.64%** (143.26%) | -22.8% | 100.0% |
| 4 | #1757 | PIT12 Championship Hepta [Mean-0.36*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **113.86** | **28.17%** (64.63%) | **77.71%** (162.79%) | -22.2% | 100.0% |
| 5 | #1768 | PIT12 Championship Hepta EX-MEGACAP-9 [Mean-0.38*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **112.94** | **42.01%** (80.48%) | **68.93%** (147.21%) | -22.3% | 95.5% |
| 6 | #1653 | PIT11 Orthogonal Hepta EX-MEGACAP-9 [No Mag7/AVGO/AMD, 0-Lag 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **112.07** | **65.19%** (103.36%) | **51.59%** (122.91%) | -22.0% | 100.0% |
| 7 | #1649 | PIT11 Orthogonal Hybrid PoE+Consensus [Hexa+#1624, 0-Lag 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **110.98** | **38.97%** (75.39%) | **62.92%** (141.3%) | -21.8% | 100.0% |
| 8 | #1468 | PIT09 Hexa-Consensus Sweet-Spot [Mean-0.30*Std, 0-Lag Mon 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **110.11** | **51.71%** (84.27%) | **59.11%** (140.61%) | -25.0% | 100.0% |
| 9 | #632 | Evo-W26.3: #565 [W, k=3, Stale=6m] | `gbdt_ml` | **109.06** | **37.4%** (113.16%) | **57.37%** (161.85%) | -41.2% | 95.5% |
| 10 | #1764 | PIT12 Multi-Scale Octa-Consensus [8 WIC Champs, Mean-0.34*Std, 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **106.88** | **46.28%** (82.46%) | **61.38%** (138.22%) | -21.9% | 100.0% |
| 11 | #1767 | PIT12 #1641 TSL-28% Sensitivity [Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL28%] | `ensemble` | **105.90** | **51.62%** (88.72%) | **58.89%** (135.72%) | -24.7% | 100.0% |
| 12 | #416 | Evo-W17.7: #336 [D, k=2, Stale=0m] | `neural_grn` | **103.56** | **126.15%** (189.72%) | **44.6%** (84.23%) | -29.2% | 86.4% |
| 13 | #1642 | PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.22*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%] | `ensemble` | **102.58** | **39.83%** (73.63%) | **51.59%** (130.82%) | -22.8% | 95.5% |
| 14 | #1765 | PIT12 Multi-Scale Octa-Consensus EX-MEGACAP-9 [No Mag7/AVGO/AMD, 42d, k=5, TSL25%] | `ensemble` | **102.44** | **56.44%** (93.16%) | **45.2%** (115.29%) | -22.0% | 100.0% |
| 15 | #1277 | PIT07 Hexa-Consensus [6 WIC Champs, Mean-0.30*Std, Fri, k=3, 21d, Keep2.0x, TSL25%] | `ensemble` | **102.35** | **49.95%** (104.08%) | **80.29%** (161.36%) | -43.5% | 100.0% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #1134 | 💀 Capital Destroyer W46: Active Weekly Wild-20% Chaser (k=1, 1.0x) | **-158.72** | -100.0% (-59.56%) | -100.0% (-50.35%) | -72.1% | 13.6% |
| #1844 | 💀 Capital Destroyer W77: Active Weekly Wild-20% Chaser (k=1, 1.5x) | **-158.72** | -100.0% (-59.56%) | -100.0% (-50.35%) | -72.1% | 13.6% |
| #1093 | 💀 Capital Destroyer W44: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-147.42** | -94.2% (-71.45%) | -89.17% (-51.29%) | -69.9% | 0.0% |
| #1366 | 💀 Capital Destroyer W56: Active Weekly Wild-20% Chaser (k=3, 1.5x) | **-147.42** | -94.2% (-71.45%) | -89.17% (-51.29%) | -69.9% | 0.0% |
| #653 | 💀 Capital Destroyer W26: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-145.78** | -100.0% (-22.72%) | -77.14% (-52.98%) | -76.7% | 9.1% |
