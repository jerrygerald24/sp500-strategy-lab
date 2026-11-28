# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 02:28:28
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 1110
- **#1 Anomaly-Proof Champion:** Sim #632 — **Evo-W26.3: #565 [W, k=3, Stale=6m]** (Score `109.059`, Val Ex-Top2 `37.4%` [Raw `113.16%`], Vault Ex-Top2 `57.37%` [Raw `161.85%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #632 | Evo-W26.3: #565 [W, k=3, Stale=6m] | `gbdt_ml` | **109.06** | **37.4%** (113.16%) | **57.37%** (161.85%) | -41.2% | 95.5% |
| 2 | #416 | Evo-W17.7: #336 [D, k=2, Stale=0m] | `neural_grn` | **103.56** | **126.15%** (189.72%) | **44.6%** (84.23%) | -29.2% | 86.4% |
| 3 | #757 | PIT03 Golden-7 Tri-Ensemble [k=6, 42d Bi-Monthly, Keep2.2x, TSL25%] | `ensemble` | **95.35** | **80.82%** (116.09%) | **19.3%** (77.63%) | -26.6% | 86.4% |
| 4 | #1095 | PIT05 Penta-Consensus [Mean-0.30*Std, k=4, 21d Monthly, Keep2.2x, TSL25%] | `ensemble` | **90.06** | **58.7%** (101.28%) | **41.16%** (116.02%) | -43.8% | 95.5% |
| 5 | #755 | PIT03 Golden-7 Tri-Ensemble [k=4, 21d Monthly, Keep2.2x, TSL25%] | `ensemble` | **84.72** | **20.08%** (55.2%) | **38.08%** (69.15%) | -30.7% | 95.5% |
| 6 | #1096 | PIT05 Penta-Consensus [Mean-0.30*Std, k=6, 21d Monthly, Keep2.3x, TSL25%] | `ensemble` | **82.47** | **5.31%** (22.31%) | **60.24%** (105.19%) | -32.2% | 95.5% |
| 7 | #830 | Evo-W34.6: #746 [W, k=3, Stale=18m] | `neural_grn` | **80.02** | **78.11%** (144.19%) | **27.82%** (56.72%) | -21.5% | 50.0% |
| 8 | #1103 | PIT05 Penta-Consensus EX-MEGACAP-9 [No Mag7/AVGO/AMD, k=6, 42d, Keep2.2x, TSL25%] | `ensemble` | **79.55** | **104.58%** (145.59%) | **19.91%** (76.08%) | -43.1% | 95.5% |
| 9 | #376 | PIT-NeuralGRN W15.4: d=32 [downside_safe_60d, k=6, Stale=12m] | `neural_grn` | **79.54** | **83.84%** (112.63%) | **42.69%** (74.7%) | -37.9% | 77.3% |
| 10 | #541 | PIT-ML W22.4: LIGHTGBM [fwd_60d_rank, k=10, Stale=0m] | `gbdt_ml` | **78.87** | **46.79%** (71.28%) | **19.44%** (47.52%) | -30.6% | 90.9% |
| 11 | #756 | PIT03 Golden-7 Tri-Ensemble [k=6, 21d Monthly, Keep2.4x, TSL25%] | `ensemble` | **78.33** | **25.0%** (48.72%) | **21.6%** (47.11%) | -27.5% | 90.9% |
| 12 | #763 | PIT03 EX-MEGACAP-9 Proof: Golden-7 Tri-Ensemble [No Mag7/AVGO/AMD, k=6, 42d] | `ensemble` | **77.93** | **61.97%** (92.38%) | **12.61%** (67.06%) | -26.6% | 86.4% |
| 13 | #737 | Evo-W30.8: #541 [W, k=4, Stale=12m] | `gbdt_ml` | **76.77** | **53.81%** (81.1%) | **14.42%** (41.54%) | -29.6% | 95.5% |
| 14 | #565 | PIT-ML W23.3: LIGHTGBM [downside_safe_60d, k=10, Stale=0m] | `gbdt_ml` | **76.23** | **48.87%** (62.32%) | **30.84%** (60.23%) | -32.1% | 81.8% |
| 15 | #1035 | PIT-NeuralGRN W42.3: d=32 [fwd_60d_rank, k=8, Stale=9m] | `neural_grn` | **74.88** | **48.28%** (82.21%) | **41.66%** (60.66%) | -38.9% | 100.0% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #1093 | 💀 Capital Destroyer W44: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-147.42** | -94.2% (-71.45%) | -89.17% (-51.29%) | -69.9% | 0.0% |
| #653 | 💀 Capital Destroyer W26: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-145.78** | -100.0% (-22.72%) | -77.14% (-52.98%) | -76.7% | 9.1% |
| #998 | 💀 Capital Destroyer W40: Active Weekly Wild-20% Chaser (k=1, 1.0x) | **-138.87** | -100.0% (-66.55%) | -61.05% (-20.78%) | -67.5% | 0.0% |
| #678 | 💀 Capital Destroyer W27: Active Weekly Wild-20% Chaser (k=1, 1.0x) | **-127.75** | -74.38% (-40.68%) | -68.69% (-8.21%) | -88.4% | 22.7% |
| #973 | 💀 Capital Destroyer W39: Active Weekly Wild-20% Chaser (k=2, 1.5x) | **-127.75** | -74.38% (-40.68%) | -68.69% (-8.21%) | -88.4% | 22.7% |
