# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 01:48:19
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 774
- **#1 Anomaly-Proof Champion:** Sim #632 — **Evo-W26.3: #565 [W, k=3, Stale=6m]** (Score `109.059`, Val Ex-Top2 `37.4%` [Raw `113.16%`], Vault Ex-Top2 `57.37%` [Raw `161.85%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #632 | Evo-W26.3: #565 [W, k=3, Stale=6m] | `gbdt_ml` | **109.06** | **37.4%** (113.16%) | **57.37%** (161.85%) | -41.2% | 95.5% |
| 2 | #416 | Evo-W17.7: #336 [D, k=2, Stale=0m] | `neural_grn` | **103.56** | **126.15%** (189.72%) | **44.6%** (84.23%) | -29.2% | 86.4% |
| 3 | #757 | PIT03 Golden-7 Tri-Ensemble [k=6, 42d Bi-Monthly, Keep2.2x, TSL25%] | `ensemble` | **95.35** | **80.82%** (116.09%) | **19.3%** (77.63%) | -26.6% | 86.4% |
| 4 | #755 | PIT03 Golden-7 Tri-Ensemble [k=4, 21d Monthly, Keep2.2x, TSL25%] | `ensemble` | **84.72** | **20.08%** (55.2%) | **38.08%** (69.15%) | -30.7% | 95.5% |
| 5 | #376 | PIT-NeuralGRN W15.4: d=32 [downside_safe_60d, k=6, Stale=12m] | `neural_grn` | **79.54** | **83.84%** (112.63%) | **42.69%** (74.7%) | -37.9% | 77.3% |
| 6 | #541 | PIT-ML W22.4: LIGHTGBM [fwd_60d_rank, k=10, Stale=0m] | `gbdt_ml` | **78.87** | **46.79%** (71.28%) | **19.44%** (47.52%) | -30.6% | 90.9% |
| 7 | #756 | PIT03 Golden-7 Tri-Ensemble [k=6, 21d Monthly, Keep2.4x, TSL25%] | `ensemble` | **78.33** | **25.0%** (48.72%) | **21.6%** (47.11%) | -27.5% | 90.9% |
| 8 | #763 | PIT03 EX-MEGACAP-9 Proof: Golden-7 Tri-Ensemble [No Mag7/AVGO/AMD, k=6, 42d] | `ensemble` | **77.93** | **61.97%** (92.38%) | **12.61%** (67.06%) | -26.6% | 86.4% |
| 9 | #737 | Evo-W30.8: #541 [W, k=4, Stale=12m] | `gbdt_ml` | **76.77** | **53.81%** (81.1%) | **14.42%** (41.54%) | -29.6% | 95.5% |
| 10 | #565 | PIT-ML W23.3: LIGHTGBM [downside_safe_60d, k=10, Stale=0m] | `gbdt_ml` | **76.23** | **48.87%** (62.32%) | **30.84%** (60.23%) | -32.1% | 81.8% |
| 11 | #743 | PIT-NeuralGRN W30.1: d=32 [fwd_60d_rank, k=6, Stale=12m] | `neural_grn` | **72.68** | **77.77%** (109.56%) | **42.03%** (60.87%) | -30.7% | 54.5% |
| 12 | #634 | Evo-W26.5: #541 [W, k=4, Stale=0m] | `gbdt_ml` | **72.12** | **40.5%** (64.5%) | **50.5%** (70.57%) | -35.2% | 81.8% |
| 13 | #451 | PIT-NeuralGRN W18.4: d=32 [fwd_60d_rank, k=8, Stale=12m] | `neural_grn` | **64.80** | **82.8%** (112.96%) | **35.28%** (49.83%) | -37.6% | 54.5% |
| 14 | #664 | PIT-ML W27.2: LIGHTGBM [fwd_60d_rank, k=8, Stale=0m] | `gbdt_ml` | **62.41** | **23.48%** (39.58%) | **45.97%** (76.77%) | -43.8% | 90.9% |
| 15 | #746 | PIT-NeuralGRN W30.4: d=24 [fwd_60d_rank, k=12, Stale=12m] | `neural_grn` | **61.84** | **84.75%** (111.16%) | **-6.83%** (16.46%) | -39.3% | 90.9% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #653 | 💀 Capital Destroyer W26: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-145.78** | -100.0% (-22.72%) | -77.14% (-52.98%) | -76.7% | 9.1% |
| #678 | 💀 Capital Destroyer W27: Active Weekly Wild-20% Chaser (k=1, 1.0x) | **-127.75** | -74.38% (-40.68%) | -68.69% (-8.21%) | -88.4% | 22.7% |
| #358 | 💀 Capital Destroyer W14: Active Weekly Wild-20% Chaser (k=3, 1.5x) | **-120.75** | -74.67% (-37.68%) | -89.02% (-17.36%) | -63.5% | 0.0% |
| #231 | 💀 Leveraged 1.6x Weekly Wild-20% FOMO Chaser (k=2) | **-119.51** | -100.0% (32.4%) | -76.67% (-54.39%) | -69.3% | 27.3% |
| #728 | 💀 Capital Destroyer W29: Active Weekly Wild-20% Chaser (k=3, 1.0x) | **-112.81** | -81.0% (-33.99%) | -81.35% (-29.03%) | -52.6% | 13.6% |
