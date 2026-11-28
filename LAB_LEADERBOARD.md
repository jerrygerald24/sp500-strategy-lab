# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)

- **Updated:** 2026-11-28 01:45:22
- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)
- **Total Simulations Completed:** 730
- **#1 Anomaly-Proof Champion:** Sim #632 — **Evo-W26.3: #565 [W, k=3, Stale=6m]** (Score `109.059`, Val Ex-Top2 `37.4%` [Raw `113.16%`], Vault Ex-Top2 `57.37%` [Raw `161.85%`], 5-Yr Win `95.5%`)

## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #632 | Evo-W26.3: #565 [W, k=3, Stale=6m] | `gbdt_ml` | **109.06** | **37.4%** (113.16%) | **57.37%** (161.85%) | -41.2% | 95.5% |
| 2 | #416 | Evo-W17.7: #336 [D, k=2, Stale=0m] | `neural_grn` | **103.56** | **126.15%** (189.72%) | **44.6%** (84.23%) | -29.2% | 86.4% |
| 3 | #376 | PIT-NeuralGRN W15.4: d=32 [downside_safe_60d, k=6, Stale=12m] | `neural_grn` | **79.54** | **83.84%** (112.63%) | **42.69%** (74.7%) | -37.9% | 77.3% |
| 4 | #541 | PIT-ML W22.4: LIGHTGBM [fwd_60d_rank, k=10, Stale=0m] | `gbdt_ml` | **78.87** | **46.79%** (71.28%) | **19.44%** (47.52%) | -30.6% | 90.9% |
| 5 | #565 | PIT-ML W23.3: LIGHTGBM [downside_safe_60d, k=10, Stale=0m] | `gbdt_ml` | **76.23** | **48.87%** (62.32%) | **30.84%** (60.23%) | -32.1% | 81.8% |
| 6 | #634 | Evo-W26.5: #541 [W, k=4, Stale=0m] | `gbdt_ml` | **72.12** | **40.5%** (64.5%) | **50.5%** (70.57%) | -35.2% | 81.8% |
| 7 | #451 | PIT-NeuralGRN W18.4: d=32 [fwd_60d_rank, k=8, Stale=12m] | `neural_grn` | **64.80** | **82.8%** (112.96%) | **35.28%** (49.83%) | -37.6% | 54.5% |
| 8 | #664 | PIT-ML W27.2: LIGHTGBM [fwd_60d_rank, k=8, Stale=0m] | `gbdt_ml` | **62.41** | **23.48%** (39.58%) | **45.97%** (76.77%) | -43.8% | 90.9% |
| 9 | #590 | PIT-ML W24.3: LIGHTGBM [fwd_20d_rank, k=12, Stale=0m] | `gbdt_ml` | **60.75** | **45.72%** (61.71%) | **12.87%** (25.23%) | -34.9% | 90.9% |
| 10 | #501 | PIT-NeuralGRN W20.4: d=48 [fwd_60d_rank, k=10, Stale=9m] | `neural_grn` | **60.01** | **67.74%** (84.35%) | **25.24%** (36.16%) | -36.0% | 68.2% |
| 11 | #488 | Evo-W20.4: #342 [W, k=8, Stale=12m] | `neural_grn` | **59.05** | **109.57%** (149.42%) | **-12.82%** (14.29%) | -40.9% | 81.8% |
| 12 | #471 | PIT-ML W19.4: LIGHTGBM [fwd_60d_rank, k=10, Stale=0m] | `gbdt_ml` | **58.26** | **51.31%** (75.11%) | **12.1%** (23.7%) | -43.8% | 95.5% |
| 13 | #298 | PIT-NeuralGRN W12.1: d=16 [downside_safe_60d, k=12, Stale=12m] | `neural_grn` | **57.76** | **35.5%** (53.59%) | **24.77%** (47.98%) | -29.2% | 68.2% |
| 14 | #645 | PIT-NeuralGRN W26.3: d=32 [fwd_60d_rank, k=10, Stale=9m] | `neural_grn` | **57.46** | **53.31%** (70.28%) | **21.05%** (45.59%) | -34.1% | 63.6% |
| 15 | #607 | Evo-W25.3: #541 [W, k=10, Stale=18m] | `gbdt_ml` | **56.73** | **22.64%** (79.39%) | **18.9%** (47.51%) | -25.8% | 100.0% |

## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')

| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |
|---:|---|---:|---:|---:|---:|---:|
| #653 | 💀 Capital Destroyer W26: Active Weekly Wild-20% Chaser (k=2, 1.0x) | **-145.78** | -100.0% (-22.72%) | -77.14% (-52.98%) | -76.7% | 9.1% |
| #678 | 💀 Capital Destroyer W27: Active Weekly Wild-20% Chaser (k=1, 1.0x) | **-127.75** | -74.38% (-40.68%) | -68.69% (-8.21%) | -88.4% | 22.7% |
| #358 | 💀 Capital Destroyer W14: Active Weekly Wild-20% Chaser (k=3, 1.5x) | **-120.75** | -74.67% (-37.68%) | -89.02% (-17.36%) | -63.5% | 0.0% |
| #231 | 💀 Leveraged 1.6x Weekly Wild-20% FOMO Chaser (k=2) | **-119.51** | -100.0% (32.4%) | -76.67% (-54.39%) | -69.3% | 27.3% |
| #728 | 💀 Capital Destroyer W29: Active Weekly Wild-20% Chaser (k=3, 1.0x) | **-112.81** | -81.0% (-33.99%) | -81.35% (-29.03%) | -52.6% | 13.6% |
