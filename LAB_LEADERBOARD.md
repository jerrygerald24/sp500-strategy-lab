# Autonomous 1,000-Simulation Strategy & ML Leaderboard

- **Updated:** 2026-11-27 23:23:44
- **Total Simulations Completed:** 134
- **Current #1 Glowing Lightbulb:** Sim #22 — **12-1 Momentum Top-5 + 9m Stale Rotation** (Score `183.799`, Val 2017–22 `377.13%`, Vault 2023–26 `68.23%`, 5-Yr Win Rate `72.7%`)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val 17–22 ROI | Vault 23–26 ROI | Worst OOS DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #22 | 12-1 Momentum Top-5 + 9m Stale Rotation | `heuristic` | **183.80** | 377.13% | 68.23% | -50.2% | 72.7% |
| 2 | #126 | Sci01: Tail-LGBM [60d, k=5] + 9m Stale | `gbdt_ml` | **168.03** | 321.46% | 40.65% | -49.7% | 100.0% |
| 3 | #6 | Weekly Momentum Top-5 (5d Gainers) | `heuristic` | **154.68** | 301.84% | 45.77% | -49.4% | 100.0% |
| 4 | #8 | 6-Month Momentum Top-5 (126d) | `heuristic` | **154.61** | 295.72% | 55.15% | -48.1% | 95.5% |
| 5 | #134 | Sci01: 3-State Meta [Mom12_1 + PanicDip(VIX>30) + BearCash50] + 9m Stale | `regime_switch` | **154.46** | 310.08% | 61.31% | -49.8% | 72.7% |
| 6 | #133 | Sci01: Tail-LGBM [Calmar, k=7] + VIX>30 Cash40 + 6m Stale | `gbdt_ml` | **153.81** | 289.69% | 45.48% | -49.9% | 100.0% |
| 7 | #128 | Sci01: Tail-LGBM [Calmar, k=5] + 9m Stale | `gbdt_ml` | **152.03** | 280.44% | 42.14% | -49.0% | 100.0% |
| 8 | #129 | Sci01: Tail-LGBM [Calmar, k=5] + VIX>32 Cash50 + 9m Stale | `gbdt_ml` | **148.47** | 278.89% | 42.14% | -48.8% | 100.0% |
| 9 | #7 | Monthly Dip Top-5 (20d Losers) | `heuristic` | **145.84** | 301.22% | 22.66% | -51.7% | 100.0% |
| 10 | #130 | Sci01: Tail-LGBM [Sharpe20d, k=5] + 9m Stale | `gbdt_ml` | **140.88** | 255.3% | 43.73% | -48.4% | 100.0% |
| 11 | #127 | Sci01: Tail-LGBM [60d, k=5] + 12m Stale | `gbdt_ml` | **140.34** | 253.69% | 40.67% | -48.4% | 100.0% |
| 12 | #9 | Academic 12-1 Momentum Top-5 | `heuristic` | **135.08** | 252.57% | 56.67% | -47.5% | 86.4% |
| 13 | #131 | Sci01: Tail-LGBM [Sharpe20d, k=8] + 9m Stale | `gbdt_ml` | **131.01** | 233.79% | 41.61% | -47.8% | 100.0% |
| 14 | #20 | Safe Dip-5 + 12m Stale Rotation (±5%) | `heuristic` | **123.71** | 234.5% | 42.05% | -47.6% | 95.5% |
| 15 | #4 | Weekly Dip Top-5 (5d Losers) | `heuristic` | **120.76** | 221.42% | 40.26% | -48.3% | 100.0% |
