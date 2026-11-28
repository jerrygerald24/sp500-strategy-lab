# Autonomous 1,000-Simulation Strategy & ML Leaderboard

- **Updated:** 2026-11-27 23:22:56
- **Total Simulations Completed:** 128
- **Current #1 Glowing Lightbulb:** Sim #22 — **12-1 Momentum Top-5 + 9m Stale Rotation** (Score `183.799`, Val 2017–22 `377.13%`, Vault 2023–26 `68.23%`, 5-Yr Win Rate `72.7%`)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val 17–22 ROI | Vault 23–26 ROI | Worst OOS DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #22 | 12-1 Momentum Top-5 + 9m Stale Rotation | `heuristic` | **183.80** | 377.13% | 68.23% | -50.2% | 72.7% |
| 2 | #126 | Sci01: Tail-LGBM [60d, k=5] + 9m Stale | `gbdt_ml` | **168.03** | 321.46% | 40.65% | -49.7% | 100.0% |
| 3 | #6 | Weekly Momentum Top-5 (5d Gainers) | `heuristic` | **154.68** | 301.84% | 45.77% | -49.4% | 100.0% |
| 4 | #8 | 6-Month Momentum Top-5 (126d) | `heuristic` | **154.61** | 295.72% | 55.15% | -48.1% | 95.5% |
| 5 | #128 | Sci01: Tail-LGBM [Calmar, k=5] + 9m Stale | `gbdt_ml` | **152.03** | 280.44% | 42.14% | -49.0% | 100.0% |
| 6 | #7 | Monthly Dip Top-5 (20d Losers) | `heuristic` | **145.84** | 301.22% | 22.66% | -51.7% | 100.0% |
| 7 | #127 | Sci01: Tail-LGBM [60d, k=5] + 12m Stale | `gbdt_ml` | **140.34** | 253.69% | 40.67% | -48.4% | 100.0% |
| 8 | #9 | Academic 12-1 Momentum Top-5 | `heuristic` | **135.08** | 252.57% | 56.67% | -47.5% | 86.4% |
| 9 | #20 | Safe Dip-5 + 12m Stale Rotation (±5%) | `heuristic` | **123.71** | 234.5% | 42.05% | -47.6% | 95.5% |
| 10 | #4 | Weekly Dip Top-5 (5d Losers) | `heuristic` | **120.76** | 221.42% | 40.26% | -48.3% | 100.0% |
| 11 | #32 | RegimeSwitch: Mom12_1_Top5 -> Calm20_HalfCash (B200<40% / VIX>28) | `regime_switch` | **104.80** | 197.77% | 43.49% | -45.1% | 72.7% |
| 12 | #5 | Weekly Dip Top-10 (5d Losers) | `heuristic` | **99.80** | 172.55% | 37.33% | -47.0% | 100.0% |
| 13 | #14 | Uptrend Pullback Dip-5 (5d Losers above SMA200) | `heuristic` | **95.51** | 164.79% | 35.28% | -44.2% | 100.0% |
| 14 | #13 | Safe Dip-5 (5d Losers, > -15% SMA200) | `heuristic` | **95.08** | 161.36% | 36.45% | -44.3% | 100.0% |
| 15 | #10 | Academic 12-1 Momentum Top-10 | `heuristic` | **92.44** | 159.49% | 44.33% | -44.7% | 86.4% |
