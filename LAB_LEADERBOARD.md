# Autonomous 1,000-Simulation Strategy & ML Leaderboard

- **Updated:** 2026-11-27 23:25:35
- **Total Simulations Completed:** 145
- **Current #1 Glowing Lightbulb:** Sim #22 — **12-1 Momentum Top-5 + 9m Stale Rotation** (Score `183.799`, Val 2017–22 `377.13%`, Vault 2023–26 `68.23%`, 5-Yr Win Rate `72.7%`)

| Rank | Sim # | Strategy / ML Model | Family | Score | Val 17–22 ROI | Vault 23–26 ROI | Worst OOS DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | #22 | 12-1 Momentum Top-5 + 9m Stale Rotation | `heuristic` | **183.80** | 377.13% | 68.23% | -50.2% | 72.7% |
| 2 | #126 | Sci01: Tail-LGBM [60d, k=5] + 9m Stale | `gbdt_ml` | **168.03** | 321.46% | 40.65% | -49.7% | 100.0% |
| 3 | #145 | Sci01: Unthrottled PyTorch GRN-d24 [fwd_20d_rank] + 6m Stale | `neural_grn` | **165.12** | 315.72% | 42.82% | -49.8% | 100.0% |
| 4 | #136 | Sci01: 3-State Meta [Mom12_1 + PanicDip(VIX>32) + BearCash40] + 6m Stale | `regime_switch` | **156.46** | 315.84% | 58.32% | -50.9% | 77.3% |
| 5 | #142 | Sci01: Unthrottled PyTorch GRN-d32 [fwd_60d_rank] + 9m Stale | `neural_grn` | **156.16** | 290.75% | 45.24% | -48.6% | 100.0% |
| 6 | #140 | Sci01: 3-State Meta [Pure Mom/Dip Switch, No Cash Drag] + 9m Stale | `regime_switch` | **156.11** | 307.99% | 64.49% | -49.9% | 77.3% |
| 7 | #6 | Weekly Momentum Top-5 (5d Gainers) | `heuristic` | **154.68** | 301.84% | 45.77% | -49.4% | 100.0% |
| 8 | #8 | 6-Month Momentum Top-5 (126d) | `heuristic` | **154.61** | 295.72% | 55.15% | -48.1% | 95.5% |
| 9 | #134 | Sci01: 3-State Meta [Mom12_1 + PanicDip(VIX>30) + BearCash50] + 9m Stale | `regime_switch` | **154.46** | 310.08% | 61.31% | -49.8% | 72.7% |
| 10 | #133 | Sci01: Tail-LGBM [Calmar, k=7] + VIX>30 Cash40 + 6m Stale | `gbdt_ml` | **153.81** | 289.69% | 45.48% | -49.9% | 100.0% |
| 11 | #135 | Sci01: 3-State Meta [Mom12_1 + PanicDip(VIX>28) + BearCash60] + 9m Stale | `regime_switch` | **152.83** | 307.2% | 59.91% | -49.8% | 72.7% |
| 12 | #128 | Sci01: Tail-LGBM [Calmar, k=5] + 9m Stale | `gbdt_ml` | **152.03** | 280.44% | 42.14% | -49.0% | 100.0% |
| 13 | #129 | Sci01: Tail-LGBM [Calmar, k=5] + VIX>32 Cash50 + 9m Stale | `gbdt_ml` | **148.47** | 278.89% | 42.14% | -48.8% | 100.0% |
| 14 | #7 | Monthly Dip Top-5 (20d Losers) | `heuristic` | **145.84** | 301.22% | 22.66% | -51.7% | 100.0% |
| 15 | #139 | Sci01: 3-State Meta [6m+12m Mom + PanicDip(VIX>27) + BearCash50] + 12m Stale | `regime_switch` | **142.31** | 281.24% | 53.97% | -48.7% | 77.3% |
