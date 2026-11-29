# AGENTS.md — Continuity & Quantitative Integrity Guide for AI Agents

Welcome! If you are an AI agent picking up this repository in a new session, **read this file before inspecting code or running backtests** so you have full context across all **4,767 simulations** (`946` Phase 1 + `2,145` Phase 2 + `180` Phase 3 + `1,496` Phase 4 Rolling Evolution) and do not get misled by early Phase-1 prototype files.

---

## 1. Source-of-Truth Hierarchy (What Is Current vs. Historical)

1. **Current Production Pipeline & Rolling Evolution Study (Phases 3 & 4 — Nov 28, 2026):**
   - **Data Refresh & Merger/Buyout Screen:** `refresh_sp500_and_buyouts.py` → builds `data/sp500_pit_500_fresh.pkl` (`537` Point-in-Time S&P 500 stocks through `2026-11-27`), `data/live_vix_2026.pkl`, and `data/buyout_screen_2026.json`.
   - **Walk-Forward + `$50 → $500` Real-World Ramp Engine (`180` sims):** `run_ramp_and_walkforward_study.py` → outputs `results/ramp_50_to_500_study.json` and `results/monday_500_live_plan.json` (also synced to `results/model_predictions_2026.json` for `/lab`).
   - **22-Window Rolling Top-5 Model Evolution & Out-of-Sample Ride-Top-5 Engine (`1,496` sims):** `run_rolling_evolution_study.py` → outputs `results/rolling_5yr_evolution.json`, `ROLLING_5YR_EVOLUTION_REPORT.md`, and powers `evolution.html` (`/evolution` & `/api/lab/rolling-evolution`).
   - **Live Monday Playbook & Sell/Reinvest Rules:** `MONDAY_500_LIVE_PLAN.md`.
   - **Live Portfolio Execution & 4-Trigger Sell/Reinvest Tracker (`portfolio.db` + Alpaca):** `portfolio_tracker.py`, `portfolio.html`, and `monday_picks.py` (uses `results/monday_500_live_plan.json` `all_ranked` `1..492` table to enforce `-22%` trailing stops, buyout exits, `42d` Rank `>#11` decay exits, and `20%` slot re-equalization).
   - **Live Forward Cohort Ledger & Quarterly Scorecard:** `quarterly_audit.py` → `results/live_forward_ledger.jsonl` & `QUARTERLY_SCORECARD.md`.
2. **Completed 6-Hour Autonomous Edison Lab (Phase 2 — `2,145` Clean PIT Sims):**
   - **Engine & Waves:** `lab_engine.py`, `run_edison_lab.py`, and `wave_scientist_pit_01..12*.py`.
   - **Experiment Log (`2,145` rows):** `data/lab_experiments.jsonl` and `results/lab_experiments.jsonl` (keep both in sync if modified; `server.py` reads `data/` first and falls back to `results/`).
   - **Scientist Notebook (`90` entries):** `data/lab_notebook.jsonl` and `results/lab_notebook.jsonl`.
   - **Plain-English Synthesis:** `LAB_2PAGER_PLAIN_ENGLISH.md` & `LAB_FINAL_REPORT.md`.
3. **Archived / Early Prototype Files (Do NOT Treat as Current Spec):**
   - `SPEC.md` and `ARCHITECTURE.md` (written Nov 15, 2026) describe the initial 10-year Top-5 Gainer/Loser POC (`index.html`).
   - `results/run1_unfiltered_archive/` holds the `946` Phase-1 runs before Point-in-Time `Date added` masking was enforced.

---

## 2. Five Non-Negotiable Quantitative Invariants

Whenever you modify or extend backtests or live stock rankings, **never violate these 5 rules**:

1. **Point-in-Time (`Date added`) S&P 500 Membership Masking:**  
   Never allow a model to buy `NVDA, TSLA, AMD, ENPH, AXON, MNST, PLTR, SMCI`, etc. **before** the exact date they entered the S&P 500 (`Date added` from Wikipedia current + historical constituent tables). Once inside the S&P 500, all constituents *are* eligible (`537` total PIT stocks in `sp500_pit_500_fresh.pkl`).
2. **Post-Delisting Flat-Fill Scrub & Merger-Arb Buyout Exclusion (Critical Real-Money Fix!):**  
   - Acquired/delisted stocks (`EA, WBD, K, ATVI, ANSS, WRK, CMA, FLT, GPS, IPG, SEE`) must **never** be forward-filled indefinitely as flat `0%-volatility` lines — scrub `>=8` consecutive identical closes at the end of a series to `NaN` and cash-settle held shares on delisting day (`run_ramp_and_walkforward_study.py`).
   - Exclude pinned cash-buyout / merger-arbitrage stocks (`30d high-low range < 3.2%` or `20d annualized vol < 6.8%`, e.g., `AES, PTC, TECH`) before scoring live picks so downside-safe ML models never mistake a cash buyout peg for "high Sharpe / zero drawdown".
3. **Strict `63`-Trading-Day Causal Embargo on `60d` Forward ML Labels:**  
   Because ML models predict `60`-trading-day forward cross-sectional rank (`fwd_60d` and `downside_safe_60d = fwd_60d - 1.5 * max(0, -fwd_20d)`), any model evaluated or deployed at date `T_cutoff` must only train on feature rows from `t <= T_cutoff - 63 trading days` so every training label has 100% completed prior to `T_cutoff`.
4. **Realistic Friction, `$12` Price Floor & `Ex-Top-2` Outlier Stress Test:**  
   - Enforce `MIN_BUY_PRICE = $12.00` (blocks reverse-split penny distress traps) and `8 bps` (`0.08%`) turnover cost on active rebalances and stop-loss exits.
   - Always report **`Ex-Top-2` ROI** (portfolio return after deleting the 2 largest winning stocks) alongside Raw ROI and **`XIRR`** (money-weighted internal rate of return across ramping cashflows).
5. **Ethical Exclusions (`portfolio_tracker.py` & `quarterly_audit.py`):**  
   Respect `ETHICAL_EXCLUDED = {"TLRY", "CGC", "ACB", "CRON", "SNDL", "OGI", "MO", "PM", "BTI", "STZ", "BF-B", "TAP", "SAM", "DEO"}` (cannabis, tobacco, alcohol) when recording live portfolio cohorts.

---

## 3. Data & JSON Schema Quick Reference

- **`results/lab_experiments.jsonl` (`2,145` JSON lines — Phase 2 Flat `$500/wk`):**
  - Keys: `sim_id` (`1..2145`), `wave` (`1..89`), `name`, `family`, `filament_score`, `val_roi_pct`, `val_ex_top2_roi_pct`, `val_max_dd_pct`, `oos_roi_pct`, `oos_ex_top2_roi_pct`, `oos_max_dd_pct`, `full_roi_pct`, `full_final_value`, `win_rate_5yr_pct`, `top1_share_pct`, `eras`, `params`.
- **`results/ramp_50_to_500_study.json` (`180` JSON objects — Phase 3 `$50 → $500` Ramp + `537` PIT Stocks):**
  - `60` strategy/neighbor configurations × `3` contribution schedules (`ramp_50_500_exp`, `ramp_50_500_lin`, `flat_500`).
  - Keys: `run_id` (`1..180`), `name`, `group` (`baseline`, `heuristic`, `single_ml`, `wf_hepta_consensus`, `frozen_vs_wf`, `ex_megacap`, `ablation`, `mistake`), `schedule`, `rebalance_days`, `tsl_pct`, `rw_score`, `contributed_full`, `final_value_full`, `multiple_full`, `xirr_full_pct`, `max_dd_full_pct`, `modern_2017_26_contributed`, `modern_2017_26_final`, `modern_2017_26_roi_pct`, `modern_2017_26_ex_top2_roi_pct`, `modern_2017_26_xirr_pct`, `modern_2017_26_max_dd_pct`, `quarterly_beat_rate_2017_26_pct`.
- **`results/monday_500_live_plan.json`:**
  - Live ranked Top-15 S&P 500 table (`#1–#5` = `$100` Monday buys; `#6–#11` = `Keep 2.2x` hold cushion; `#12–#15` = backup watchlist), `22%` and `25%` trailing disaster stop prices, Tree vs. Neural Z-scores, and auto-excluded buyout suspects.
- **`results/live_forward_ledger.jsonl`:**
  - Append-only log of locked pre-Monday `$500` cohorts with `SPY` and `RSP` entry benchmarks, audited anytime via `python quarterly_audit.py`.

---

## 4. GitHub Sync Rules (`push_to_github.py`)

- Target repo: `https://github.com/jerrygerald24/sp500-strategy-lab`
- Never commit `.env`, `portfolio.db`, or binary `.pkl` / `>45 MB` `.csv` caches in `data/`.
- Whenever `data/lab_notebook.jsonl` or `data/lab_status.json` is updated locally, copy it into `results/` before running `.\.venv\Scripts\python.exe push_to_github.py` so GitHub stays 100% identical to local state.
