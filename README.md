# S&P 500 Autonomous Strategy & Walk-Forward ML Research Lab (`2000–2026`)

An end-to-end Point-in-Time S&P 500 backtesting engine, autonomous ML hypothesis lab (**4,767 total simulations** across 4 research phases), interactive web dashboard (`FastAPI` + `Chart.js`), and live weekly `$500` execution & quarterly auditing system.

> **For AI Agents & Collaborators:** Read **[AGENTS.md](./AGENTS.md)** first for the complete architecture contract, data-hygiene invariants, schema map, and source-of-truth file hierarchy.

---

## 1. Four-Phase Research Chronology (`4,767` Total Simulations)

| Phase | Simulations | Universe & Contribution Setup | Key Discovery / Outcome | Canonical Data & Report Files |
|---|---:|---|---|---|
| **Phase 1: Unfiltered Discovery Archive** | `946` | Survivorship-inclusive S&P history (`$500/wk`) | Uncovered pre-S&P micro-cap anomaly distortion (`AXON, MNST, NVDA, TSLA, DECK, ODFL` before S&P 500 inclusion). Led directly to strict Point-in-Time `Date added` masking, `$12` buy floor, and `Ex-Top-2` outlier-stripped scoring. | `results/run1_unfiltered_archive/` |
| **Phase 2: 6-Hour Autonomous Clean PIT Edison Lab** | `2,145` *(Waves 1–89)* | `304` verified Point-in-Time S&P 500 stocks, Flat `$500/wk`, causal ML train `<= 2016-09-30`, Validation `2017–2022`, Unseen Vault `2023–2026` + `22` sliding 5-yr windows | Tested heuristics, selling science, behavioral anti-patterns, LightGBM, HistGB, WIC macro context, and PyTorch VSN-GRN. Crowned **Sim `#1766`: `Orthogonal Hepta-Consensus [Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL22%]`** (`Score 122.97`, `+75.79%` Vault Ex-Top-2 ROI, `-21.5%` OOS MaxDD, `95.5%` 5-Yr Win Rate). | `results/lab_experiments.jsonl`<br>`results/lab_notebook.jsonl`<br>[LAB_2PAGER_PLAIN_ENGLISH.md](./LAB_2PAGER_PLAIN_ENGLISH.md)<br>[LAB_FINAL_REPORT.md](./LAB_FINAL_REPORT.md) |
| **Phase 3: Real-World `$50 → $500` Ramp + `537`-Stock Expanding Walk-Forward + Buyout Scrub *(Current Production)*** | `180` *(60 configs × 3 schedules)* | **`537` verified Point-in-Time S&P 500 stocks** (`503` current + `34` former, including `NVDA, TSLA, AMD, ENPH, LLY, PLTR`) refreshed through **`2026-11-27`**, delisted flat-fills & pinned cash-buyouts scrubbed, Expanding Walk-Forward (`2016 → 2018 → 2020 → 2022 → 2024 → Aug 2026`), tested on **`$50 (2000) → $500 (2027)`** exponential & linear ramps vs. flat `$500/wk` | **100% Algorithm Convergence** across all 3 contribution schedules & **37/37 (`100%`)** neighbor grid runs beating S&P 500 (`26.18%` XIRR on `[k=5, 42d, Keep2.2x, TSL22%]`, `-24.57%` Modern MaxDD, `+172.38%` Modern Ex-Top-2 ROI). Locked **Monday Nov 30, 2026's `$500` Buy/Sell/Reinvest Plan** & **Quarterly Scorecard**. | `results/ramp_50_to_500_study.json`<br>`results/monday_500_live_plan.json`<br>`results/live_forward_ledger.jsonl`<br>[MONDAY_500_LIVE_PLAN.md](./MONDAY_500_LIVE_PLAN.md)<br>[QUARTERLY_SCORECARD.md](./QUARTERLY_SCORECARD.md) |
| **Phase 4: 22-Window Rolling Top-5 Evolution (`2000–05` → `2021–26`) & Out-of-Sample Ride-Top-5 Meta-Portfolio** | `1,496` *(68 models × 22 windows)* | `537` PIT S&P 500 stocks, `$50 → $500` ramp, `13` strictly causal Walk-Forward checkpoints (`2001 → 2024`, zero lookahead in any window), plus continuous `2006–2026` Out-of-Sample rotation (`W(t)` Top-5 trades `Year t+1`) | Showed exact 3-era evolution from early Macro/Heuristics (`2000–07`) → GBDT Trees (`2004–15`) → Multi-Model Ensembles (`2013–26`). On `2006–2026` (`$252k` in), Riding Prior Top-5 grew to **`$1.35M–$2.08M`** vs S&P's `$617k`, while holding Static Causal **`WF Ortho-Hepta [k=5, 42d, TSL22%]`** grew to **`$2.13M` (`21.63%` XIRR)** with the lowest winner MaxDD (**`-33.72%`**). | `results/rolling_5yr_evolution.json`<br>`evolution.html` (`/evolution`)<br>[ROLLING_5YR_EVOLUTION_REPORT.md](./ROLLING_5YR_EVOLUTION_REPORT.md) |

---

## 2. Winning Production Strategy Summary (Buy + Hold-Cushion + Sell + Reinvest)

**Model:** `Walk-Forward Orthogonal Hepta-Consensus [k=5, 42d Bi-Monthly (or 63d Quarterly), Keep 2.2x, TSL 22%]`
- **Brain (7 Orthogonal Models + WIC Macro Context):** Combines 4 gradient-boosted decision trees (`Golden-7 LightGBM`, `Ortho-6 LightGBM`, `Golden-8 LightGBM`, `Fortress HistGB`) and 3 `PyTorch Variable-Selection Gated Residual Networks (VSN-GRN)` conditioned on `VIX`, yield-curve spread, credit spread, and S&P 200-day breadth.
- **Epistemic Consensus Formula:** `Score = Weighted_Mean_Z - 0.30 * Std_Z` (penalizes stocks where Tree models and Neural Networks disagree).
- **Buying Rule:** Invest weekly `$500` (`$100 × 5`, `$12` minimum order floor) into the Top-5 clean, non-buyout S&P 500 stocks.
- **Selling & Reinvestment Engine (4 Triggers):**
  1. **Rank-Decay Sell (`42d` or `63d` checkup):** Keep any owned stock still ranked **`#1` through `#11`** (`5 × 2.2` Keep Cushion). Sell `100%` of any stock that drops to **`#12` or worse** and immediately reinvest into the highest-ranked Top-5 stocks.
  2. **Winner Trim / Re-Equalization (`42d` or `63d` checkup):** Rebalance surviving + new Top-5 holdings back toward equal `20%` weights (in taxable accounts, prefer directing new weekly `$500` inflows to underweight Top-5 slots first).
  3. **`-22%` Trailing Disaster Stop:** If any holding closes `-22%` below its **highest closing price since purchase**, sell immediately and reinvest on the next Monday signal day (`tsl_reinvest=True`).
  4. **Buyout / Delisting Exit:** Auto-exclude and exit stocks pinned in cash-merger arbitrage (`30d range < 3.2%` or `20d ann vol < 6.8%`).

---

## 3. Repository File Map

### Core Production & Research Scripts
- `refresh_sp500_and_buyouts.py` — Downloads/refreshes the full `537`-stock Point-in-Time S&P 500 matrix (`data/sp500_pit_500_fresh.pkl`), live `^VIX` (`data/live_vix_2026.pkl`), and merger-buyout screen (`data/buyout_screen_2026.json`).
- `run_ramp_and_walkforward_study.py` — Scrubs post-delisting flat fills, trains Frozen-2016 + Expanding Walk-Forward (`2016→2026`) 7-model ensembles with strict 63-trading-day forward target embargoes, runs all `180` `$50 → $500` ramp & neighbor stress tests (`results/ramp_50_to_500_study.json`), and outputs Monday's live ranked buy/sell sheet (`results/monday_500_live_plan.json`).
- `quarterly_audit.py` — Records pre-Monday `$500` cohorts into `results/live_forward_ledger.jsonl` (`--record`) and grades live return vs. `SPY` & `RSP` plus `-22%` trailing stop alerts (`QUARTERLY_SCORECARD.md`).
- `server.py` & `lab.html` — FastAPI server (`http://127.0.0.1:8000/lab`) serving both Phase 2 (`2,145` Edison Lab runs with Plain-English Strategy Decoder) and Phase 3 (`180` `$50 → $500` Walk-Forward Ramp runs + Live Monday `$500` Plan).
- `lab_engine.py`, `run_edison_lab.py`, `wave_scientist_pit_01..12*.py` — Phase 2 autonomous 6-hour Edison Lab engine and 12 Scientist hypothesis modules.
- `portfolio_tracker.py` & `portfolio.html` — Live weekly execution & SQLite (`portfolio.db`) lot tracker implementing the complete **Walk-Forward Ortho-Hepta `[k=5, 42d, Keep 2.2x, TSL 22%]` Buy + Hold-Cushion + Sell + Reinvest Engine** (with `--dry-run`, `--rebalance`, `--refresh-signals`, `--execute-alpaca`, and ethical/buyout exclusions).
- `monday_picks.py` — Automated Monday `$500` HTML sheet generator (`monday_picks.html`) synced safely via `.env` without touching `index.html`.
- `push_to_github.py` — Syncs code, reports, and `<45 MB` JSON/JSONL results to GitHub via REST API (`data/` `.pkl` caches and `.env` are excluded).

### Executive Reports & Playbooks
- [MONDAY_500_LIVE_PLAN.md](./MONDAY_500_LIVE_PLAN.md) — Complete `$50 → $500` study results, Monday Nov 30 `$500` buy sheet, 4-rule sell/reinvest playbook, and quarterly health guide.
- [QUARTERLY_SCORECARD.md](./QUARTERLY_SCORECARD.md) — Live forward benchmark scorecard vs. `SPY` and `RSP`.
- [LAB_2PAGER_PLAIN_ENGLISH.md](./LAB_2PAGER_PLAIN_ENGLISH.md) — Plain-English 2-page synthesis of all `2,145` Phase-2 simulations and JSON parameter decoder.
- [LAB_FINAL_REPORT.md](./LAB_FINAL_REPORT.md) — Quantitative summary of the 6 controlled scientific proofs from Phase 2.

---

## 4. Quick-Start Commands (Windows PowerShell)

```powershell
# 1. Start the Interactive Strategy Simulator & Research Lab UI (http://127.0.0.1:8000/lab)
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000

# 2. Refresh S&P 500 prices + live VIX + buyout screen (run every 2 months / quarter)
.\.venv\Scripts\python.exe refresh_sp500_and_buyouts.py

# 3. Re-run Walk-Forward training, 180 ramp tests & generate fresh Monday $500 picks
.\.venv\Scripts\python.exe run_ramp_and_walkforward_study.py

# 4. Lock a new Monday $500 cohort into the live ledger & update QUARTERLY_SCORECARD.md
.\.venv\Scripts\python.exe quarterly_audit.py --record

# 5. Audit all recorded cohorts vs SPY & RSP and check -22% trailing stops (anytime / quarterly)
.\.venv\Scripts\python.exe quarterly_audit.py
```
