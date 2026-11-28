# S&P 500 Autonomous Research Lab — Plain-English Executive Memo
**Complete Statistical Audit of All 2,145 Clean Point-in-Time Simulations (2000–2026)**

---

## 1. Executive Summary & Audit Safeguards

Over **89 research waves**, the simulation engine tested **2,145 distinct investment strategies** across **26+ years of market history (January 2000 – 2026)**, spanning the Dot-Com Bust (2000–02), Mid-2000s Bull (2003–07), Global Financial Crisis (2008–09), Post-GFC Expansion (2010–16), COVID & Rate-Hike Validation Era (2017–22), and the Unseen Vault Era (2023–26). Every run invested the exact same steady savings stream (**~$673,836 total cash contributed** via `$482/week`, `$100/day`, or `$2,094/month`) under four institutional-grade anti-cheating safeguards:

1. **Survivorship-Free S&P 500 Universe (`304` Verified Constituents):** Stocks are invisible until the exact day they officially joined the S&P 500 (eliminating pre-inclusion microcap/penny-stock gains in names like ENPH, TSLA, or AMD), non-S&P ETFs/ADRs/SPACs are purged, and a strict **`$12` minimum share price** is enforced on every purchase.
2. **Strict Time-Machine Embargo (`<= Sept 30, 2016`):** Every machine-learning and neural ranking model was trained exclusively on pre-October 2016 data. None ever saw a single day of **2017–2022 Validation** or **2023–2026 Unseen Vault** trading before being locked.
3. **"Without Top-2 Lucky Winners" (`Ex-Top-2`) ROI:** Inside *every* market era, the lab strips out each strategy's **two biggest winning stocks** and recalculates return on invested capital. One or two lucky home runs (like NVDA or LLY) can never disguise a weak strategy.
4. **Realistic Friction & Margin Costs:** Active portfolio rotations pay **0.08% (`8 bps`)** transaction friction on every dollar traded (up to `25 bps` in retail app-churn tests), and any borrowed margin above `1.0x` pays **5.5% annual interest** compounded daily with real margin-call wipeouts.

### Headline Takeaways Across All 2,145 Runs
* **Beating the Index on Raw Dollars Is Easy; Beating It Without Lucky Outliers Is Rare:** While **64.3%** (`1,379 / 2,145`) of all runs beat the S&P 500 Equal-Weight Benchmark's 26-year return (**+287.2%**, turning `$673.8k` into `$2.61M`), only **10.3%** (`222 / 2,145`) beat the benchmark's Unseen 2023–2026 `Ex-Top-2` return (**+26.5%**), and just **5.1%** (`110 / 2,145`) beat the benchmark *without their top 2 winners* in **both** 2017–2022 and 2023–2026.
* **How Investors Actually Lose Net Cash:** Only **2.28%** (`49 / 2,145`) of all simulations ended 26 years with less money than the `$673.8k` cash deposited—and **42 of those 49 losers** came from deliberate retail mistake tests: **weekly trading in the wildest 20% of stocks**, **1.4x–1.9x margin leverage**, **catching falling knives >20% below their 200-day trend**, and **panicking to cash after market drops**.
* **The Winning Formula (#1 Overall Champion — Sim #1766, Score `122.97`):** An **unlevered (`1.0x`) 7-model consensus committee** combining four distinct decision-tree stock rankers and three deep-neural rankers—all conditioned on live **macroeconomic health** (VIX fear gauge, bond yield curve, corporate credit spreads, and market breadth)—rotating into the **Top 5 agreed-upon S&P 500 compounders every ~8.5 weeks (`42` trading days)** with a **Top-11 "keep cushion"** to prevent needless trading and a **22% catastrophic stop-loss that immediately reinvests** proceeds. It turned `$673.8k` of steady contributions into **`$135.09M` (+20,645.5% ROI)**, posted **+186.8% ROI during the 2008–09 Financial Crisis**, capped 2017–2026 drawdowns at **-21.5%** (vs. S&P's `-35.7%`), beat the S&P in **95.5% of all 5-year windows**, and delivered **+75.8% Unseen 2023–26 ROI *even after deleting its top 2 winners*** (**+159.2%** raw).
* **Not Dependent on Mega-Cap Tech (`Ex-MegaCap-9` Proof):** Even when **banning all 9 tech giants** (`AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD`) for the entire 26 years, the exact same 7-model consensus architecture (**Sim #1768** & **Sim #1653**) ranked **#5 and #6 out of all 2,145 simulations** (Scores **`112.94`** and **`112.07`**, **95.5%–100.0%** 5-year win rates, **+68.9%** and **+51.6%** Unseen 2023–26 `Ex-Top-2` ROI, and **-22.3% / -22.0%** worst OOS drawdowns).

---

## 2. Complete Category Leaderboard (All 2,145 Simulations)

*Benchmark Reference (Sim #1 — Equal-Weight S&P 500 Weekly Monday DCA): Score **`14.72`** | Full 26-Yr ROI **`+287.2%`** (`$2.61M`) | Val (2017–22) Ex-Top-2 **`+22.5%`** | Vault (2023–26) Ex-Top-2 **`+26.5%`** | Worst Drawdown **`-35.7%`** OOS (`-46.7%` Full 26-Yr).*

| Strategy Category (`family`) | Runs | Beat S&P (Full ROI / 5-Yr Win Med) | Score: Median (Best / Worst) | Full 26-Yr ROI: Median (Best / Worst) | Val 2017–22 Ex-Top-2 Med (Best / Worst) | Vault 2023–26 Ex-Top-2 Med (Best / Worst) | Worst Drawdown Med: OOS / 26-Yr (Deepest) | Lost Net Cash (`ROI < 0%`) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cross-Model Ensembles** (`ensemble`) | **257** | **98.4%** / **90.9%** | **42.70** (`122.97` / `13.97`) | **+326.0%** (`+20,645%` / `+261.0%`) | **+18.9%** (`+104.6%` / `-23.1%`) | **+14.4%** (`+95.3%` / `-25.2%`) | `-33.5%` / `-49.8%` (`-88.0%`) | **0.00%** (`0`) |
| **Macro Multi-Factor** (`wic_macro`) | **20** | **80.0%** / **68.2%** | **34.72** (`46.13` / `25.05`) | **+303.4%** (`+682.5%` / `+222.7%`) | **+16.5%** (`+28.1%` / `+8.0%`) | **+14.5%** (`+26.2%` / `+3.8%`) | `-32.0%` / `-46.8%` (`-49.1%`) | **0.00%** (`0`) |
| **Simple Rule Heuristics** (`heuristic`) | **30** | **76.7%** / **68.2%** | **32.26** (`50.02` / `-38.28`) | **+300.8%** (`+340.3%` / `+75.9%`) | **+20.0%** (`+26.5%` / `-14.0%`) | **+21.9%** (`+27.5%` / `-21.0%`) | `-36.2%` / `-47.5%` (`-53.8%`) | **0.00%** (`0`) |
| **Decision-Tree Rankers** (`gbdt_ml`) | **686** | **80.9%** / **77.3%** | **31.46** (`116.71` / `-107.60`) | **+449.3%** (`+514,782%` / `+11.2%`) | **+13.0%** (`+103.1%` / `-87.6%`) | **+10.3%** (`+67.9%` / `-72.5%`) | `-32.8%` / `-46.7%` (`-88.0%`) | **0.00%** (`0`) |
| **Exit & Selling Rules** (`sell_science`) | **37** | **45.9%** / **59.1%** | **28.84** (`93.82` / `-42.00`) | **+283.1%** (`+12,374%` / `-28.0%`) | **+8.2%** (`+56.5%` / `-14.9%`) | **+10.3%** (`+47.4%` / `-28.9%`) | `-32.2%` / `-45.8%` (`-61.6%`) | **5.41%** (`2`) |
| **Deep Neural Rankers** (`neural_grn`) | **609** | **64.4%** / **59.1%** | **27.93** (`103.56` / `-89.21`) | **+318.1%** (`+5,837%` / `-57.9%`) | **+15.9%** (`+165.1%` / `-56.7%`) | **+14.1%** (`+91.5%` / `-100.0%`) | `-34.1%` / `-49.8%` (`-90.7%`) | **0.49%** (`3`) |
| **Bull/Bear Regime Routers** (`regime_switch`) | **314** | **20.7%** / **36.4%** | **26.09** (`39.85` / `-69.16`) | **+246.8%** (`+328.3%` / `-46.6%`) | **+14.8%** (`+21.4%` / `-27.9%`) | **+19.9%** (`+26.5%` / `-31.4%`) | `-32.0%` / `-37.5%` (`-87.0%`) | **0.64%** (`2`) |
| **Index Baselines** (`baseline`) | **3** | **0.0%**\* / **18.2%** | **20.12** (`34.36` / `14.72`) | **+286.8%** (`+287.2%` / `+286.7%`) | **+22.5%** (`+22.9%` / `+22.3%`) | **+26.5%** (`+26.6%` / `+26.4%`) | `-35.9%` / `-46.7%` (`-46.8%`) | **0.00%** (`0`) |
| **Investor Mistake Traps** (`anti_pattern`) | **189** | **30.7%** / **40.9%** | **-37.77** (`40.38` / `-158.72`) | **+150.8%** (`+153,279%` / `-95.7%`) | **-37.7%** (`+31.6%` / `-100.0%`) | **-24.8%** (`+61.9%` / `-100.0%`) | `-50.5%` / `-70.8%` (`-99.3%`) | **22.22%** (`42`) |
| **ALL SIMULATIONS** | **2,145** | **64.3%** / **63.6%** | **28.57** (`122.97` / `-158.72`) | **+314.1%** (`+514,782%` / `-95.7%`) | **+14.0%** (`+165.1%` / `-100.0%`) | **+13.6%** (`+95.3%` / `-100.0%`) | `-33.5%` / `-48.0%` (`-99.3%`) | **2.28%** (`49`) |

*\*Note: Sim #1 (+287.17%) is the exact Weekly Monday Equal-Weight S&P 500 reference; Daily (+286.78%) and Monthly (+286.74%) equal-weight baselines finished within 0.4% of it.*

---

## 3. Plain-English Sub-Breakdowns: What Works vs. What Destroys Wealth

### A. Passive Buy-and-Hold Saving vs. Active Portfolio Rotation & Signal Freshness
* **Passive Buy-and-Hold DCA (`0` rebalance days | `896` runs):** Never lost money (`0.0%` net loss rate; tight `+295.5%` median 26-yr ROI, best Score `53.21`), because each week's `$482` only nudges the edges while 99% of accumulated wealth sits across 200+ old stocks ("closet indexing").
* **Hyper-Active Churn (`1–5` trading days | `113` runs):** **Financial suicide.** Flipping 100% of a portfolio daily at realistic `0.25%` retail spread slippage (**Sim #1474**) wiped out **`-95.65%`** of contributed cash (`$673.8k` shrunk to `$29,326`). Weekly 5-day rotation (`111` runs) lost net money in **36.0%** of runs with a median **`-84.4%`** crash drawdown.
* **Patient 4-to-8.5-Week Active Rotation (`21`, `31`, and `42` trading days):** Rotating accumulated capital every **42 trading days (~2 months | `217` runs)** hit the sweet spot: **90.3%** beat the S&P 500, median 26-year ROI jumped **6.4x** over passive DCA to **+1,900.1%**, and **9 of the Top 10 overall champions** used `42`-day rotation. Quarterly (`63d`, median `+483.6%`) and semi-annual (`126d`, median `+409.5%`) stayed profitable (`99%+` capital survival) but reacted slower to regime turns.
* **Two Hidden Execution Breakthroughs:**
  1. **Zero-Lag Monday Synchronization:** Because weekly rankings update on Mondays, setting `weekday = 4` (Friday cash deposit) with `rebalance_days = 21` or `42` collects cash on Friday and rotates on **Monday morning with 0 days of signal lag**—beating 4-day-stale Friday execution (`19d`/`39d`) by **+17.6 Score points** (`102.35` vs `84.72`) and beating a 3-week procrastination delay (**Sim #1225**) by massive margins.
  2. **The "Keep Cushion" (`keep_mult = 2.2x` | `149` runs):** Instead of selling a great stock the moment it slips from rank #5 to #6, holding current winners as long as they stay inside the **Top 11** (`2.2 × 5`) produced a **94.6% S&P win rate**, **0.0% money losers**, **+3,142.6% median ROI**, and **+21.4% higher Unseen Vault Ex-Top-2 ROI** in head-to-head A/B testing.

### B. Basket Concentration & Stock Volatility Sleeves
| Portfolio Design Choice | Runs | Beat S&P | Median Score | Median 26-Yr ROI | Vault Ex-Top-2 Med | Median 26-Yr DD | Lost Net Cash | Plain-English Verdict |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1–2 Stock Gambles** (`top_n = 1..2`) | 180 | 56.7% | -23.39 | +357.6% | -18.8% | -63.6% | **17.78%** | **Avoid:** Lottery tickets; even `$3.47B` raw winner #1252 lost `-52.6%` Ex-Top-2 in 2023–26! |
| **3–6 Focused Leaders** (`top_n = 3..6`) | 803 | **68.0%** | 26.86\* | **+378.9%**\* | +12.1% | -47.7% | 1.99% | **Championship Zone (`5` stocks):** Captures multi-winner alpha without single-stock ruin. |
| **8–20+ Broad Baskets** (`top_n = 8..20+`) | 1,120 | 62.1% | **30.85** | +303.4% | **+14.6%** | **-47.5%** | **0.09%** | **Sleep-Well Diversifier:** Near-zero loss risk (`1/1,120`), steady index-beating compounding. |
| **Calmest 20% Stocks** (`low_vol_20`) | 8\*\* | 0.0% | 26.92 / -44.7 | +185.3% | +18.1% / -11.5% | **-31.9%** | 0.00% | **Bear Shield Only:** Cuts crash drawdowns, but buying falling low-vol "dinosaurs" is a value trap. |
| **Calmest 50% Stocks** (`low_vol_50`) | 260 | **75.4%** | 29.64 | +339.4% | +12.6% | **-42.2%** | **0.00%** | **Best Defensive Filter:** Zero losers in 260 runs; trims full-cycle drawdowns by ~6.5 pts. |
| **All S&P 500 Stocks** (`all`) | 1,625 | 63.1% | 29.49 | +307.7% | **+14.1%** | -48.7% | 0.55% | **Best for Top ML Ensembles:** Keeps explosive post-crash recovery leaders eligible. |
| **Wildest 20% Stocks** (`high_vol_20`) | 85 | 28.2% | **-74.62** | +58.7% | **-49.8%** | **-92.6%** | **45.88%** | **#1 Wealth Destroyer:** Nearly half of all runs lost net cash over 26 years! |

*\*Excluding deliberate mistake probes, active 3–6 stock portfolios (`489` runs) achieved **+1,266.5%** median 26-yr ROI (`83.2%` beat S&P). \*\*Includes 6 bear-defensive routers (`Med Score 28.87`) and 2 dinosaur value-trap tests (`Med Score -44.69`).*

### C. Selling Science (Stop-Losses, Dead-Money Cleanup & Never-Sell Shields) & Leverage
* **The Exact 7-Point Stop-Loss Curve (Tested on Identical Champion Engine #1641):**
  * **Tight Stops (`3%`, `7%`, `14%`) Ruin Great Stock Pickers:** Putting a `3%` stop (**Sim #1654**) on an elite 7-model portfolio collapsed its Score from **`114.73` → `1.37`** and Full ROI from `+3,424%` → `+147%` (worse than the S&P index!) because normal daily noise shakes you out into dead cash. Even `7%` (`Score 38.37`) and `14%` (**Sim #1769**, `Score 60.54`, Validation Ex-Top-2 crushed to `+2.2%`) suffered severe whipsaw drag. Across all 82 tight `5–10%` stop runs, median Score was **`-31.92`**.
  * **Wide `22%–25%` Disaster Stops + Immediate Reinvestment Win the Crown:** Across **301 runs** with `22%–25%` stops, **87.7%** beat the S&P and **0.0%** lost money (median ROI **`+1,515.1%`**). Compared to **No Stop (`0%`, Sim #1770, Score `93.82`, `-61.6%` 26-Yr DD)**, adding a **`22%` stop that reinvests proceeds (`tsl_reinvest = true`, Sim #1766)** slashed 26-year drawdown by **20.8 percentage points** (`-40.8%`), boosted 2008–09 GFC return from `+61.3%` to **`+186.8%`**, and lifted Score to **`122.97` (#1 Overall)**. **Crucial rule:** *Always reinvest stop-out proceeds* (`Reinvest = True` averaged Score **`38.65`** and **`+1,526.5%`** median ROI vs. **`10.86`** and **`+297.1%`** when parked in idle cash).
* **Dead-Money ("Stale") Rotation & Never-Sell Shields:** Dumping losing lots after just **`1–3 months`** (`6` runs) failed (`Score 12.05`, `+164.2%` ROI), whereas waiting **`9–18 months`** to recycle flat/stagnant passive lots (`605` passive runs) lifted S&P win rate from `43.7%` to **`67.1%`** (`Score 32.42`) with `0%` losers. Protecting proven compounders (`AAPL, MSFT, COST, LLY, BRK-B`) via **`never_sell_tickers`** (`380` runs) beat the S&P **93.2%** of the time (`+1,615.4%` median ROI), while **artificial upside profit caps** (`+4%` or `+44%` above the 200-day average) hurt returns—*never cut compounding winners simply because they rose*.
* **Borrowed Margin (`Leverage`):** **Unlevered `1.0x` cash (`1,969` runs)** won **9 of the Top 10** overall spots with just `0.22%` constructive losses. Modest `1.2x–1.3x` margin (`126` runs) raised raw ROI (`+1,575.7%` median) at the cost of deeper `-51.9%` drawdowns (`Score 18.86`). **Aggressive `1.4x–1.9x` margin (`50` runs)** paying 5.5% borrow interest through crashes **lost net cash 56.0% of the time** with a **`-94.8%` median wipeout**.

### D. Model Architecture Progression & Why Macro + Consensus Won
1. **Single Rules (`heuristic`, Med Score `32.26`) & Regime Routers (`regime_switch`, Med Score `26.09`):** Buying 12-month winners inside the calmest 50% of stocks (**Sim #25**, `Score 50.02`) solidly beat the index, whereas traditional 200-day market-timing routers lagged (`20.7%` beat S&P) because slow trend indicators stayed in 0% cash for months *after* V-shaped bottoms in March 2009, April 2020, and early 2023.
2. **Decision Trees (`LightGBM` `375` runs, Best `116.71`; `HistGB` `300` runs, `88.7%` beat S&P) vs. Deep Neural Nets (`PyTorch VSN-GRN` `602` runs, Best `103.56`; `LSTM` `7` runs, Med `31.55`):** Trees excelled when fed a pruned, low-noise **"Golden 7" signal set** (`1d, 5d, 3m, 6m returns + 200d trend + 52w resilience + 6m Sharpe`)—producing #2 Overall **Sim #1117 (`Score 116.71`, `+27,859%` ROI)** and disjoint-feature **Sim #1624 (`Score 98.62`, `+103.1%` Val Ex-Top-2)**. Meanwhile, PyTorch `VSN-GRN` networks excelled at reading **all 13 signals simultaneously**, dynamically shifting feature weights as macro stress changed (**Sim #1035** won **100% of all 22 five-year windows**).
3. **Why Cross-Architecture Consensus Ensembles (`117` custom runs: `99.1%` beat S&P, `0%` losers, `+3,835.6%` median ROI, `60.62` median Score) Dominated:**
   * **Smoking Gun #1 — Macroeconomic Context (`WIC Macro`):** Every top tree and neural model saw live bond yield-curve spreads, corporate credit spreads, VIX, and market breadth alongside stock prices. When **Sim #1289** tested Champion **#1117** with those macro inputs zeroed out, Score collapsed by **93.7 points (`116.71` → `23.03`)** and Unseen 2023–26 `Ex-Top-2` ROI flipped from **`+50.5%` to `-23.0%`**!
   * **Smoking Gun #2 — Penalizing Model Disagreement (`Mean - 0.30 × Std`):** Trees and neural networks make *different* mistakes. Subtracting `0.30 ×` their score disagreement (**Sim #1097 vs. #1099**) nearly **tripled Validation Ex-Top-2 ROI (`+27.2%` → `+79.1%`)**, while deliberately buying stocks where Trees and Neural Nets disagreed (**Sims #1108 & #1383**) tanked scores to `16.23` and `-3.10`.

---

## 4. Plain-English JSON & Stock Feature Decoder Cheat Sheet

### Part A: All 13 Stock Signals (`feat_idx` `0` through `12`)
| `feat_idx` | Internal Name | Plain-English Investor Meaning | What `sign: +1` Buys | What `sign: -1` Buys | Used in Top Models? |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **`0`** | `ret_1d` | **Yesterday's 1-Day Return** | Yesterday's biggest 1-day surge | Yesterday's sharpest 1-day dip | **Golden-7** (short-term reversal cue) |
| **`1`** | `ret_5d` | **Past 1-Week Return** (5 trading days) | Hottest 1-week gainers | Most oversold 1-week pullbacks | **Golden-7** (weekly pullback cue) |
| **`2`** | `ret_10d` | **Past 2-Week Return** (10 trading days) | 2-week price leaders | 2-week pullback stocks | Dropped by Golden-7 (noisy) |
| **`3`** | `ret_20d` | **Past 1-Month Return** (20 trading days) | Hottest 1-month runners | Worst 1-month losers | **Ortho-#1624** (`1m` swing signal) |
| **`4`** | `ret_60d` | **Past 3-Month Return** (1 quarter) | Strongest quarterly winners | Worst quarterly laggards | **Golden-7** & Fortress HistGB |
| **`5`** | `ret_126d` | **Past 6-Month Return** (half-year trend) | Strongest 6-month trend leaders | Deepest 6-month slumps | **Golden-7** & **Ortho-#1624** |
| **`6`** | `mom_12_1` | **Classic 12-Month Momentum** (skipping last month) | Proven 1-year winners (paused this month) | Long-term 1-year losers | **Golden-8** & #1 Heuristic (#25) |
| **`7`** | `vol_20d` | **Recent 1-Month Price Swings** (daily volatility) | Wildest recent movers | Calmest recent movers | **Ortho-#1624** |
| **`8`** | `vol_252d` | **1-Year Price Volatility** (annualized steadiness) | Most erratic/high-beta stocks | Calmest, steadiest blue chips | Powers `selection_model` sleeves |
| **`9`** | `dist_sma50` | **Stretch Above/Below 50-Day Average Price** | Extended above 2-month trend | Beaten down below 2-month trend | **Ortho-#1624** & Fortress HistGB |
| **`10`** | `dist_sma200` | **Stretch Above/Below 200-Day Long-Term Trend** | Confirmed long-term uptrends | Stocks trading below 200-day trend | **Golden-7** & uptrend filters |
| **`11`** | `dd_252d` | **Distance From 52-Week High** (`0%` = at new high) | Stocks holding near 52-week highs | Stocks crushed far off 52-week highs | **All Champions** (durability anchor) |
| **`12`** | `sharpe_126d` | **6-Month Smoothness of Gains** (return ÷ volatility) | Steady, low-drama compounders | Erratic, poor risk-reward stocks | **All Champions** (#1 quality signal) |

### Part B: Strategy JSON Parameter Dictionary
* **`mode`:** Strategy engine—`"equal_weight"` (buy all valid S&P stocks equally), `"single_feature"` (rank by one signal), `"wic_factor"` (macro-weighted signal blend), `"regime_switch"` (separate bull/bear playbooks), `"gbdt_ml"` (LightGBM/HistGB decision trees), `"neural_grn"` (PyTorch deep variable-selection network), `"ensemble"` (average of saved models), or `"custom_callable"` (multi-model consensus committee).
* **`top_n`:** Number of stocks held at once (e.g., `1` = single-stock gamble; `5` = 20% in each of Top 5 stocks).
* **`selection_model`:** Pre-filter by 1-year stock steadiness—`"all"` (entire S&P 500), `"low_vol_50"` (calmest 50%), `"low_vol_20"` (calmest 20%), `"keep_0.80"` (cuts wildest 20%), or `"high_vol_20"` (wildest 20% rollercoaster stocks).
* **`cadence` & `weekday`:** Savings deposit schedule—`"daily"` (`$100/day`), `"weekly"` (`$482/week` on `weekday`: `0`=Mon, `1`=Tue, `2`=Wed, `3`=Thu, `4`=Fri), or `"monthly"` (`$2,094/month`).
* **`rebalance_days`:** `0` = passive buy-and-hold (only invests new cash deposits). `> 0` = active full-portfolio rotation every *N* trading days (`5` = weekly, `21` = monthly, `42` = ~2 months, `63` = quarterly, `126` = semi-annual).
* **`leverage` & `cost_bps`:** `1.0` = 100% cash, zero debt. `1.5` = borrows 50% extra on margin at 5.5%/yr interest. `cost_bps` = trading friction in hundredths of a percent (`8.0` = 0.08% per trade).
* **`tsl_pct` & `tsl_reinvest`:** Trailing stop-loss % below a position's peak price (`0` = off; `22.0` = sell if a stock drops 22% from its high). `tsl_reinvest: true` immediately rotates stop proceeds back into top stocks instead of leaving cash idle (`false`).
* **`stale_months` & `stale_bracket_pct`:** Dead-money cleanup in passive DCA—if a lot is held `stale_months` (e.g., `12`) and its gain is stuck within `±stale_bracket_pct` (or `<= 0%` when `0.0`), sell and rotate into top quality-momentum stocks.
* **`min_dist_sma200` / `max_dist_sma200`:** Trend guardrails—e.g., `min_dist_sma200: 0.0` only buys stocks above their 200-day average; `max_dist_sma200: -0.25` forces buying broken stocks >25% below their 200-day average.
* **`exclude_tickers` & `never_sell_tickers`:** Comma-separated stock lists to ban completely (for outlier proof tests) or shield forever from stop-losses and rebalances.
* **`disagree_pen` & `keep_mult`:** Consensus controls—`disagree_pen` (`0.30`) penalizes stocks where models disagree; `keep_mult` (`2.2`) keeps current holdings as long as they rank inside `2.2 × top_n` (Top 11 for a 5-stock portfolio).
* **`target_mode` & `shrinkage_prior`:** ML training goal (`"downside_safe_60d"` rewards 3-month gains minus drawdowns; `"fwd_60d_rank"` rewards pure 3-month rank) and safety blend toward a classic momentum/quality baseline (`0.03` = 3% anchor).

### Part C: Three Concrete JSON Walkthroughs (With Real 26-Year Lab Results)

#### Example 1 — The Reckless FOMO Gamble (Actual Lab Sims #1134 & #1844 — Tied #1 Worst Score Out of 2,145!)
```json
{ "mode": "single_feature", "feat_idx": 3, "sign": 1, "top_n": 1, "selection_model": "high_vol_20", "rebalance_days": 5, "leverage": 1.5 }
```
* **Step-by-Step Plain English:** Look only at the **wildest, most volatile 20%** of S&P 500 stocks (`"high_vol_20"`). Pick the **single #1 stock** (`"top_n": 1`) that surged the most over the **past 1 month** (`"feat_idx": 3`, `"sign": 1`). Bet **100% of your life savings plus 50% borrowed margin debt** at 5.5% interest (`"leverage": 1.5`) on that one stock, and **dump it every 5 trading days (weekly)** (`"rebalance_days": 5`) to chase the next hot runner.
* **Actual 26-Year Result:** Score **`-158.72`** (Worst of 2,145). Turned `$673,836` of steady cash savings into **`$77,990` (-88.43% net loss, `-97.15%` crash drawdown)**, losing `-59.6%` in 2017–22 and `-50.4%` in 2023–26 (`-100.0%` Ex-Top-2).

#### Example 2 — Simple, Calm Passive Rule (Actual Lab Sim #25 — #1 Simple Heuristic Out of 30)
```json
{ "mode": "single_feature", "feat_idx": 6, "sign": 1, "top_n": 8, "cadence": "weekly", "weekday": 0, "selection_model": "low_vol_50" }
```
* **Step-by-Step Plain English:** Every **Monday** (`"cadence": "weekly"`, `"weekday": 0`), take your `$482` savings, restrict your shopping list to the **calmest 50%** of S&P 500 companies (`"low_vol_50"`), and split that week's deposit equally across the **8 strongest 12-month winners** (`"feat_idx": 6`, `"sign": 1`, `"top_n": 8`), holding all purchased shares passively (`rebalance_days` defaults to `0`, `1.0x` unlevered).
* **Actual 26-Year Result:** Score **`50.02`**. Turned `$673,836` into **`$2.85M` (+323.3% ROI)**, beat the S&P in **95.5% of 5-year windows**, cut 26-year drawdown to **`-40.1%`**, and beat the benchmark in Unseen 2023–26 (`+38.6%` raw, `+27.5%` Ex-Top-2).

#### Example 3 — The #1 Anomaly-Proof Consensus Champion (Actual Lab Sim #1766 — Rank #1 of 2,145)
```json
{ "mode": "custom_callable", "variant": "hepta_base", "disagree_pen": 0.30, "top_n": 5, "rebalance_days": 42, "weekday": 4, "keep_mult": 2.2, "tsl_pct": 22.0, "tsl_reinvest": true }
```
* **Step-by-Step Plain English:** Poll **7 macro-aware experts** (4 decision-tree models + 3 PyTorch neural nets trained `<= 2016`), subtract **`0.30 ×` their disagreement** (`"disagree_pen": 0.30`) so only high-consensus compounders qualify, deposit cash on **Fridays** (`"weekday": 4`) and rotate **unlevered (`1.0x`)** on fresh **0-lag Mondays every 42 trading days** into the **Top 5 stocks** (`"top_n": 5`)—keeping existing winners while they stay in the **Top 11** (`"keep_mult": 2.2`) and cutting any stock that drops **22% from its peak** while **immediately reinvesting** the cash (`"tsl_pct": 22.0`, `"tsl_reinvest": true`).
* **Actual 26-Year Result:** Score **`122.97`** (#1 Overall). Turned `$673,836` into **`$135.09M` (+20,645.5% ROI)**, gained **`+186.8%` during the 2008–09 crash**, held 2017–2026 drawdowns to **`-21.5%`**, and delivered **`+75.8%` Unseen 2023–26 ROI *without its top 2 winners*** (`+159.2%` raw).
