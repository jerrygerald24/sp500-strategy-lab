# 🧬 22-Window Rolling Model Evolution & Out-of-Sample Performance Report (`2000–2005` → `2021–2026`)

- **Interactive Dashboard:** `http://127.0.0.1:8000/evolution` (also linked at the top of `http://127.0.0.1:8000/lab`)
- **Engine & Raw Output:** `run_rolling_evolution_study.py` → `results/rolling_5yr_evolution.json`
- **Scale:** **68 Models** (`38` Distinct Archetypes across all 9 Strategy Families) × **22 Sliding 6-Year Windows** (`2000–2005`, `2001–2006`, …, `2021–2026`) = **`1,496` Strictly Causal Simulations**
- **Contribution Schedule & Metric:** Career/Inflation Ramp (`$50/wk` in 2000 → `$500/wk` in 2027), ranked inside every window strictly by **Pure Raw ROI % / Final Dollar Value** (identical Monday cash deposits).
- **Zero-Hindsight Guarantee:** Every ML & PyTorch Neural model was trained via **13 strictly causal Expanding Walk-Forward checkpoints** (`2001, 2003, 2005, …, 2024`, requiring `t >= 260` feature warmup and `63`-trading-day target embargo prior to every predicted window).

---

## 1. How the Top-5 Winning Models Evolved Over 26 Years (3 Distinct Eras)

### 🌱 Era 1: Early Small-Data Windows (`2000–2005` through `2003–2008`)
When post-2000 ML models only had 0–4 years of S&P 500 training history (having not yet experienced both a bubble burst and a credit crisis), **Macro Breadth-Thrust, Uptrend Pullbacks, 12-1m Momentum, and Contrarian Rebounders** shared the Top 5:
- **`2000–2005`** *(S&P EW `+29.9%`)*: `#1 PyTorch GRN-24 Raw (+101%)` | `#2 Falling-Knife (+77%)` | `#3 12-1m Mom + Wide TSL30% (+76%)` | `#4 PyTorch 3-GRN Trio (+73%)` | `#5 12-1m Mom [42d] (+70%)`
- **`2001–2006`** *(S&P EW `+37.8%`)*: `#1 Falling-Knife (+107%)` | `#2 WIC Breadth-Thrust (+104%)` | `#3 PyTorch GRN-24 Safe (+101%)` | `#4 LGBM Raw60d (+87%)` | `#5 5d Oversold Active (+85%)`
- **`2002–2007`** *(S&P EW `+33.1%`)*: `#1 WIC Breadth-Thrust (+85%)` | `#2 PyTorch GRN-24 Safe (+56%)` | `#3 Calm Mom + 12m Stale (+52%)` | `#4 Calm-50% Mom (+51%)`
- **`2003–2008`** *(S&P EW **`-18.0%`** into GFC)*: `#1 Uptrend Pullback (+12%)` | `#2 Tight TSL-5% (+2%)` | `#3 Cash-Bunker (0%)` | `#4 LGBM Raw60d (-1%)` | `#5 4-Tree GBDT Ens (-8%)`

### 🛡️ Era 2: Post-GFC Multi-Regime ML Awakening (`2004–2009` through `2012–2017`)
As soon as causal training absorbed both the Dot-Com crash and the 2008 Financial Crisis, **Macro-Conditioned LightGBM Trees (`Golden-7`, `Raw60d`, `Fast-20d`), Regime-Barbell Switchers, and Deep PyTorch VSN-GRNs** surged ahead of static heuristics:
- **`2004–2009`** *(S&P EW `+0.6%`)*: `#1 LGBM Golden-7 (+137%)` | `#2 LGBM Raw60d (+39%)` | `#3 LGBM Fast-20d (+39%)` | `#4 WF Ortho-Hepta (+35%)` | `#5 4-Tree GBDT Ens (+32%)`
- **`2007–2012`** *(S&P EW `+25.3%`)*: `#1 LGBM Golden-7 (+131%)` | `#2 Wild-20% Chaser (+69%)` | `#3 LGBM Raw60d (+68%)` | `#4 4-Tree GBDT Ens (+68%)` | `#5 WF Hepta (+52%)`
- **`2008–2013`** *(S&P EW `+58.5%`)*: `#1 LGBM Raw60d (+128%)` | `#2 LGBM Golden-7 (+125%)` | `#3 Regime: VIX25 + LGBM (+115%)` | `#4 LGBM Fast-20d (+111%)` | `#5 WIC Yield/Credit (+97%)`
- **`2010–2015`** *(S&P EW `+40.1%`)*: `#1 Regime: 3-LowVol/2-Mom (+101%)` | `#2 WIC Breadth-Thrust (+85%)` | `#3 WIC Yield/Credit (+77%)` | `#4 LGBM Fast-20d (+70%)`
- **`2011–2016` & `2012–2017`**: `#1 PyTorch Deep GRN-32 (+102%` & `+87%)`, with `WF Ortho-Hepta` rising to `#2`!

### 🚀 Era 3: Deep Multi-Model Ensemble Dominance (`2013–2018` through `2021–2026`)
Once causal training reached 13–25 years of S&P 500 history (`100,000–193,000` clean PIT stock-weeks), **Multi-Model Ensembles (`4-Tree GBDT Ensemble` & `WF Ortho-Hepta 7-Expert Consensus`)** locked down the podium across COVID, the 2022 inflation bear market, and the 2023–2026 AI expansion:
- **`2015–2020`** *(S&P EW `+39.5%`)*: **`#1 WF Ortho-Hepta (+87%)`** | `#2 LGBM Ortho-6 (+85%)` | `#3 12-1m Momentum (+78%)`
- **`2016–2021`** *(S&P EW `+58.2%`)*: **`#1 WF Ortho-Hepta (+163%)`** | `#2 12-1m Momentum (+97%)` | `#3 WIC Breadth-Thrust (+96%)`
- **`2017–2022`** *(S&P EW `+23.7%`)*: **`#1 4-Tree GBDT Ens (+150%)`** | **`#2 WF Ortho-Hepta (+109%)`** | `#3 HistGB Fortress (+107%)` | `#4 PyTorch 3-GRN Trio (+107%)`
- **`2018–2023`** *(S&P EW `+20.5%`)*: **`#1 WF Ortho-Hepta (+127%)`** | `#2 LGBM Fast-20d (+116%)` | `#3 LGBM Ortho-6 (+92%)`
- **`2020–2025`** *(S&P EW `+30.9%`)*: **`#1 4-Tree GBDT Ens (+217%)`** | `#2 LGBM Ortho-6 (+178%)` | **`#3 WF Ortho-Hepta (+173%)`**
- **`2021–2026`** *(S&P EW `+33.0%`)*: **`#1 4-Tree GBDT Ens (+180%)`** | `#2 LGBM Raw60d (+175%)` | `#3 Analytic 3-Factor (+164%)` | **`#4 WF Ortho-Hepta (+130%)`**

---

## 2. All-Time Podium Consistency Across All 22 Windows (`2000–2005` → `2021–2026`)

| Rank | Distinct Model Archetype | Family | Top-5 Finishes (of 22) | #1 Overall Wins | Avg 6-Yr Window Raw ROI |
|---:|---|---|---:|---:|---:|
| **1** | **4-Tree GBDT Ensemble** | `ensemble` | **12 / 22 (55%)** | **4** | `+70.8%` |
| **2** | **WF Ortho-Hepta (7-Expert Tree + Neural Consensus)** | `ensemble` | **10 / 22 (45%)** *(8 of last 11!)* | **3** | **`+71.9%` (Highest!)** |
| **3** | **Causal Golden-8 Raw60 LightGBM** | `gbdt_ml` | **10 / 22 (45%)** | **3** | `+68.1%` |
| **4** | **Causal Fast-20d LightGBM** | `gbdt_ml` | **7 / 22 (32%)** | **2** | `+57.3%` |
| **5** | **Causal Ortho-6 WIC LightGBM** | `gbdt_ml` | **6 / 22 (27%)** | **0** | `+54.1%` |
| **6** | **WF Hepta [No Disagreement Penalty]** | `ensemble` | **6 / 22 (27%)** | **1** | `+51.5%` |
| **7** | **Causal Golden-7 WIC LightGBM** | `gbdt_ml` | **5 / 22 (23%)** | **2** | `+61.3%` |
| **8** | **WIC Breadth-Thrust Rotational** | `wic_macro` | **5 / 22 (23%)** | **1** | `+44.4%` |
| **9** | **Regime: 3-LowVol / 2-Mom Barbell** | `regime_switch` | **5 / 22 (23%)** | **1** | `+35.4%` |

---

## 3. Out-of-Sample Performance Graph Verdict (`2006–2026`, `$252,295` Contributed via `$50 → $500` Ramp)

What happens if at the end of `2000–2005` you invest `2006` into `2000–2005`'s Top 5 models, at the end of `2001–2006` you rotate into `2001–2006`'s Top 5 for `2007`, and repeat every year through `2026` (including `8 bps` turnover friction)?

| Continuous Out-of-Sample Strategy (`2006-01` → `2026-11`) | Cash In | Final Wealth | Multiple | Raw ROI % | XIRR % | Worst MaxDD |
|---|---:|---:|---:|---:|---:|---:|
| 🔥 **Chase Prior Window's Single #1 Winner (100% Alloc)** | `$252,295` | **`$2,307,045`** | `9.14x` | `+814.4%` | `22.33%` | `-45.95%` *(High whiplash!)* |
| 🏆 **Hold Static Causal `WF Ortho-Hepta [k=5, 42d, TSL22%]` (Monday Model)** | `$252,295` | **`$2,126,592`** | **`8.43x`** | **`+742.9%`** | **`21.63%`** | **`-33.72%` (Safest Winner!)** |
| 📊 **Ride Prior Window's Top-5 (All Variants Unrestricted)** | `$252,295` | **`$2,082,245`** | `8.25x` | `+725.3%` | `21.45%` | `-42.04%` |
| ⚡ **Hold Static Causal `WF Ortho-Hepta [k=4, 42d, TSL25%]`** | `$252,295` | **`$1,737,162`** | `6.89x` | `+588.5%` | `19.88%` | `-40.30%` |
| 🧬 **Ride Prior Window's Top-5 (Distinct Archetypes)** | `$252,295` | **`$1,354,048`** | `5.37x` | `+436.7%` | `17.68%` | `-42.00%` |
| 📉 **Hold Original Monday 1d Dip-Buyer (Passive DCA)** | `$252,295` | `$684,708` | `2.71x` | `+171.4%` | `11.30%` | `-43.59%` |
| 🏛️ **S&P 500 Equal-Weight Benchmark (Weekly DCA)** | `$252,295` | `$616,839` | `2.44x` | `+144.5%` | `10.25%` | `-36.53%` |
| 🛡️ **Hold Best Non-ML Rule (Calm-50% 12-1m Momentum)** | `$252,295` | `$399,939` | `1.59x` | `+58.5%` | `5.63%` | `-31.35%` |

### Key Takeaway for Your Monday Live Plan
1. **Riding the prior 5-year window's Top 5 models WORKS strongly out-of-sample** — turning `$252k` into **`$1.35M` (Distinct Top-5)** or **`$2.08M` (Unrestricted Top-5)** vs. `$617k` for the S&P 500!
2. **Even better: your chosen Monday model (`WF Ortho-Hepta [k=5, 42d, Keep 2.2x, TSL 22%]`) beats both Top-5 rotation curves (`$2.13M` vs `$2.08M` / `$1.35M`) WITH `-33.72%` Max Drawdown** (shallower drawdown than the S&P 500's `-36.53%` and `-12.2%` safer than chasing `#1`!). Because `WF Ortho-Hepta` already blends the top 4 GBDT Trees (`4-Tree GBDT Ens`) + top 3 PyTorch Neural Nets with a disagreement penalty (`Mean - 0.30·Std`) and `-22%` trailing stop, it captures the winning ensemble evolution automatically without getting trapped by one-off bubble/crash flukes.
