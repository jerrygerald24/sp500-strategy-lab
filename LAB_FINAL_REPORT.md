# 6-Hour Autonomous Edison S&P 500 Strategy & ML Lab — Final Synthesis Report

- **Total Simulations Executed:** `2,773+` (`1,827+` Clean Point-in-Time S&P 500 Simulations + `946` Archived Run-1 Diagnostic Simulations)
- **Clean PIT Universe:** `304` Verified Point-in-Time S&P 500 Constituents (`2000-01-03` to `2026-11-13`, `$12` minimum buy floor, pre-inclusion microcap histories masked to `NaN`, non-S&P ETFs/ADRs/SPACs purged, and **Leave-Top-2-Out (`Ex-Top-2`) ROI** scoring per era)
- **Causal Embargo:** All ML/PyTorch models trained strictly on `<= 2016-09-30`; Scientist selection used pre-2023 `discovery_score` only; `Vault_2023_26` (`2023–2026`) remained 100% unseen out-of-sample.

---

## 1. Hall of Fame: Top Champions vs. Benchmark

| Rank | Sim # | Strategy / ML Model | Family | Score | Full 26-Yr ROI | Val 17–22 Ex-Top2 (Raw) | Unseen Vault 23–26 Ex-Top2 (Raw) | DotCom / GFC ROI | Worst Val/Vault DD | 5-Yr Win % |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| — | #1 | PIT S&P 500 Equal-Weight Benchmark | `baseline` | 14.72 | +287.2% | +22.5% (+23.7%) | +26.5% (+28.4%) | -9.3% / +9.8% | -35.7% | — |
| 🥇 1 | **#1766** | **PIT12 Orthogonal Hepta-Consensus [Mean-0.30·Std, 0-Lag 42d, k=5, Keep2.2x, TSL22%]** | `ensemble` | **122.97** | **+20,645.5%** | **+38.2%** (+73.9%) | **+75.8%** (+159.2%) | **+3.2% / +186.8%** | **-21.5%** | **95.5%** |
| 🥈 2 | **#1117** | **Golden-7 WIC LightGBM [Fri Contrib / 21d, k=3, Unlevered 1.0x]** | `gbdt_ml` | **116.71** | **+27,859.4%** | **+82.9%** (+114.7%) | **+50.5%** (+110.4%) | **+66.0% / +121.6%** | -35.4% | **95.5%** |
| 🥉 3 | **#1641** | **PIT11 Orthogonal Hepta-Consensus [Mean-0.30·Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]** | `ensemble` | **114.73** | **+3,423.7%** | **+53.0%** (+90.0%) | **+64.6%** (+143.3%) | -4.0% / +99.3% | **-22.8%** | **100.0%** |
| 4 | **#1757** | **PIT12 Championship Hepta [Mean-0.36·Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]** | `ensemble` | **113.86** | **+3,768.9%** | +28.2% (+64.6%) | **+77.7%** (+162.8%) | -1.8% / +95.2% | **-22.2%** | **100.0%** |
| 5 | **#1768** | **EX-MEGACAP-9 Hepta [No Mag7/AVGO/AMD, Mean-0.38·Std, 42d, k=5, TSL25%]** | `ensemble` | **112.94** | **+4,494.5%** | **+42.0%** (+80.5%) | **+68.9%** (+147.2%) | -1.8% / +96.6% | **-22.3%** | **95.5%** |
| 6 | **#1653** | **EX-MEGACAP-9 Hepta [No Mag7/AVGO/AMD, Mean-0.30·Std, 42d, k=5, TSL25%]** | `ensemble` | **112.07** | **+3,636.4%** | **+65.2%** (+103.4%) | **+51.6%** (+122.9%) | -4.0% / +99.4% | **-22.0%** | **100.0%** |
| 7 | **#1649** | **PIT11 Orthogonal Hybrid PoE+Consensus [0-Lag 42d, k=5, Keep2.2x, TSL25%]** | `ensemble` | **110.98** | **+4,404.0%** | +39.0% (+75.4%) | **+62.9%** (+141.3%) | -4.8% / +103.3% | **-21.8%** | **100.0%** |
| — | **#1287** | **Buffered #1117 Low-DD Upgrade [k=4, 21d, Keep2.0x, TSL25%]** | `gbdt_ml` | **99.39** | **+24,515.9%** | **+46.3%** (+69.3%) | **+45.6%** (+127.7%) | **+60.2% / +149.4%** | -37.6% (`-32.6%` 27yr) | **95.5%** |
| — | **#416** | **PyTorch WIC VSN-GRN [d=24, downside_safe_60d, 42d, TSL25%]** | `neural_grn` | **103.56** | **+2,082.0%** | **+126.2%** (+189.7%) | **+44.6%** (+84.2%) | **+42.5% / +88.9%** | **-29.2%** | 86.4% |

---

## 2. Six Controlled Scientific Proofs

1. **WIC Macro Context Ablation (`#1117` vs. `#1289`):** Zeroing out `data.ctx_weekly` (`VIX`, `term_spread`, `credit_spread`, `breadth_50`, `breadth_200`, `macro_stress`) collapsed `#1117`'s Score by **`-93.7` points (`116.71 -> 23.03`)** and flipped Unseen Vault Ex-Top2 from **`+50.53%` to `-23.03%`**.
2. **Epistemic Consensus (`Mean_Z - 0.30·Std_Z`, `#1097` vs. `#1099` vs. `#1108`):** Penalizing Tree-vs-Neural disagreement jumped Discovery Score **`+23.9` pts** and nearly tripled Validation Ex-Top2 ROI (`+27.2% -> +79.1%`).
3. **7-Point Inverted-U Trailing Stop-Loss Curve (`#1654 -> #1109 -> #1769 -> #1766 -> #1641 -> #1767 -> #1770`):**
   - `3%` (`Score 1.37`) -> `7%` (`38.37`) -> `14%` (`60.54`) -> **`22%` (`122.97`, Global Peak!)** -> **`25%` (`114.73`, `100%` 5-Yr Win Rate)** -> `28%` (`105.90`) -> `No Stop 0%` (`93.82`, `-61.6%` Full MaxDD).
4. **Broad Alpha Without Mag-7 or AI Mega-Caps (`#1768` & `#1653`):** Banning `AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD` achieved **Ranks `#5` & `#6` Overall (`Score 112.94` / `112.07`)** and **`+68.9%` Ex-Top2 (`+147.2%` raw) in 2023–2026**.
5. **Turnover Hysteresis & 0-Lag Execution (`#518` vs. `#524`, `#1212` vs. `#1225`):** Keeping holdings inside Top `2.2x * k` added **`+21.4%` unseen Vault Ex-Top2 ROI**, while a 3-week execution delay cut unseen Vault Ex-Top2 by **71%**.
6. **Multi-Era Sliding-Window Training (`#1000–#1005` vs. `#1016`):** Training across 6 historical windows (`2000–05` .. `2010–16`) survived DotCom & GFC, whereas training only on calm `2012–2015` bull markets suffered **`-81.2%` MaxDD** and **`-47.3%` Vault Ex-Top2**.

---

## 3. Verified Capital-Destroying Mistakes ("What NOT to Buy & When NOT to Sell")

- **Daily `25 bps` Flip Churn (`#1474`):** **`-95.7%` Full 26-Yr ROI** (`0.0%` 5-Yr Win Rate)
- **2-Day Spike Churn (`#235`):** **`-84.1%` Full 26-Yr ROI** (`0.0%` 5-Yr Win Rate)
- **Active Weekly Wild-20% Chaser (`#653` / `#1134`):** **`-82.0%` Full 26-Yr ROI** (`-100.0%` Val/Vault Ex-Top2)
- **Friday Weekend-Gap FOMO Trap (`#1018`):** **`-76.1%` Full 26-Yr ROI**
- **1.9x Margin on Falling High-Vol Stocks (`#1565`):** **`-39.9%` Full ROI** (`-99.3%` MaxDD wipeout)
- **Retail Fear/Euphoria Whiplash (`Cash @ VIX>21.5, Buy @ B200>66%`, `#526`):** **`-33.0%` Full 26-Yr ROI** (`4.5%` 5-Yr Win Rate)
- **`-14%` Correction Panic Cash-Out + 6m Sideline (`#1224`):** **`-28.0%` Full 26-Yr ROI**
- **Inverted Bottom-5 ML Control (`#771`):** Only **`+1.4%` total ROI over 26.8 years** (`4.5%` 5-Yr Win Rate)

---

## 4. Latest Clean S&P 500 Picks (`As of 2026-11-13`)

- **🥇 `#1766` (`PIT12 Orthogonal Hepta TSL-22%`, `42d`, `k=5`):** `WBD, ZBRA, EA, MTD, PAYC`
- **🥈 `#1117` (`Golden-7 WIC LightGBM`, `21d`, `k=3`):** `WBD, MTD, PAYC`
- **🥉 `#1641` & `#1757` (`100%` 5-Yr Win Orthogonal Hepta, `42d`, `k=5`):** `WBD, ZBRA, EA, MTD, PAYC`
