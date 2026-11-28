"""
Autonomous 1,000-Simulation Research Lab Runner (Run 2 — Clean PIT S&P 500 + Full Parameter Space).

Covers 100% of user StrategyConfig parameters AND explicitly discovers BOTH:
  - What NOT to buy & When NOT to sell ("Broken Filaments" — value traps, FOMO spikes,
    tight stop-loss whipsaws, premature stale selling, single-stock gambles, panic bottom exits)
  - Anomaly-Proof Champions verified by Leave-Top-2-Out (`Ex-Top-2`) ROI across 6 eras
    and 22 sliding 5-year windows!
"""
from __future__ import annotations

import importlib.util
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from lab_engine import (
    FEATURE_NAMES,
    MarketLabData,
    classify_current_regime,
    evaluate_picker,
    fit_gbdt_weekly_scores,
    fit_neural_grn_weekly_scores,
    load_lab_data,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WAVES_DIR = BASE_DIR / "lab_waves"
try:
    WAVES_DIR.mkdir(exist_ok=True)
except OSError:
    pass

EXP_PATH = DATA_DIR / "lab_experiments.jsonl"
CHAMP_PATH = DATA_DIR / "lab_champions.json"
NOTES_PATH = DATA_DIR / "lab_notebook.jsonl"
STATUS_PATH = DATA_DIR / "lab_status.json"
LEADERBOARD_MD = BASE_DIR / "LAB_LEADERBOARD.md"


def make_score_picker(
    data: MarketLabData,
    score_fn,
    top_n: int = 5,
    selection_model: str = "all",
    min_dist_sma200: float | None = None,
    max_dist_sma200: float | None = None,
    bear_cash_frac: float = 0.0,
    bear_breadth_thresh: float = 0.35,
    bear_stress_thresh: float = 0.90,
):
    vol_252 = data.feats[8]
    dist_200 = data.feats[10]
    b200 = data.regime["breadth_200"]
    stress = data.regime["macro_stress"]

    def _picker(wi: int, t: int, valid_idx: np.ndarray) -> tuple[np.ndarray, float]:
        cand = valid_idx
        if min_dist_sma200 is not None and t >= 60:
            d2 = dist_200[t, cand]
            sub = cand[np.isfinite(d2) & (d2 >= min_dist_sma200)]
            if len(sub) >= max(top_n, 4):
                cand = sub
        if max_dist_sma200 is not None and t >= 60:
            d2 = dist_200[t, cand]
            sub = cand[np.isfinite(d2) & (d2 <= max_dist_sma200)]
            if len(sub) >= max(top_n, 4):
                cand = sub

        if selection_model != "all" and t >= 40 and len(cand) > 12:
            v = np.nan_to_num(vol_252[t, cand], nan=np.median(np.nan_to_num(vol_252[t, cand], nan=0.02)))
            if selection_model == "low_vol_50":
                k_v = min(len(cand) - 1, max(1, int(len(cand) * 0.50)))
                cand = cand[np.argpartition(v, k_v)[:k_v]]
            elif selection_model == "low_vol_20":
                k_v = min(len(cand) - 1, max(1, int(len(cand) * 0.20)))
                cand = cand[np.argpartition(v, k_v)[:k_v]]
            elif selection_model == "high_vol_20":
                k_v = min(len(cand) - 1, max(1, int(len(cand) * 0.20)))
                cand = cand[np.argpartition(v, -k_v)[-k_v:]]
            elif selection_model.startswith("keep_"):
                frac = float(selection_model.split("_")[1])
                k_v = min(len(cand) - 1, max(1, int(len(cand) * frac)))
                if k_v < len(cand):
                    cand = cand[np.argpartition(v, k_v)[:k_v]]

        sc = score_fn(wi, t, cand)
        finite = np.isfinite(sc)
        cand = cand[finite]
        sc = sc[finite]
        if len(cand) == 0:
            return np.array([], dtype=np.int32), 1.0

        k = min(top_n, len(cand))
        chosen = cand if k >= len(cand) else cand[np.argpartition(sc, -k)[-k:]]

        cash_frac = 0.0
        if bear_cash_frac > 0.0 and (b200[t] < bear_breadth_thresh or stress[t] > bear_stress_thresh):
            cash_frac = bear_cash_frac
        return chosen, cash_frac

    return _picker


def build_wave_1_full_parameter_grid() -> list[dict]:
    """Wave 1 (30 Sims): Full User Parameter Sweep — Cadence (D/W/M), Weekday (Mon-Fri), Basket (1..25), Sleeves & Exclusions."""
    specs = [
        {"name": "PIT S&P 500 Equal-Weight Benchmark (Weekly Mon)", "family": "baseline", "params": {"mode": "equal_weight", "cadence": "weekly", "weekday": 0}, "rationale": "Clean Point-in-Time S&P 500 baseline (zero pre-inclusion microcaps/ETFs/ADRs)."},
        {"name": "PIT S&P 500 Equal-Weight (Daily $100/d)", "family": "baseline", "params": {"mode": "equal_weight", "cadence": "daily"}, "rationale": "Tests daily DCA vs weekly DCA on identical annual capital."},
        {"name": "PIT S&P 500 Equal-Weight (Monthly $2094/mo)", "family": "baseline", "params": {"mode": "equal_weight", "cadence": "monthly"}, "rationale": "Tests monthly DCA vs weekly DCA."},
        {"name": "Calm-50% Low-Vol Equal-Weight Sleeve", "family": "baseline", "params": {"mode": "equal_sleeve", "selection_model": "low_vol_50"}, "rationale": "Calmest 50% S&P 500 equal-weight baseline."},
        {"name": "Calm-20% Low-Vol Equal-Weight Sleeve", "family": "baseline", "params": {"mode": "equal_sleeve", "selection_model": "low_vol_20"}, "rationale": "Calmest 20% (~60 stocks) defensive baseline."},
    ]

    # Cadence & Weekday comparisons (Daily 1d, Weekly Mon-Fri 5d, Monthly 20d)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    for wd in range(5):
        specs.append({
            "name": f"Weekly ({day_names[wd]}) Dip-Buying Top-5 (5d Losers)",
            "family": "heuristic",
            "params": {"mode": "single_feature", "feat_idx": 1, "sign": -1.0, "top_n": 5, "cadence": "weekly", "weekday": wd, "selection_model": "all"},
            "rationale": f"Tests day-of-week effect ({day_names[wd]}) for weekly 5d dip-buying.",
        })
    for wd in [0, 2, 4]:
        specs.append({
            "name": f"Weekly ({day_names[wd]}) Momentum Top-5 (5d Gainers)",
            "family": "heuristic",
            "params": {"mode": "single_feature", "feat_idx": 1, "sign": 1.0, "top_n": 5, "cadence": "weekly", "weekday": wd, "selection_model": "all"},
            "rationale": f"Tests day-of-week effect ({day_names[wd]}) for weekly 5d momentum.",
        })

    more = [
        ("Daily ($100/d) 1d Dip-Buying Top-5", 0, -1.0, 5, "daily", 0, "all", ""),
        ("Daily ($100/d) 1d Momentum Top-5", 0, 1.0, 5, "daily", 0, "all", ""),
        ("Monthly ($2094/m) 20d Dip-Buying Top-5", 3, -1.0, 5, "monthly", 0, "all", ""),
        ("Monthly ($2094/m) 20d Momentum Top-5", 3, 1.0, 5, "monthly", 0, "all", ""),
        ("Monthly ($2094/m) 12-1 Momentum Top-8", 6, 1.0, 8, "monthly", 0, "all", ""),
        # Basket size concentration sweep (Top 1 vs 3 vs 5 vs 10 vs 20)
        ("Single-Stock Gamble: Top-1 Weekly Gainer (k=1)", 1, 1.0, 1, "weekly", 0, "all", ""),
        ("Single-Stock Gamble: Bottom-1 Weekly Loser (k=1)", 1, -1.0, 1, "weekly", 0, "all", ""),
        ("12-1 Momentum Top-1 Single Stock (k=1)", 6, 1.0, 1, "weekly", 0, "all", ""),
        ("12-1 Momentum Top-5 (k=5)", 6, 1.0, 5, "weekly", 0, "all", ""),
        ("12-1 Momentum Top-10 Diversified (k=10)", 6, 1.0, 10, "weekly", 0, "all", ""),
        ("12-1 Momentum Top-20 Broad (k=20)", 6, 1.0, 20, "weekly", 0, "all", ""),
        ("Quality Sharpe-6m Top-8 (k=8)", 12, 1.0, 8, "weekly", 0, "all", ""),
        ("Calm-50% Dip-Buying Top-8", 1, -1.0, 8, "weekly", 0, "low_vol_50", ""),
        ("Calm-50% 12-1 Momentum Top-8", 6, 1.0, 8, "weekly", 0, "low_vol_50", ""),
        # Explicit user `exclude_tickers` mega-cap outlier stress tests!
        ("12-1 Momentum Top-8 [Excl: NVDA, AMD, AVGO, LLY, TSLA]", 6, 1.0, 8, "weekly", 0, "all", "NVDA, AMD, AVGO, LLY, TSLA"),
        ("Weekly Dip Top-8 [Excl: NVDA, AMD, AVGO, LLY, TSLA]", 1, -1.0, 8, "weekly", 0, "all", "NVDA, AMD, AVGO, LLY, TSLA"),
        ("Quality Sharpe Top-8 [Excl: NVDA, AAPL, MSFT, LLY, AVGO]", 12, 1.0, 8, "weekly", 0, "all", "NVDA, AAPL, MSFT, LLY, AVGO"),
    ]
    for title, fi, sgn, k, cad, wd, sel, excl in more:
        specs.append({
            "name": title,
            "family": "anti_pattern" if k == 1 else "heuristic",
            "params": {
                "mode": "single_feature",
                "feat_idx": fi,
                "sign": sgn,
                "top_n": k,
                "cadence": cad,
                "weekday": wd,
                "selection_model": sel,
                "exclude_tickers": excl,
            },
            "rationale": f"Cadence={cad}, TopN={k}, Sleeve={sel}, Excl='{excl}'.",
        })
    return specs


def build_wave_2_selling_science() -> list[dict]:
    """Wave 2 (30 Sims): When NOT to Sell vs Smart Rotation (TSL, Stale Exit, Bracket=0, Never-Sell)."""
    specs = []
    # 1) Tight Trailing Stop-Loss Whipsaws (proving why tight stops -> 3% cash destroy returns!)
    for tsl in [5.0, 8.0, 12.0, 18.0, 25.0, 35.0]:
        specs.append({
            "name": f"TSL-{int(tsl)}% -> Park in Cash (12-1 Mom Top-8)",
            "family": "anti_pattern" if tsl <= 12.0 else "sell_science",
            "params": {"mode": "single_feature", "feat_idx": 6, "sign": 1.0, "top_n": 8, "tsl_pct": tsl, "tsl_reinvest": False},
            "rationale": f"Tests {tsl}% Trailing Stop parking proceeds in 3% cash (tests premature stop-out & cash drag).",
        })
    # Compare identical TSL when REINVESTING proceeds instead of sitting in cash!
    for tsl in [10.0, 18.0, 25.0]:
        specs.append({
            "name": f"TSL-{int(tsl)}% -> Reinvest into Quality-Mom (12-1 Mom Top-8)",
            "family": "sell_science",
            "params": {"mode": "single_feature", "feat_idx": 6, "sign": 1.0, "top_n": 8, "tsl_pct": tsl, "tsl_reinvest": True},
            "rationale": f"Tests {tsl}% Trailing Stop when rotating proceeds back into stocks instead of cash forever.",
        })

    # 2) Premature Stale Exits vs Patient Stale Rotation + Bracket=0 (sell all red lots <=0%!)
    stale_tests = [
        ("Premature Sell: Dump All Red Lots (<=0%) After 1 Month (Dip-8)", 1, -1.0, 1, 0.0, "anti_pattern"),
        ("Premature Sell: Dump All Red Lots (<=0%) After 2 Months (Dip-8)", 1, -1.0, 2, 0.0, "anti_pattern"),
        ("Premature Sell: Dump All Red Lots (<=0%) After 2 Months (Mom-8)", 6, 1.0, 2, 0.0, "anti_pattern"),
        ("Sell Red Lots (<=0%) After 6 Months (Mom-8)", 6, 1.0, 6, 0.0, "sell_science"),
        ("Sell Red Lots (<=0%) After 12 Months (Mom-8)", 6, 1.0, 12, 0.0, "sell_science"),
        ("Sell Red Lots (<=0%) After 12 Months (Dip-8)", 1, -1.0, 12, 0.0, "sell_science"),
        ("Stale Flat Rotation: 6m (±10%) on Mom Top-8", 6, 1.0, 6, 10.0, "sell_science"),
        ("Stale Flat Rotation: 9m (±10%) on Mom Top-8", 6, 1.0, 9, 10.0, "sell_science"),
        ("Stale Flat Rotation: 9m (±20%) on Mom Top-8", 6, 1.0, 9, 20.0, "sell_science"),
        ("Stale Flat Rotation: 12m (±10%) on Mom Top-8", 6, 1.0, 12, 10.0, "sell_science"),
        ("Stale Flat Rotation: 12m (±20%) on Mom Top-8", 6, 1.0, 12, 20.0, "sell_science"),
        ("Stale Flat Rotation: 18m (±15%) on Mom Top-8", 6, 1.0, 18, 15.0, "sell_science"),
        ("Stale Flat Rotation: 24m (±15%) on Dip Top-8", 1, -1.0, 24, 15.0, "sell_science"),
        ("Stale Flat Rotation: 12m (±15%) on Quality Sharpe Top-8", 12, 1.0, 12, 15.0, "sell_science"),
        # 3) User's `never_sell_tickers` shield tests!
        ("TSL-15% WITH Never-Sell Compounders [AAPL,MSFT,COST,LLY,BRK-B,LIN,ORLY]", 6, 1.0, 8, 0, 0.0, "sell_science", 15.0, "AAPL, MSFT, COST, LLY, BRK-B, LIN, ORLY"),
        ("9m Stale(<=0%) WITH Never-Sell Compounders [AAPL,MSFT,COST,LLY,BRK-B,NVDA]", 1, -1.0, 8, 9, 0.0, "sell_science", 0.0, "AAPL, MSFT, COST, LLY, BRK-B, NVDA"),
        ("12m Stale(±18%) + TSL-25% Reinvest (Mom Top-8)", 6, 1.0, 8, 12, 18.0, "sell_science", 25.0, "", True),
        ("9m Stale(±20%) on Mom Top-8 [Excl: NVDA, AMD, AVGO, LLY, TSLA]", 6, 1.0, 8, 9, 20.0, "sell_science", 0.0, "", False, "NVDA, AMD, AVGO, LLY, TSLA"),
        ("Daily Dip-8 + Tight TSL-8% Whipsaw Trap", 0, -1.0, 8, 0, 0.0, "anti_pattern", 8.0, "", False, "", "daily"),
        ("Monthly Quality-Mom Top-8 + 12m Stale(±15%)", 6, 1.0, 8, 12, 15.0, "sell_science", 0.0, "", False, "", "monthly"),
        ("Friday Dip-8 + 12m Stale(±15%)", 1, -1.0, 8, 12, 15.0, "sell_science", 0.0, "", False, "", "weekly", 4),
    ]
    for item in stale_tests:
        title, fi, sgn, sm_or_k = item[0], item[1], item[2], item[3]
        if len(item) == 6:
            sm, sb, fam = item[3], item[4], item[5]
            specs.append({
                "name": title, "family": fam,
                "params": {"mode": "single_feature", "feat_idx": fi, "sign": sgn, "top_n": 8, "stale_months": sm, "stale_bracket_pct": sb},
                "rationale": f"Selling rule study: Stale={sm}m, Bracket={sb}%.",
            })
        else:
            k = item[3]
            sm = item[4]
            sb = item[5]
            fam = item[6]
            tsl = item[7] if len(item) > 7 else 0.0
            ns = item[8] if len(item) > 8 else ""
            tre = item[9] if len(item) > 9 else False
            excl = item[10] if len(item) > 10 else ""
            cad = item[11] if len(item) > 11 else "weekly"
            wd = item[12] if len(item) > 12 else 0
            specs.append({
                "name": title, "family": fam,
                "params": {
                    "mode": "single_feature", "feat_idx": fi, "sign": sgn, "top_n": k,
                    "stale_months": sm, "stale_bracket_pct": sb, "tsl_pct": tsl,
                    "tsl_reinvest": tre, "never_sell_tickers": ns, "exclude_tickers": excl,
                    "cadence": cad, "weekday": wd,
                },
                "rationale": f"Tests {title}.",
            })
    return specs


def build_wave_3_what_not_to_buy_vs_protected_dip() -> list[dict]:
    """Wave 3 (25 Sims): Explicit Anti-Patterns ('What NOT to Buy') vs Protected Quality Dip-Buying."""
    specs = [
        # Anti-Patterns: Value Traps, Falling Knives, Wild FOMO, Panic Cash-Out at Bottoms
        {"name": "💀 Falling Knife Trap: Bottom-3 Losers >25% Below SMA200", "family": "anti_pattern", "params": {"mode": "single_feature", "feat_idx": 3, "sign": -1.0, "top_n": 3, "max_dist_sma200": -0.25}, "rationale": "Buys deeply broken stocks (>25% below 200d SMA) — classic value-trap mistake."},
        {"name": "💀 Falling Knife Trap: Bottom-5 Losers >20% Below SMA200 + Tight TSL-10%", "family": "anti_pattern", "params": {"mode": "single_feature", "feat_idx": 1, "sign": -1.0, "top_n": 5, "max_dist_sma200": -0.20, "tsl_pct": 10.0}, "rationale": "Catches falling knives AND stops out on 10% further dip — double mistake."},
        {"name": "💀 Wildest-20% High-Vol 1-Day FOMO Spike Chaser (k=3)", "family": "anti_pattern", "params": {"mode": "single_feature", "feat_idx": 0, "sign": 1.0, "top_n": 3, "selection_model": "high_vol_20"}, "rationale": "Chases 1-day spikes inside the top 20% wildest-volatility stocks."},
        {"name": "💀 Wildest-20% High-Vol Deepest 20d Losers (k=3)", "family": "anti_pattern", "params": {"mode": "single_feature", "feat_idx": 3, "sign": -1.0, "top_n": 3, "selection_model": "high_vol_20"}, "rationale": "Buys crashing high-volatility distressed S&P laggards."},
        {"name": "💀 Worst-Sharpe Junk Chaser (Bottom-5 6m Sharpe)", "family": "anti_pattern", "params": {"mode": "single_feature", "feat_idx": 12, "sign": -1.0, "top_n": 5}, "rationale": "Buys stocks with the worst risk-adjusted 6m trend."},
        {"name": "💀 Deepest 52-Week Drawdown Laggards (Bottom-5 dd_252d)", "family": "anti_pattern", "params": {"mode": "single_feature", "feat_idx": 11, "sign": -1.0, "top_n": 5}, "rationale": "Buys the 5 stocks farthest below their 52-week highs (anti-durability)."},
        {"name": "💀 Panic-at-Bottom Mistake: 90% Cash Whenever VIX > 24 (Misses Recoveries)", "family": "anti_pattern", "params": {"mode": "single_feature", "feat_idx": 1, "sign": -1.0, "top_n": 5, "bear_cash_frac": 0.90, "bear_breadth_thresh": 0.52}, "rationale": "Refuses to buy equities whenever market dips slightly, missing cheap DCA accumulation."},
        {"name": "💀 Overextended Blow-Off Chaser (>30% Above SMA200 + Top 5d Surge, k=3)", "family": "anti_pattern", "params": {"mode": "single_feature", "feat_idx": 1, "sign": 1.0, "top_n": 3, "min_dist_sma200": 0.30}, "rationale": "Chases parabolic stocks >30% stretched above 200d SMA right after a 5-day surge."},

        # Contrasting Smart / Protected Dip & Pullback Strategies!
        {"name": "Smart Dip: 5d Pullback ONLY in Stocks > SMA200 (k=8)", "family": "heuristic", "params": {"mode": "single_feature", "feat_idx": 1, "sign": -1.0, "top_n": 8, "min_dist_sma200": 0.0, "stale_months": 12, "stale_bracket_pct": 15.0}, "rationale": "Buys short-term 5-day dips strictly inside long-term 200d uptrends."},
        {"name": "Smart Dip: 10d Pullback in Stocks > SMA200 + Calm-50% (k=8)", "family": "heuristic", "params": {"mode": "single_feature", "feat_idx": 2, "sign": -1.0, "top_n": 8, "min_dist_sma200": 0.0, "selection_model": "low_vol_50", "stale_months": 12, "stale_bracket_pct": 15.0}, "rationale": "Calm-50% uptrend 10-day pullback buyer."},
        {"name": "WIC Quality-Pullback: High 6m Sharpe + 5d Oversold Dip (k=8)", "family": "wic_macro", "params": {"mode": "wic_factor", "weights": {"12": 0.60, "11": 0.25, "1": -0.40}, "min_dist_sma200": 0.0, "top_n": 8, "stale_months": 9, "stale_bracket_pct": 18.0}, "rationale": "Buys proven 6m compounders experiencing a temporary 1-week dip."},
        {"name": "WIC Quality-Pullback (Friday Execution, k=8) + 9m Stale(±18%)", "family": "wic_macro", "params": {"mode": "wic_factor", "weights": {"12": 0.55, "6": 0.35, "1": -0.35}, "min_dist_sma200": 0.0, "top_n": 8, "cadence": "weekly", "weekday": 4, "stale_months": 9, "stale_bracket_pct": 18.0}, "rationale": "Buys compounder pullbacks on Friday close."},
        {"name": "WIC Compounder Momentum + Durability (k=8) + 9m Stale(±18%)", "family": "wic_macro", "params": {"mode": "wic_factor", "weights": {"6": 0.45, "12": 0.35, "11": 0.20}, "top_n": 8, "stale_months": 9, "stale_bracket_pct": 18.0}, "rationale": "Balanced 12-1 momentum + 6m Sharpe + 52w drawdown resilience."},
        {"name": "WIC Compounder Momentum + Durability (k=10, Monthly) + 12m Stale(±18%)", "family": "wic_macro", "params": {"mode": "wic_factor", "weights": {"6": 0.45, "12": 0.35, "11": 0.20}, "top_n": 10, "cadence": "monthly", "stale_months": 12, "stale_bracket_pct": 18.0}, "rationale": "Monthly low-turnover compounder basket."},
        {"name": "WIC Macro-Adaptive Compounder (k=8) + 9m Stale(±20%)", "family": "wic_macro", "params": {"mode": "wic_factor", "weights": "macro_adaptive_1", "top_n": 8, "stale_months": 9, "stale_bracket_pct": 20.0}, "rationale": "Shifts from Momentum-Pullback in calm tapes to Durability-Sharpe in high macro_stress tapes."},
        {"name": "WIC Yield-Curve & Credit-Spread Defender (k=8) + 9m Stale(±20%)", "family": "wic_macro", "params": {"mode": "wic_factor", "weights": "macro_adaptive_2", "top_n": 8, "stale_months": 9, "stale_bracket_pct": 20.0}, "rationale": "Defends when 10Y-2Y yield curve is inverted or credit spreads widen."},
    ]
    rng = random.Random(333)
    for i in range(9):
        k = rng.choice([6, 8, 10, 12])
        sm = rng.choice([0, 9, 12])
        sb = rng.choice([0.0, 15.0, 22.0])
        specs.append({
            "name": f"WIC Factor Blend v{i+1} (k={k}, Stale={sm}m ±{int(sb)}%)",
            "family": "wic_macro",
            "params": {
                "mode": "wic_factor",
                "weights": {
                    "6": round(rng.uniform(0.2, 0.6), 2),
                    "12": round(rng.uniform(0.2, 0.5), 2),
                    "11": round(rng.uniform(0.0, 0.35), 2),
                    "1": round(rng.uniform(-0.35, 0.05), 2),
                    "8": round(rng.uniform(-0.25, 0.0), 2),
                },
                "stress_quality_boost": round(rng.uniform(0.15, 0.50), 2),
                "top_n": k,
                "stale_months": sm,
                "stale_bracket_pct": sb,
            },
            "rationale": "Randomized WIC multi-factor blend evaluated by Ex-Top-2 anomaly-proof ROI.",
        })
    return specs


def build_wave_4_regime_switchers() -> list[dict]:
    """Wave 4 (25 Sims): Bull/Volatile/Panic Market Regime State-Machines on Clean PIT S&P 500."""
    specs = []
    rng = random.Random(444)
    for i in range(25):
        b_th = rng.choice([0.35, 0.40, 0.45, 0.50])
        v_th = rng.choice([23.0, 26.0, 29.0, 32.0])
        k = rng.choice([5, 7, 8, 10])
        sm = rng.choice([0, 9, 12])
        sb = rng.choice([0.0, 15.0, 22.0])
        bear_cash = rng.choice([0.0, 0.0, 0.25, 0.45])
        specs.append({
            "name": f"RegimeRouter v{i+1} [VIX<{int(v_th)}/B200>{int(b_th*100)}%, k={k}, Stale={sm}m]",
            "family": "regime_switch",
            "params": {
                "mode": "regime_switch",
                "bull": {
                    "blend": [(6, round(rng.uniform(0.4, 0.7), 2)), (12, round(rng.uniform(0.2, 0.45), 2)), (1, round(rng.uniform(-0.3, 0.0), 2))],
                    "sma200": rng.choice([None, -0.05, 0.0]),
                    "sel": rng.choice(["all", "all", "keep_0.80"]),
                },
                "bear": {
                    "blend": [(11, round(rng.uniform(0.3, 0.6), 2)), (12, round(rng.uniform(0.2, 0.5), 2)), (3, round(rng.uniform(-0.4, 0.0), 2))],
                    "sel": rng.choice(["low_vol_50", "low_vol_20", "all"]),
                    "cash": bear_cash,
                },
                "breadth_thresh": b_th,
                "vix_thresh": v_th,
                "top_n": k,
                "stale_months": sm,
                "stale_bracket_pct": sb,
            },
            "rationale": f"Routes between compounder offense in calm tapes and quality/oversold defense when VIX>{v_th} or B200<{b_th}.",
        })
    return specs


def build_wave_5_gbdt_ml() -> list[dict]:
    """Wave 5 (25 Sims): Embargoed LightGBM & HistGB Rankers on Clean PIT S&P 500."""
    rng = random.Random(555)
    targets = ["cascade_sharpe", "downside_safe_60d", "sharpe_20d", "fwd_60d_rank", "fwd_20d_rank"]
    specs = []
    for i in range(25):
        eng = "lightgbm" if i % 3 != 2 else "histgb"
        t_mode = targets[i % len(targets)]
        k = rng.choice([5, 7, 8, 10, 12])
        sm = rng.choice([0, 9, 12])
        sb = rng.choice([0.0, 15.0, 22.0])
        shrink = rng.choice([0.0, 0.15, 0.30])
        sel = rng.choice(["all", "all", "low_vol_50"])
        cad = rng.choice(["weekly", "weekly", "monthly"])
        f_sub = sorted(rng.sample(range(len(FEATURE_NAMES)), k=rng.randint(7, 13)))
        specs.append({
            "name": f"{eng.upper()} PIT-Ranker v{i+1} [{t_mode}, k={k}, {cad[0].upper()}, Stale={sm}m]",
            "family": "gbdt_ml",
            "params": {
                "mode": "gbdt_ml",
                "engine": eng,
                "target_mode": t_mode,
                "feat_indices": f_sub,
                "shrinkage_prior": shrink,
                "max_depth": rng.choice([3, 4, 5]),
                "n_estimators": rng.choice([110, 160]),
                "learning_rate": rng.choice([0.035, 0.05]),
                "top_n": k,
                "selection_model": sel,
                "cadence": cad,
                "stale_months": sm,
                "stale_bracket_pct": sb,
                "seed": 5100 + i,
            },
            "rationale": f"Trained strictly <=2016 on Clean PIT S&P 500 ({t_mode}), evaluated by Ex-Top-2 ROI.",
        })
    return specs


def build_wave_6_neural_grn() -> list[dict]:
    """Wave 6 (25 Sims): PyTorch WIC Variable-Selection GRN Models on Clean PIT S&P 500."""
    rng = random.Random(666)
    targets = ["cascade_sharpe", "downside_safe_60d", "sharpe_20d", "fwd_60d_rank"]
    specs = []
    for i in range(25):
        t_mode = targets[i % len(targets)]
        dm = rng.choice([16, 24, 32, 48])
        k = rng.choice([5, 7, 8, 10, 12])
        sm = rng.choice([0, 9, 12])
        sb = rng.choice([15.0, 22.0])
        specs.append({
            "name": f"PyTorch PIT-VSN/GRN v{i+1} [d={dm}, {t_mode}, k={k}, Stale={sm}m]",
            "family": "neural_grn",
            "params": {
                "mode": "neural_grn",
                "target_mode": t_mode,
                "d_model": dm,
                "dropout": round(rng.uniform(0.12, 0.28), 2),
                "epochs": rng.choice([10, 14]),
                "lr": rng.choice([2.5e-3, 3.5e-3]),
                "weight_decay": rng.choice([1e-3, 3e-3]),
                "shrinkage_prior": rng.choice([0.0, 0.15, 0.30]),
                "top_n": k,
                "selection_model": rng.choice(["all", "all", "low_vol_50"]),
                "stale_months": sm,
                "stale_bracket_pct": sb,
                "seed": 6100 + i,
            },
            "rationale": f"PyTorch Variable-Selection GRN trained <=2016 on Clean PIT S&P 500 ({t_mode}).",
        })
    return specs


def execute_spec(
    data: MarketLabData,
    spec: dict,
    score_cache: dict[int, np.ndarray],
    custom_factories: dict[str, object],
    sim_id: int,
    collect_curve: bool = False,
) -> dict:
    p = spec["params"]
    mode = p.get("mode", "single_feature")
    cadence = p.get("cadence", "weekly")
    weekday = int(p.get("weekday", 0))
    tsl_pct = float(p.get("tsl_pct", 0.0))
    tsl_reinvest = bool(p.get("tsl_reinvest", False))
    stale_months = int(p.get("stale_months", 0))
    stale_bracket = float(p.get("stale_bracket_pct", 5.0))
    excl = str(p.get("exclude_tickers", ""))
    ns = str(p.get("never_sell_tickers", ""))
    sel_model = str(p.get("selection_model", "all"))
    extra_meta = {}

    if mode == "equal_weight":
        picker = lambda wi, t, valid_idx: (valid_idx, 0.0)
    elif mode == "equal_sleeve":
        picker = make_score_picker(data, lambda wi, t, cand: np.ones(len(cand), dtype=np.float32), top_n=500, selection_model=sel_model)
    elif mode == "single_feature":
        fi = int(p["feat_idx"])
        sign = float(p.get("sign", 1.0))
        fmat = data.feats[fi]
        picker = make_score_picker(
            data,
            lambda wi, t, cand: sign * fmat[t, cand],
            top_n=int(p.get("top_n", 5)),
            selection_model=sel_model,
            min_dist_sma200=p.get("min_dist_sma200"),
            max_dist_sma200=p.get("max_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
            bear_breadth_thresh=float(p.get("bear_breadth_thresh", 0.35)),
        )
    elif mode == "regime_switch":
        b_cfg = p["bull"]
        d_cfg = p["bear"]
        b_th = float(p.get("breadth_thresh", 0.42))
        v_th = float(p.get("vix_thresh", 26.0))
        top_n = int(p.get("top_n", 7))
        b200 = data.regime["breadth_200"]
        vix = data.regime["vix"]
        v252 = data.feats[8]
        d200 = data.feats[10]

        def _score_sub(wi: int, cand: np.ndarray, sub: dict) -> np.ndarray:
            if "blend" in sub:
                acc = np.zeros(len(cand), dtype=np.float32)
                for fi, wt in sub["blend"]:
                    acc += float(wt) * data.ranks_weekly[wi, int(fi), cand]
                return acc
            return float(sub["sign"]) * data.ranks_weekly[wi, int(sub["feat"]), cand]

        def picker(wi: int, t: int, valid_idx: np.ndarray):
            is_bear = (b200[t] < b_th) or (vix[t] > v_th)
            active = d_cfg if is_bear else b_cfg
            cand = valid_idx
            sma_min = active.get("sma200")
            if sma_min is not None and t >= 60:
                safe = cand[np.isfinite(d200[t, cand]) & (d200[t, cand] >= float(sma_min))]
                if len(safe) >= max(top_n, 6):
                    cand = safe
            sm_sub = active.get("sel", "all")
            if sm_sub != "all" and t >= 40 and len(cand) > 12:
                vols = np.nan_to_num(v252[t, cand], nan=np.inf)
                frac = 0.50 if sm_sub == "low_vol_50" else (0.20 if sm_sub == "low_vol_20" else 0.80)
                kv = max(top_n, int(len(cand) * frac))
                if kv < len(cand):
                    cand = cand[np.argpartition(vols, kv)[:kv]]
            sc = _score_sub(wi, cand, active)
            k = min(top_n, len(cand))
            return cand[np.argpartition(sc, -k)[-k:]], float(active.get("cash", 0.0)) if is_bear else 0.0

    elif mode == "wic_factor":
        weights = p["weights"]
        stress_boost = float(p.get("stress_quality_boost", 0.25))
        stress = data.regime["macro_stress"]
        ts_arr = data.regime["term_spread"]

        def _wic_score(wi: int, t: int, cand: np.ndarray) -> np.ndarray:
            s_val = stress[t]
            if weights == "macro_adaptive_1":
                if s_val > 0.5:
                    return 0.50 * data.ranks_weekly[wi, 12, cand] + 0.40 * data.ranks_weekly[wi, 11, cand] - 0.25 * data.ranks_weekly[wi, 8, cand]
                return 0.40 * data.ranks_weekly[wi, 12, cand] + 0.40 * data.ranks_weekly[wi, 6, cand] - 0.20 * data.ranks_weekly[wi, 1, cand]
            if weights == "macro_adaptive_2":
                if ts_arr[t] < 0.0 or s_val > 0.45:
                    return 0.50 * data.ranks_weekly[wi, 11, cand] + 0.40 * data.ranks_weekly[wi, 12, cand] - 0.20 * data.ranks_weekly[wi, 7, cand]
                return 0.45 * data.ranks_weekly[wi, 6, cand] + 0.35 * data.ranks_weekly[wi, 12, cand] - 0.20 * data.ranks_weekly[wi, 3, cand]

            acc = np.zeros(len(cand), dtype=np.float32)
            for k_str, wt in weights.items():
                acc += float(wt) * data.ranks_weekly[wi, int(k_str), cand]
            if s_val > 0.5:
                acc += stress_boost * (0.6 * data.ranks_weekly[wi, 11, cand] - 0.4 * data.ranks_weekly[wi, 8, cand])
            return acc

        picker = make_score_picker(
            data, _wic_score, top_n=int(p.get("top_n", 8)), selection_model=sel_model,
            min_dist_sma200=p.get("min_dist_sma200"), bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
    elif mode == "gbdt_ml":
        sc_mat = fit_gbdt_weekly_scores(data, p)
        score_cache[sim_id] = sc_mat
        picker = make_score_picker(
            data, lambda wi, t, cand: sc_mat[wi, cand], top_n=int(p.get("top_n", 8)),
            selection_model=sel_model, min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
    elif mode == "neural_grn":
        sc_mat, top_vars = fit_neural_grn_weekly_scores(data, p)
        score_cache[sim_id] = sc_mat
        extra_meta["learned_var_weights_pct"] = top_vars
        picker = make_score_picker(
            data, lambda wi, t, cand: sc_mat[wi, cand], top_n=int(p.get("top_n", 8)),
            selection_model=sel_model, min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
    elif mode == "ensemble":
        parent_ids = p.get("parent_ids", [])
        avail = [score_cache[pid] for pid in parent_ids if pid in score_cache]
        blend_mat = np.mean(np.stack(avail, axis=0), axis=0) if avail else fit_gbdt_weekly_scores(data, p)
        score_cache[sim_id] = blend_mat
        picker = make_score_picker(
            data, lambda wi, t, cand: blend_mat[wi, cand], top_n=int(p.get("top_n", 8)),
            selection_model=sel_model, min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
    elif mode == "custom_callable":
        fn = spec.get("callable_factory") or custom_factories.get(spec["name"])
        if not callable(fn):
            raise ValueError(f"Missing callable_factory for {spec['name']}")
        picker = fn(data, p)
    else:
        raise ValueError(f"Unknown spec mode: {mode}")

    res = evaluate_picker(
        data, picker, cadence=cadence, weekday=weekday,
        rebalance_days=int(p.get("rebalance_days", 0)),
        leverage=float(p.get("leverage", 1.0)),
        cost_bps=float(p.get("cost_bps", 8.0)),
        tsl_pct=tsl_pct, tsl_reinvest=tsl_reinvest,
        stale_months=stale_months, stale_bracket_pct=stale_bracket,
        exclude_tickers=excl, never_sell_tickers=ns,
        collect_curve=collect_curve,
    )
    if extra_meta:
        p = {**p, **extra_meta}
    return {**res, "params": p}


def evolve_next_wave(wave_num: int, history: list[dict], cached_ids: list[int]) -> tuple[list[dict], str]:
    """Evolution strictly guided by Pre-2023 Ex-Top-2 Discovery Score across ALL user parameters!"""
    rng = random.Random(20000 + wave_num * 131)
    # Exclude custom_callable from generic dict-mutation unless built-in mode
    builtin_hist = [e for e in history if e.get("params", {}).get("mode") != "custom_callable" and e.get("family") != "anti_pattern"]
    ranked = sorted(builtin_hist or history, key=lambda x: float(x.get("discovery_score", 0.0)), reverse=True)
    top12 = ranked[:12]

    specs: list[dict] = []

    # 1) 8 Parameter & Selling-Rule Mutations of Pre-2023 Ex-Top-2 Leaders (varying Cadence, Weekday, Basket, Stale, TSL, Never-Sell!)
    for i in range(8):
        parent = rng.choice(top12)
        cp = json.loads(json.dumps(parent.get("params", {})))
        cp.pop("learned_var_weights_pct", None)
        if cp.get("mode") in ("equal_weight", "equal_sleeve"):
            cp = {"mode": "wic_factor", "weights": {"6": 0.45, "12": 0.35, "11": 0.20}}
        cp["top_n"] = rng.choice([2, 3, 4, 5, 8, 10])
        cp["rebalance_days"] = rng.choice([0, 21, 42, 63, 126])
        cp["leverage"] = rng.choice([1.0, 1.0, 1.0, 1.25])
        cp["cadence"] = rng.choice(["weekly", "weekly", "monthly", "daily"])
        cp["weekday"] = rng.choice([0, 1, 2, 3, 4])
        cp["selection_model"] = rng.choice(["all", "all", "low_vol_50", "keep_0.80"])
        cp["stale_months"] = rng.choice([0, 6, 9, 12, 18])
        cp["stale_bracket_pct"] = rng.choice([0.0, 12.0, 18.0, 24.0])
        cp["tsl_pct"] = rng.choice([0.0, 0.0, 18.0, 25.0])
        cp["tsl_reinvest"] = rng.choice([False, True])
        if rng.random() < 0.25:
            cp["never_sell_tickers"] = "AAPL, MSFT, COST, LLY, BRK-B, LIN"
        if rng.random() < 0.20:
            cp["exclude_tickers"] = "NVDA, AMD, AVGO, TSLA"
        cp["seed"] = wave_num * 100 + i
        specs.append({
            "name": f"Evo-W{wave_num}.{i+1}: #{parent['sim_id']} [{cp['cadence'][:1].upper()}, k={cp['top_n']}, Stale={cp['stale_months']}m]",
            "family": parent["family"] if parent["family"] != "baseline" else "wic_macro",
            "params": cp,
            "rationale": f"Mutates Ex-Top-2 winner #{parent['sim_id']} across cadence, weekday, basket size, and exit rules.",
        })

    # 2) 5 LightGBM / HistGB Explorers
    targets = ["cascade_sharpe", "downside_safe_60d", "sharpe_20d", "fwd_60d_rank", "fwd_20d_rank"]
    for i in range(5):
        f_sub = sorted(rng.sample(range(len(FEATURE_NAMES)), k=rng.randint(6, 13)))
        tm = rng.choice(targets)
        eng = rng.choice(["lightgbm", "lightgbm", "histgb"])
        k = rng.choice([6, 8, 10, 12])
        sm = rng.choice([0, 9, 12])
        sb = rng.choice([0.0, 15.0, 22.0])
        specs.append({
            "name": f"PIT-ML W{wave_num}.{i+1}: {eng.upper()} [{tm}, k={k}, Stale={sm}m]",
            "family": "gbdt_ml",
            "params": {
                "mode": "gbdt_ml", "engine": eng, "target_mode": tm, "feat_indices": f_sub,
                "n_estimators": rng.choice([110, 160, 210]), "max_depth": rng.choice([3, 4, 5]),
                "learning_rate": rng.choice([0.03, 0.045]), "shrinkage_prior": round(rng.uniform(0.0, 0.35), 2),
                "top_n": k, "selection_model": rng.choice(["all", "all", "low_vol_50"]),
                "rebalance_days": rng.choice([0, 21, 63, 126]),
                "cadence": rng.choice(["weekly", "weekly", "monthly"]), "weekday": rng.choice([0, 2, 4]),
                "stale_months": sm, "stale_bracket_pct": sb, "seed": wave_num * 300 + i,
            },
            "rationale": "Clean PIT S&P 500 gradient-boosted subspace search evaluated by Ex-Top-2 ROI.",
        })

    # 3) 4 PyTorch VSN-GRN Neural Explorers
    for i in range(4):
        tm = rng.choice(targets)
        dm = rng.choice([16, 24, 32, 48])
        k = rng.choice([6, 8, 10, 12])
        sm = rng.choice([0, 9, 12])
        specs.append({
            "name": f"PIT-NeuralGRN W{wave_num}.{i+1}: d={dm} [{tm}, k={k}, Stale={sm}m]",
            "family": "neural_grn",
            "params": {
                "mode": "neural_grn", "target_mode": tm, "d_model": dm,
                "dropout": round(rng.uniform(0.12, 0.30), 2), "epochs": rng.choice([10, 14]),
                "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": round(rng.uniform(0.0, 0.35), 2),
                "top_n": k, "rebalance_days": rng.choice([0, 21, 63, 126]),
                "stale_months": sm, "stale_bracket_pct": rng.choice([0.0, 18.0]),
                "seed": wave_num * 500 + i,
            },
            "rationale": "Clean PIT S&P 500 PyTorch Variable-Selection GRN.",
        })

    # 4) 4 Regime Routers + 2 Ensembles + 2 Diagnostic Anti-Pattern Probes (continuing negative-control learning!)
    for i in range(4):
        v_th = rng.choice([24.0, 27.0, 30.0])
        b_th = rng.choice([0.36, 0.42, 0.48])
        k = rng.choice([6, 8, 10])
        specs.append({
            "name": f"PIT-RegimeRouter W{wave_num}.{i+1} [VIX<{int(v_th)}/B200>{int(b_th*100)}%, k={k}]",
            "family": "regime_switch",
            "params": {
                "mode": "regime_switch",
                "bull": {"blend": [(6, round(rng.uniform(0.35, 0.65), 2)), (12, round(rng.uniform(0.25, 0.45), 2)), (1, round(rng.uniform(-0.3, 0.0), 2))], "sma200": rng.choice([None, 0.0]), "sel": "all"},
                "bear": {"blend": [(11, 0.45), (12, 0.40), (3, -0.25)], "sel": rng.choice(["low_vol_50", "all"]), "cash": rng.choice([0.0, 0.25, 0.45])},
                "breadth_thresh": b_th, "vix_thresh": v_th, "top_n": k,
                "stale_months": rng.choice([0, 9, 12]), "stale_bracket_pct": rng.choice([0.0, 18.0]),
            },
            "rationale": "Regime router tested against Ex-Top-2 anomaly-free scoring.",
        })

    top_ml_ids = [e["sim_id"] for e in sorted(history, key=lambda x: float(x.get("discovery_score", 0.0)), reverse=True) if e["sim_id"] in cached_ids][:8]
    for i in range(2):
        pids = rng.sample(top_ml_ids, k=min(len(top_ml_ids), rng.randint(2, 4))) if len(top_ml_ids) >= 2 else []
        k = rng.choice([7, 8, 10, 12])
        specs.append({
            "name": f"PIT-Ensemble W{wave_num}.{i+1}: Blend {pids} (k={k})",
            "family": "ensemble",
            "params": {"mode": "ensemble", "parent_ids": pids, "top_n": k, "stale_months": rng.choice([9, 12]), "stale_bracket_pct": 18.0},
            "rationale": "Multi-model rank average ensemble.",
        })

    # 2 High-Risk Negative-control / Capital-Destroying Probes per wave!
    bad_modes = [
        (f"💀 Capital Destroyer W{wave_num}: Active Weekly Wild-20% Chaser (k={rng.choice([1,2,3])}, {rng.choice([1.0,1.5])}x)", {"mode": "single_feature", "feat_idx": rng.choice([0, 1, 3]), "sign": rng.choice([-1.0, 1.0]), "top_n": rng.choice([1, 2, 3]), "selection_model": "high_vol_20", "rebalance_days": 5, "leverage": rng.choice([1.0, 1.5])}),
        (f"💀 Capital Destroyer W{wave_num}: Active Falling-Knife Rebalancer (k={rng.choice([2,3])}, TSL-{rng.choice([6,10])}%)", {"mode": "single_feature", "feat_idx": rng.choice([3, 11]), "sign": -1.0, "top_n": rng.choice([2, 3]), "max_dist_sma200": -0.20, "rebalance_days": rng.choice([5, 21]), "tsl_pct": float(rng.choice([6, 10]))}),
    ]
    for b_title, b_p in bad_modes:
        specs.append({"name": b_title, "family": "anti_pattern", "params": b_p, "rationale": "Negative-control probe mapping destructive trading & exit behaviors."})

    t3 = ", ".join([f"#{e['sim_id']} {e['name']} (ValEx2: {e.get('val_ex_top2_roi_pct')}%)" for e in top12[:3]])
    return specs, f"Pre-2023 Ex-Top-2 leaders: {t3}. Exploring cadence/weekday/selling mutations + PIT ML/Neural ensembles + negative-control traps."


def load_pending_custom_wave(completed_custom: set[str], custom_factories: dict[str, object]) -> tuple[str | None, list[dict], str]:
    for p in sorted(WAVES_DIR.glob("wave_*.py")):
        if p.name in completed_custom:
            continue
        spec_mod = importlib.util.spec_from_file_location(p.stem, p)
        if spec_mod and spec_mod.loader:
            mod = importlib.util.module_from_spec(spec_mod)
            spec_mod.loader.exec_module(mod)
            if hasattr(mod, "get_wave_specs"):
                specs, note = mod.get_wave_specs()
                for s in specs:
                    if "callable_factory" in s:
                        custom_factories[s["name"]] = s["callable_factory"]
                return p.name, specs, note
    return None, [], ""


def update_champions_and_markdown(data: MarketLabData, history: list[dict], score_cache: dict[int, np.ndarray], custom_factories: dict[str, object]):
    if not history:
        return
    top5 = sorted(history, key=lambda x: float(x.get("filament_score", -1e9)), reverse=True)[:5]
    worst5 = sorted(history, key=lambda x: float(x.get("filament_score", 1e9)))[:5]
    dates = data.bench_full_curve.get("dates", [])
    series = []
    for e in top5:
        curve = e.get("_curve")
        if not curve and "spec_obj" in e:
            try:
                re_eval = execute_spec(data, e["spec_obj"], score_cache, custom_factories, e["sim_id"], collect_curve=True)
                curve = re_eval.get("curve")
                e["_curve"] = curve
            except Exception:
                curve = None
        if curve and curve.get("equity"):
            series.append({
                "label": f"#{e['sim_id']} {e['name']} (Score {e['filament_score']:.1f})",
                "values": curve["equity"],
                "is_benchmark": False,
                "is_cash": False,
            })

    if data.bench_full_curve.get("equity"):
        series.append({"label": "PIT S&P 500 Equal-Weight Benchmark", "values": data.bench_full_curve["equity"], "is_benchmark": True, "is_cash": False, "is_loser": False})
        series.append({"label": "Cash Contributed ($482/wk — Below = Net Loss!)", "values": data.bench_full_curve["contributed"], "is_benchmark": False, "is_cash": True, "is_loser": False})

    # ALSO plot the Bottom 2 Money-Losing Disasters in Red so you visually see strategies losing money below Cash Contributed!
    for e in worst5[:2]:
        curve = e.get("_curve")
        if not curve and "spec_obj" in e:
            try:
                re_eval = execute_spec(data, e["spec_obj"], score_cache, custom_factories, e["sim_id"], collect_curve=True)
                curve = re_eval.get("curve")
                e["_curve"] = curve
            except Exception:
                curve = None
        if curve and curve.get("equity"):
            series.append({
                "label": f"💀 LOSER #{e['sim_id']} {e['name']} ({e['full_roi_pct']}%)",
                "values": curve["equity"],
                "is_benchmark": False,
                "is_cash": False,
                "is_loser": True,
            })

    CHAMP_PATH.write_text(json.dumps({"dates": dates, "series": series}), encoding="utf-8")

    top15 = sorted(history, key=lambda x: float(x.get("filament_score", -1e9)), reverse=True)[:15]
    lines = [
        "# Anomaly-Proof S&P 500 Strategy & ML Leaderboard (Point-in-Time Clean Universe + Leave-Top-2-Out Scoring)",
        "",
        f"- **Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Universe:** `304` Verified Point-In-Time S&P 500 Constituents (pre-inclusion penny/microcap history masked out; `$12` floor; ETFs/ADRs/SPACs purged)",
        f"- **Total Simulations Completed:** {len(history)}",
        f"- **#1 Anomaly-Proof Champion:** Sim #{top15[0]['sim_id']} — **{top15[0]['name']}** (Score `{top15[0]['filament_score']}`, Val Ex-Top2 `{top15[0]['val_ex_top2_roi_pct']}%` [Raw `{top15[0]['val_roi_pct']}%`], Vault Ex-Top2 `{top15[0]['oos_ex_top2_roi_pct']}%` [Raw `{top15[0]['oos_roi_pct']}%`], 5-Yr Win `{top15[0]['win_rate_5yr_pct']}%`)",
        "",
        "## Top 15 Best Strategies (Verified Without Top-2 Lucky Outliers)",
        "",
        "| Rank | Sim # | Strategy / ML Model | Family | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, e in enumerate(top15, 1):
        wdd = min(float(e["val_max_dd_pct"]), float(e["oos_max_dd_pct"]))
        lines.append(
            f"| {rank} | #{e['sim_id']} | {e['name']} | `{e['family']}` | **{e['filament_score']:.2f}** | **{e['val_ex_top2_roi_pct']}%** ({e['val_roi_pct']}%) | **{e['oos_ex_top2_roi_pct']}%** ({e['oos_roi_pct']}%) | {wdd:.1f}% | {e['win_rate_5yr_pct']}% |"
        )

    lines.extend([
        "",
        "## 💀 Top 5 Worst Investing Mistakes Discovered ('What NOT to Buy & When NOT to Sell')",
        "",
        "| Sim # | Mistake / Anti-Pattern | Score | Val Ex-Top2 (Raw) | Vault Ex-Top2 (Raw) | Worst DD | 5-Yr Win % |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for e in worst5:
        wdd = min(float(e["val_max_dd_pct"]), float(e["oos_max_dd_pct"]))
        lines.append(
            f"| #{e['sim_id']} | {e['name']} | **{e['filament_score']:.2f}** | {e['val_ex_top2_roi_pct']}% ({e['val_roi_pct']}%) | {e['oos_ex_top2_roi_pct']}% ({e['oos_roi_pct']}%) | {wdd:.1f}% | {e['win_rate_5yr_pct']}% |"
        )
    LEADERBOARD_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_notebook(wave: int, title: str, body: str):
    rec = {"wave": wave, "title": title, "body": body, "timestamp": datetime.now().strftime("%H:%M:%S")}
    with NOTES_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    start_wall = time.time()
    max_hours = 5.0
    min_target_runs = 1000

    print("[Clean PIT Lab] Loading 304-stock Point-in-Time Clean S&P 500 matrix & WIC macro...")
    data = load_lab_data()
    regime_str = classify_current_regime(data)
    print(f"[Clean PIT Lab] Ready! {regime_str}")

    history: list[dict] = []
    if EXP_PATH.exists():
        with EXP_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        history.append(json.loads(line))
                    except Exception:
                        pass

    sim_id = (max(int(e["sim_id"]) for e in history) + 1) if history else 1
    wave_num = (max(int(e.get("wave", 1)) for e in history) + 1) if history else 1
    score_cache: dict[int, np.ndarray] = {}
    custom_factories: dict[str, object] = {}
    completed_custom: set[str] = set()
    done_marker = WAVES_DIR / "completed.json"
    if done_marker.exists():
        try:
            completed_custom = set(json.loads(done_marker.read_text(encoding="utf-8")))
        except Exception:
            completed_custom = set()

    while True:
        elapsed_hr = (time.time() - start_wall) / 3600.0
        if elapsed_hr >= max_hours and len(history) >= min_target_runs:
            break

        custom_file, custom_specs, custom_note = load_pending_custom_wave(completed_custom, custom_factories)
        if custom_file and custom_specs:
            specs = custom_specs
            focus = f"Scientist Custom Wave ({custom_file})"
            append_notebook(wave_num, f"Wave {wave_num} — Scientist Hypothesis ({custom_file})", custom_note)
            completed_custom.add(custom_file)
            done_marker.write_text(json.dumps(sorted(completed_custom)), encoding="utf-8")
        elif wave_num == 1:
            specs = build_wave_1_full_parameter_grid()
            focus = "Wave 1: Full Parameter Grid (Cadence D/W/M, Weekday Mon-Fri, Basket 1..20, Exclusions)"
            append_notebook(1, "Wave 1 — Clean PIT S&P 500 & Full Parameter Sweep", "Switched to 304 verified Point-in-Time S&P 500 constituents ($12 floor, pre-inclusion ENPH/TSLA & ETFs/ADRs/SPACs purged) + Leave-Top-2-Out (Ex-Top2) scoring! Testing Daily vs Weekly (Mon-Fri) vs Monthly, Basket 1..20, Sleeves, and mega-cap exclusions.")
        elif wave_num == 2:
            specs = build_wave_2_selling_science()
            focus = "Wave 2: Selling Science (When NOT to Sell vs Smart Rotation & Never-Sell)"
            append_notebook(2, "Wave 2 — Selling Science: Tight TSL Whipsaws vs Stale Rotation & Never-Sell", "Testing tight 5-12% TSL cash traps vs TSL-Reinvest, premature 1-2m loser dumping (<=0%) vs patient 9-24m Stale Rotation, and Never-Sell compounder shields.")
        elif wave_num == 3:
            specs = build_wave_3_what_not_to_buy_vs_protected_dip()
            focus = "Wave 3: What NOT to Buy (Falling Knives, FOMO) vs Protected WIC Quality Pullbacks"
            append_notebook(3, "Wave 3 — Anti-Patterns ('What NOT to Buy') vs Protected Quality Pullbacks", "Directly contrasting value-trap falling knives (>25% below SMA200), Wild-20% 1d FOMO spikes, and panic cash-outs against Uptrend Quality Pullbacks & WIC Macro-Adaptive factors.")
        elif wave_num == 4:
            specs = build_wave_4_regime_switchers()
            focus = "Wave 4: Market Regime Routers on Clean PIT S&P 500"
            append_notebook(4, "Wave 4 — Bull/Bear Market Regime Routers", "Testing VIX & Breadth200 state-machines on the clean anomaly-free S&P 500 universe.")
        elif wave_num == 5:
            specs = build_wave_5_gbdt_ml()
            focus = "Wave 5: Embargoed LightGBM & HistGB Rankers (Ex-Top-2 Scored)"
            append_notebook(5, "Wave 5 — Clean PIT LightGBM & HistGB Rankers", "Training gradient-boosted rankers strictly <=2016 on Clean PIT S&P 500 and scoring by Leave-Top-2-Out ROI.")
        elif wave_num == 6:
            specs = build_wave_6_neural_grn()
            focus = "Wave 6: PyTorch WIC Variable-Selection GRN Neural Nets"
            append_notebook(6, "Wave 6 — Clean PIT PyTorch Variable-Selection GRN", "Training PyTorch VSN+GRN neural networks <=2016 on Clean PIT S&P 500.")
        else:
            specs, hyp = evolve_next_wave(wave_num, history, list(score_cache.keys()))
            focus = f"Wave {wave_num}: Ex-Top-2 Evolution + Boundary Mistake Probes"
            append_notebook(wave_num, f"Wave {wave_num} — Anomaly-Proof Evolution", hyp)

        wave_results = []
        best_before = max((float(e["filament_score"]) for e in history), default=-1e9)

        for spec in specs:
            elapsed_min = round((time.time() - start_wall) / 60.0, 1)
            rate_hr = int(round(max(1, len(history)) / max(0.02, (time.time() - start_wall) / 3600.0)))
            STATUS_PATH.write_text(json.dumps({
                "state": "running",
                "current_wave": wave_num,
                "current_sim": sim_id,
                "current_focus": focus,
                "current_regime": regime_str,
                "target_runs": max(min_target_runs, ((len(history) // 250) + 1) * 250 if len(history) >= 950 else min_target_runs),
                "elapsed_min": elapsed_min,
                "rate_per_hour": rate_hr,
            }), encoding="utf-8")

            try:
                eval_out = execute_spec(data, spec, score_cache, custom_factories, sim_id, collect_curve=False)
            except Exception as exc:
                print(f"[Clean PIT Lab] Sim #{sim_id} ({spec.get('name')}) failed: {exc}")
                continue

            if len(score_cache) > 28:
                keep_ids = {e["sim_id"] for e in sorted(history, key=lambda x: float(x.get("discovery_score", 0.0)), reverse=True)[:22]}
                keep_ids.add(sim_id)
                for old_id in list(score_cache.keys()):
                    if old_id not in keep_ids:
                        score_cache.pop(old_id, None)

            scores_sorted = sorted([float(x["filament_score"]) for x in history], reverse=True) if history else []
            is_new_top5 = len(history) < 5 or eval_out["filament_score"] >= scores_sorted[min(4, len(scores_sorted) - 1)]
            is_new_worst2 = len(history) < 2 or eval_out["filament_score"] <= scores_sorted[-min(2, len(scores_sorted))]
            curve_obj = execute_spec(data, spec, score_cache, custom_factories, sim_id, collect_curve=True).get("curve") if (is_new_top5 or is_new_worst2) else None

            rec = {
                "sim_id": sim_id,
                "wave": wave_num,
                "name": spec["name"],
                "family": spec["family"],
                "rationale": spec.get("rationale", ""),
                "summary": f"Val ExTop2: {eval_out['val_ex_top2_roi_pct']}% (Raw {eval_out['val_roi_pct']}%) | Vault ExTop2: {eval_out['oos_ex_top2_roi_pct']}% | Top1: {eval_out['top1_share_pct']}%",
                "discovery_score": eval_out["discovery_score"],
                "filament_score": eval_out["filament_score"],
                "val_roi_pct": eval_out["val_roi_pct"],
                "val_ex_top2_roi_pct": eval_out["val_ex_top2_roi_pct"],
                "val_cagr_pct": eval_out["val_cagr_pct"],
                "val_max_dd_pct": eval_out["val_max_dd_pct"],
                "oos_roi_pct": eval_out["oos_roi_pct"],
                "oos_ex_top2_roi_pct": eval_out["oos_ex_top2_roi_pct"],
                "oos_cagr_pct": eval_out["oos_cagr_pct"],
                "oos_max_dd_pct": eval_out["oos_max_dd_pct"],
                "full_final_value": eval_out["full_final_value"],
                "full_roi_pct": eval_out["full_roi_pct"],
                "full_max_dd_pct": eval_out["full_max_dd_pct"],
                "win_rate_5yr_pct": eval_out["win_rate_5yr_pct"],
                "worst_5yr_roi_pct": eval_out["worst_5yr_roi_pct"],
                "median_5yr_roi_pct": eval_out["median_5yr_roi_pct"],
                "top1_share_pct": eval_out["top1_share_pct"],
                "eras": eval_out["eras"],
                "params": eval_out["params"],
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            with EXP_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            history.append({**rec, "_curve": curve_obj, "spec_obj": spec})
            wave_results.append(rec)

            if is_new_top5 or sim_id % 10 == 0:
                update_champions_and_markdown(data, history, score_cache, custom_factories)

            if sim_id > 120 and len(history) >= min_target_runs:
                time.sleep(10.0)
            elif sim_id > 120:
                time.sleep(1.5)

            sim_id += 1

        if wave_results:
            best_w = max(wave_results, key=lambda x: float(x["filament_score"]))
            worst_w = min(wave_results, key=lambda x: float(x["filament_score"]))
            rec_tag = "NEW CLEAN CHAMPION!" if float(best_w["filament_score"]) > best_before else "Wave Complete"
            pm = (
                f"[{rec_tag}] Best: #{best_w['sim_id']} '{best_w['name']}' -> Score {best_w['filament_score']:.1f} "
                f"(Val Ex-Top2: {best_w['val_ex_top2_roi_pct']}%, Vault Ex-Top2: {best_w['oos_ex_top2_roi_pct']}%, Top1Share: {best_w['top1_share_pct']}%).\n"
                f"💀 Worst Mistake in Wave: #{worst_w['sim_id']} '{worst_w['name']}' -> Score {worst_w['filament_score']:.1f} "
                f"(Val Ex-Top2: {worst_w['val_ex_top2_roi_pct']}%, Vault Ex-Top2: {worst_w['oos_ex_top2_roi_pct']}%, DD: {worst_w['val_max_dd_pct']}%)."
            )
            append_notebook(wave_num, f"Wave {wave_num} Post-Mortem ({len(wave_results)} sims)", pm)
            update_champions_and_markdown(data, history, score_cache, custom_factories)

        wave_num += 1


if __name__ == "__main__":
    main()
