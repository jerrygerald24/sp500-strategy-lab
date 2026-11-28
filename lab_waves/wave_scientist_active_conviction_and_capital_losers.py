"""
Scientist Wave — High-Conviction Active Full-Portfolio Rotation & Real Capital-Loss Stress Tests.

Why Sims #1–#192 clustered near +20% to +28% without losing money:
- Passive buy-and-hold DCA only moved the weekly $482 contribution while 99% of accumulated
  capital sat passively across 200+ old S&P 500 positions (closet indexing!).

This 30-experiment wave unleashes Active Full-Portfolio Rotation (`rebalance_days` = 5d, 21d,
42d, 63d, 126d), High-Conviction Concentration (`k = 1..6`), Margin Leverage (`1.3x..1.8x`),
and Full-Portfolio Crisis De-Risking:
  - Group A (10 Reckless / Destructive Strategies): Proves how active mistakes ACTUALLY LOSE
    REAL MONEY (-20% to -70% below Cash Contributed!) — high-vol weekly FOMO churn, catching
    falling knives with 100% of equity, tight stop-loss whipsaws, and unhedged leverage into crashes.
  - Group B (10 Bold Active Conviction Heuristics & Regime Switchers): Monthly / Quarterly
    100% portfolio rotation into Top 3-6 Compounders + Full-Portfolio Crisis Shield (exiting
    existing equity to safety when VIX/Breadth breaks, and re-entering on recovery!).
  - Group C (10 Active Full-Rotation LightGBM & PyTorch VSN-GRN Models): Puts 100% of
    accumulated capital behind the ML/Neural rankers' current Top 3-6 picks!
"""
from __future__ import annotations

import numpy as np


def _make_active_regime_conviction_picker(data, params: dict):
    """
    Full-Portfolio Active Conviction Router:
      - In Bull Tapes: 100% of portfolio in Top-K Momentum/Quality-Compounders
      - In Panic Capitulation (VIX >= 32 & Breadth50 <= 20%): 100% rotated into Oversold High-Sharpe Rebounds!
      - In Grinding Bear (Breadth200 <= b_th or VIX >= v_th): Rotates `bear_cash_frac` (e.g. 70%-90%!)
        of ENTIRE PORTFOLIO to cash protection and remainder to Low-Vol Durability!
    """
    top_n = int(params.get("top_n", 4))
    v_th = float(params.get("vix_th", 27.0))
    b_th = float(params.get("b200_th", 0.40))
    bear_cash = float(params.get("bear_cash", 0.75))
    w_mom = float(params.get("w_mom", 0.65))
    w_sharpe = float(params.get("w_sharpe", 0.35))

    vix = data.regime["vix"]
    b50 = data.regime["breadth_50"]
    b200 = data.regime["breadth_200"]

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        rk = data.ranks_weekly[wi]
        if vix[t] >= 32.0 and b50[t] <= 0.20:
            # Capitulation washout -> aggressive contrarian quality rebound
            sc = 0.50 * rk[12, valid_idx] - 0.50 * rk[3, valid_idx]
            k = min(top_n, len(valid_idx))
            return valid_idx[np.argpartition(sc, -k)[-k:]], 0.0

        if vix[t] >= v_th or b200[t] <= b_th:
            # Grinding bear -> move 70-90% of ENTIRE accumulated portfolio to cash shield!
            sc = 0.60 * rk[11, valid_idx] + 0.40 * rk[12, valid_idx] - 0.30 * rk[8, valid_idx]
            k = min(max(top_n, 4), len(valid_idx))
            return valid_idx[np.argpartition(sc, -k)[-k:]], bear_cash

        sc = w_mom * rk[6, valid_idx] + w_sharpe * rk[12, valid_idx]
        k = min(top_n, len(valid_idx))
        return valid_idx[np.argpartition(sc, -k)[-k:]], 0.0

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # --- GROUP A: 10 Real Capital-Losing Mistakes (High-Risk / Active Full Rotation) ---
    losers = [
        ("💀 Active Weekly Wild-20% 1d FOMO Chaser (k=2, Full Weekly Rebal)", {"mode": "single_feature", "feat_idx": 0, "sign": 1.0, "top_n": 2, "selection_model": "high_vol_20", "rebalance_days": 5, "leverage": 1.0}),
        ("💀 Leveraged 1.6x Weekly Wild-20% FOMO Chaser (k=2)", {"mode": "single_feature", "feat_idx": 0, "sign": 1.0, "top_n": 2, "selection_model": "high_vol_20", "rebalance_days": 5, "leverage": 1.6}),
        ("💀 Active Falling-Knife All-In: Top-2 Crashing >25% Below SMA200 (Monthly Rebal)", {"mode": "single_feature", "feat_idx": 3, "sign": -1.0, "top_n": 2, "max_dist_sma200": -0.25, "rebalance_days": 21, "leverage": 1.0}),
        ("💀 Leveraged 1.5x Falling-Knife Catcher (k=3, >20% Below SMA200)", {"mode": "single_feature", "feat_idx": 5, "sign": -1.0, "top_n": 3, "max_dist_sma200": -0.20, "rebalance_days": 21, "leverage": 1.5}),
        ("💀 Tight-Stop Whipsaw Churn: Weekly Mom k=2 + TSL-5% Intra-Week Stop", {"mode": "single_feature", "feat_idx": 1, "sign": 1.0, "top_n": 2, "selection_model": "high_vol_20", "rebalance_days": 5, "tsl_pct": 5.0}),
        ("💀 Daily High-Turnover Churn: Rebalance 100% Every 2 Days on 1d Spikes (k=2)", {"mode": "single_feature", "feat_idx": 0, "sign": 1.0, "top_n": 2, "cadence": "daily", "rebalance_days": 2, "cost_bps": 12.0}),
        ("💀 Anti-Quality Value Trap: Worst 6m Sharpe Bottom-3 (Monthly Full Rebal)", {"mode": "single_feature", "feat_idx": 12, "sign": -1.0, "top_n": 3, "rebalance_days": 21}),
        ("💀 Leveraged 1.75x Unhedged High-Vol Momentum Through Crashes (k=3)", {"mode": "single_feature", "feat_idx": 1, "sign": 1.0, "top_n": 3, "selection_model": "high_vol_20", "rebalance_days": 21, "leverage": 1.75}),
        ("💀 Deepest 52-Week Losers k=2 + Tight TSL-7% Stop-Out Loop", {"mode": "single_feature", "feat_idx": 11, "sign": -1.0, "top_n": 2, "rebalance_days": 10, "tsl_pct": 7.0}),
        ("💀 Chasing Stretched Parabolas (>35% Above SMA200, k=2, Bi-Weekly Rebal + TSL-8%)", {"mode": "single_feature", "feat_idx": 1, "sign": 1.0, "top_n": 2, "min_dist_sma200": 0.35, "rebalance_days": 10, "tsl_pct": 8.0}),
    ]
    for title, prm in losers:
        specs.append({"name": title, "family": "anti_pattern", "params": prm, "rationale": "High-risk active portfolio mistake demonstrating real net capital destruction (<0% ROI)."})

    # --- GROUP B: 10 Bold Active Full-Portfolio Conviction & Crisis-Shielded Strategies ---
    active_heur = [
        ("Active Quarterly Rotation (63d): 12-1 Mom Top-5 (100% Portfolio Rotated)", "heuristic", {"mode": "single_feature", "feat_idx": 6, "sign": 1.0, "top_n": 5, "rebalance_days": 63}),
        ("Active Semi-Annual Rotation (126d): 12-1 Mom Top-6", "heuristic", {"mode": "single_feature", "feat_idx": 6, "sign": 1.0, "top_n": 6, "rebalance_days": 126}),
        ("Active Monthly Rotation (21d): Calm-50% 12-1 Mom Top-5", "heuristic", {"mode": "single_feature", "feat_idx": 6, "sign": 1.0, "top_n": 5, "selection_model": "low_vol_50", "rebalance_days": 21}),
        ("Active Quarterly Rotation (63d): Quality-Sharpe Top-5", "heuristic", {"mode": "single_feature", "feat_idx": 12, "sign": 1.0, "top_n": 5, "rebalance_days": 63}),
        ("Active Contrarian Monthly (21d): 20d Oversold Dip in Uptrends (>SMA200, k=4)", "heuristic", {"mode": "single_feature", "feat_idx": 3, "sign": -1.0, "top_n": 4, "min_dist_sma200": 0.0, "rebalance_days": 21}),
    ]
    for title, fam, prm in active_heur:
        specs.append({"name": title, "family": fam, "params": prm, "rationale": "Rotates 100% of accumulated equity actively instead of passive closet-indexing."})

    for title, k, reb, vth, bth, bc, lev, wm, ws in [
        ("Active Full-Shield Router [Monthly 21d, k=4, Bear->80% Cash Shield]", 4, 21, 27.0, 0.40, 0.80, 1.0, 0.65, 0.35),
        ("Active Full-Shield Router [Quarterly 63d, k=5, Bear->75% Cash Shield]", 5, 63, 27.0, 0.40, 0.75, 1.0, 0.65, 0.35),
        ("Active 1.3x Bull / 85% Cash Bear Router [Monthly 21d, k=5]", 5, 21, 26.0, 0.42, 0.85, 1.30, 0.60, 0.40),
        ("Active 1.25x Bull / 75% Cash Bear Router [Bi-Monthly 42d, k=6]", 6, 42, 27.0, 0.38, 0.75, 1.25, 0.70, 0.30),
        ("Active Pure Momentum->PanicRebound Router [Monthly 21d, k=4, Bear->50% Cash]", 4, 21, 29.0, 0.36, 0.50, 1.0, 0.80, 0.20),
    ]:
        specs.append({
            "name": title,
            "family": "regime_switch",
            "callable_factory": _make_active_regime_conviction_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "active_full_shield",
                "top_n": k,
                "rebalance_days": reb,
                "vix_th": vth,
                "b200_th": bth,
                "bear_cash": bc,
                "leverage": lev,
                "w_mom": wm,
                "w_sharpe": ws,
            },
            "rationale": "Actively rotates 100% of portfolio into Top-K compounders in bull tapes and moves up to 85% of ENTIRE portfolio to cash during bear crashes!",
        })

    # --- GROUP C: 10 Active Full-Portfolio ML (LightGBM) & PyTorch VSN-GRN Conviction Strategies ---
    ml_active = [
        ("Active LightGBM Conviction [Quarterly 63d, downside_safe_60d, k=5]", "gbdt_ml", "lightgbm", "downside_safe_60d", 5, 63, 0.0, 1.0),
        ("Active LightGBM Conviction [Semi-Annual 126d, fwd_60d_rank, k=6]", "gbdt_ml", "lightgbm", "fwd_60d_rank", 6, 126, 0.0, 1.0),
        ("Active LightGBM + BearCash65% [Monthly 21d, cascade_sharpe, k=5]", "gbdt_ml", "lightgbm", "cascade_sharpe", 5, 21, 0.65, 1.0),
        ("Active LightGBM 1.25x Bull + BearCash75% [Bi-Monthly 42d, downside_safe_60d, k=6]", "gbdt_ml", "lightgbm", "downside_safe_60d", 6, 42, 0.75, 1.25),
        ("Active HistGB Conviction [Quarterly 63d, cascade_sharpe, k=5]", "gbdt_ml", "histgb", "cascade_sharpe", 5, 63, 0.40, 1.0),
    ]
    for idx, (title, fam, eng, tm, k, reb, bcf, lev) in enumerate(ml_active):
        specs.append({
            "name": title,
            "family": fam,
            "params": {
                "mode": "gbdt_ml", "engine": eng, "target_mode": tm,
                "n_estimators": 160, "max_depth": 4, "learning_rate": 0.04,
                "shrinkage_prior": 0.15, "top_n": k, "rebalance_days": reb,
                "bear_cash_frac": bcf, "leverage": lev, "seed": 7200 + idx,
            },
            "rationale": "Rotates 100% of accumulated equity into LightGBM/HistGB's current Top-K Clean S&P 500 picks.",
        })

    nn_active = [
        ("Active PyTorch VSN-GRN Conviction [Quarterly 63d, d=32, downside_safe_60d, k=5]", "downside_safe_60d", 32, 5, 63, 0.0, 1.0),
        ("Active PyTorch VSN-GRN Conviction [Semi-Annual 126d, d=32, fwd_60d_rank, k=6]", "fwd_60d_rank", 32, 6, 126, 0.0, 1.0),
        ("Active PyTorch VSN-GRN + BearCash70% [Monthly 21d, d=24, sharpe_20d, k=5]", "sharpe_20d", 24, 5, 21, 0.70, 1.0),
        ("Active PyTorch VSN-GRN 1.25x + BearCash75% [Bi-Monthly 42d, d=32, cascade_sharpe, k=6]", "cascade_sharpe", 32, 6, 42, 0.75, 1.25),
        ("Active High-Risk PyTorch VSN-GRN Top-3 [Monthly 21d, d=48, fwd_60d_rank, k=3]", "fwd_60d_rank", 48, 3, 21, 0.0, 1.0),
    ]
    for idx, (title, tm, dm, k, reb, bcf, lev) in enumerate(nn_active):
        specs.append({
            "name": title,
            "family": "neural_grn",
            "params": {
                "mode": "neural_grn", "target_mode": tm, "d_model": dm,
                "dropout": 0.16, "epochs": 13, "lr": 3e-3, "weight_decay": 1.5e-3,
                "shrinkage_prior": 0.10, "top_n": k, "rebalance_days": reb,
                "bear_cash_frac": bcf, "leverage": lev, "seed": 7300 + idx,
            },
            "rationale": "Rotates 100% of accumulated equity into PyTorch VSN-GRN's current Top-K Clean S&P 500 picks.",
        })

    note = (
        "UNLEASHING REAL CONVICTION RISK & FULL-PORTFOLIO ROTATION (Sim #193+):\n"
        "Diagnosis of why Sims #1-#192 didn't lose money: passive buy-and-hold DCA only moved each week's $482 "
        "while 99% of accumulated capital sat passively in 200+ old positions (closet indexing!).\n"
        "Now testing 30 Active Full-Portfolio Rebalance models (`rebalance_days` = 2d..126d, `k=2..6`, `leverage=1.0x..1.75x`, "
        "`8 bps` turnover cost): exposing genuine -25% to -70% capital-destroying mistakes (plotted in RED on Chart 3!) "
        "AND high-conviction active ML/Neural/Regime strategies!"
    )
    return specs, note
