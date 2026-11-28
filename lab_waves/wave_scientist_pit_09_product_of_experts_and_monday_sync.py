"""
Scientist Wave PIT-09 — Hinton 'Product-of-Experts' Log-Rank Consensus + Fresh-Monday
Rebalance Synchronization (`21d / 31d / 42d`) on the Winning 6-Model WIC Hexa-Stack.

Microstructure Discovery from Comparing Wave 53 (`PIT07`: Score 102.35) vs Wave 57 (`PIT08`: Score 84.72):
- WHY did `weekday=4` + `rebalance_days = 21` / `42` (#1117 Score 116.71, #1277 Score 102.35, #1281 Score 102.05)
  beat `rebalance_days = 19` / `39` (#1374 Score 84.72) by +17.6 points?!
- Because `fit_gbdt_weekly_scores` & `fit_neural_grn_weekly_scores` evaluate features on MONDAYS
  (`data.weekly_indices[wi]`)!
  - When `rebalance_days = 19` (Friday #4), the rebalance executed on FRIDAY using a **4-day-stale** Monday signal!
  - When `rebalance_days = 21` (`20d < 21d`), Friday #4 accumulated the weekly cash contribution, and the
    portfolio rotation triggered the very next trading day on **MONDAY (`weekly_0`) with ZERO DAYS OF SIGNAL LAG**!
- Setting `rebalance_days` to `21` (4-week fresh Monday), `31` (6-week fresh Monday), and `42` (8.5-week fresh Monday)
  guarantees 0-day signal freshness!

New Mathematical Consensus Architecture — Geoffrey Hinton's **Product of Experts (`Log-Rank Sum`)**:
- Converts each of the 6 WIC-Macro Champions' weekly scores into cross-sectional percentiles `p_i in [0.03, 1.0]`
  and scores stocks by `sum_i w_i * log(p_i)`.
- If ANY Tree or PyTorch Neural model sees a structural red flag (`p_i -> 0.03`, `log -> -3.5`), it naturally
  vetoes the stock without hard thresholds, while stocks in the top decile across ALL 6 models compound cleanly!
"""
from __future__ import annotations

import numpy as np

from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]
FORTRESS_SUB = [0, 4, 5, 8, 9, 11, 12]

_POE_CACHE: dict[str, tuple] = {}


def _norm_and_pct(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_mask = m > -1e8
    valid = np.where(valid_mask, m, np.nan)
    mu = np.nanmean(valid, axis=1, keepdims=True)
    sd = np.nanstd(valid, axis=1, keepdims=True) + 1e-6
    z = np.where(valid_mask, (m - mu) / sd, -1e9).astype(np.float32)

    W, N = m.shape
    pct = np.full((W, N), 0.03, dtype=np.float32)
    for wi in range(W):
        idx = np.where(valid_mask[wi])[0]
        if len(idx) > 1:
            order = np.argsort(m[wi, idx])
            ranks = np.empty(len(idx), dtype=np.float32)
            ranks[order] = np.linspace(0.03, 1.0, len(idx), dtype=np.float32)
            pct[wi, idx] = ranks
    return z, np.log(pct).astype(np.float32)


def _get_poe_hexa_tensors(data):
    if "poe6" in _POE_CACHE:
        return _POE_CACHE["poe6"]

    raw_models = [
        # M1: #1117 (#1 Overall: Golden-7 + WIC LightGBM downside_safe_60d)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 110, "max_depth": 5, "learning_rate": 0.045, "shrinkage_prior": 0.03, "seed": 4606}),
        # M2: #541 (Golden-8 + WIC LightGBM fwd_60d_rank)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "fwd_60d_rank", "feat_indices": GOLDEN_8, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 6603}),
        # M3: #1118 (Fortress-Sub + WIC HistGB downside_safe_60d — -27.1% DD, 100% 5yWin)
        fit_gbdt_weekly_scores(data, {"engine": "histgb", "target_mode": "downside_safe_60d", "feat_indices": FORTRESS_SUB, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 4607}),
        # M4: #1257 (#7 Overall: Full-13 + WIC PyTorch GRN d=24 fwd_60d_rank)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 24, "dropout": 0.21, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.11, "seed": 5205})[0],
        # M5: #416 (#3 Overall: Full-13 + WIC PyTorch GRN d=24 downside_safe_60d)
        fit_neural_grn_weekly_scores(data, {"target_mode": "downside_safe_60d", "d_model": 24, "dropout": 0.25, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.04, "seed": 1706})[0],
        # M6: #1035 (100% 5-Yr Win Full-13 + WIC PyTorch GRN d=32 fwd_60d_rank)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.13, "epochs": 10, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.05, "seed": 21002})[0],
    ]

    zs, log_ps = zip(*[_norm_and_pct(m) for m in raw_models])
    z_stack = np.stack(zs, axis=0)      # [6, W, N]
    lp_stack = np.stack(log_ps, axis=0) # [6, W, N]

    wts = np.array([0.24, 0.16, 0.14, 0.16, 0.16, 0.14], dtype=np.float32)[:, None, None]
    mean_z = np.sum(z_stack * wts, axis=0).astype(np.float32)
    std_z = np.std(z_stack, axis=0).astype(np.float32)
    poe_score = np.sum(lp_stack * wts, axis=0).astype(np.float32)
    max_z = np.max(z_stack, axis=0).astype(np.float32)
    min_z = np.min(z_stack, axis=0).astype(np.float32)

    _POE_CACHE["poe6"] = (mean_z, std_z, poe_score, max_z, min_z)
    return _POE_CACHE["poe6"]


def _make_poe_hexa_picker(data, params: dict):
    mean_z, std_z, poe_score, max_z, min_z = _get_poe_hexa_tensors(data)
    variant = str(params.get("variant", "poe"))
    top_n = int(params.get("top_n", 4))
    keep_mult = float(params.get("keep_mult", 2.0))
    disagree_pen = float(params.get("disagree_pen", 0.30))
    perm_cash = float(params.get("perm_cash", 0.0))

    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        if variant == "poe":
            sc = poe_score[wi, cand]
        elif variant == "hybrid_poe_consensus":
            sc = 0.50 * poe_score[wi, cand] + 0.50 * (mean_z[wi, cand] - disagree_pen * std_z[wi, cand])
        elif variant == "one_story_red_flags_mistake":
            # Stock loved by 1 model (`max_z` high) while hated by another (`min_z` deeply negative)!
            sc = max_z[wi, cand] - 1.5 * min_z[wi, cand] - 1.2 * np.maximum(0.0, mean_z[wi, cand])
        else:
            sc = mean_z[wi, cand] - disagree_pen * std_z[wi, cand]

        order = np.argsort(sc)[::-1]
        ranked = cand[order]
        k = min(top_n, len(ranked))

        if keep_mult > 1.0 and held:
            buf = min(len(ranked), max(k, int(round(k * keep_mult))))
            allowed = set(int(x) for x in ranked[:buf])
            kept = [int(x) for x in ranked if int(x) in held and int(x) in allowed][:k]
            for x in ranked:
                if len(kept) >= k:
                    break
                if int(x) not in kept:
                    kept.append(int(x))
            chosen = np.array(kept, dtype=np.int64)
        else:
            chosen = ranked[:k]

        held = set(int(x) for x in chosen)
        return chosen, perm_cash

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # 1) 13 Product-of-Experts & Fresh-Monday-Synced (`21d / 31d / 42d`) Hexa-Champion Configurations
    rows = [
        # Hinton Product-of-Experts (`sum w_i * log(rank_pct_i)`)
        ("PIT09 Product-of-Experts Hexa [LogRank PoE, 0-Lag Mon 21d, k=3, Keep2.0x, TSL25%]", "poe", 0.30, 3, 21, 2.0, 25.0, "", ""),
        ("PIT09 Product-of-Experts Hexa [LogRank PoE, 0-Lag Mon 21d, k=4, Keep2.0x, TSL25%]", "poe", 0.30, 4, 21, 2.0, 25.0, "", ""),
        ("PIT09 Product-of-Experts Hexa [LogRank PoE, 0-Lag Mon 31d, k=5, Keep2.2x, TSL25%]", "poe", 0.30, 5, 31, 2.2, 25.0, "", ""),
        ("PIT09 Product-of-Experts Hexa [LogRank PoE, 0-Lag Mon 42d, k=5, Keep2.2x, TSL25%]", "poe", 0.30, 5, 42, 2.2, 25.0, "", ""),
        ("PIT09 Product-of-Experts Hexa [LogRank PoE, 0-Lag Mon 42d, k=6, Keep2.2x, TSL25%]", "poe", 0.30, 6, 42, 2.2, 25.0, "", ""),
        # Hybrid PoE + Mean-Std Consensus around #1277 (`21d`) & #1281 (`42d`) sweet spots!
        ("PIT09 Hybrid PoE+Consensus Hexa [0-Lag Mon 21d, k=3, Keep1.8x, TSL25%]", "hybrid_poe_consensus", 0.30, 3, 21, 1.8, 25.0, "", ""),
        ("PIT09 Hybrid PoE+Consensus Hexa [0-Lag Mon 31d, k=4, Keep2.0x, TSL25%]", "hybrid_poe_consensus", 0.30, 4, 31, 2.0, 25.0, "", ""),
        ("PIT09 Hybrid PoE+Consensus Hexa [0-Lag Mon 42d, k=5, Keep2.2x, TSL25%]", "hybrid_poe_consensus", 0.30, 5, 42, 2.2, 25.0, "", ""),
        # Fine-grained exploration of #1281 (`42d` -21.3% DD!) at k=4, k=5, k=7 and `31d`!
        ("PIT09 Hexa-Consensus Sweet-Spot [Mean-0.30*Std, 0-Lag Mon 42d, k=4, Keep2.0x, TSL25%]", "consensus", 0.30, 4, 42, 2.0, 25.0, "", ""),
        ("PIT09 Hexa-Consensus Sweet-Spot [Mean-0.30*Std, 0-Lag Mon 42d, k=5, Keep2.2x, TSL25%]", "consensus", 0.30, 5, 42, 2.2, 25.0, "", ""),
        ("PIT09 Hexa-Consensus Sweet-Spot [Mean-0.30*Std, 0-Lag Mon 31d, k=5, Keep2.2x, TSL25%]", "consensus", 0.30, 5, 31, 2.2, 25.0, "", ""),
        # Never-Sell Compounder Shield + Ex-MegaCap-9 PoE Proof!
        ("PIT09 Product-of-Experts + NeverSell Compounders [k=6, 42d, Keep2.2x, TSL25%]", "poe", 0.30, 6, 42, 2.2, 25.0, "AAPL, MSFT, COST, LLY, BRK-B, LIN", ""),
        ("PIT09 Product-of-Experts EX-MEGACAP-9 [No Mag7/AVGO/AMD, k=6, 42d, Keep2.2x, TSL25%]", "poe", 0.30, 6, 42, 2.2, 25.0, "", "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, var, dp, k, reb, km, tsl, ns, excl in rows:
        specs.append({
            "name": title,
            "family": "ensemble",
            "callable_factory": _make_poe_hexa_picker,
            "params": {
                "mode": "custom_callable",
                "variant": var,
                "disagree_pen": dp,
                "top_n": k,
                "rebalance_days": reb,
                "weekday": 4,
                "keep_mult": km,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "never_sell_tickers": ns,
                "exclude_tickers": excl,
            },
            "rationale": "Applies Geoffrey Hinton's Product-of-Experts (`sum w_i * log(rank_pct_i)`) across the 6 WIC-Macro Champions with 0-lag Monday rebalance synchronization (`21d/31d/42d`).",
        })

    # 2) 3 Diagnostic Investor Mistakes
    specs.extend([
        {
            "name": "💀 'One Great Story, Three Red Flags' Mistake: Loved by 1 Model, Vetoed by Others (21d)",
            "family": "anti_pattern",
            "callable_factory": _make_poe_hexa_picker,
            "params": {"mode": "custom_callable", "variant": "one_story_red_flags_mistake", "top_n": 4, "rebalance_days": 21, "weekday": 4, "keep_mult": 1.0},
            "rationale": "Tests buying polarizing stocks where 1 model ranks it high while another model sees severe red flags (`min_z << 0`).",
        },
        {
            "name": "💀 Permanent 55% Cash 'Waiting for the Big Crash' Opportunity-Cost Mistake (42d)",
            "family": "sell_science",
            "callable_factory": _make_poe_hexa_picker,
            "params": {"mode": "custom_callable", "variant": "poe", "perm_cash": 0.55, "top_n": 6, "rebalance_days": 42, "weekday": 4, "keep_mult": 2.2, "tsl_pct": 25.0, "tsl_reinvest": True},
            "rationale": "Quantifies the 27-year wealth destruction of sitting 55% in permanent idle cash out of perpetual crash fear, even with a great stock-picker!",
        },
        {
            "name": "💀 Retail Daily App-Trading Friction Trap: 100% Daily Flip @ 25bps Spread/Slippage (k=3)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 0, "sign": 1.0, "top_n": 3, "cadence": "daily", "rebalance_days": 1, "cost_bps": 25.0},
            "rationale": "Models the mathematical ruin of daily 100% portfolio flipping under realistic 25bps retail spread/slippage.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-09 (16 Experiments — Product-of-Experts Log-Rank Consensus + 0-Lag Monday Synchronization):\n"
        "1. Solved why `21d / 42d` (`PIT07` Score 102.35) beat `19d / 39d` (`PIT08` Score 84.72): weekly ML/Neural tensors are computed on Mondays, "
        "so `19d` traded on Fridays with 4-day-old signals, whereas `21d / 31d / 42d` (`20d < 21d`) accumulates Friday cash and rotates on MONDAY with 0.0 days of signal lag!\n"
        "2. Testing Geoffrey Hinton's Product-of-Experts (`sum w_i * log(p_i)`) smooth veto consensus across the 6 WIC-Macro Champions + 3 new behavioral/friction traps!"
    )
    return specs, note
