"""
Scientist Wave PIT-05 — Cross-Architecture Epistemic-Consensus Penta-Ensembles
(`Mean - Lambda * Disagreement`) + Hedged #1035 Full-13 PyTorch VSN-GRN Refinements.

Scientific Synthesis of Clean PIT Sims #1–#1,081:
1. Why PIT03 (#755 Score 84.7, #756 Score 78.3, #757 Score 95.4) beat PIT04 (#1012 Score 64.5):
   - PIT04's `keep_80_vol=True` filtered out legitimate post-crash rebounders in 2003/2009/2020/2023,
     and PIT04 omitted Golden-8 `LightGBM(fwd_60d_rank)` (#541 Score 78.9).
2. Discovery of Sim #1035 (`Full-13 + WIC-Macro PyTorch VSN-GRN [fwd_60d_rank, d=32, dropout=0.13, shrink=0.05]`):
   - Achieved **100.0% 5-Yr Win Rate (22/22 windows!)**, +48.3% Val Ex-Top2, +41.7% Vault Ex-Top2,
     and 11.2% Top-1 share — its ONLY weakness was -70.6% Full MaxDD from having `tsl_pct=0`!
3. NEW HYPOTHESIS — Epistemic Consensus Scoring (`Mean_Z - lambda * Std_Z`):
   - Combines all 5 orthogonal <=2016 champions WITHOUT `keep_80_vol` caps:
     M1: Golden-7 LightGBM (`downside_safe_60d`, #565/#632)
     M2: Golden-8 LightGBM (`fwd_60d_rank`, #541)
     M3: Golden-7 HistGB (`downside_safe_60d`, #689)
     M4: Full-13 + WIC PyTorch VSN-GRN (`fwd_60d_rank`, #1035 100%-Win architecture)
     M5: Full-13 + WIC PyTorch VSN-GRN (`downside_safe_60d`, #376 architecture)
   - Penalizing cross-model disagreement (`std_z`) filters out single-architecture mirages,
     while a negative-control experiment (`Maximum-Disagreement Speculator`) buys ONLY stocks
     where Trees and Neural Nets maximally disagree!
"""
from __future__ import annotations

import numpy as np

from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]

_PENTA_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _norm_w(m: np.ndarray) -> np.ndarray:
    valid = np.where(m > -1e8, m, np.nan)
    mu = np.nanmean(valid, axis=1, keepdims=True)
    sd = np.nanstd(valid, axis=1, keepdims=True) + 1e-6
    return np.where(m > -1e8, (m - mu) / sd, -1e9).astype(np.float32)


def _get_penta_tensors(data, seed: int = 9700):
    if seed in _PENTA_CACHE:
        return _PENTA_CACHE[seed]

    # M1: Golden-7 LightGBM downside_safe_60d (#565/#632)
    m1 = _norm_w(
        fit_gbdt_weekly_scores(
            data,
            {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 130, "max_depth": 5, "learning_rate": 0.045, "shrinkage_prior": 0.03, "seed": seed},
        )
    )
    # M2: Golden-8 LightGBM fwd_60d_rank (#541)
    m2 = _norm_w(
        fit_gbdt_weekly_scores(
            data,
            {"engine": "lightgbm", "target_mode": "fwd_60d_rank", "feat_indices": GOLDEN_8, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": seed + 3},
        )
    )
    # M3: Golden-7 HistGB downside_safe_60d (#689)
    m3 = _norm_w(
        fit_gbdt_weekly_scores(
            data,
            {"engine": "histgb", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 160, "max_depth": 4, "learning_rate": 0.04, "shrinkage_prior": 0.05, "seed": seed + 7},
        )
    )
    # M4: Full-13 + WIC PyTorch VSN-GRN fwd_60d_rank (#1035 100% 5-Yr Win architecture!)
    m4_raw, _ = fit_neural_grn_weekly_scores(
        data,
        {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.13, "epochs": 10, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.05, "seed": 21002},
    )
    m4 = _norm_w(m4_raw)
    # M5: Full-13 + WIC PyTorch VSN-GRN downside_safe_60d (#376 architecture!)
    m5_raw, _ = fit_neural_grn_weekly_scores(
        data,
        {"target_mode": "downside_safe_60d", "d_model": 32, "dropout": 0.15, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.12, "seed": 7503},
    )
    m5 = _norm_w(m5_raw)

    stack = np.stack([m1, m2, m3, m4, m5], axis=0)  # [5, W, N]
    weights = np.array([0.24, 0.20, 0.14, 0.22, 0.20], dtype=np.float32)[:, None, None]
    mean_z = np.sum(stack * weights, axis=0).astype(np.float32)
    std_z = np.std(stack, axis=0).astype(np.float32)
    min_z = np.min(stack, axis=0).astype(np.float32)
    nn_1035 = (0.65 * m4 + 0.35 * m5).astype(np.float32)

    _PENTA_CACHE[seed] = (mean_z, std_z, min_z, nn_1035)
    return _PENTA_CACHE[seed]


def _make_penta_consensus_picker(data, params: dict):
    mean_z, std_z, min_z, nn_1035 = _get_penta_tensors(data, int(params.get("seed", 9700)))
    variant = str(params.get("variant", "consensus"))
    disagree_pen = float(params.get("disagree_pen", 0.30))
    veto_floor = params.get("veto_floor", None)
    top_n = int(params.get("top_n", 6))
    keep_mult = float(params.get("keep_mult", 2.2))

    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        if veto_floor is not None:
            safe = cand[min_z[wi, cand] >= float(veto_floor)]
            if len(safe) >= max(top_n * 2, 10):
                cand = safe

        if variant == "nn_1035_hedged":
            sc = nn_1035[wi, cand]
        elif variant == "max_disagreement_mistake":
            # Buys stocks with MAXIMUM epistemic disagreement between Tree ML and Neural GRN!
            sc = std_z[wi, cand] - 0.25 * np.abs(mean_z[wi, cand])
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
        return chosen, 0.0

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # 1) 9 Penta-Consensus Ensembles (Golden-7/8 LightGBM + HistGB + Full-13 PyTorch #1035 & #376, NO vol cap!)
    penta_rows = [
        ("PIT05 Penta-Consensus [Mean-0.30*Std, k=4, 21d Monthly, Keep2.2x, TSL25%]", "consensus", 0.30, None, 4, 21, 2.2, 25.0, 1.0, ""),
        ("PIT05 Penta-Consensus [Mean-0.30*Std, k=6, 21d Monthly, Keep2.3x, TSL25%]", "consensus", 0.30, None, 6, 21, 2.3, 25.0, 1.0, ""),
        ("PIT05 Penta-Consensus [Mean-0.30*Std, k=6, 42d Bi-Monthly, Keep2.2x, TSL25%]", "consensus", 0.30, None, 6, 42, 2.2, 25.0, 1.0, ""),
        ("PIT05 Penta-Consensus [Mean-0.50*Std StrictAgree, k=5, 21d, Keep2.2x, TSL25%]", "consensus", 0.50, -0.5, 5, 21, 2.2, 25.0, 1.0, ""),
        ("PIT05 Penta-Consensus [Zero-Penalty Mean, k=6, 42d, Keep2.2x, TSL25%]", "consensus", 0.00, None, 6, 42, 2.2, 25.0, 1.0, ""),
        ("PIT05 Penta-Consensus Veto-Floor [MinZ>=-0.35, k=6, 42d, Keep2.2x, TSL25%]", "consensus", 0.25, -0.35, 6, 42, 2.2, 25.0, 1.0, ""),
        ("PIT05 Penta-Consensus Diversified [Mean-0.30*Std, k=8, 42d, Keep2.4x, TSL25%]", "consensus", 0.30, None, 8, 42, 2.4, 25.0, 1.0, ""),
        ("PIT05 Penta-Consensus 1.2x Conviction [Mean-0.35*Std, k=4, 21d, Keep2.2x, TSL25%]", "consensus", 0.35, -0.4, 4, 21, 2.2, 25.0, 1.20, ""),
        ("PIT05 Penta-Consensus EX-MEGACAP-9 [No Mag7/AVGO/AMD, k=6, 42d, Keep2.2x, TSL25%]", "consensus", 0.30, None, 6, 42, 2.2, 25.0, 1.0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, var, dp, vf, k, reb, km, tsl, lev, excl in penta_rows:
        specs.append({
            "name": title,
            "family": "ensemble",
            "callable_factory": _make_penta_consensus_picker,
            "params": {
                "mode": "custom_callable",
                "variant": var,
                "disagree_pen": dp,
                "veto_floor": vf,
                "top_n": k,
                "rebalance_days": reb,
                "keep_mult": km,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "leverage": lev,
                "exclude_tickers": excl,
                "seed": 9700,
            },
            "rationale": "5-model cross-architecture consensus ensemble penalizing Tree-vs-Neural epistemic disagreement (`Mean_Z - lambda * Std_Z`).",
        })

    # 2) 4 Direct Drawdown-Hedged Upgrades of Sim #1035 (100% 5-Yr Win Full-13 PyTorch VSN-GRN!)
    for title, k, reb, km, tsl in [
        ("PIT05 Hedged #1035 Dual-GRN [Full13 VSN-GRN, k=6, 21d, Keep2.2x, TSL25%]", 6, 21, 2.2, 25.0),
        ("PIT05 Hedged #1035 Dual-GRN [Full13 VSN-GRN, k=8, 21d, Keep2.4x, TSL24%]", 8, 21, 2.4, 24.0),
        ("PIT05 Hedged #1035 Dual-GRN [Full13 VSN-GRN, k=6, 42d, Keep2.2x, TSL25%]", 6, 42, 2.2, 25.0),
        ("PIT05 Hedged #1035 Dual-GRN [Full13 VSN-GRN, k=4, 21d, Keep2.2x, TSL25%]", 4, 21, 2.2, 25.0),
    ]:
        specs.append({
            "name": title,
            "family": "neural_grn",
            "callable_factory": _make_penta_consensus_picker,
            "params": {
                "mode": "custom_callable",
                "variant": "nn_1035_hedged",
                "top_n": k,
                "rebalance_days": reb,
                "keep_mult": km,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "seed": 9700,
            },
            "rationale": "Upgrades Sim #1035 (100% 5-Yr Win Rate Full-13 PyTorch VSN-GRN) with TSL=24-25% tail protection & Keep2.2x turnover buffer to slash its -70.6% unhedged MaxDD.",
        })

    # 3) 3 Diagnostic Epistemic-Disagreement & Whipsaw Mistakes
    specs.extend([
        {
            "name": "💀 Epistemic-Disagreement Mistake: Buying Stocks Where Tree ML & PyTorch GRN Maximally Disagree (21d)",
            "family": "anti_pattern",
            "callable_factory": _make_penta_consensus_picker,
            "params": {"mode": "custom_callable", "variant": "max_disagreement_mistake", "top_n": 5, "rebalance_days": 21, "keep_mult": 1.0, "seed": 9700},
            "rationale": "Negative control testing whether high cross-model disagreement (`Std_Z`) identifies noisy mirage stocks.",
        },
        {
            "name": "💀 Tight-Stop Whipsaw on Good Model: Penta-Consensus + Ultra-Tight TSL-7% Stop-Out Churn (42d)",
            "family": "sell_science",
            "callable_factory": _make_penta_consensus_picker,
            "params": {"mode": "custom_callable", "variant": "consensus", "disagree_pen": 0.30, "top_n": 6, "rebalance_days": 42, "keep_mult": 1.0, "tsl_pct": 7.0, "tsl_reinvest": False, "seed": 9700},
            "rationale": "Proves how even a top 5-model ML ensemble gets ruined when paired with an overly tight 7% trailing stop!",
        },
        {
            "name": "💀 Monday Opening-Surge FOMO Chaser: Active Weekly High-Vol Top-2 (Monday Rebal)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 1, "sign": 1.0, "top_n": 2, "selection_model": "high_vol_20", "weekday": 0, "rebalance_days": 5},
            "rationale": "Chases speculative 5-day high-volatility surges every Monday morning.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-05 (16 Experiments — Penta-Architecture Epistemic Consensus + Hedged #1035 Neural GRN):\n"
        "1. Diagnosed why PIT03 (#757 Score 95.4) beat PIT04 (#1012 Score 64.5): `keep_80_vol` capped post-crash rebounders.\n"
        "2. Discovered Sim #1035 (`Full-13 PyTorch VSN-GRN`, **100.0% 5-Yr Win Rate**, +41.7% Vault Ex-Top2, 11.2% Top1 share) — "
        "now adding TSL=24-25% + Keep2.2x buffer to fix its -70.6% unhedged drawdown!\n"
        "3. Testing Epistemic Consensus (`Mean_Z - lambda * Std_Z` across 5 Tree + Neural champions) vs a `Maximum-Disagreement` negative control "
        "and a `Tight 7% TSL on a Great Model` selling mistake!"
    )
    return specs, note
