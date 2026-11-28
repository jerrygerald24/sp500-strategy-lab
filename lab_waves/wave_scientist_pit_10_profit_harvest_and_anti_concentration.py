"""
Scientist Wave PIT-10 — Parabolic Profit-Harvesting (`max_dist_sma200 = +38%..+45%` &
Tenure Rotation) to Eliminate Single-Stock Concentration Penalty on #1468 (Score 110.11).

Scientific Diagnosis of Wave 61 (`PIT09` — Sim #1468 Reached #2 Overall, Score 110.11!):
- Sim #1468 (`Hexa-Consensus [Mean-0.30*Std, 0-Lag Mon 42d, k=5, Keep2.2x, TSL25%]`) achieved:
  - **100.0% 5-Yr Win Rate (22/22 windows!)**
  - **-25.0% Worst Val/Vault Drawdown** | **GFC +105.61%**
  - **Val Ex-Top2 +51.71%** | **Vault Ex-Top2 +59.11%** (+140.61% raw)
- WHY was #1468 6.6 points behind #1117 (116.71)?
  - Its `top1_share` was `32.85%` (incurring a `-9.77` point single-stock concentration penalty
    above the `22.0%` threshold; without it, #1468 scores **119.88**!).
- SOLUTION TESTED HERE — **Smart Parabolic Profit-Harvesting vs Premature Cutting**:
  1. When a stock stretches `> +38%..+46%` above its 200-day SMA (`d200 <= max_stretch`) OR has been
     held for `max_holds` consecutive rebalances (`3-4` periods), harvest the mature parabolic gain
     and rotate into the next fresh consensus compounder — broadening `Ex-Top-2` gains across more
     stocks and keeping `top1_share <= 22%`!
  2. Contrasts smart `+42%` parabolic harvesting against a **💀 'Cut Winners in the Cradle (+5% > SMA200)'**
     selling mistake to map the exact optimal profit-taking frontier!
"""
from __future__ import annotations

import numpy as np

from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]
FORTRESS_SUB = [0, 4, 5, 8, 9, 11, 12]

_P10_CACHE: dict[str, tuple] = {}


def _norm_and_logp(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def _get_p10_tensors(data):
    if "p10" in _P10_CACHE:
        return _P10_CACHE["p10"]

    models = [
        # M1: #1117 (#1 Overall: Golden-7 + WIC LightGBM downside_safe_60d)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 110, "max_depth": 5, "learning_rate": 0.045, "shrinkage_prior": 0.03, "seed": 4606}),
        # M2: #541 (Golden-8 + WIC LightGBM fwd_60d_rank)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "fwd_60d_rank", "feat_indices": GOLDEN_8, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 6603}),
        # M3: #1118 (Fortress-Sub + WIC HistGB downside_safe_60d)
        fit_gbdt_weekly_scores(data, {"engine": "histgb", "target_mode": "downside_safe_60d", "feat_indices": FORTRESS_SUB, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 4607}),
        # M4: #1257 (Full-13 + WIC PyTorch GRN d=24 fwd_60d_rank)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 24, "dropout": 0.21, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.11, "seed": 5205})[0],
        # M5: #416 (Full-13 + WIC PyTorch GRN d=24 downside_safe_60d)
        fit_neural_grn_weekly_scores(data, {"target_mode": "downside_safe_60d", "d_model": 24, "dropout": 0.25, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.04, "seed": 1706})[0],
        # M6: #1035 (100%-Win Full-13 + WIC PyTorch GRN d=32 fwd_60d_rank)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.13, "epochs": 10, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.05, "seed": 21002})[0],
        # M7: #1482 (+91.5% Vault Ex-Top2 Full-13 + WIC PyTorch GRN d=24 fwd_60d_rank seed=6207)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 24, "dropout": 0.21, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.11, "seed": 6207})[0],
    ]

    zs, lps = zip(*[_norm_and_logp(m) for m in models])
    z6 = np.stack(zs[:6], axis=0)
    lp6 = np.stack(lps[:6], axis=0)
    w6 = np.array([0.24, 0.16, 0.14, 0.16, 0.16, 0.14], dtype=np.float32)[:, None, None]

    mean6 = np.sum(z6 * w6, axis=0).astype(np.float32)
    std6 = np.std(z6, axis=0).astype(np.float32)
    poe6 = np.sum(lp6 * w6, axis=0).astype(np.float32)

    z7 = np.stack(zs, axis=0)
    w7 = np.array([0.23, 0.15, 0.13, 0.13, 0.14, 0.11, 0.11], dtype=np.float32)[:, None, None]
    mean7 = np.sum(z7 * w7, axis=0).astype(np.float32)
    std7 = np.std(z7, axis=0).astype(np.float32)

    _P10_CACHE["p10"] = (mean6, std6, poe6, mean7, std7)
    return _P10_CACHE["p10"]


def _make_profit_harvest_picker(data, params: dict):
    mean6, std6, poe6, mean7, std7 = _get_p10_tensors(data)
    variant = str(params.get("variant", "hexa_consensus"))
    top_n = int(params.get("top_n", 5))
    keep_mult = float(params.get("keep_mult", 2.0))
    disagree_pen = float(params.get("disagree_pen", 0.30))
    max_stretch = params.get("max_stretch", None)       # e.g., +0.42 (+42% above SMA200 -> harvest gain!)
    max_consec_reb = int(params.get("max_consec_reb", 0))  # e.g., 4 rebalances -> rotate to fresh compounder
    reb_days = max(1, int(params.get("rebalance_days", 42)))

    d200 = data.feats[10]
    held_since: dict[int, int] = {}
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held_since, last_t
        if t < last_t:
            held_since = {}
        last_t = t

        cand = valid_idx
        if max_stretch is not None and t >= 60:
            not_parabolic = cand[(~np.isfinite(d200[t, cand])) | (d200[t, cand] <= float(max_stretch))]
            if len(not_parabolic) >= max(top_n * 2, 8):
                cand = not_parabolic

        if max_consec_reb > 0 and held_since:
            max_age_days = max_consec_reb * reb_days
            expired = {tk for tk, entry_t in held_since.items() if (t - entry_t) >= max_age_days}
            if expired:
                fresh = np.array([x for x in cand if int(x) not in expired], dtype=np.int64)
                if len(fresh) >= max(top_n * 2, 8):
                    cand = fresh

        if variant == "hepta_1482":
            sc = mean7[wi, cand] - disagree_pen * std7[wi, cand]
        elif variant == "hybrid_poe":
            sc = 0.45 * poe6[wi, cand] + 0.55 * (mean6[wi, cand] - disagree_pen * std6[wi, cand])
        else:
            sc = mean6[wi, cand] - disagree_pen * std6[wi, cand]

        order = np.argsort(sc)[::-1]
        ranked = cand[order]
        k = min(top_n, len(ranked))

        if keep_mult > 1.0 and held_since:
            buf = min(len(ranked), max(k, int(round(k * keep_mult))))
            allowed = set(int(x) for x in ranked[:buf])
            kept = [int(x) for x in ranked if int(x) in held_since and int(x) in allowed][:k]
            for x in ranked:
                if len(kept) >= k:
                    break
                if int(x) not in kept:
                    kept.append(int(x))
            chosen = np.array(kept, dtype=np.int64)
        else:
            chosen = ranked[:k]

        new_set = set(int(x) for x in chosen)
        held_since = {tk: held_since.get(tk, t) for tk in new_set}
        return chosen, 0.0

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # 1) 13 Anti-Concentration Profit-Harvest Upgrades of #1468 (Score 110.11), #1465 (98.57), and #1277 (102.35)
    rows = [
        # Stretch-Trim (`max_stretch = 0.38, 0.44, 0.50`) on #1468 (`42d, k=5`)!
        ("PIT10 #1468 + Parabolic Harvest <=44% SMA200 [0-Lag 42d, k=5, Keep2.0x, TSL25%]", "hexa_consensus", 5, 42, 2.0, 0.44, 0, ""),
        ("PIT10 #1468 + Parabolic Harvest <=38% SMA200 [0-Lag 42d, k=5, Keep2.0x, TSL25%]", "hexa_consensus", 5, 42, 2.0, 0.38, 0, ""),
        ("PIT10 #1468 + Tenure Harvest (Max 4 Windows) [0-Lag 42d, k=5, Keep2.0x, TSL25%]", "hexa_consensus", 5, 42, 2.0, None, 4, ""),
        ("PIT10 #1468 + Dual Harvest (<=44% SMA200 & 4-Win Cap) [42d, k=5, Keep2.0x, TSL25%]", "hexa_consensus", 5, 42, 2.0, 0.44, 4, ""),
        ("PIT10 #1468 Tighter Buffer [Mean-0.30*Std, 0-Lag 42d, k=5, Keep1.6x, TSL25%]", "hexa_consensus", 5, 42, 1.6, None, 0, ""),
        ("PIT10 #1468 Diversified k=6 + Harvest <=44% [0-Lag 42d, k=6, Keep2.0x, TSL25%]", "hexa_consensus", 6, 42, 2.0, 0.44, 0, ""),
        # Stretch-Trim on #1277 (`21d, k=3 & k=4`) and #1465 (`31d, k=4 & k=5`)!
        ("PIT10 #1277 + Parabolic Harvest <=42% SMA200 [0-Lag 21d, k=3, Keep1.8x, TSL25%]", "hexa_consensus", 3, 21, 1.8, 0.42, 0, ""),
        ("PIT10 #1277 + Parabolic Harvest <=42% SMA200 [0-Lag 21d, k=4, Keep1.8x, TSL25%]", "hexa_consensus", 4, 21, 1.8, 0.42, 0, ""),
        ("PIT10 Hybrid PoE+Consensus + Harvest <=44% [0-Lag 31d, k=4, Keep1.8x, TSL25%]", "hybrid_poe", 4, 31, 1.8, 0.44, 0, ""),
        ("PIT10 Hybrid PoE+Consensus + Harvest <=44% [0-Lag 42d, k=5, Keep2.0x, TSL25%]", "hybrid_poe", 5, 42, 2.0, 0.44, 0, ""),
        # Hepta-Consensus adding #1482 (+91.47% Vault Ex-Top2 Neural GRN!)
        ("PIT10 Hepta-Consensus (+#1482 GRN) [0-Lag 42d, k=5, Keep2.0x, Harvest<=45%, TSL25%]", "hepta_1482", 5, 42, 2.0, 0.45, 0, ""),
        ("PIT10 Hepta-Consensus (+#1482 GRN) [0-Lag 21d, k=4, Keep1.8x, Harvest<=45%, TSL25%]", "hepta_1482", 4, 21, 1.8, 0.45, 0, ""),
        ("PIT10 #1468 EX-MEGACAP-9 + Harvest <=44% [No Mag7/AVGO/AMD, 42d, k=5, TSL25%]", "hexa_consensus", 5, 42, 2.0, 0.44, 0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, var, k, reb, km, ms, mh, excl in rows:
        specs.append({
            "name": title,
            "family": "ensemble",
            "callable_factory": _make_profit_harvest_picker,
            "params": {
                "mode": "custom_callable",
                "variant": var,
                "disagree_pen": 0.30,
                "top_n": k,
                "rebalance_days": reb,
                "weekday": 4,
                "keep_mult": km,
                "max_stretch": ms,
                "max_consec_reb": mh,
                "tsl_pct": 25.0,
                "tsl_reinvest": True,
                "exclude_tickers": excl,
            },
            "rationale": "Harvests overextended parabolic winners (>38-45% above SMA200 or after 4 windows) so gains compound across more S&P 500 stocks (`top1 <= 22%`).",
        })

    # 2) 3 Selling-Science & Concentration Mistakes
    specs.extend([
        {
            "name": "💀 'Cut Winners in the Cradle' Mistake: Dump Any Stock >+4% Above 200d SMA (#1468 Capped!)",
            "family": "sell_science",
            "callable_factory": _make_profit_harvest_picker,
            "params": {"mode": "custom_callable", "variant": "hexa_consensus", "top_n": 5, "rebalance_days": 42, "weekday": 4, "keep_mult": 1.0, "max_stretch": 0.04, "tsl_pct": 25.0, "tsl_reinvest": True},
            "rationale": "Controlled contrast vs +44% parabolic harvest: selling winners as soon as they rise +4% above 200d SMA strangles all trend compounding!",
        },
        {
            "name": "💀 Extreme Concentration + Never-Rotate Trap: k=2 with KeepTop-20 Lazy Hold (42d)",
            "family": "sell_science",
            "callable_factory": _make_profit_harvest_picker,
            "params": {"mode": "custom_callable", "variant": "hexa_consensus", "top_n": 2, "rebalance_days": 42, "weekday": 4, "keep_mult": 10.0, "tsl_pct": 0.0},
            "rationale": "Tests extreme 2-stock concentration refusing to rotate until stocks fall below rank #20, with zero stop-loss.",
        },
        {
            "name": "💀 1.9x Margin Wipeout on Crashing High-Vol Stocks (Weekly Full Rebal, k=2)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 2, "sign": -1.0, "top_n": 2, "selection_model": "high_vol_20", "rebalance_days": 5, "leverage": 1.90},
            "rationale": "Demonstrates total margin ruin from 1.9x leverage on falling high-volatility stocks.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-10 (16 Experiments — Parabolic Profit-Harvesting to Beat #1117 & Eliminate Concentration Excess):\n"
        "1. PIT09's #1468 surged to **#2 Overall (Score 110.11, 100.0% 5-Yr Win Rate, -25.0% Worst Val/Vault DD, +59.1% Vault Ex-Top2)**, "
        "held back ONLY by a -9.8 pt single-stock concentration penalty (`top1 = 32.85% > 22%`).\n"
        "2. Testing Smart Parabolic Profit-Harvesting (`<= +38%..+45%` above SMA200 & 4-window tenure rotation) vs "
        "a controlled 💀 'Cut Winners in the Cradle (+4% > SMA200)' mistake!"
    )
    return specs, note
