"""
Scientist Wave PIT-12 (Grand Finale Championship Wave) — Steepest-Gradient Epistemic
Strictness (`lambda = 0.36..0.46`), Tree-Boosted Orthogonal Hepta/Octa Consensus,
and the Complete 5-Point Trailing-Stop Curve (`3% -> 7% -> 14% -> 25% -> NoTSL`).

Wave 69 (`PIT11`) Landed Ranks #2, #3, and #4 Overall (Out of 1,726 Clean PIT Sims!):
- **#2 Overall (`Sim #1641`, Score `114.73`):** Orthogonal Hepta (`Mean - 0.30*Std`, `42d, k=5, Keep2.2x, TSL25%`)
  -> **100.0% 5-Yr Win Rate**, **-22.8% Worst Val/Vault DD**, **Val Ex-Top2 +53.02%**, **Vault Ex-Top2 +64.64%** (+143.3% raw)!
- **#3 Overall (`Sim #1653`, Score `112.07`):** **EX-MEGACAP-9** version of `#1641` (banning Mag-7 + AVGO/AMD!)
  -> **100.0% 5-Yr Win Rate**, **-22.0% Worst DD**, **Val Ex-Top2 +65.19%**, **Vault Ex-Top2 +51.59%** (+122.9% raw)!
- **#4 Overall (`Sim #1649`, Score `110.98`):** Orthogonal Hybrid PoE+Consensus (`100.0%` Win, `-21.8%` DD)!

Steepest Ascent for the #1 Crown (Closing the 1.98-pt gap to `#1117`'s `116.71`):
1. Raising `disagree_pen` from `0.22 -> 0.30` jumped Score by **+12.15 pts (`102.58 -> 114.73`)**!
   We now test `disagree_pen = 0.35, 0.40, 0.46` along that exact upward gradient!
2. Boosting `#1117 + #1624` Orthogonal Dual-GBDT weight (`0.25 + 0.18`) to lift DotCom from `-3.9%` into positive territory.
3. Adding Multi-Scale `d=48` PyTorch GRN (`#1671`, `+91.2%` ValEx2, `11.4%` Top1) for an 8-Expert Multi-Scale Consensus (`d=24, 32, 48`).
4. Completing the exact `TSL = 14%` and `TSL = 0% (NoTSL)` ablation points on `#1641` (`3%, 7%, 14%, 22%, 25%, 28%, 0%`).
"""
from __future__ import annotations

import numpy as np

from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]
FORTRESS_SUB = [0, 4, 5, 8, 9, 11, 12]
ORTHO_1624_SUB = [3, 5, 7, 9, 11, 12]

_P12_CACHE: dict[str, tuple] = {}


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


def _get_p12_tensors(data):
    if "p12" in _P12_CACHE:
        return _P12_CACHE["p12"]

    models = [
        # M1: #1117 (#1 Overall: Golden-7 + WIC LightGBM downside_safe_60d)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 110, "max_depth": 5, "learning_rate": 0.045, "shrinkage_prior": 0.03, "seed": 4606}),
        # M2: #1624 (Orthogonal [3,5,7,9,11,12] + WIC LightGBM downside_safe_60d, +103.1% ValEx2)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": ORTHO_1624_SUB, "n_estimators": 110, "max_depth": 4, "learning_rate": 0.03, "shrinkage_prior": 0.03, "seed": 20400}),
        # M3: #541 (Golden-8 + WIC LightGBM fwd_60d_rank)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "fwd_60d_rank", "feat_indices": GOLDEN_8, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 6603}),
        # M4: #1118 (Fortress-Sub + WIC HistGB downside_safe_60d — -27.1% MaxDD, 100% 5yWin)
        fit_gbdt_weekly_scores(data, {"engine": "histgb", "target_mode": "downside_safe_60d", "feat_indices": FORTRESS_SUB, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 4607}),
        # M5: #1257 (Full-13 + WIC PyTorch GRN d=24 fwd_60d_rank)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 24, "dropout": 0.21, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.11, "seed": 5205})[0],
        # M6: #416 (Full-13 + WIC PyTorch GRN d=24 downside_safe_60d)
        fit_neural_grn_weekly_scores(data, {"target_mode": "downside_safe_60d", "d_model": 24, "dropout": 0.25, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.04, "seed": 1706})[0],
        # M7: #1035 (100%-Win Full-13 + WIC PyTorch GRN d=32 fwd_60d_rank)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.13, "epochs": 10, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.05, "seed": 21002})[0],
        # M8: #1671 (Wide d=48 Full-13 + WIC PyTorch GRN fwd_60d_rank, +91.2% ValEx2, 11.4% Top1!)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 48, "dropout": 0.20, "epochs": 12, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.12, "seed": 35001})[0],
    ]

    zs, lps = zip(*[_norm_and_logp(m) for m in models])
    z7 = np.stack(zs[:7], axis=0)
    lp7 = np.stack(lps[:7], axis=0)

    # Exact #1641 weights vs Tree-Boosted Orthogonal weights (`0.25 #1117 + 0.18 #1624`)
    w7_base = np.array([0.20, 0.16, 0.12, 0.11, 0.14, 0.14, 0.13], dtype=np.float32)[:, None, None]
    w7_tree = np.array([0.25, 0.18, 0.11, 0.11, 0.12, 0.12, 0.11], dtype=np.float32)[:, None, None]

    mean7_base = np.sum(z7 * w7_base, axis=0).astype(np.float32)
    mean7_tree = np.sum(z7 * w7_tree, axis=0).astype(np.float32)
    std7 = np.std(z7, axis=0).astype(np.float32)
    poe7 = np.sum(lp7 * w7_tree, axis=0).astype(np.float32)

    z8 = np.stack(zs, axis=0)
    w8 = np.array([0.22, 0.16, 0.11, 0.10, 0.11, 0.11, 0.10, 0.09], dtype=np.float32)[:, None, None]
    mean8 = np.sum(z8 * w8, axis=0).astype(np.float32)
    std8 = np.std(z8, axis=0).astype(np.float32)

    _P12_CACHE["p12"] = (mean7_base, mean7_tree, std7, poe7, mean8, std8)
    return _P12_CACHE["p12"]


def _make_finale_picker(data, params: dict):
    mean7_base, mean7_tree, std7, poe7, mean8, std8 = _get_p12_tensors(data)
    variant = str(params.get("variant", "hepta_base"))
    disagree_pen = float(params.get("disagree_pen", 0.36))
    top_n = int(params.get("top_n", 5))
    keep_mult = float(params.get("keep_mult", 2.2))

    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        if variant == "hepta_tree_boost":
            sc = mean7_tree[wi, cand] - disagree_pen * std7[wi, cand]
        elif variant == "hepta_tree_poe":
            sc = 0.40 * poe7[wi, cand] + 0.60 * (mean7_tree[wi, cand] - disagree_pen * std7[wi, cand])
        elif variant == "octa_multiscale":
            sc = mean8[wi, cand] - disagree_pen * std8[wi, cand]
        else:
            sc = mean7_base[wi, cand] - disagree_pen * std7[wi, cand]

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

    # 12 Championship Contenders Ascending `#1641`'s Gradient + 2 TSL-Curve Completion Controls
    rows = [
        # Steepest gradient on `disagree_pen` (`0.22 -> 102.58`, `0.30 -> 114.73`, now `0.35, 0.40, 0.46`!)
        ("PIT12 Championship Hepta [Mean-0.36*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "hepta_base", 0.36, 5, 42, 2.2, 25.0, ""),
        ("PIT12 Championship Hepta [Mean-0.42*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "hepta_base", 0.42, 5, 42, 2.2, 25.0, ""),
        ("PIT12 Championship Hepta [Mean-0.48*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "hepta_base", 0.48, 5, 42, 2.2, 25.0, ""),
        # Tree-Boosted Orthogonal Hepta (`65%` Dual-Ortho GBDT/HistGB + `35%` Neural GRN)
        ("PIT12 Tree-Boosted Ortho-Hepta [Mean-0.34*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "hepta_tree_boost", 0.34, 5, 42, 2.2, 25.0, ""),
        ("PIT12 Tree-Boosted Ortho-Hepta [Mean-0.38*Std, 0-Lag 42d, k=4, Keep2.0x, TSL25%]", "hepta_tree_boost", 0.38, 4, 42, 2.0, 25.0, ""),
        ("PIT12 Tree-Boosted Ortho-Hepta [Mean-0.34*Std, 0-Lag 21d, k=3, Keep1.9x, TSL25%]", "hepta_tree_boost", 0.34, 3, 21, 1.9, 25.0, ""),
        ("PIT12 Tree-Boosted Hybrid PoE+Hepta [0-Lag 42d, k=5, Keep2.2x, TSL25%]", "hepta_tree_poe", 0.34, 5, 42, 2.2, 25.0, ""),
        # Multi-Scale 8-Expert Octa-Consensus (`d=24 + d=32 + d=48` PyTorch GRNs + 4 Orthogonal GBDTs!)
        ("PIT12 Multi-Scale Octa-Consensus [8 WIC Champs, Mean-0.34*Std, 42d, k=5, Keep2.2x, TSL25%]", "octa_multiscale", 0.34, 5, 42, 2.2, 25.0, ""),
        ("PIT12 Multi-Scale Octa-Consensus EX-MEGACAP-9 [No Mag7/AVGO/AMD, 42d, k=5, TSL25%]", "octa_multiscale", 0.34, 5, 42, 2.2, 25.0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
        # Exact TSL Curve Sensitivity on `#1641` (`22%` and `28%` around `25%`, plus `14%` and `0%` controls!)
        ("PIT12 #1641 TSL-22% Sensitivity [Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL22%]", "hepta_base", 0.30, 5, 42, 2.2, 22.0, ""),
        ("PIT12 #1641 TSL-28% Sensitivity [Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL28%]", "hepta_base", 0.30, 5, 42, 2.2, 28.0, ""),
        ("PIT12 Championship Hepta EX-MEGACAP-9 [Mean-0.38*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "hepta_base", 0.38, 5, 42, 2.2, 25.0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, var, dp, k, reb, km, tsl, excl in rows:
        specs.append({
            "name": title,
            "family": "ensemble",
            "callable_factory": _make_finale_picker,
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
                "exclude_tickers": excl,
            },
            "rationale": "Grand Finale championship sweep along `#1641`'s steepest consensus-strictness & multi-scale gradient.",
        })

    # Complete the 6-Point TSL Controlled Curve on `#1641` (`3%, 7%, 14%, 22%, 25%, 28%, NoTSL`)!
    specs.extend([
        {
            "name": "💀 Mid-Tight TSL-14% Whipsaw Probe on #1641 [0-Lag 42d, k=5, TSL14% NoReinvest]",
            "family": "sell_science",
            "callable_factory": _make_finale_picker,
            "params": {"mode": "custom_callable", "variant": "hepta_base", "disagree_pen": 0.30, "top_n": 5, "rebalance_days": 42, "weekday": 4, "keep_mult": 2.2, "tsl_pct": 14.0, "tsl_reinvest": False},
            "rationale": "Measures exact whip-saw cost of a 14% stop-loss on #1641 to complete the controlled 3%->28% TSL curve.",
        },
        {
            "name": "🧪 Unhedged No-TSL Control on #1641 [Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL=0%]",
            "family": "sell_science",
            "callable_factory": _make_finale_picker,
            "params": {"mode": "custom_callable", "variant": "hepta_base", "disagree_pen": 0.30, "top_n": 5, "rebalance_days": 42, "weekday": 4, "keep_mult": 2.2, "tsl_pct": 0.0, "tsl_reinvest": False},
            "rationale": "Controlled `TSL=0%` baseline on `#1641` isolating the exact drawdown protection of `TSL=25%`.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-12 (Grand Finale Championship — 14 Experiments):\n"
        "1. PIT11 swept **Ranks #2 (`#1641` Score 114.73), #3 (`#1653` Ex-MegaCap-9 Score 112.07!), and #4 (`#1649` Score 110.98)** — "
        "all achieving **100.0% 5-Yr Win Rate** and **-21.8% to -22.8% Worst Val/Vault Drawdown**!\n"
        "2. Following the steepest upward gradient (`disagree_pen 0.22 -> 0.30` added +12.15 pts!) into `0.36..0.48`, "
        "adding Multi-Scale `d=48` PyTorch GRN (`#1671`), and completing the 7-point controlled TSL curve (`3%, 7%, 14%, 22%, 25%, 28%, 0%`)!"
    )
    return specs, note
