"""
Scientist Wave PIT-08 — True 4/6/8-Week Friday Cadence (`19d / 29d / 39d`) +
Tree-Anchored Septa-Champion Epistemic Consensus (`#1117 + #541 + #1118 + #1257 + #416 + #1035 + #1333`).

Two Major Discoveries from Wave 53 (`PIT07` — 4 New Top-10 Leaders!):
1. WIC-Macro Smoking Gun (#1117 vs #1289):
   - Zeroing out `data.ctx_weekly` collapsed #1117's Score from 116.71 -> 23.03 and flipped
     Unseen Vault Ex-Top2 from +50.53% -> -23.03%!
   - Combining all 6 WIC-Macro Champions in `PIT07` produced #1277 (Score 102.35, **100.0% 5-Yr Win Rate**,
     **+80.29% Vault Ex-Top2**), #1281 (Score 102.05, **-21.3% Val/Vault DD**), and #1287 (Score 99.39,
     **+24,516% Full ROI with -32.55% Full 26-Yr MaxDD**!).
2. Exact Trading-Day Calendar Discovery (`19d / 29d / 39d` vs `21d / 42d`):
   - 4 trading weeks = 20 trading days (19 if a holiday occurs!). Setting `rebalance_days=21` caused
     Friday #4 (`t - last = 20 < 21`) to skip Friday and trigger on the following Monday (`t - last = 21`)!
   - Setting `rebalance_days = 19` (True 4-Week Friday), `29` (True 6-Week Friday), and `39` (True 8-Week Friday)
     locks rebalances onto Friday closes while combining #1287's 65% Tree Anchor (-32.55% MaxDD) with
     35% Quad-Neural Booster (#1257 + #416 + #1035 + #1333 `cascade_sharpe`)!
"""
from __future__ import annotations

import numpy as np

from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]
FORTRESS_SUB = [0, 4, 5, 8, 9, 11, 12]

_SEPTA_CACHE: dict[str, tuple] = {}


def _norm_w(m: np.ndarray) -> np.ndarray:
    valid = np.where(m > -1e8, m, np.nan)
    mu = np.nanmean(valid, axis=1, keepdims=True)
    sd = np.nanstd(valid, axis=1, keepdims=True) + 1e-6
    return np.where(m > -1e8, (m - mu) / sd, -1e9).astype(np.float32)


def _get_septa_tensors(data):
    if "septa" in _SEPTA_CACHE:
        return _SEPTA_CACHE["septa"]

    # Tree Champions (with full WIC Macro Context)
    t1 = _norm_w(fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 110, "max_depth": 5, "learning_rate": 0.045, "shrinkage_prior": 0.03, "seed": 4606}))
    t2 = _norm_w(fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "fwd_60d_rank", "feat_indices": GOLDEN_8, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 6603}))
    t3 = _norm_w(fit_gbdt_weekly_scores(data, {"engine": "histgb", "target_mode": "downside_safe_60d", "feat_indices": FORTRESS_SUB, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 4607}))

    # Neural PyTorch VSN-GRN Champions (Full-13 + WIC Macro Context)
    n1 = _norm_w(fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 24, "dropout": 0.21, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.11, "seed": 5205})[0])
    n2 = _norm_w(fit_neural_grn_weekly_scores(data, {"target_mode": "downside_safe_60d", "d_model": 24, "dropout": 0.25, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.04, "seed": 1706})[0])
    n3 = _norm_w(fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.13, "epochs": 10, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.05, "seed": 21002})[0])
    n4 = _norm_w(fit_neural_grn_weekly_scores(data, {"target_mode": "cascade_sharpe", "d_model": 32, "dropout": 0.18, "epochs": 12, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.08, "seed": 27502})[0])

    stack = np.stack([t1, t2, t3, n1, n2, n3, n4], axis=0)  # [7, W, N]
    std_all = np.std(stack, axis=0).astype(np.float32)

    # Balanced Septa (54% Tree / 46% Neural) vs Tree-Anchored Septa (66% Tree / 34% Neural — #1287 Low-DD Anchor!)
    w_bal = np.array([0.24, 0.16, 0.14, 0.13, 0.13, 0.10, 0.10], dtype=np.float32)[:, None, None]
    w_anc = np.array([0.36, 0.16, 0.14, 0.10, 0.10, 0.07, 0.07], dtype=np.float32)[:, None, None]

    mean_bal = np.sum(stack * w_bal, axis=0).astype(np.float32)
    mean_anc = np.sum(stack * w_anc, axis=0).astype(np.float32)

    _SEPTA_CACHE["septa"] = (mean_bal, mean_anc, std_all, t1)
    return _SEPTA_CACHE["septa"]


def _make_septa_friday_picker(data, params: dict):
    mean_bal, mean_anc, std_all, t1_only = _get_septa_tensors(data)
    variant = str(params.get("variant", "tree_anchored"))
    disagree_pen = float(params.get("disagree_pen", 0.30))
    top_n = int(params.get("top_n", 4))
    keep_mult = float(params.get("keep_mult", 2.0))

    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        if variant == "t1_1117_exact_fri":
            sc = t1_only[wi, cand]
        elif variant == "balanced_septa":
            sc = mean_bal[wi, cand] - disagree_pen * std_all[wi, cand]
        elif variant == "anti_consensus_40d":
            sc = std_all[wi, cand] - 0.30 * np.abs(mean_bal[wi, cand])
        else:
            sc = mean_anc[wi, cand] - disagree_pen * std_all[wi, cand]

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

    # 1) 13 Tree-Anchored & Balanced Septa-Consensus + Exact 4w/6w/8w Friday Cadence (`19d / 29d / 39d`)
    rows = [
        ("PIT08 Tree-Anchored Septa [66%Tree/34%NN, True 4w-Fri 19d, k=3, Keep2.0x, TSL25%]", "tree_anchored", 0.30, 3, 19, 2.0, 25.0, ""),
        ("PIT08 Tree-Anchored Septa [66%Tree/34%NN, True 4w-Fri 19d, k=4, Keep2.0x, TSL25%]", "tree_anchored", 0.30, 4, 19, 2.0, 25.0, ""),
        ("PIT08 Tree-Anchored Septa [66%Tree/34%NN, True 6w-Fri 29d, k=4, Keep2.2x, TSL25%]", "tree_anchored", 0.30, 4, 29, 2.2, 25.0, ""),
        ("PIT08 Tree-Anchored Septa [66%Tree/34%NN, True 6w-Fri 29d, k=6, Keep2.2x, TSL25%]", "tree_anchored", 0.30, 6, 29, 2.2, 25.0, ""),
        ("PIT08 Tree-Anchored Septa [66%Tree/34%NN, True 8w-Fri 39d, k=6, Keep2.2x, TSL25%]", "tree_anchored", 0.30, 6, 39, 2.2, 25.0, ""),
        ("PIT08 Tree-Anchored Septa Diversified [True 6w-Fri 29d, k=8, Keep2.4x, TSL25%]", "tree_anchored", 0.30, 8, 29, 2.4, 25.0, ""),
        ("PIT08 Balanced Septa [54%Tree/46%NN, True 4w-Fri 19d, k=3, Keep2.0x, TSL25%]", "balanced_septa", 0.30, 3, 19, 2.0, 25.0, ""),
        ("PIT08 Balanced Septa [54%Tree/46%NN, True 6w-Fri 29d, k=5, Keep2.2x, TSL25%]", "balanced_septa", 0.30, 5, 29, 2.2, 25.0, ""),
        ("PIT08 Balanced Septa [54%Tree/46%NN, True 8w-Fri 39d, k=6, Keep2.2x, TSL25%]", "balanced_septa", 0.30, 6, 39, 2.2, 25.0, ""),
        ("PIT08 Strict-Agree Septa [Mean-0.45*Std, True 8w-Fri 39d, k=5, Keep2.2x, TSL25%]", "tree_anchored", 0.45, 5, 39, 2.2, 25.0, ""),
        ("PIT08 Exact-4w-Fri #1117 [Golden-7 WIC LGBM, True 4w-Fri 19d, k=3, Keep1.8x, TSL25%]", "t1_1117_exact_fri", 0.0, 3, 19, 1.8, 25.0, ""),
        ("PIT08 Exact-4w-Fri #1117 [Golden-7 WIC LGBM, True 4w-Fri 19d, k=4, Keep2.0x, TSL25%]", "t1_1117_exact_fri", 0.0, 4, 19, 2.0, 25.0, ""),
        ("PIT08 Tree-Anchored Septa EX-MEGACAP-9 [No Mag7/AVGO/AMD, True 8w-Fri 39d, k=6, TSL25%]", "tree_anchored", 0.30, 6, 39, 2.2, 25.0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, var, dp, k, reb, km, tsl, excl in rows:
        specs.append({
            "name": title,
            "family": "gbdt_ml" if "t1_1117" in var else "ensemble",
            "callable_factory": _make_septa_friday_picker,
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
            "rationale": "Locks 4w/6w/8w rebalances strictly onto Fridays (`19d/29d/39d`) while anchoring 7 WIC-Macro Tree & PyTorch GRN champions.",
        })

    # 2) 3 Diagnostic Mistakes
    specs.extend([
        {
            "name": "💀 Leveraged Yield-Trap Dinosaurs: 1.5x Margin on Calm-20% Stocks >12% Below SMA200 (21d)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 5, "sign": -1.0, "top_n": 3, "selection_model": "low_vol_20", "max_dist_sma200": -0.12, "rebalance_days": 21, "leverage": 1.50},
            "rationale": "Pays 5.5% margin interest to lever up structurally declining low-vol S&P 500 laggards.",
        },
        {
            "name": "💀 Stop-Out & Sideline Mistake: Quarterly 63d Rebal + Tight TSL-9% Sitting Dead Until Next Quarter",
            "family": "sell_science",
            "callable_factory": _make_septa_friday_picker,
            "params": {"mode": "custom_callable", "variant": "tree_anchored", "top_n": 5, "rebalance_days": 63, "weekday": 4, "keep_mult": 1.0, "tsl_pct": 9.0, "tsl_reinvest": False},
            "rationale": "Gets stopped out on minor 9% dips and leaves capital uninvested until the next quarterly rebalance.",
        },
        {
            "name": "💀 Bi-Monthly Epistemic-Disagreement Chaser: Buying Max Tree-vs-Neural Disagreement (39d)",
            "family": "anti_pattern",
            "callable_factory": _make_septa_friday_picker,
            "params": {"mode": "custom_callable", "variant": "anti_consensus_40d", "top_n": 5, "rebalance_days": 39, "weekday": 4, "keep_mult": 1.0},
            "rationale": "Confirms that buying high cross-architecture dispersion underperforms on 8-week horizons too.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-08 (16 Experiments — True 4/6/8-Week Friday Cadence `19d/29d/39d` + Tree-Anchored Septa-Consensus):\n"
        "1. PIT07's WIC-Macro Ablation proved `data.ctx_weekly` adds +93.7 Score points (#1117 Score 116.71 vs Macro-Blind #1289 Score 23.03) "
        "and delivered #1277 (**100% 5-Yr Win Rate, +80.29% Vault Ex-Top2**), #1281 (**-21.3% Val/Vault DD**), and #1287 (**+24,516% Full ROI, -32.55% Full MaxDD**).\n"
        "2. Discovered a calendar nuance: `rebalance_days=21` skips every 4th Friday (`20d < 21d`) and spills onto Monday! "
        "Testing `19d / 29d / 39d` (True 4w/6w/8w Fridays) with a 66%-Tree / 34%-Neural Septa-Champion Consensus!"
    )
    return specs, note
