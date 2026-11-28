"""
Scientist Wave PIT-11 — Orthogonal Feature-Subspace Super-Consensus (`#1468 Hexa` +
`#1624 Disjoint-Subspace LightGBM [3,5,7,9,11,12]`) + Horizon-Mismatch & TSL-Curve Proofs.

Key Scientific Findings from Wave 65 (`PIT10`) & Wave 68 (`Sim #1624`):
1. Empirical Law of Letting Winners Run (`#1468` vs `#1550` vs `#1563`):
   - Uncapped `#1468` (`TSL=25%` + `Keep2.2x` rank decay): Score **110.11**, ValEx2 **+51.7%**, VaultEx2 **+59.1%** (+140.6% raw), **100% 5yWin**.
   - Capped at `+44% > SMA200` (`#1550`): cut `top1` to `12.9%` (and pushed Ex-MegaCap-9 `#1562` to Score **83.07**!),
     but trimmed +20 pts of `Ex-Top-2` ROI because #3/#4/#5 winners also compound above +45% SMA200!
   - Capped at `+4% > SMA200` (`#1563`): collapsed Score to **46.50** (ValEx2 **-4.3%**).
   -> Conclusion: NEVER cap upside price stretch; diversify organically via orthogonal models!
2. Discovery of Orthogonal Tree Expert `Sim #1624` (Rank #9 Overall, Score **98.62**, ValEx2 **+103.11%**):
   - Uses `[3: ret_20d, 5: ret_126d, 7: vol_20d, 9: dist_sma50, 11: dd_252d, 12: sharpe_126d]` — disjoint
     from `#1117`'s `[0, 1, 4, 10]` short/long features, with DotCom **+16.35%** and GFC **+58.33%**!
   - Adding `#1624` as Expert #7 to `#1468`'s 6-model WIC stack injects genuine cross-subspace diversity
     without capping upside compounders!
"""
from __future__ import annotations

import numpy as np

from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]
FORTRESS_SUB = [0, 4, 5, 8, 9, 11, 12]
ORTHO_1624_SUB = [3, 5, 7, 9, 11, 12]  # Sim #1624 (+103.11% ValEx2, Score 98.62!)

_P11_CACHE: dict[str, tuple] = {}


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


def _get_p11_tensors(data):
    if "p11" in _P11_CACHE:
        return _P11_CACHE["p11"]

    models = [
        # M1: #1117 (#1 Overall: Golden-7 + WIC LightGBM downside_safe_60d)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 110, "max_depth": 5, "learning_rate": 0.045, "shrinkage_prior": 0.03, "seed": 4606}),
        # M2: #1624 (#9 Overall: Orthogonal [3,5,7,9,11,12] + WIC LightGBM downside_safe_60d, +103.1% ValEx2!)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": ORTHO_1624_SUB, "n_estimators": 110, "max_depth": 4, "learning_rate": 0.03, "shrinkage_prior": 0.03, "seed": 20400}),
        # M3: #541 (Golden-8 + WIC LightGBM fwd_60d_rank)
        fit_gbdt_weekly_scores(data, {"engine": "lightgbm", "target_mode": "fwd_60d_rank", "feat_indices": GOLDEN_8, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 6603}),
        # M4: #1118 (Fortress-Sub + WIC HistGB downside_safe_60d — -27.1% MaxDD, 100% 5yWin)
        fit_gbdt_weekly_scores(data, {"engine": "histgb", "target_mode": "downside_safe_60d", "feat_indices": FORTRESS_SUB, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 4607}),
        # M5: #1257 (Full-13 + WIC PyTorch GRN d=24 fwd_60d_rank, +126.5% ValEx2)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 24, "dropout": 0.21, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.11, "seed": 5205})[0],
        # M6: #416 (Full-13 + WIC PyTorch GRN d=24 downside_safe_60d, +126.2% ValEx2)
        fit_neural_grn_weekly_scores(data, {"target_mode": "downside_safe_60d", "d_model": 24, "dropout": 0.25, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.04, "seed": 1706})[0],
        # M7: #1035 (100%-Win Full-13 + WIC PyTorch GRN d=32 fwd_60d_rank)
        fit_neural_grn_weekly_scores(data, {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.13, "epochs": 10, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.05, "seed": 21002})[0],
    ]

    zs, lps = zip(*[_norm_and_logp(m) for m in models])
    z_stk = np.stack(zs, axis=0)    # [7, W, N]
    lp_stk = np.stack(lps, axis=0)  # [7, W, N]

    w7 = np.array([0.20, 0.16, 0.12, 0.11, 0.14, 0.14, 0.13], dtype=np.float32)[:, None, None]
    mean7 = np.sum(z_stk * w7, axis=0).astype(np.float32)
    std7 = np.std(z_stk, axis=0).astype(np.float32)
    poe7 = np.sum(lp_stk * w7, axis=0).astype(np.float32)

    # Pure Dual-Orthogonal GBDT (#1117 + #1624)
    dual_ortho_tree = (0.55 * zs[0] + 0.45 * zs[1]).astype(np.float32)
    only_1624 = zs[1]

    _P11_CACHE["p11"] = (mean7, std7, poe7, dual_ortho_tree, only_1624)
    return _P11_CACHE["p11"]


def _make_ortho_super_picker(data, params: dict):
    mean7, std7, poe7, dual_ortho_tree, only_1624 = _get_p11_tensors(data)
    variant = str(params.get("variant", "ortho_hepta"))
    disagree_pen = float(params.get("disagree_pen", 0.30))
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
        if variant == "only_1624_buffered":
            sc = only_1624[wi, cand]
        elif variant == "dual_ortho_tree_1117_1624":
            sc = dual_ortho_tree[wi, cand]
        elif variant == "ortho_hybrid_poe":
            sc = 0.45 * poe7[wi, cand] + 0.55 * (mean7[wi, cand] - disagree_pen * std7[wi, cand])
        else:
            sc = mean7[wi, cand] - disagree_pen * std7[wi, cand]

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

    # 1) 13 Orthogonal Super-Consensus (`#1468 Hexa + #1624 Orthogonal Tree`) & `#1117 + #1624` Dual-Subspace Runs
    rows = [
        ("PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.30*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "ortho_hepta", 0.30, 5, 42, 2.2, 25.0, ""),
        ("PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.22*Std, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "ortho_hepta", 0.22, 5, 42, 2.2, 25.0, ""),
        ("PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.30*Std, 0-Lag 42d, k=6, Keep2.2x, TSL25%]", "ortho_hepta", 0.30, 6, 42, 2.2, 25.0, ""),
        ("PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.30*Std, 0-Lag 31d, k=4, Keep2.0x, TSL25%]", "ortho_hepta", 0.30, 4, 31, 2.0, 25.0, ""),
        ("PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.30*Std, 0-Lag 31d, k=5, Keep2.2x, TSL25%]", "ortho_hepta", 0.30, 5, 31, 2.2, 25.0, ""),
        ("PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.30*Std, 0-Lag 21d, k=3, Keep2.0x, TSL25%]", "ortho_hepta", 0.30, 3, 21, 2.0, 25.0, ""),
        ("PIT11 Orthogonal Hepta-Consensus [Hexa+#1624, Mean-0.30*Std, 0-Lag 21d, k=4, Keep2.0x, TSL25%]", "ortho_hepta", 0.30, 4, 21, 2.0, 25.0, ""),
        ("PIT11 Orthogonal Hybrid PoE+Consensus [Hexa+#1624, 0-Lag 31d, k=4, Keep2.0x, TSL25%]", "ortho_hybrid_poe", 0.30, 4, 31, 2.0, 25.0, ""),
        ("PIT11 Orthogonal Hybrid PoE+Consensus [Hexa+#1624, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "ortho_hybrid_poe", 0.30, 5, 42, 2.2, 25.0, ""),
        # Dual-Subspace GBDT (#1117 [0,1,4,5,10,11,12] + #1624 [3,5,7,9,11,12])!
        ("PIT11 Dual-Orthogonal WIC GBDT [#1117 + #1624, 0-Lag 21d, k=3, Keep1.8x, TSL25%]", "dual_ortho_tree_1117_1624", 0.0, 3, 21, 1.8, 25.0, ""),
        ("PIT11 Dual-Orthogonal WIC GBDT [#1117 + #1624, 0-Lag 21d, k=4, Keep2.0x, TSL25%]", "dual_ortho_tree_1117_1624", 0.0, 4, 21, 2.0, 25.0, ""),
        ("PIT11 Buffered #1624 Upgrade [Ortho-6 WIC LGBM, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "only_1624_buffered", 0.0, 5, 42, 2.2, 25.0, ""),
        ("PIT11 Orthogonal Hepta EX-MEGACAP-9 [No Mag7/AVGO/AMD, 0-Lag 42d, k=5, Keep2.2x, TSL25%]", "ortho_hepta", 0.30, 5, 42, 2.2, 25.0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, var, dp, k, reb, km, tsl, excl in rows:
        specs.append({
            "name": title,
            "family": "gbdt_ml" if ("1624" in var and "ortho_hepta" not in var and "poe" not in var) else "ensemble",
            "callable_factory": _make_ortho_super_picker,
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
            "rationale": "Combines disjoint feature subspaces (#1117 `[0,1,4,5,10,11,12]` + #1624 `[3,5,7,9,11,12]`) with WIC PyTorch GRNs and 0-lag Monday rotation.",
        })

    # 2) 3 Diagnostic Selling & Horizon-Mismatch Mistakes
    specs.extend([
        {
            "name": "💀 Micro-Panic TSL-3% Mistake on Elite Orthogonal Hepta (Shaken Out on Normal Daily Noise!)",
            "family": "sell_science",
            "callable_factory": _make_ortho_super_picker,
            "params": {"mode": "custom_callable", "variant": "ortho_hepta", "disagree_pen": 0.30, "top_n": 5, "rebalance_days": 42, "weekday": 4, "keep_mult": 1.0, "tsl_pct": 3.0, "tsl_reinvest": False},
            "rationale": "Completes the TSL curve (3% vs 7% vs 25%): shows how a 3% trailing stop destroys an otherwise #1/#2 ML strategy.",
        },
        {
            "name": "💀 Horizon-Mismatch Mistake: Buying 1-Day News Spikes & Holding Blindly for 1 Quarter (63d, k=3)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 0, "sign": 1.0, "top_n": 3, "selection_model": "high_vol_20", "rebalance_days": 63},
            "rationale": "Mismatches an ultra-fast 1-day spike signal with a slow 3-month holding horizon.",
        },
        {
            "name": "💀 Distressed High-Vol Worst-Sharpe Junk (Bottom-3 6m Sharpe inside Wild-20%, 21d)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 12, "sign": -1.0, "top_n": 3, "selection_model": "high_vol_20", "rebalance_days": 21},
            "rationale": "Buys the lowest-Sharpe deteriorating names inside the wildest-volatility S&P 500 quintile.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-11 (16 Experiments — Orthogonal Feature-Subspace Super-Consensus `#1468 + #1624`):\n"
        "1. Wave 65 proved an important law: capping upside stretch (`+44%` or `+4%` > SMA200) cuts off #3/#4/#5 winners too, "
        "though `#1562` pushed our Ex-MegaCap-9 proof to a new record **Score 83.07 (+40.5% Vault Ex-Top2, 12.6% Top1)**!\n"
        "2. Wave 68 discovered `Sim #1624` (**Score 98.62, +103.11% Val Ex-Top2**) on a disjoint feature subspace `[3,5,7,9,11,12]`!\n"
        "3. Fusing `#1624` into `#1468`'s 0-lag WIC Consensus (with NO artificial upside cap) + Dual-Orthogonal `#1117+#1624` GBDTs!"
    )
    return specs, note
