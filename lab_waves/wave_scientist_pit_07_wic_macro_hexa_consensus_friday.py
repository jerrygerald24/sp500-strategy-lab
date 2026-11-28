"""
Scientist Wave PIT-07 — WIC-Macro Ablation Proof + Hexa-Champion Epistemic Consensus
(`#1117 + #541 + #1118 + #1257 + #416 + #1035`) with Friday Execution (`weekday=4`).

Breakthrough Diagnosis from Wave 50 (`PIT06` vs `PIT05`):
- Why did `PIT05` (#1096: +17,084% Full ROI, -36.96% MaxDD, +60.2% Vault Ex-Top2; #1097: +79.1% Val Ex-Top2)
  dominate `PIT06` (#1212: +569% Full ROI, -6.2% Val Ex-Top2)?
- Because `lab_engine.fit_gbdt_weekly_scores` concatenates `data.ctx_weekly` (WIC Macro Context:
  VIX, Yield Curve Term Spread, Credit Spread, Breadth50, Breadth200, Macro Stress) directly into
  every tree split (`np.hstack([X_s[:, feat_subset], X_c])`)! When `PIT06` trained custom trees
  without `X_c`, 2017-2022 Validation Ex-Top2 dropped by 100 percentage points (+79.1% -> -21.1%)
  across the 2020 COVID crash and 2022 Fed rate-hike bear!

This 16-experiment wave:
1. Runs a direct side-by-side **WIC-Macro Ablation Control** (`X_c = real WIC macro` vs `X_c = zeros`)
   on Champion #1117's exact architecture!
2. Unites ALL SIX Clean PIT Top Champions WITH full WIC Macro Context (`data.ctx_weekly`) into the
   **Hexa-Champion Epistemic Consensus (`Mean_Z - lambda * Std_Z`)**, executed on **Friday (`weekday=4`)**
   with `KeepTop 2.0x-2.3x` turnover buffering across `k = 3, 4, 5, 6, 8` + Ex-MegaCap-9!
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from lab_engine import (
    MIN_BUY_PRICE,
    build_training_dataset,
    fit_gbdt_weekly_scores,
    fit_neural_grn_weekly_scores,
)

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]
FORTRESS_SUB = [0, 4, 5, 8, 9, 11, 12]

_HEXA_CACHE: dict[str, object] = {}


def _norm_w(m: np.ndarray) -> np.ndarray:
    valid = np.where(m > -1e8, m, np.nan)
    mu = np.nanmean(valid, axis=1, keepdims=True)
    sd = np.nanstd(valid, axis=1, keepdims=True) + 1e-6
    return np.where(m > -1e8, (m - mu) / sd, -1e9).astype(np.float32)


def _fit_macro_blind_1117(data) -> np.ndarray:
    """Ablation control: exact #1117 LightGBM params, but with WIC Macro `X_c` zeroed out!"""
    if "macro_blind_1117" in _HEXA_CACHE:
        return _HEXA_CACHE["macro_blind_1117"]

    X_s, X_c, y = build_training_dataset(data, target_mode="downside_safe_60d", sample_stride=2)
    X_tr = np.hstack([X_s[:, GOLDEN_7], np.zeros_like(X_c)])
    model = lgb.LGBMRegressor(
        n_estimators=110, max_depth=5, num_leaves=15, learning_rate=0.045,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5,
        random_state=4606, n_jobs=1, verbose=-1,
    ).fit(X_tr, y)

    n_w, _, n_stocks = data.ranks_weekly.shape
    scores = np.full((n_w, n_stocks), -1e9, dtype=np.float32)
    z_ctx = np.zeros((1, X_c.shape[1]), dtype=np.float32)
    for wi in range(n_w):
        t = int(data.weekly_indices[wi])
        valid = np.isfinite(data.prices[t]) & (data.prices[t] >= MIN_BUY_PRICE)
        nv = int(np.sum(valid))
        if nv < 10:
            continue
        xs = data.ranks_weekly[wi][:, valid].T
        xc = np.repeat(z_ctx, nv, axis=0)
        pred = model.predict(np.hstack([xs[:, GOLDEN_7], xc])).astype(np.float32)
        prior = 0.40 * data.ranks_weekly[wi, 12, valid] + 0.35 * data.ranks_weekly[wi, 6, valid] + 0.25 * data.ranks_weekly[wi, 11, valid]
        scores[wi, valid] = 0.97 * pred + 0.03 * prior

    _HEXA_CACHE["macro_blind_1117"] = scores
    return scores


def _get_hexa_tensors(data):
    if "hexa" in _HEXA_CACHE:
        return _HEXA_CACHE["hexa"]

    # M1: #1117 (#1 Overall Champion: Golden-7 + WIC Macro LightGBM downside_safe_60d)
    m1 = _norm_w(
        fit_gbdt_weekly_scores(
            data,
            {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 110, "max_depth": 5, "learning_rate": 0.045, "shrinkage_prior": 0.03, "seed": 4606},
        )
    )
    # M2: #541 (Golden-8 + WIC Macro LightGBM fwd_60d_rank)
    m2 = _norm_w(
        fit_gbdt_weekly_scores(
            data,
            {"engine": "lightgbm", "target_mode": "fwd_60d_rank", "feat_indices": GOLDEN_8, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 6603},
        )
    )
    # M3: #1118 (Fortress-Sub + WIC Macro HistGB downside_safe_60d — -27.1% DD, 100% 5yWin!)
    m3 = _norm_w(
        fit_gbdt_weekly_scores(
            data,
            {"engine": "histgb", "target_mode": "downside_safe_60d", "feat_indices": FORTRESS_SUB, "n_estimators": 210, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": 4607},
        )
    )
    # M4: #1257 (Rank #4 Overall: Full-13 + WIC PyTorch VSN-GRN d=24 fwd_60d_rank, ValEx2 +126.5%!)
    m4_raw, _ = fit_neural_grn_weekly_scores(
        data,
        {"target_mode": "fwd_60d_rank", "d_model": 24, "dropout": 0.21, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.11, "seed": 5205},
    )
    m4 = _norm_w(m4_raw)
    # M5: #416 (Rank #3 Overall: Full-13 + WIC PyTorch VSN-GRN d=24 downside_safe_60d, ValEx2 +126.2%!)
    m5_raw, _ = fit_neural_grn_weekly_scores(
        data,
        {"target_mode": "downside_safe_60d", "d_model": 24, "dropout": 0.25, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.04, "seed": 1706},
    )
    m5 = _norm_w(m5_raw)
    # M6: #1035 (100% 5-Yr Win Rate Full-13 + WIC PyTorch VSN-GRN d=32 fwd_60d_rank)
    m6_raw, _ = fit_neural_grn_weekly_scores(
        data,
        {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.13, "epochs": 10, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.05, "seed": 21002},
    )
    m6 = _norm_w(m6_raw)

    stack = np.stack([m1, m2, m3, m4, m5, m6], axis=0)  # [6, W, N]
    wts = np.array([0.24, 0.16, 0.14, 0.16, 0.16, 0.14], dtype=np.float32)[:, None, None]
    mean_z = np.sum(stack * wts, axis=0).astype(np.float32)
    std_z = np.std(stack, axis=0).astype(np.float32)
    tree_z = (0.50 * m1 + 0.25 * m2 + 0.25 * m3).astype(np.float32)
    neural_z = (0.36 * m4 + 0.36 * m5 + 0.28 * m6).astype(np.float32)

    _HEXA_CACHE["hexa"] = (mean_z, std_z, tree_z, neural_z, m1)
    return _HEXA_CACHE["hexa"]


def _make_hexa_picker(data, params: dict):
    variant = str(params.get("variant", "hexa_consensus"))
    top_n = int(params.get("top_n", 5))
    keep_mult = float(params.get("keep_mult", 2.2))
    disagree_pen = float(params.get("disagree_pen", 0.30))

    if variant == "macro_blind_1117":
        mb_mat = _fit_macro_blind_1117(data)
        mean_z = std_z = tree_z = neural_z = m1 = None
    else:
        mean_z, std_z, tree_z, neural_z, m1 = _get_hexa_tensors(data)
        mb_mat = None

    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        if variant == "macro_blind_1117":
            sc = mb_mat[wi, cand]
        elif variant == "buffered_1117":
            sc = m1[wi, cand]
        elif variant == "neural_tri_416_1257_1035":
            sc = neural_z[wi, cand]
        elif variant == "tree_tri_1117_541_1118":
            sc = tree_z[wi, cand]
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

    # 1) 10 WIC-Macro Hexa-Champion Epistemic Consensus & Sub-Family Champions (with Friday Execution!)
    hexa_rows = [
        ("PIT07 Hexa-Consensus [6 WIC Champs, Mean-0.30*Std, Fri, k=3, 21d, Keep2.0x, TSL25%]", "hexa_consensus", 0.30, 3, 21, 4, 2.0, 25.0, ""),
        ("PIT07 Hexa-Consensus [6 WIC Champs, Mean-0.30*Std, Fri, k=4, 21d, Keep2.2x, TSL25%]", "hexa_consensus", 0.30, 4, 21, 4, 2.2, 25.0, ""),
        ("PIT07 Hexa-Consensus [6 WIC Champs, Mean-0.30*Std, Fri, k=5, 21d, Keep2.2x, TSL25%]", "hexa_consensus", 0.30, 5, 21, 4, 2.2, 25.0, ""),
        ("PIT07 Hexa-Consensus [6 WIC Champs, Mean-0.30*Std, Fri, k=6, 21d, Keep2.3x, TSL25%]", "hexa_consensus", 0.30, 6, 21, 4, 2.3, 25.0, ""),
        ("PIT07 Hexa-Consensus [6 WIC Champs, Mean-0.30*Std, Fri, k=6, 42d, Keep2.2x, TSL25%]", "hexa_consensus", 0.30, 6, 42, 4, 2.2, 25.0, ""),
        ("PIT07 Hexa-Consensus Diversified [6 WIC Champs, Fri, k=8, 21d, Keep2.4x, TSL25%]", "hexa_consensus", 0.30, 8, 21, 4, 2.4, 25.0, ""),
        ("PIT07 Hexa-Consensus Unstopped [6 WIC Champs, Fri, k=6, 21d, Keep2.3x, NoTSL]", "hexa_consensus", 0.30, 6, 21, 4, 2.3, 0.0, ""),
        ("PIT07 Hexa-Consensus EX-MEGACAP-9 [No Mag7/AVGO/AMD, Fri, k=6, 21d, TSL25%]", "hexa_consensus", 0.30, 6, 21, 4, 2.3, 25.0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
        ("PIT07 Neural-Trinity [#1257+#416+#1035 Full-13 WIC GRNs, Fri, k=6, 21d, Keep2.2x, TSL25%]", "neural_tri_416_1257_1035", 0.0, 6, 21, 4, 2.2, 25.0, ""),
        ("PIT07 Tree-Trinity [#1117+#541+#1118 WIC GBDTs, Fri, k=5, 21d, Keep2.2x, TSL25%]", "tree_tri_1117_541_1118", 0.0, 5, 21, 4, 2.2, 25.0, ""),
    ]
    for title, var, dp, k, reb, wk, km, tsl, excl in hexa_rows:
        specs.append({
            "name": title,
            "family": "neural_grn" if "Neural-Trinity" in title else ("gbdt_ml" if "Tree-Trinity" in title else "ensemble"),
            "callable_factory": _make_hexa_picker,
            "params": {
                "mode": "custom_callable",
                "variant": var,
                "disagree_pen": dp,
                "top_n": k,
                "rebalance_days": reb,
                "weekday": wk,
                "keep_mult": km,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "exclude_tickers": excl,
            },
            "rationale": "Fuses the top 6 WIC-Macro-conditioned Tree & PyTorch VSN-GRN champions (#1117, #541, #1118, #1257, #416, #1035) with Friday execution & turnover buffering.",
        })

    # 2) 3 Direct Upgrades + WIC-Macro Ablation Control on #1 overall Champion (#1117)
    specs.extend([
        {
            "name": "PIT07 Buffered #1117 Upgrade [Golden-7 WIC LGBM, Fri, k=4, 21d, Keep2.0x, TSL25%]",
            "family": "gbdt_ml",
            "callable_factory": _make_hexa_picker,
            "params": {"mode": "custom_callable", "variant": "buffered_1117", "top_n": 4, "rebalance_days": 21, "weekday": 4, "keep_mult": 2.0, "tsl_pct": 25.0, "tsl_reinvest": True},
            "rationale": "Adds k=4 diversification, Keep2.0x buffer, and TSL=25% tail protection to #1 Champion #1117.",
        },
        {
            "name": "PIT07 Buffered #1117 Diversified [Golden-7 WIC LGBM, Fri, k=6, 21d, Keep2.2x, TSL25%]",
            "family": "gbdt_ml",
            "callable_factory": _make_hexa_picker,
            "params": {"mode": "custom_callable", "variant": "buffered_1117", "top_n": 6, "rebalance_days": 21, "weekday": 4, "keep_mult": 2.2, "tsl_pct": 25.0, "tsl_reinvest": True},
            "rationale": "Tests #1117 expanded to k=6 stocks with Keep2.2x turnover buffering.",
        },
        {
            "name": "🧪 WIC-Macro Ablation Control: Exact #1117 WITH WIC Macro Zeroed Out [Fri, k=3, 21d]",
            "family": "gbdt_ml",
            "callable_factory": _make_hexa_picker,
            "params": {"mode": "custom_callable", "variant": "macro_blind_1117", "top_n": 3, "rebalance_days": 21, "weekday": 4, "keep_mult": 1.0, "stale_months": 6, "stale_bracket_pct": 18.0},
            "rationale": "Controlled ablation vs #1117: zeroes out `data.ctx_weekly` (VIX, TermSpread, CreditSpread, Breadth) to measure WIC Macro's exact contribution!",
        },
    ])

    # 3) 3 High-Contrast Bubble-Chasing & Stop-Out Mistakes
    specs.extend([
        {
            "name": "💀 Parabolic Bubble-Top Chaser: Buy Only Stocks >60% Above 200d SMA (21d Active, k=3)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 10, "sign": 1.0, "top_n": 3, "min_dist_sma200": 0.60, "rebalance_days": 21},
            "rationale": "Buys extreme parabolic blow-offs (>60% stretched above 200d SMA) right before mean-reversion crashes.",
        },
        {
            "name": "💀 Ultra-Tight 5% Stop-Out into Dead Cash (Passive DCA, Never Reinvests)",
            "family": "sell_science",
            "params": {"mode": "single_feature", "feat_idx": 6, "sign": 1.0, "top_n": 5, "tsl_pct": 5.0, "tsl_reinvest": False},
            "rationale": "Gets shaken out on normal 5% pullbacks and leaves capital stranded in cash.",
        },
        {
            "name": "💀 Leveraged 1.6x Worst-Drawdown Distressed Junk (Bottom-3 52w DD, Weekly Rebal)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 11, "sign": -1.0, "top_n": 3, "rebalance_days": 5, "leverage": 1.60},
            "rationale": "Doubles down with 1.6x margin on the 3 S&P stocks in the deepest 52-week collapses.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-07 (16 Experiments — WIC-Macro Ablation Proof + Hexa-Champion Friday Consensus):\n"
        "1. Diagnosed Wave 50's surprise: custom trees without `data.ctx_weekly` (WIC Macro: VIX, Yield Curve, Credit Spread, Breadth) "
        "lost 100 pts of 2017-2022 Val Ex-Top2 ROI (+79.1% -> -21.1%) during COVID & 2022! Running a direct WIC-Macro Zeroed Ablation on #1117 to prove it.\n"
        "2. Built the 6-Model WIC-Conditioned Hexa-Champion Consensus (`#1117 + #541 + #1118 + #1257 + #416 + #1035`) with Friday execution (`weekday=4`) and turnover buffering!"
    )
    return specs, note
