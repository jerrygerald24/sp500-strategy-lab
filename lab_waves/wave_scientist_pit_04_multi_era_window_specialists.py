"""
Scientist Wave PIT-04 — Multi-Era Sliding-Window Specialist Ensembles ('2000-2005',
'2001-2006', '2004-2010', '2007-2013', '2010-2016') + Species-A/B Hybrid Fusion
(Golden-7 GBDT + Full-13 WIC PyTorch VSN-GRN).

Directly tests the user's core 'Gazillion Sliding-Window Models' insight while
preserving strict <=2016-09-30 causal embargo:
1. Trains 6 distinct historical era-window LightGBM specialists inside <=2016-09-30:
   - W1 `2000-2005` (DotCom Bust + Value Recovery)
   - W2 `2001-2006` (Post-Bubble Mid-Cycle Expansion)
   - W3 `2000-2006` (Full Early Cycle)
   - W4 `2004-2010` (GFC Crash + 2009 V-Bottom)
   - W5 `2007-2013` (Systemic Stress + Early Recovery)
   - W6 `2010-2016` (Modern Secular Compounder Bull)
   Compares single narrow-era models (including a `2012-2015` Easy-Money Overfit trap
   that never saw a crash!) against Equal Multi-Era Bagging and WIC Macro-Regime
   Similarity Gating (matching live VIX/Breadth/YieldCurve/CreditSpread to each
   historical window's macro centroid!).
2. Corrects Wave-31's PyTorch discovery: Tree models thrive on pruned `Golden-7`
   `[0,1,4,5,10,11,12]`, whereas PyTorch `fit_neural_grn_weekly_scores` thrives on ALL
   13 stock features + WIC Macro via its learned Variable Selection Softmax! Fuses both
   with `keep_0.80` anti-junk filtering and `KeepTop 2.2x-2.4x` turnover buffering.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
HIST_SUB = [0, 4, 5, 8, 9, 11, 12]  # From #926 (100% 5-Yr Win Rate, -37.2% DD)

ERA_WINDOWS = [
    ("2000_2005", "2000-06-01", "2005-12-31"),
    ("2001_2006", "2001-01-01", "2006-12-31"),
    ("2000_2006", "2000-06-01", "2006-12-31"),
    ("2004_2010", "2004-01-01", "2010-12-31"),
    ("2007_2013", "2007-01-01", "2013-12-31"),
    ("2010_2016", "2010-01-01", "2016-06-30"),
]

_ERA_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_HYBRID_CACHE: dict[tuple, np.ndarray] = {}


def _norm_w(m: np.ndarray) -> np.ndarray:
    valid = np.where(m > -1e8, m, np.nan)
    mu = np.nanmean(valid, axis=1, keepdims=True)
    sd = np.nanstd(valid, axis=1, keepdims=True) + 1e-6
    return np.where(m > -1e8, (m - mu) / sd, -1e9).astype(np.float32)


def _macro_vec_at(data, t_indices: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            (data.regime["vix"][t_indices] - 18.0) / 8.0,
            (data.regime["breadth_200"][t_indices] - 0.55) / 0.20,
            (data.regime["breadth_50"][t_indices] - 0.55) / 0.22,
            data.regime["macro_stress"][t_indices] * 2.0,
        ],
        axis=1,
    ).astype(np.float32)


def _fit_window_lgbm(data, tag: str, start_date: str, end_date: str, feat_idx: list[int], target_mode: str = "downside_safe_60d", max_depth: int = 4, n_est: int = 120) -> tuple[np.ndarray, np.ndarray]:
    ck = f"{tag}_{target_mode}_{max_depth}_{n_est}_{len(feat_idx)}"
    if ck in _ERA_CACHE:
        return _ERA_CACHE[ck]

    W, _, N = data.ranks_weekly.shape
    w_idx = data.weekly_indices
    prices = data.prices

    t_start = int(np.searchsorted(data.dates, np.datetime64(start_date), side="left"))
    # Subtract 63 trading days from end_date so 60d forward labels NEVER cross end_date (strict embargo <= 2016-09-30!)
    t_end_raw = int(np.searchsorted(data.dates, np.datetime64(end_date), side="right")) - 63

    xs, ys, w_ts = [], [], []
    for wi in range(10, W - 13):
        t0 = int(w_idx[wi])
        if t0 < t_start or t0 > t_end_raw:
            continue
        t60 = min(prices.shape[0] - 1, t0 + 60)
        p0, p60 = prices[t0], prices[t60]
        valid = np.where(np.isfinite(p0) & (p0 >= 12.0) & np.isfinite(p60) & (p60 > 0))[0]
        if len(valid) < 25:
            continue
        fwd_ret = (p60[valid] / p0[valid]) - 1.0
        if target_mode == "downside_safe_60d":
            seg = prices[t0 : t60 + 1, valid]
            rmax = np.maximum.accumulate(np.where(np.isfinite(seg), seg, p0[valid]), axis=0)
            dd = np.nanmin((seg / np.maximum(rmax, 1e-8)) - 1.0, axis=0)
            raw_y = fwd_ret - 0.85 * np.abs(dd)
        elif target_mode == "invert_bear":
            raw_y = -fwd_ret
        else:
            raw_y = fwd_ret

        order = np.argsort(raw_y)
        rk = np.empty_like(raw_y, dtype=np.float32)
        rk[order] = np.linspace(-1.0, 1.0, len(valid), dtype=np.float32)

        x_sub = np.transpose(data.ranks_weekly[wi, feat_idx, :][:, valid], (1, 0))  # [V, Fsub]
        xs.append(x_sub)
        ys.append(rk)
        w_ts.append(t0)

    X_tr = np.concatenate(xs, axis=0).astype(np.float32)
    Y_tr = np.concatenate(ys, axis=0).astype(np.float32)
    centroid = np.mean(_macro_vec_at(data, np.array(w_ts, dtype=np.int64)), axis=0)

    model = lgb.LGBMRegressor(
        n_estimators=n_est,
        max_depth=max_depth,
        num_leaves=min(24, (2 ** max_depth) - 1),
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.85,
        min_child_samples=40,
        random_state=9400 + len(ck),
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_tr, Y_tr)

    all_x = np.transpose(data.ranks_weekly[:, feat_idx, :], (0, 2, 1)).reshape(W * N, len(feat_idx)).astype(np.float32)
    preds = model.predict(all_x).reshape(W, N).astype(np.float32)
    normed = _norm_w(preds)
    _ERA_CACHE[ck] = (normed, centroid)
    return normed, centroid


def _make_multi_era_specialist_picker(data, params: dict):
    mode_type = str(params.get("era_mode", "macro_similarity"))
    top_n = int(params.get("top_n", 6))
    keep_mult = float(params.get("keep_mult", 2.2))
    keep_80_vol = bool(params.get("keep_80_vol", True))
    temp_beta = float(params.get("temp_beta", 1.5))

    if mode_type == "single_2000_2005":
        mats = [_fit_window_lgbm(data, "2000_2005", "2000-06-01", "2005-12-31", GOLDEN_7)[0]]
        centroids = None
    elif mode_type == "single_2012_2015_overfit":
        mats = [_fit_window_lgbm(data, "2012_2015_ovf", "2012-01-01", "2015-12-31", [0, 1, 2, 3, 7, 8], target_mode="fwd_60d_rank", max_depth=7, n_est=260)[0]]
        centroids = None
    elif mode_type == "bear_only_2000_2002_invert":
        mats = [_fit_window_lgbm(data, "2000_2002_inv", "2000-03-01", "2002-12-31", GOLDEN_7, target_mode="invert_bear")[0]]
        centroids = None
    else:
        built = [_fit_window_lgbm(data, tag, s_d, e_d, GOLDEN_7) for tag, s_d, e_d in ERA_WINDOWS]
        mats = [b[0] for b in built]
        centroids = np.stack([b[1] for b in built], axis=0)  # [6, 4]

    w_macro = _macro_vec_at(data, data.weekly_indices)  # [W, 4]
    v252 = data.feats[8]
    b200 = data.regime["breadth_200"]
    b50 = data.regime["breadth_50"]
    vix = data.regime["vix"]
    use_shield = bool(params.get("use_shield", False))

    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        if keep_80_vol and t >= 40 and len(cand) > 20:
            vols = np.nan_to_num(v252[t, cand], nan=np.inf)
            kv = max(top_n * 2, int(len(cand) * 0.80))
            if kv < len(cand):
                cand = cand[np.argpartition(vols, kv)[:kv]]

        if len(mats) == 1:
            sc = mats[0][wi, cand]
        elif mode_type == "equal_bagging":
            sc = np.zeros(len(cand), dtype=np.float32)
            for m in mats:
                sc += m[wi, cand]
            sc /= len(mats)
        else:
            # Macro-Regime Similarity Gating: weight each historical window by proximity to current macro state!
            cur_m = w_macro[wi]  # [4]
            dists = np.sum((centroids - cur_m[None, :]) ** 2, axis=1)
            wts = np.exp(-temp_beta * dists)
            wts = wts / np.sum(wts)
            sc = np.zeros(len(cand), dtype=np.float32)
            for idx_m, m in enumerate(mats):
                sc += float(wts[idx_m]) * m[wi, cand]

        c_frac = 0.0
        if use_shield:
            fast_ok = b50[t] >= 0.50 or (vix[t] >= 34.0 and b50[t] <= 0.18)
            if (not fast_ok) and (b200[t] < 0.35 and b50[t] < 0.40):
                c_frac = 0.25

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
        return chosen, c_frac

    return _picker


def _make_species_ab_hybrid_picker(data, params: dict):
    """
    Unites Species A (Golden-7 LightGBM #565 + HistGB #926 Crash/Consistency Fortresses)
    with Species B (Full-13-Feature + WIC-Macro PyTorch VSN-GRN #376/#807 Vault Champions)!
    """
    seed = int(params.get("seed", 9500))
    w_tree = float(params.get("w_tree", 0.55))
    w_neural = float(params.get("w_neural", 0.45))
    regime_tilt = bool(params.get("regime_tilt", True))
    key = (seed, round(w_tree, 2), round(w_neural, 2), regime_tilt)

    if key not in _HYBRID_CACHE:
        # Species A1: Golden-7 LightGBM downside_safe_60d (#565/#632)
        s_lgb = _norm_w(
            fit_gbdt_weekly_scores(
                data,
                {"engine": "lightgbm", "target_mode": "downside_safe_60d", "feat_indices": GOLDEN_7, "n_estimators": 130, "max_depth": 5, "learning_rate": 0.045, "shrinkage_prior": 0.03, "seed": seed},
            )
        )
        # Species A2: Subspace HistGB downside_safe_60d (#926 100% 5-Yr Win Rate)
        s_hgb = _norm_w(
            fit_gbdt_weekly_scores(
                data,
                {"engine": "histgb", "target_mode": "downside_safe_60d", "feat_indices": HIST_SUB, "n_estimators": 190, "max_depth": 4, "learning_rate": 0.045, "shrinkage_prior": 0.08, "seed": seed + 5},
            )
        )
        # Species B1: FULL-13-Feature + WIC-Macro PyTorch VSN-GRN downside_safe_60d (#376)
        s_grn_safe_raw, _ = fit_neural_grn_weekly_scores(
            data,
            {"target_mode": "downside_safe_60d", "d_model": 32, "dropout": 0.16, "epochs": 13, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.10, "seed": seed + 11},
        )
        # Species B2: FULL-13-Feature + WIC-Macro PyTorch VSN-GRN fwd_60d_rank (#807 +71.9% VaultEx2!)
        s_grn_fwd_raw, _ = fit_neural_grn_weekly_scores(
            data,
            {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.17, "epochs": 13, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.10, "seed": seed + 19},
        )
        s_tree = 0.60 * s_lgb + 0.40 * s_hgb
        s_nn = 0.50 * _norm_w(s_grn_safe_raw) + 0.50 * _norm_w(s_grn_fwd_raw)

        if regime_tilt:
            w_idx = data.weekly_indices
            stress_reg = ((data.regime["vix"][w_idx] > 23.0) | (data.regime["breadth_200"][w_idx] < 0.46))[:, None]
            # In choppy/bear stress, lean 75% on Crash-Fortress Trees; in calm bulls, lean 60% on Full-13 PyTorch VSN-GRN!
            mat = np.where(stress_reg, 0.75 * s_tree + 0.25 * s_nn, 0.40 * s_tree + 0.60 * s_nn).astype(np.float32)
        else:
            mat = (w_tree * s_tree + w_neural * s_nn).astype(np.float32)

        _HYBRID_CACHE[key] = mat

    sc_mat = _HYBRID_CACHE[key]
    top_n = int(params.get("top_n", 6))
    keep_mult = float(params.get("keep_mult", 2.2))
    keep_80_vol = bool(params.get("keep_80_vol", True))
    v252 = data.feats[8]
    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        if keep_80_vol and t >= 40 and len(cand) > 20:
            vols = np.nan_to_num(v252[t, cand], nan=np.inf)
            kv = max(top_n * 2, int(len(cand) * 0.80))
            if kv < len(cand):
                cand = cand[np.argpartition(vols, kv)[:kv]]

        sc = sc_mat[wi, cand]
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

    # 1) 8 Multi-Era Sliding-Window Specialist Experiments ('2000-05', '2001-06', '2000-06', '2004-10', '2007-13', '2010-16')
    era_exps = [
        ("PIT04 6-Era Macro-Similarity Specialist Ensemble [2000-05..2010-16, k=5, 21d, TSL25%]", "macro_similarity", 5, 21, 2.2, True, 1.5, False, 25.0, 1.0),
        ("PIT04 6-Era Macro-Similarity Specialist Ensemble [2000-05..2010-16, k=6, 42d, TSL25%]", "macro_similarity", 6, 42, 2.2, True, 1.5, False, 25.0, 1.0),
        ("PIT04 6-Era Macro-Similarity Sharp-Gate [beta=3.0, k=6, 42d + FastShield, TSL25%]", "macro_similarity", 6, 42, 2.3, True, 3.0, True, 25.0, 1.0),
        ("PIT04 6-Era Macro-Similarity Diversified [2000-05..2010-16, k=8, 63d Quarterly]", "macro_similarity", 8, 63, 2.4, True, 1.5, False, 0.0, 1.0),
        ("PIT04 6-Era Equal-Bagging Specialist Ensemble [2000-05..2010-16, k=6, 42d, TSL25%]", "equal_bagging", 6, 42, 2.2, True, 1.0, False, 25.0, 1.0),
        ("PIT04 6-Era Equal-Bagging Monthly [2000-05..2010-16, k=5, 21d, Keep2.4x, TSL25%]", "equal_bagging", 5, 21, 2.4, True, 1.0, False, 25.0, 1.0),
        ("PIT04 6-Era Macro-Similarity 1.2x Conviction [k=5, 42d, Keep80Vol, TSL25%]", "macro_similarity", 5, 42, 2.2, True, 2.0, True, 25.0, 1.20),
        ("PIT04 Single-Window Control: Trained ONLY on 2000-2005 [k=6, 42d, TSL25%]", "single_2000_2005", 6, 42, 2.2, True, 1.0, False, 25.0, 1.0),
    ]
    for title, emode, k, reb, km, k80, beta, sh, tsl, lev in era_exps:
        specs.append({
            "name": title,
            "family": "wic_macro" if "Macro-Similarity" in title else "ensemble",
            "callable_factory": _make_multi_era_specialist_picker,
            "params": {
                "mode": "custom_callable",
                "era_mode": emode,
                "top_n": k,
                "rebalance_days": reb,
                "keep_mult": km,
                "keep_80_vol": k80,
                "temp_beta": beta,
                "use_shield": sh,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "leverage": lev,
            },
            "rationale": "Trains 6 separate sliding-window ML models across 2000-2005, 2001-2006, 2000-2006, 2004-2010, 2007-2013, and 2010-2016 (<=2016-06-30) and weights them by live WIC macro similarity.",
        })

    # 2) 8 Species-A (Golden-7 GBDT + HistGB) + Species-B (Full-13 WIC PyTorch VSN-GRN) Hybrid Champions
    hyb_exps = [
        ("PIT04 Species-AB Regime-Tilted Hybrid [Golden7-GBDT + Full13-GRN, k=4, 21d, TSL25%]", True, 0.55, 0.45, 4, 21, 2.2, True, 25.0, 1.0, 0, ""),
        ("PIT04 Species-AB Regime-Tilted Hybrid [Golden7-GBDT + Full13-GRN, k=6, 21d, TSL25%]", True, 0.55, 0.45, 6, 21, 2.4, True, 25.0, 1.0, 3, ""),
        ("PIT04 Species-AB Regime-Tilted Hybrid [Golden7-GBDT + Full13-GRN, k=6, 42d, TSL25%]", True, 0.55, 0.45, 6, 42, 2.2, True, 25.0, 1.0, 4, ""),
        ("PIT04 Species-AB Regime-Tilted Hybrid [Golden7-GBDT + Full13-GRN, k=8, 42d, Diversified]", True, 0.55, 0.45, 8, 42, 2.4, True, 25.0, 1.0, 0, ""),
        ("PIT04 Species-AB Static 50/50 Hybrid [Golden7-GBDT + Full13-GRN, k=6, 42d, TSL25%]", False, 0.50, 0.50, 6, 42, 2.2, True, 25.0, 1.0, 0, ""),
        ("PIT04 Species-AB Neural-Heavy 35/65 Hybrid [k=6, 63d Quarterly, Keep2.4x]", False, 0.35, 0.65, 6, 63, 2.4, True, 0.0, 1.0, 0, ""),
        ("PIT04 Species-AB 1.2x Conviction [Golden7-GBDT + Full13-GRN, k=4, 21d, TSL25%]", True, 0.55, 0.45, 4, 21, 2.2, True, 25.0, 1.20, 0, ""),
        ("PIT04 Species-AB EX-MEGACAP-9 Hybrid [No Mag7/AVGO/AMD, k=6, 42d, TSL25%]", True, 0.55, 0.45, 6, 42, 2.2, True, 25.0, 1.0, 0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, r_tilt, wt, wn, k, reb, km, k80, tsl, lev, wk, excl in hyb_exps:
        specs.append({
            "name": title,
            "family": "ensemble",
            "callable_factory": _make_species_ab_hybrid_picker,
            "params": {
                "mode": "custom_callable",
                "regime_tilt": r_tilt,
                "w_tree": wt,
                "w_neural": wn,
                "top_n": k,
                "rebalance_days": reb,
                "keep_mult": km,
                "keep_80_vol": k80,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "leverage": lev,
                "weekday": wk,
                "exclude_tickers": excl,
                "seed": 9500,
            },
            "rationale": "Fuses pruned-feature Crash-Fortress GBDT/HistGB (Species A) with Full-13-Feature + WIC-Macro PyTorch VSN-GRN (Species B).",
        })

    # 3) 4 Era-Overfit & Behavioral Mistake Probes
    specs.extend([
        {
            "name": "💀 Era-Overfit Mistake: Unregularized Depth-7 Model Trained ONLY on Calm 2012-2015 QE Bull (1.4x)",
            "family": "anti_pattern",
            "callable_factory": _make_multi_era_specialist_picker,
            "params": {"mode": "custom_callable", "era_mode": "single_2012_2015_overfit", "top_n": 3, "rebalance_days": 21, "keep_mult": 1.0, "keep_80_vol": False, "leverage": 1.40},
            "rationale": "Proves how training an ML model exclusively on calm 2012-2015 bull years without crash history blows up in volatile/bear eras.",
        },
        {
            "name": "💀 Perma-Bear Model Mistake: Trained ONLY to Short/Invert 2000-2002 Crashers Held Forever (21d)",
            "family": "anti_pattern",
            "callable_factory": _make_multi_era_specialist_picker,
            "params": {"mode": "custom_callable", "era_mode": "bear_only_2000_2002_invert", "top_n": 4, "rebalance_days": 21, "keep_mult": 1.0, "keep_80_vol": False},
            "rationale": "Demonstrates how anchoring exclusively to 2000-2002 trauma underperforms across multi-decade recoveries.",
        },
        {
            "name": "💀 Friday Weekend-Gap FOMO Trap: Chasing 1d Friday Spikes in Wild-20% Stocks (Weekly Full Rebal)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 0, "sign": 1.0, "top_n": 2, "selection_model": "high_vol_20", "weekday": 4, "rebalance_days": 5},
            "rationale": "Buys speculative Friday 1-day spikes right into weekend headline risk and dumps the next Friday.",
        },
        {
            "name": "💀 Cut-Winners-Early Mistake: Dump All Moderate Winners (±30% @ 6m) on High-Vol Chasers, Hold -60% Losers",
            "family": "sell_science",
            "params": {"mode": "single_feature", "feat_idx": 1, "sign": 1.0, "top_n": 3, "selection_model": "high_vol_20", "stale_months": 6, "stale_bracket_pct": 30.0, "tsl_pct": 0.0},
            "rationale": "Cuts compounding winners inside ±30% at 6 months while letting deep -50% losers sit untouched.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-04 (20 Experiments — Crossing the 1,000-Sim Milestone with Multi-Era Window Specialists!):\n"
        "1. Directly implements your '2000-2005 + 2001-2006 + 2000-2006...' multi-window idea strictly inside <=2016-06-30: "
        "trains 6 distinct era specialists (`2000-05`, `2001-06`, `2000-06`, `2004-10`, `2007-13`, `2010-16`) and gates them by live WIC Macro Similarity!\n"
        "2. Fuses Species A (`Golden-7` LightGBM + HistGB `keep_0.80` Crash Fortress) with Species B (`Full-13 + WIC Macro` PyTorch VSN-GRN Vault Champion, fixing Wave-31's 7-feature neural bottleneck).\n"
        "3. Tests Era-Overfit Mistakes (`2012-2015` Easy-Money-Only model & `2000-2002` Perma-Bear model)!"
    )
    return specs, note
