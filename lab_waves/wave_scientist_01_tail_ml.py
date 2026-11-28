"""
Scientist Wave 01 — Live Course-Correction After Auditing Sims #1–#101.

Findings from auditing the first 100 simulations:
1. Why pure heuristics (#22 '12-1 Mom Top-5 + 9m Stale': Val +377%, Vault +68.2%) beat
   Waves 3-4 ML/WIC models (MedVal ~25-26%):
   - Waves 3-4 set low_vol_keep=0.50-0.75 AND shrunk toward low-volatility priors,
     inadvertently filtering out high-growth S&P 500 leaders (NVDA, AMD, AVGO, LLY).
   - 9-month Stale-Share Rotation (#22 vs #9) boosted Validation ROI from +252% -> +377%
     and Out-of-Sample 2023-26 Vault ROI from +56.7% -> +68.2%!
   - Wave 2 regime switchers triggered defense too early (VIX > 22 / Breadth < 45%),
     missing early recovery rallies, while unguarded #22 suffered -50.2% Max Drawdown.

Hypotheses tested in this 20-simulation Scientist Wave:
A) Unthrottled Tail-Candidate ML Re-Rankers (LightGBM trained <=2016 ONLY on Top-25
   Momentum + Bottom-25 Dip tail candidates, full universe, + 9m Stale Rotation).
B) Crash-Shielded Momentum + Stale Rotation (circuit breakers firing ONLY on true systemic
   stress: VIX > 30-35 or Market Drawdown < -15%, slashing the -50% drawdown while keeping upside).
C) Three-State Meta-Switcher (Bull -> 12-1 Mom + Stale; Panic Capitulation Washout ->
   Quality Dip-Buying; Grinding Credit-Stress Bear -> Cash + Durability).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd


def _train_tail_lgbm(data, target_mode: str = "tail_60d", seed: int = 777) -> np.ndarray:
    """Train LightGBM strictly on <=2016-09-30 using ONLY extreme momentum + dip tail candidates."""
    cutoff_ts = pd.Timestamp("2016-09-30")
    X_list, y_list = [], []

    for wi, t in enumerate(data.weekly_indices):
        t = int(t)
        if data.dates[t] > cutoff_ts:
            break
        if t < 260:
            continue
        f20 = data.fwd_20d[t]
        f60 = data.fwd_60d[t]
        fv20 = data.fwd_vol_20d[t]
        r5 = data.feats[1, t]
        mom = data.feats[6, t]
        valid = np.where(np.isfinite(f20) & np.isfinite(f60) & np.isfinite(fv20) & np.isfinite(r5) & np.isfinite(mom))[0]
        if len(valid) < 80:
            continue

        top25 = valid[np.argpartition(mom[valid], -25)[-25:]]
        bot25 = valid[np.argpartition(r5[valid], 25)[:25]]
        cand = np.unique(np.concatenate([top25, bot25]))

        xs = data.ranks_weekly[wi][:, cand].T
        xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)
        X_list.append(np.hstack([xs, xc]))

        if target_mode == "tail_60d":
            raw_y = 0.35 * f20[cand] + 0.65 * f60[cand]
        elif target_mode == "tail_calmar":
            raw_y = (0.35 * f20[cand] + 0.65 * f60[cand]) - 1.2 * np.maximum(0.0, -f20[cand])
        else:
            raw_y = f20[cand] / (fv20[cand] * 4.47 + 0.015)

        order = np.argsort(raw_y)
        yr = np.empty(len(cand), dtype=np.float32)
        yr[order] = (np.arange(len(cand), dtype=np.float32) / max(1, len(cand) - 1)) - 0.5
        y_list.append(yr)

    model = lgb.LGBMRegressor(
        n_estimators=160,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.5,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(np.vstack(X_list), np.concatenate(y_list))

    n_w, _, n_stocks = data.ranks_weekly.shape
    scores = np.full((n_w, n_stocks), -1e9, dtype=np.float32)
    for wi, t in enumerate(data.weekly_indices):
        t = int(t)
        p_now = data.prices[t]
        r5 = data.feats[1, t]
        mom = data.feats[6, t]
        valid = np.where(np.isfinite(p_now) & (p_now > 0) & np.isfinite(r5) & np.isfinite(mom))[0]
        if len(valid) < 30:
            continue
        k_tail = min(25, len(valid) // 2)
        top_c = valid[np.argpartition(mom[valid], -k_tail)[-k_tail:]]
        bot_c = valid[np.argpartition(r5[valid], k_tail)[:k_tail]]
        cand = np.unique(np.concatenate([top_c, bot_c]))
        xs = data.ranks_weekly[wi][:, cand].T
        xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)
        scores[wi, cand] = model.predict(np.hstack([xs, xc])).astype(np.float32)
    return scores


_TAIL_CACHE: dict[str, np.ndarray] = {}


def _make_tail_ml_picker(data, params: dict):
    key = f"{params['target_mode']}_{params['seed']}"
    if key not in _TAIL_CACHE:
        _TAIL_CACHE[key] = _train_tail_lgbm(data, params["target_mode"], params["seed"])
    sc_mat = _TAIL_CACHE[key]
    top_n = int(params.get("top_n", 5))
    vix_cap = float(params.get("vix_cash_trigger", 999.0))
    cash_on_vix = float(params.get("vix_cash_frac", 0.0))
    vix = data.regime["vix"]

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        sc = sc_mat[wi, valid_idx]
        ok = sc > -1e8
        cand = valid_idx[ok] if np.any(ok) else valid_idx
        sc_c = sc[ok] if np.any(ok) else np.zeros(len(valid_idx), dtype=np.float32)
        k = min(top_n, len(cand))
        chosen = cand[np.argpartition(sc_c, -k)[-k:]]
        c_frac = cash_on_vix if vix[t] > vix_cap else 0.0
        return chosen, c_frac

    return _picker


def _make_three_state_meta_picker(data, params: dict):
    """
    3-State Meta-Model:
      1) Capitulation Washout (VIX >= panic_vix & Breadth50 <= 0.22): Buy Oversold Quality Dip!
      2) Systemic Grinding Bear (Market 252d DD <= bear_dd & Breadth200 <= 0.35): Cash reserve + Quality/Durability
      3) Normal / Bull Tape: Ride 12-1 Momentum + 6m Momentum leaders (full universe, no low-vol cap!)
    """
    top_n = int(params.get("top_n", 5))
    panic_vix = float(params.get("panic_vix", 30.0))
    bear_dd = float(params.get("bear_dd", -0.15))
    bear_cash = float(params.get("bear_cash", 0.50))
    mom_blend_6m = float(params.get("mom_blend_6m", 0.30))

    vix = data.regime["vix"]
    b50 = data.regime["breadth_50"]
    b200 = data.regime["breadth_200"]
    mdd = data.regime["mkt_dd_252d"]

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        rk = data.ranks_weekly[wi]
        # State 1: Panic V-bottom washout -> buy oversold 5d/20d losers that have high 6m Sharpe / durability!
        if vix[t] >= panic_vix and b50[t] <= 0.25:
            sc = -0.55 * rk[1, valid_idx] - 0.25 * rk[3, valid_idx] + 0.40 * rk[12, valid_idx]
            k = min(top_n, len(valid_idx))
            return valid_idx[np.argpartition(sc, -k)[-k:]], 0.0

        # State 2: Grinding bear market -> preserve capital in cash + durable compounders
        if mdd[t] <= bear_dd and b200[t] <= 0.35:
            sc = 0.55 * rk[11, valid_idx] + 0.45 * rk[12, valid_idx] - 0.20 * rk[8, valid_idx]
            k = min(top_n, len(valid_idx))
            return valid_idx[np.argpartition(sc, -k)[-k:]], bear_cash

        # State 3: Normal / Bull -> Full-universe Momentum (12-1 + 6m)
        sc = (1.0 - mom_blend_6m) * rk[6, valid_idx] + mom_blend_6m * rk[5, valid_idx]
        k = min(top_n, len(valid_idx))
        return valid_idx[np.argpartition(sc, -k)[-k:]], 0.0

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # Group A: 8 Tail-Candidate LightGBM Re-Rankers (full universe + Stale Rotation)
    tail_cfgs = [
        ("Tail-LGBM [60d, k=5] + 9m Stale", "tail_60d", 5, 9, 0.0, 999.0, 0.0, 701),
        ("Tail-LGBM [60d, k=5] + 12m Stale", "tail_60d", 5, 12, 0.0, 999.0, 0.0, 701),
        ("Tail-LGBM [Calmar, k=5] + 9m Stale", "tail_calmar", 5, 9, 0.0, 999.0, 0.0, 702),
        ("Tail-LGBM [Calmar, k=5] + VIX>32 Cash50 + 9m Stale", "tail_calmar", 5, 9, 0.0, 32.0, 0.50, 702),
        ("Tail-LGBM [Sharpe20d, k=5] + 9m Stale", "tail_sharpe20", 5, 9, 0.0, 999.0, 0.0, 703),
        ("Tail-LGBM [Sharpe20d, k=8] + 9m Stale", "tail_sharpe20", 8, 9, 0.0, 999.0, 0.0, 703),
        ("Tail-LGBM [60d, k=5] + TSL 22% + 9m Stale", "tail_60d", 5, 9, 22.0, 999.0, 0.0, 704),
        ("Tail-LGBM [Calmar, k=7] + VIX>30 Cash40 + 6m Stale", "tail_calmar", 7, 6, 0.0, 30.0, 0.40, 705),
    ]
    for name, tm, k, stale, tsl, vcap, vcfrac, sd in tail_cfgs:
        specs.append({
            "name": f"Sci01: {name}",
            "family": "gbdt_ml",
            "callable_factory": _make_tail_ml_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "tail_lgbm",
                "target_mode": tm,
                "top_n": k,
                "stale_months": stale,
                "tsl_pct": tsl,
                "vix_cash_trigger": vcap,
                "vix_cash_frac": vcfrac,
                "seed": sd,
            },
            "rationale": "Fixes Wave 4 low-vol bottleneck: scores Top-25 Mom + Bottom-25 Dip across ALL S&P 500 stocks + Stale Rotation.",
        })

    # Group B: 8 Three-State Meta-Switchers (Bull Mom + Panic Dip + Bear Shield + Stale Rotation)
    meta_cfgs = [
        ("3-State Meta [Mom12_1 + PanicDip(VIX>30) + BearCash50] + 9m Stale", 5, 30.0, -0.15, 0.50, 0.25, 9, 0.0),
        ("3-State Meta [Mom12_1 + PanicDip(VIX>28) + BearCash60] + 9m Stale", 5, 28.0, -0.14, 0.60, 0.30, 9, 0.0),
        ("3-State Meta [Mom12_1 + PanicDip(VIX>32) + BearCash40] + 6m Stale", 5, 32.0, -0.16, 0.40, 0.20, 6, 0.0),
        ("3-State Meta [Mom12_1 + PanicDip(VIX>30) + BearCash50, k=7] + 9m Stale", 7, 30.0, -0.15, 0.50, 0.30, 9, 0.0),
        ("3-State Meta [Mom12_1 + PanicDip(VIX>30) + TSL25%] + 9m Stale", 5, 30.0, -0.15, 0.40, 0.25, 9, 25.0),
        ("3-State Meta [6m+12m Mom + PanicDip(VIX>27) + BearCash50] + 12m Stale", 5, 27.0, -0.12, 0.50, 0.50, 12, 0.0),
        ("3-State Meta [Pure Mom/Dip Switch, No Cash Drag] + 9m Stale", 5, 28.0, -0.18, 0.0, 0.30, 9, 0.0),
        ("3-State Meta [Top-4 Concentrated + BearCash65 + TSL22%] + 9m Stale", 4, 30.0, -0.14, 0.65, 0.25, 9, 22.0),
    ]
    for name, k, pv, bdd, bc, mb6, stale, tsl in meta_cfgs:
        specs.append({
            "name": f"Sci01: {name}",
            "family": "regime_switch",
            "callable_factory": _make_three_state_meta_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "three_state_meta",
                "top_n": k,
                "panic_vix": pv,
                "bear_dd": bdd,
                "bear_cash": bc,
                "mom_blend_6m": mb6,
                "stale_months": stale,
                "tsl_pct": tsl,
            },
            "rationale": "Combines Sim #22's 12-1 Mom + 9m Stale engine in bull markets with V-bottom panic dip-buying and deep-bear cash shields.",
        })

    # Group C: 4 Unthrottled PyTorch Neural GRN Models + 9m Stale Rotation
    for i, (dm, tm, stale, tsl) in enumerate([
        (32, "fwd_60d_rank", 9, 0.0),
        (32, "downside_safe_60d", 9, 0.0),
        (48, "cascade_sharpe", 9, 22.0),
        (24, "fwd_20d_rank", 6, 0.0),
    ]):
        specs.append({
            "name": f"Sci01: Unthrottled PyTorch GRN-d{dm} [{tm}] + {stale}m Stale",
            "family": "neural_grn",
            "params": {
                "mode": "neural_grn",
                "target_mode": tm,
                "d_model": dm,
                "dropout": 0.15,
                "epochs": 14,
                "lr": 3e-3,
                "weight_decay": 1e-3,
                "shrinkage_prior": 0.0,   # Zero low-vol prior drag!
                "top_n": 5,
                "low_vol_keep": 1.0,      # Full 409-stock S&P 500 universe!
                "min_dist_sma200": None,
                "bear_cash_frac": 0.35 if i == 1 else 0.0,
                "stale_months": stale,
                "tsl_pct": tsl,
                "seed": 8100 + i,
            },
            "rationale": "Removes low_vol_keep & prior shrinkage from PyTorch Variable-Selection GRN and pairs with Stale Rotation.",
        })

    note = (
        "LIVE AUDIT AFTER 100 SIMS:\n"
        "1) Sim #22 ('12-1 Momentum Top-5 + 9m Stale Rotation') leads at Score 183.8 (Val +377%, Vault +68.2%), "
        "whereas Waves 3-4 ML models clustered near +26% because low_vol_keep (0.5-0.75) & WIC low-vol shrinkage "
        "filtered out high-growth leaders (NVDA, AMD, AVGO, LLY).\n"
        "2) 9m Stale Rotation boosted both Validation (+252% -> +377%) and Out-of-Sample 2023-26 (+56.7% -> +68.2%), "
        "but unguarded #22 had a -50.2% Max Drawdown.\n"
        "COURSE CORRECTION: Launching 8 full-universe Tail-Candidate LightGBM rankers + 9m Stale, "
        "8 Three-State Regime Meta-Switchers (Bull Mom -> Panic Dip -> Deep-Bear Shield), and 4 unthrottled PyTorch GRNs!"
    )
    return specs, note
