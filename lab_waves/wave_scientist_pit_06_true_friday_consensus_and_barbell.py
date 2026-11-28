"""
Scientist Wave PIT-06 — True Day-Of-Trade (Thu/Fri) Live-Feature Penta-Consensus,
Barbell Core-Satellite Portfolios (`Low-DD Calm-50% Core` + `High-Alpha Satellite`),
and Signal-Lag / Correction-Panic Mistakes.

Scientific Synthesis of Clean PIT Sims #1–#1,177:
1. Wave-45 Controlled A/B Proof (#1097 vs #1099):
   - Epistemic Consensus (`Mean_Z - 0.30 * Std_Z`) jumped Discovery Score from 45.57 -> 69.49
     and nearly tripled Validation Ex-Top2 ROI (+27.2% -> +79.1%), while Monthly `k=6` (#1096)
     hit +17,083.9% Full ROI, -36.96% Full MaxDD, +60.24% Unseen Vault Ex-Top2, 95.5% 5yWin,
     and only 15.68% Top-1 share!
2. Wave-46 Friday Breakthrough (#1117 — New #1 Overall, Score 116.71, Unlevered 1.0x!):
   - Executing unlevered Golden-7 LightGBM on Friday (`weekday=4`) hit +82.94% Val Ex-Top2,
     +50.53% Vault Ex-Top2 (+110.4% raw), DotCom +66.0%, GFC +121.6%, 95.5% 5yWin!
   - Here we upgrade Friday/Thursday execution to score **LIVE day-`t` cross-sectional ranks**
     (true Friday Mon-Fri weekly candles, zero Monday-to-Friday feature staleness!) AND run a
     controlled 15-day Signal-Lag Mistake to measure alpha decay!
3. Barbell Core-Satellite Architecture (inspired by #1118's -27.14% MaxDD & 100% 5yWin):
   - Pairs `k_core` Calm-50% Low-DD Fortress picks (#1118 HistGB subspace) with `k_sat`
     Epistemic-Consensus Compounder picks (#1095/#1117) in a single unified portfolio!
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from lab_engine import fit_neural_grn_weekly_scores

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]
FORTRESS_SUB = [0, 4, 5, 8, 9, 11, 12]  # Sim #1118 (-27.14% MaxDD, 100% 5-Yr Win Rate!)
TRAIN_END_DATE = "2016-09-30"

_MODELS_P6: dict[int, dict] = {}


def _rank_slice_1d(arr_2d: np.ndarray) -> np.ndarray:
    """Rank-normalize [F, V] -> [V, F] in [-1, 1] strictly at day t."""
    F, V = arr_2d.shape
    out = np.zeros((V, F), dtype=np.float32)
    if V <= 1:
        return out
    grid = np.linspace(-1.0, 1.0, V, dtype=np.float32)
    for fi in range(F):
        col = np.nan_to_num(arr_2d[fi], nan=0.0)
        order = np.argsort(col)
        out[order, fi] = grid
    return out


def _zscore_1d(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    if sd < 1e-7:
        return np.zeros_like(v, dtype=np.float32)
    return ((v - float(np.mean(v))) / sd).astype(np.float32)


def _get_live_day_models(data, seed: int = 9800) -> dict:
    if seed in _MODELS_P6:
        return _MODELS_P6[seed]

    W, _, N = data.ranks_weekly.shape
    w_idx = data.weekly_indices
    prices = data.prices
    cutoff_t = int(np.searchsorted(data.dates, np.datetime64(TRAIN_END_DATE), side="right")) - 65

    x_g7, x_g8, x_fort, y_safe, y_fwd = [], [], [], [], []
    # Train on Thursday/Friday/Monday historical snapshots <= 2016-09-30 so trees see true intra-week candles too!
    sample_ts = [t for t in range(80, cutoff_t, 7)]
    for t0 in sample_ts:
        t60 = min(prices.shape[0] - 1, t0 + 60)
        p0, p60 = prices[t0], prices[t60]
        valid = np.where(np.isfinite(p0) & (p0 >= 12.0) & np.isfinite(p60) & (p60 > 0))[0]
        if len(valid) < 30:
            continue
        fwd_ret = (p60[valid] / p0[valid]) - 1.0
        seg = prices[t0 : t60 + 1, valid]
        rmax = np.maximum.accumulate(np.where(np.isfinite(seg), seg, p0[valid]), axis=0)
        dd = np.nanmin((seg / np.maximum(rmax, 1e-8)) - 1.0, axis=0)
        safe_raw = fwd_ret - 0.85 * np.abs(dd)

        grid = np.linspace(-1.0, 1.0, len(valid), dtype=np.float32)
        rk_safe = np.empty(len(valid), dtype=np.float32)
        rk_safe[np.argsort(safe_raw)] = grid
        rk_fwd = np.empty(len(valid), dtype=np.float32)
        rk_fwd[np.argsort(fwd_ret)] = grid

        x_g7.append(_rank_slice_1d(data.feats[GOLDEN_7, t0, :][:, valid]))
        x_g8.append(_rank_slice_1d(data.feats[GOLDEN_8, t0, :][:, valid]))
        x_fort.append(_rank_slice_1d(data.feats[FORTRESS_SUB, t0, :][:, valid]))
        y_safe.append(rk_safe)
        y_fwd.append(rk_fwd)

    X7 = np.concatenate(x_g7, axis=0)
    X8 = np.concatenate(x_g8, axis=0)
    XF = np.concatenate(x_fort, axis=0)
    YS = np.concatenate(y_safe, axis=0)
    YF = np.concatenate(y_fwd, axis=0)

    m_lgb_safe = lgb.LGBMRegressor(
        n_estimators=130, max_depth=5, num_leaves=24, learning_rate=0.045,
        subsample=0.8, colsample_bytree=0.85, min_child_samples=45,
        random_state=seed, n_jobs=1, verbose=-1,
    ).fit(X7, YS)

    m_lgb_fwd = lgb.LGBMRegressor(
        n_estimators=190, max_depth=4, num_leaves=15, learning_rate=0.045,
        subsample=0.8, colsample_bytree=0.85, min_child_samples=45,
        random_state=seed + 3, n_jobs=1, verbose=-1,
    ).fit(X8, YF)

    m_hgb_fort = HistGradientBoostingRegressor(
        max_iter=190, max_depth=4, learning_rate=0.045, min_samples_leaf=45, random_state=seed + 7
    ).fit(XF, YS)

    # Full-13 + WIC-Macro PyTorch VSN-GRN weekly scores (#1035 + #416 d=24)
    grn_fwd, _ = fit_neural_grn_weekly_scores(
        data, {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.13, "epochs": 10, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.05, "seed": 21002}
    )
    grn_safe, _ = fit_neural_grn_weekly_scores(
        data, {"target_mode": "downside_safe_60d", "d_model": 24, "dropout": 0.22, "epochs": 14, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.04, "seed": 4600}
    )

    bundle = {
        "lgb_safe": m_lgb_safe,
        "lgb_fwd": m_lgb_fwd,
        "hgb_fort": m_hgb_fort,
        "grn_fwd": grn_fwd,
        "grn_safe": grn_safe,
    }
    _MODELS_P6[seed] = bundle
    return bundle


def _make_live_penta_or_barbell_picker(data, params: dict):
    b = _get_live_day_models(data, int(params.get("seed", 9800)))
    mode_p6 = str(params.get("p6_mode", "live_penta"))
    disagree_pen = float(params.get("disagree_pen", 0.30))
    top_n = int(params.get("top_n", 6))
    k_core = int(params.get("k_core", 3))
    keep_mult = float(params.get("keep_mult", 2.2))
    lag_days = int(params.get("lag_days", 0))

    v252 = data.feats[8]
    held: set[int] = set()
    last_t = -1

    def _score_live_at(wi: int, t_eval: int, cand: np.ndarray):
        x7 = _rank_slice_1d(data.feats[GOLDEN_7, t_eval, :][:, cand])
        x8 = _rank_slice_1d(data.feats[GOLDEN_8, t_eval, :][:, cand])
        xf = _rank_slice_1d(data.feats[FORTRESS_SUB, t_eval, :][:, cand])

        z1 = _zscore_1d(b["lgb_safe"].predict(x7))
        z2 = _zscore_1d(b["lgb_fwd"].predict(x8))
        z3 = _zscore_1d(b["hgb_fort"].predict(xf))
        wi_eval = max(0, wi - (lag_days // 5))
        z4 = _zscore_1d(b["grn_fwd"][wi_eval, cand])
        z5 = _zscore_1d(b["grn_safe"][wi_eval, cand])

        stk = np.stack([z1, z2, z3, z4, z5], axis=0)
        wts = np.array([0.26, 0.20, 0.16, 0.19, 0.19], dtype=np.float32)[:, None]
        mean_z = np.sum(stk * wts, axis=0)
        std_z = np.std(stk, axis=0)
        consensus = mean_z - disagree_pen * std_z
        fortress_sc = 0.65 * z3 + 0.35 * z5 - 0.20 * std_z
        return consensus, fortress_sc, z1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        t_eval = max(20, t - lag_days) if lag_days > 0 else t
        cand = valid_idx
        if len(cand) <= top_n:
            return cand, 0.0

        consensus, fortress_sc, z1_only = _score_live_at(wi, t_eval, cand)

        if mode_p6 == "live_golden7_lgbm":
            sc = z1_only
        elif mode_p6 == "barbell_core_satellite":
            # Core sleeve: Calm-50% Low-Vol Fortress (#1118 style)
            vols = np.nan_to_num(v252[t_eval, cand], nan=np.inf)
            kv = max(k_core * 2, int(len(cand) * 0.50))
            calm_mask = np.zeros(len(cand), dtype=bool)
            calm_local = np.argpartition(vols, min(kv, len(cand) - 1))[:kv]
            calm_mask[calm_local] = True

            core_order = calm_local[np.argsort(fortress_sc[calm_local])[::-1]]
            sat_order = np.argsort(consensus)[::-1]

            chosen_list: list[int] = []
            # Hysteresis buffer on core + satellite
            buf_core = set(int(cand[i]) for i in core_order[: max(k_core, int(round(k_core * keep_mult)))])
            for i in core_order:
                tk = int(cand[i])
                if tk in held and tk in buf_core and len(chosen_list) < k_core:
                    chosen_list.append(tk)
            for i in core_order:
                if len(chosen_list) >= k_core:
                    break
                tk = int(cand[i])
                if tk not in chosen_list:
                    chosen_list.append(tk)

            k_sat = max(1, top_n - len(chosen_list))
            buf_sat = set(int(cand[i]) for i in sat_order[: max(top_n, int(round(top_n * keep_mult)))])
            for i in sat_order:
                if len(chosen_list) >= top_n:
                    break
                tk = int(cand[i])
                if tk not in chosen_list and tk in held and tk in buf_sat:
                    chosen_list.append(tk)
            for i in sat_order:
                if len(chosen_list) >= top_n:
                    break
                tk = int(cand[i])
                if tk not in chosen_list:
                    chosen_list.append(tk)

            chosen = np.array(chosen_list, dtype=np.int64)
            held = set(chosen_list)
            return chosen, 0.0
        else:
            sc = consensus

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


def _make_sell_after_correction_mistake(data, params: dict):
    """
    Behavioral Mistake: Invests normally until the market drops -14% from its 1-year high,
    then panics 100% into cash and waits 126 trading days (6 months) on the sidelines!
    """
    bench_eq = np.nanmean(data.prices, axis=1)
    lockout_until = -1
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal lockout_until, last_t
        if t < last_t:
            lockout_until = -1
        last_t = t

        if t >= 252:
            peak_1y = float(np.nanmax(bench_eq[t - 252 : t + 1]))
            if peak_1y > 0 and (bench_eq[t] / peak_1y - 1.0) <= -0.14 and t > lockout_until:
                lockout_until = t + 126

        sc = data.ranks_weekly[wi, 6, valid_idx]
        k = min(6, len(valid_idx))
        ch = valid_idx[np.argpartition(sc, -k)[-k:]]
        return ch, (1.0 if t <= lockout_until else 0.0)

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # 1) 7 True Day-of-Trade (Friday / Thursday) Live-Feature Penta-Consensus & Golden-7 Models
    live_rows = [
        ("PIT06 True-Friday Live Penta-Consensus [Fri Close, k=4, 21d, Keep2.2x, TSL25%]", "live_penta", 4, 0, 21, 4, 2.2, 25.0, ""),
        ("PIT06 True-Friday Live Penta-Consensus [Fri Close, k=6, 21d, Keep2.3x, TSL25%]", "live_penta", 6, 0, 21, 4, 2.3, 25.0, ""),
        ("PIT06 True-Friday Live Penta-Consensus [Fri Close, k=6, 42d, Keep2.2x, TSL25%]", "live_penta", 6, 0, 42, 4, 2.2, 25.0, ""),
        ("PIT06 True-Thursday Live Penta-Consensus [Thu Close, k=5, 21d, Keep2.2x, TSL25%]", "live_penta", 5, 0, 21, 3, 2.2, 25.0, ""),
        ("PIT06 True-Friday Live Golden-7 LightGBM [Fri Close, k=4, 21d, Keep2.0x, TSL25%]", "live_golden7_lgbm", 4, 0, 21, 4, 2.0, 25.0, ""),
        ("PIT06 True-Friday Live Golden-7 LightGBM [Fri Close, k=6, 21d, Keep2.2x, TSL25%]", "live_golden7_lgbm", 6, 0, 21, 4, 2.2, 25.0, ""),
        ("PIT06 True-Friday Live Penta-Consensus EX-MEGACAP-9 [Fri, k=6, 21d, TSL25%]", "live_penta", 6, 0, 21, 4, 2.3, 25.0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, pmode, k, kc, reb, wk, km, tsl, excl in live_rows:
        specs.append({
            "name": title,
            "family": "ensemble" if "Penta" in title else "gbdt_ml",
            "callable_factory": _make_live_penta_or_barbell_picker,
            "params": {
                "mode": "custom_callable",
                "p6_mode": pmode,
                "disagree_pen": 0.30,
                "top_n": k,
                "k_core": kc,
                "rebalance_days": reb,
                "weekday": wk,
                "keep_mult": km,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "exclude_tickers": excl,
                "seed": 9800,
            },
            "rationale": "Evaluates Golden-7/8 LightGBM + Fortress HistGB on exact day-`t` (Thu/Fri) live feature ranks fused with PyTorch VSN-GRN Epistemic Consensus.",
        })

    # 2) 6 Barbell Core-Satellite Portfolios (50% Ultra-Low-DD Calm-50% Fortress Core + 50% High-Alpha Consensus Satellite!)
    barbell_rows = [
        ("PIT06 Barbell Core-Satellite [3 CalmFortress + 3 PentaSat, Fri 21d, Keep2.3x, TSL25%]", 6, 3, 21, 4, 2.3, 25.0, ""),
        ("PIT06 Barbell Core-Satellite [3 CalmFortress + 3 PentaSat, Fri 42d, Keep2.2x, TSL25%]", 6, 3, 42, 4, 2.2, 25.0, ""),
        ("PIT06 Barbell Core-Satellite [4 CalmFortress + 4 PentaSat, Fri 21d, Keep2.4x, NoTSL]", 8, 4, 21, 4, 2.4, 0.0, ""),
        ("PIT06 Barbell Core-Satellite [4 CalmFortress + 4 PentaSat, Fri 63d Quarterly, LowDD]", 8, 4, 63, 4, 2.4, 0.0, ""),
        ("PIT06 Barbell Core-Satellite [2 CalmFortress + 3 PentaSat, Thu 21d, Keep2.2x, TSL25%]", 5, 2, 21, 3, 2.2, 25.0, ""),
        ("PIT06 Barbell Core-Satellite EX-MEGACAP-9 [3 Core + 3 Sat, Fri 21d, TSL25%]", 6, 3, 21, 4, 2.3, 25.0, "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, AMD"),
    ]
    for title, k, kc, reb, wk, km, tsl, excl in barbell_rows:
        specs.append({
            "name": title,
            "family": "ensemble",
            "callable_factory": _make_live_penta_or_barbell_picker,
            "params": {
                "mode": "custom_callable",
                "p6_mode": "barbell_core_satellite",
                "disagree_pen": 0.30,
                "top_n": k,
                "k_core": kc,
                "rebalance_days": reb,
                "weekday": wk,
                "keep_mult": km,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "exclude_tickers": excl,
                "seed": 9800,
            },
            "rationale": "Combines Sim #1118's -27.1% MaxDD Calm-50% Fortress Core with Sim #1096/#1117's High-Alpha Epistemic-Consensus Satellite.",
        })

    # 3) 3 Real-World Execution & Behavioral Mistakes
    specs.extend([
        {
            "name": "💀Panic-After-Correction Mistake: Dump 100% to Cash After -14% Market Drop & Sit Out 6 Months",
            "family": "sell_science",
            "callable_factory": _make_sell_after_correction_mistake,
            "params": {"mode": "custom_callable", "top_n": 6, "rebalance_days": 21},
            "rationale": "Models investors who capitulate to 100% cash after a -14% correction and wait 6 months on the sidelines, missing V-bottom rebounds.",
        },
        {
            "name": "💀 Procrastination / Stale-Signal Lag Mistake: 3-Week (15d) Execution Delay on Live Penta-Consensus",
            "family": "sell_science",
            "callable_factory": _make_live_penta_or_barbell_picker,
            "params": {"mode": "custom_callable", "p6_mode": "live_penta", "lag_days": 15, "top_n": 6, "rebalance_days": 21, "weekday": 4, "keep_mult": 1.0, "tsl_pct": 25.0, "tsl_reinvest": True, "seed": 9800},
            "rationale": "Controlled A/B vs #1 in this wave: executes the exact same model 15 trading days (3 weeks) late to measure signal-lag decay!",
        },
        {
            "name": "💀 New-Year Performance Chaser: Buy Only Last Year's Top-2 Hottest Stocks Once a Year (252d)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 6, "sign": 1.0, "top_n": 2, "rebalance_days": 252},
            "rationale": "Tests the classic retail habit of piling 100% into last year's 2 biggest winners once a year with no risk controls.",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-06 (16 Experiments — True Friday-Candle Penta-Consensus + Barbell Core-Satellite):\n"
        "1. Wave 45 proved Epistemic Consensus (`Mean - 0.30*Std`) jumped Discovery Score +23.9 pts (#1097 vs #1099) and pushed #1096 to +17,084% Full ROI / -36.96% MaxDD / +60.24% Vault Ex-Top2!\n"
        "2. Wave 46 discovered Friday execution (#1117 Score 116.71, unlevered 1.0x!) and #1118's -27.14% MaxDD / 100% Win-Rate Calm-50% Fortress.\n"
        "3. Now testing LIVE day-of-trade (Thu/Fri) feature ranking, Barbell Core-Satellite (`3 CalmFortress + 3 ConsensusSat`), "
        "plus a 3-Week Procrastination Lag A/B test & a -14% Correction Cash-Out Mistake!"
    )
    return specs, note
