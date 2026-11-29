"""
Phase 4: 22-Window Rolling Model Evolution & Out-of-Sample "Ride Yesterday's Top-5" Study
(`2000-2005`, `2001-2006`, ..., `2021-2026` across 68 Models & All 9 Strategy Families).

Strict Quantitative Safeguards (per AGENTS.md):
1. Point-in-Time (`Date added`) S&P 500 masking on all 537 constituents (`sp500_pit_500_fresh.pkl`).
2. Scrubs >=8-day frozen post-delisting stretches & excludes pinned cash-buyout merger-arb pegs.
3. 100% Causal Annual Expanding Walk-Forward ML Training (`2000` cold-start structural prior;
   for every year `Y = 2001..2026`, all 8 Tree & PyTorch Neural experts train strictly on
   `t <= (Y-1)-12-31 minus 63 trading days` so ZERO window `2000-2005`..`2021-2026` has hindsight!).
4. Enforces `$12.00` minimum buy price floor and `8 bps` (`0.08%`) turnover/stop-loss/sleeve-rotation friction.
5. Uses the user's `$50 (2000) -> $500 (2027)` career/inflation contribution ramp inside every window
   with identical Monday deposit timing so Pure Raw ROI % and Final Dollar Value rank identically,
   plus tracks Ex-Top-2 ROI %, XIRR %, and Max Drawdown % for every model in every window.
6. Simulates the continuous Out-of-Sample "Ride Yesterday's Top-5" Meta-Portfolios (`2006-01` to `2026-11`):
   - `2000-2005` Top-5 models trade `2006`
   - `2001-2006` Top-5 models trade `2007`
   - ...
   - `2020-2025` Top-5 models trade `2026`
   with multi-sleeve share carryover and `8 bps` transition costs, compared head-to-head against
   S&P 500 Equal-Weight, Original Dip-Buyer, Calm-50% Momentum, and Static Causal `WF Ortho-Hepta`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor

from lab_engine import MIN_BUY_PRICE, WICVariableSelectionRanker
from run_ramp_and_walkforward_study import (
    FORTRESS_SUB,
    GOLDEN_7,
    GOLDEN_8,
    ORTHO_6,
    build_picks_map,
    compute_xirr,
    load_clean_fresh_universe,
    make_hepta_picker,
    simulate_ramp_interval,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
OUT_JSON = RESULTS_DIR / "rolling_5yr_evolution.json"
OUT_MD = BASE_DIR / "ROLLING_5YR_EVOLUTION_REPORT.md"


def _build_causal_xy_up_to(
    u: dict,
    cutoff_date: str,
    target_mode: str,
    embargo_days: int = 63,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds strictly causal training arrays up to `cutoff_date - embargo_days`,
    requiring `t >= 260` so all 252-day momentum/drawdown/volatility features are 100% populated
    (never poisoning ML/Neural training with Year-2000 zero-filled warmup rows!).
    """
    cutoff_t = int(np.searchsorted(u["dates"], pd.Timestamp(cutoff_date), side="right")) - embargo_days
    w_idx = u["weekly_indices"]
    prices = u["prices"]
    f20, f60 = u["fwd_20d"], u["fwd_60d"]
    pinned = u["is_pinned_buyout"]

    # Use stride=1 on early small-sample checkpoints (<=2005) and stride=2 thereafter (matching Phase 3!)
    eff_stride = 1 if cutoff_t < 1500 else stride

    xs_l, xc_l, y_l = [], [], []
    for wi in range(0, len(w_idx), eff_stride):
        t = int(w_idx[wi])
        if t > cutoff_t:
            break
        if t < 260:
            continue
        if target_mode == "fwd_20d_rank":
            valid = np.isfinite(f20[t]) & np.isfinite(prices[t]) & (prices[t] >= MIN_BUY_PRICE) & (~pinned[t])
        else:
            valid = np.isfinite(f20[t]) & np.isfinite(f60[t]) & np.isfinite(prices[t]) & (prices[t] >= MIN_BUY_PRICE) & (~pinned[t])
        nv = int(np.sum(valid))
        if nv < 50:
            continue
        if target_mode == "downside_safe_60d":
            raw_y = f60[t, valid] - 1.5 * np.maximum(0.0, -f20[t, valid])
        elif target_mode == "fwd_20d_rank":
            raw_y = f20[t, valid]
        else:
            raw_y = f60[t, valid]
        order = np.argsort(raw_y)
        yrk = np.empty(nv, dtype=np.float32)
        yrk[order] = (np.arange(nv, dtype=np.float32) / (nv - 1.0)) - 0.5
        xs_l.append(u["ranks_weekly"][wi][:, valid].T)
        xc_l.append(np.repeat(u["ctx_weekly"][wi : wi + 1], nv, axis=0))
        y_l.append(yrk)

    return np.vstack(xs_l), np.vstack(xc_l), np.concatenate(y_l)


def _norm_rows(m: np.ndarray) -> np.ndarray:
    vm = m > -1e8
    val = np.where(vm, m, np.nan)
    mu = np.nanmean(val, axis=1, keepdims=True)
    sd = np.nanstd(val, axis=1, keepdims=True) + 1e-6
    return np.where(vm, (m - mu) / sd, -1e9).astype(np.float32)


def build_annual_causal_ml_tensors(u: dict) -> np.ndarray:
    """
    Trains all 8 orthogonal Tree & PyTorch VSN-GRN experts across strictly causal Expanding
    Walk-Forward checkpoints (`2001 -> 2003 -> 2005 -> 2007 -> 2009 -> 2011 -> 2013 -> 2015 ->
    2016 -> 2018 -> 2020 -> 2022 -> 2024`, strictly `<= cutoff - 63d` with exact Phase-3
    hyperparameters `t >= 260`, `batch_size = 2048`, `epochs = 13/13/10`).
    - Years `2000-2001` (while first 252d features + 60d labels complete): cold-start structural priors.
    - Years `2002-2026`: 100% causal out-of-sample walk-forward ML predictions (matching Phase 3
      checkpoint-for-checkpoint on 2017-2026!).
    """
    print("2. Building 100% Causal Expanding Walk-Forward ML Tensors (13 Checkpoints, 2000 -> 2026)...")
    t0 = time.time()
    n_w, _, n_s = u["ranks_weekly"].shape
    mats = [np.full((n_w, n_s), -1e9, dtype=np.float32) for _ in range(8)]

    prices = u["prices"]
    pinned = u["is_pinned_buyout"]
    w_idx = u["weekly_indices"]
    w_dates = u["dates"][w_idx]

    # Step A: 2000-2001 Cold-Start Structural Priors (until t>=260 + 63d embargo labels exist at 2001-12-31)
    wi_cold = np.where(w_dates.year <= 2001)[0]
    for wi in wi_cold:
        t = int(w_idx[wi])
        valid = np.isfinite(prices[t]) & (prices[t] >= MIN_BUY_PRICE) & (~pinned[t])
        if int(np.sum(valid)) < 10:
            continue
        rk13 = u["ranks_weekly"][wi][:, valid]
        safe_prior = 0.45 * rk13[12] + 0.30 * rk13[11] - 0.25 * rk13[7]
        mom_prior = 0.40 * rk13[12] + 0.35 * rk13[6] + 0.25 * rk13[10]
        fast_prior = -0.45 * rk13[1] + 0.35 * rk13[12] + 0.20 * rk13[3]
        for k in (0, 1, 3, 5):
            mats[k][wi, valid] = safe_prior
        for k in (2, 4, 6):
            mats[k][wi, valid] = mom_prior
        mats[7][wi, valid] = fast_prior

    def _fit_grn(xs: np.ndarray, xc: np.ndarray, y: np.ndarray, dm: int, drop: float, ep: int, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = WICVariableSelectionRanker(xs.shape[1], xc.shape[1], d_model=dm, dropout=drop)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1.5e-3)
        xst, xct, yt = torch.from_numpy(xs), torch.from_numpy(xc), torch.from_numpy(y)
        net.train()
        for _ in range(ep):
            perm = torch.randperm(len(y))
            for i in range(0, len(y), 2048):
                idx = perm[i : i + 2048]
                pred, w = net(xst[idx], xct[idx])
                loss = F.smooth_l1_loss(pred, yt[idx]) + 0.002 * (w * torch.log(w + 1e-6)).sum(dim=-1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        return net

    checkpoints = [
        ("2001-12-31", "2002-01-01", "2003-12-31"),
        ("2003-12-31", "2004-01-01", "2005-12-31"),
        ("2005-12-31", "2006-01-01", "2007-12-31"),
        ("2007-12-31", "2008-01-01", "2009-12-31"),
        ("2009-12-31", "2010-01-01", "2011-12-31"),
        ("2011-12-31", "2012-01-01", "2013-12-31"),
        ("2013-12-31", "2014-01-01", "2015-12-31"),
        ("2015-12-31", "2016-01-01", "2016-12-31"),
        ("2016-12-31", "2017-01-01", "2018-12-31"),
        ("2018-12-31", "2019-01-01", "2020-12-31"),
        ("2020-12-31", "2021-01-01", "2022-12-31"),
        ("2022-12-31", "2023-01-01", "2024-12-31"),
        ("2024-12-31", "2025-01-01", "2027-12-31"),
    ]

    for train_cutoff, apply_start, apply_end in checkpoints:
        wi_target = np.where((w_dates >= pd.Timestamp(apply_start)) & (w_dates <= pd.Timestamp(apply_end)))[0]
        if len(wi_target) == 0:
            continue

        t_yr = time.time()
        xs_safe, xc_safe, y_safe = _build_causal_xy_up_to(u, train_cutoff, "downside_safe_60d", embargo_days=63)
        xs_fwd, xc_fwd, y_fwd = _build_causal_xy_up_to(u, train_cutoff, "fwd_60d_rank", embargo_days=63)
        xs_fast, xc_fast, y_fast = _build_causal_xy_up_to(u, train_cutoff, "fwd_20d_rank", embargo_days=63)

        m0 = lgb.LGBMRegressor(n_estimators=115, max_depth=5, num_leaves=15, learning_rate=0.045, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5, random_state=4606, n_jobs=-1, verbose=-1)
        m0.fit(np.hstack([xs_safe[:, GOLDEN_7], xc_safe]), y_safe)

        m1 = lgb.LGBMRegressor(n_estimators=115, max_depth=4, num_leaves=15, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5, random_state=20400, n_jobs=-1, verbose=-1)
        m1.fit(np.hstack([xs_safe[:, ORTHO_6], xc_safe]), y_safe)

        m2 = lgb.LGBMRegressor(n_estimators=190, max_depth=4, num_leaves=15, learning_rate=0.045, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5, random_state=6603, n_jobs=-1, verbose=-1)
        m2.fit(np.hstack([xs_fwd[:, GOLDEN_8], xc_fwd]), y_fwd)

        m3 = HistGradientBoostingRegressor(max_iter=190, max_depth=4, learning_rate=0.045, l2_regularization=2.5, random_state=4607)
        m3.fit(np.hstack([xs_safe[:, FORTRESS_SUB], xc_safe]), y_safe)

        m4 = _fit_grn(xs_fwd, xc_fwd, y_fwd, 24, 0.21, 13, 5205)
        m5 = _fit_grn(xs_safe, xc_safe, y_safe, 24, 0.25, 13, 1706)
        m6 = _fit_grn(xs_fwd, xc_fwd, y_fwd, 32, 0.13, 10, 21002)

        m7 = lgb.LGBMRegressor(n_estimators=115, max_depth=4, num_leaves=15, learning_rate=0.045, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, random_state=8801, n_jobs=-1, verbose=-1)
        m7.fit(np.hstack([xs_fast, xc_fast]), y_fast)

        with torch.no_grad():
            for wi in wi_target:
                t = int(w_idx[wi])
                valid = np.isfinite(prices[t]) & (prices[t] >= MIN_BUY_PRICE) & (~pinned[t])
                nv = int(np.sum(valid))
                if nv < 10:
                    continue
                xs = u["ranks_weekly"][wi][:, valid].T
                xc = np.repeat(u["ctx_weekly"][wi : wi + 1], nv, axis=0)
                prior = 0.40 * u["ranks_weekly"][wi, 12, valid] + 0.35 * u["ranks_weekly"][wi, 6, valid] + 0.25 * u["ranks_weekly"][wi, 11, valid]

                mats[0][wi, valid] = 0.97 * m0.predict(np.hstack([xs[:, GOLDEN_7], xc])).astype(np.float32) + 0.03 * prior
                mats[1][wi, valid] = 0.97 * m1.predict(np.hstack([xs[:, ORTHO_6], xc])).astype(np.float32) + 0.03 * prior
                mats[2][wi, valid] = 0.92 * m2.predict(np.hstack([xs[:, GOLDEN_8], xc])).astype(np.float32) + 0.08 * prior
                mats[3][wi, valid] = 0.92 * m3.predict(np.hstack([xs[:, FORTRESS_SUB], xc])).astype(np.float32) + 0.08 * prior

                xst, xct = torch.from_numpy(xs), torch.from_numpy(xc)
                mats[4][wi, valid] = 0.89 * m4(xst, xct)[0].numpy() + 0.11 * prior
                mats[5][wi, valid] = 0.96 * m5(xst, xct)[0].numpy() + 0.04 * prior
                mats[6][wi, valid] = 0.95 * m6(xst, xct)[0].numpy() + 0.05 * prior
                mats[7][wi, valid] = 0.95 * m7.predict(np.hstack([xs, xc])).astype(np.float32) + 0.05 * prior

        print(f"   Trained <= {train_cutoff} (n={len(y_safe):,}) -> scored {apply_start}..{apply_end} in {time.time() - t_yr:.1f}s")

    norm_stack = np.stack([_norm_rows(m) for m in mats], axis=0)
    print(f"   Completed all 13 causal Walk-Forward ML checkpoints in {time.time() - t0:.1f}s!")
    return norm_stack


def make_score_picker(score_mat: np.ndarray, top_n: int = 5, keep_mult: float = 1.0, excl_idx: set[int] | None = None):
    """Generic stateful score ranker supporting optional Keep-Cushion turnover buffer."""
    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray) -> np.ndarray:
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t
        cand = np.array([x for x in valid_idx if int(x) not in excl_idx], dtype=np.int64) if excl_idx else valid_idx
        sc = score_mat[wi, cand]
        ranked = cand[np.argsort(sc)[::-1]]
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
        return chosen

    return _picker


def build_68_tournament_models(u: dict, ml8: np.ndarray) -> list[dict]:
    """
    Constructs the 68-model tournament spanning all 9 strategy families and 38 distinct archetypes.
    """
    hepta7 = ml8[:7]  # The 7 core orthogonal Tree + Neural experts
    mag9_set = {i for i, s in enumerate(u["tickers"]) if s in {"AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "AVGO", "AMD"}}

    # Precompute composite weekly score matrices for fast pickers
    rk_w = u["ranks_weekly"]  # [W, 13, N]
    analytic_mat = (0.40 * rk_w[:, 12, :] + 0.35 * rk_w[:, 6, :] + 0.25 * rk_w[:, 11, :]).astype(np.float32)

    tree4_stack = ml8[:4]
    tree4_mat = (np.mean(tree4_stack, axis=0) - 0.25 * np.std(tree4_stack, axis=0)).astype(np.float32)

    nn3_stack = ml8[4:7]
    nn3_mat = (np.mean(nn3_stack, axis=0) - 0.25 * np.std(nn3_stack, axis=0)).astype(np.float32)

    wts7 = np.array([0.20, 0.16, 0.12, 0.11, 0.14, 0.14, 0.13], dtype=np.float32)[:, None, None]
    hepta_score_mat = (np.sum(hepta7 * wts7, axis=0) - 0.30 * np.std(hepta7, axis=0)).astype(np.float32)
    hybrid_mat = (0.55 * hepta_score_mat + 0.45 * _norm_rows(analytic_mat)).astype(np.float32)

    def _calm_mom(k_n: int):
        def _p(wi: int, t: int, v: np.ndarray) -> np.ndarray:
            vols = np.nan_to_num(u["feats"][8, t, v], nan=np.inf)
            calm = v[np.argsort(vols)[: max(k_n * 2, len(v) // 2)]]
            sc = np.nan_to_num(u["feats"][6, t, calm], nan=-999.0)
            return calm[np.argsort(sc)[::-1][:k_n]]
        return _p

    def _ultra_lowvol(k_n: int):
        def _p(wi: int, t: int, v: np.ndarray) -> np.ndarray:
            vols = np.nan_to_num(u["feats"][8, t, v], nan=np.inf)
            calm20 = v[np.argsort(vols)[: max(k_n * 2, len(v) // 5)]]
            sc = np.nan_to_num(u["feats"][12, t, calm20], nan=-999.0)
            return calm20[np.argsort(sc)[::-1][:k_n]]
        return _p

    def _pullback_uptrend(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        d200 = np.nan_to_num(u["feats"][10, t, v], nan=-1.0)
        up = v[d200 > 0.0]
        pool = up if len(up) >= 10 else v
        r20 = np.nan_to_num(u["feats"][3, t, pool], nan=0.0)
        return pool[np.argsort(r20)[:5]]

    # WIC Macro & Regime Switchers
    def _wic_vix_adaptive(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        vx = float(u["vix"][t])
        if vx >= 24.0:
            # High VIX -> Calmest-40% sorted by 6m Sharpe + Near-52w-High
            vols = np.nan_to_num(u["feats"][8, t, v], nan=np.inf)
            calm = v[np.argsort(vols)[: max(12, int(len(v) * 0.4))]]
            sc = 0.6 * rk_w[wi, 12, calm] + 0.4 * rk_w[wi, 11, calm]
            return calm[np.argsort(sc)[::-1][:5]]
        sc = 0.55 * rk_w[wi, 6, v] + 0.45 * rk_w[wi, 12, v]
        return v[np.argsort(sc)[::-1][:5]]

    def _wic_breadth_thrust(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        br = float(u["breadth_200"][t])
        if br < 0.35:
            # Washed-out market breadth -> buy oversold quality blue-chips
            sc = -0.55 * rk_w[wi, 3, v] + 0.45 * rk_w[wi, 12, v]
            return v[np.argsort(sc)[::-1][:5]]
        sc = 0.50 * rk_w[wi, 12, v] + 0.50 * rk_w[wi, 5, v]
        return v[np.argsort(sc)[::-1][:5]]

    def _wic_fortress_shield(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        if float(u["vix"][t]) > 28.0:
            return _ultra_lowvol(5)(wi, t, v)
        return v[np.argsort(analytic_mat[wi, v])[::-1][:5]]

    def _wic_yield_credit_tilt(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        stress = float(u["ctx_cols"][t, 5])  # macro_stress Z
        if stress > 0.5:
            sc = 0.50 * rk_w[wi, 11, v] - 0.30 * rk_w[wi, 8, v] + 0.20 * rk_w[wi, 12, v]
        else:
            sc = 0.45 * rk_w[wi, 6, v] + 0.35 * rk_w[wi, 12, v] + 0.20 * rk_w[wi, 10, v]
        return v[np.argsort(sc)[::-1][:6]]

    def _wic_contrarian_panic(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        if float(u["vix"][t]) > 30.0:
            r20 = np.nan_to_num(u["feats"][3, t, v], nan=0.0)
            return v[np.argsort(r20)[:5]]
        return _calm_mom(5)(wi, t, v)

    def _reg_sma200_bull_bear(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        if float(u["breadth_200"][t]) >= 0.50:
            sc = np.nan_to_num(u["feats"][6, t, v], nan=-999.0)
            return v[np.argsort(sc)[::-1][:5]]
        vols = np.nan_to_num(u["feats"][8, t, v], nan=np.inf)
        calm = v[np.argsort(vols)[: max(15, len(v) // 3)]]
        r5 = np.nan_to_num(u["feats"][1, t, calm], nan=0.0)
        return calm[np.argsort(r5)[:5]]

    def _reg_vix25_defensive(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        if float(u["vix"][t]) >= 25.0:
            return _ultra_lowvol(5)(wi, t, v)
        return v[np.argsort(ml8[0, wi, v])[::-1][:5]]

    def _reg_cash_bunker(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        if float(u["breadth_200"][t]) < 0.25 and float(u["vix"][t]) > 32.0:
            return np.array([], dtype=np.int64)
        return v[np.argsort(analytic_mat[wi, v])[::-1][:5]]

    def _reg_barbell(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        lowv = _ultra_lowvol(3)(wi, t, v)
        rem = np.array([x for x in v if x not in set(lowv)], dtype=np.int64)
        mom = rem[np.argsort(np.nan_to_num(u["feats"][5, t, rem], nan=-999.0))[::-1][:2]]
        return np.concatenate([lowv, mom])

    def _reg_tree_fortress(k_n: int):
        def _p(wi: int, t: int, v: np.ndarray) -> np.ndarray:
            if float(u["breadth_200"][t]) < 0.42 or float(u["vix"][t]) > 26.0:
                vols = np.nan_to_num(u["feats"][8, t, v], nan=np.inf)
                calm = v[np.argsort(vols)[: max(15, len(v) // 2)]]
                return calm[np.argsort(ml8[3, wi, calm])[::-1][:k_n]]
            return v[np.argsort(tree4_mat[wi, v])[::-1][:k_n]]
        return _p

    def _wild20_fomo(wi: int, t: int, v: np.ndarray) -> np.ndarray:
        vols = np.nan_to_num(u["feats"][8, t, v], nan=0.0)
        wild = v[np.argsort(vols)[-max(12, len(v) // 5):]]
        r20 = np.nan_to_num(u["feats"][3, t, wild], nan=-999.0)
        return wild[np.argsort(r20)[::-1][:4]]

    raw_defs = [
        # 1. BASELINES (2)
        ("S&P 500 Equal-Weight Benchmark (Weekly DCA)", "S&P 500 Equal-Wt (DCA)", "baseline", "ew_passive", lambda wi, t, v: v, 0, 0.0, True, 0),
        ("S&P 500 Equal-Weight Benchmark (Quarterly Rebal)", "S&P 500 Equal-Wt (Qtr)", "baseline", "ew_rebal", lambda wi, t, v: v, 63, 0.0, True, 0),

        # 2. HEURISTICS & PURE FACTORS (12)
        ("Original Monday Bottom-5 1d Dip-Buyer (Passive DCA)", "1d Dip-Buyer (DCA)", "heuristic", "dip_1d_passive", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][0, t, v], nan=0.0))[:5]], 0, 0.0, True, 0),
        ("Weekly Bottom-5 5d Losers Dip-Buyer (Passive DCA)", "5d Losers Dip (DCA)", "heuristic", "dip_5d_passive", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][1, t, v], nan=0.0))[:5]], 0, 0.0, True, 0),
        ("Active 5d Oversold Mean-Reversion [k=5, 21d, TSL22%]", "5d Oversold Active [21d]", "heuristic", "dip_5d_active", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][1, t, v], nan=0.0))[:5]], 21, 22.0, True, 0),
        ("Pullback-in-Uptrend (>SMA200 20d Dip) [k=5, 42d, TSL22%]", "Uptrend Pullback [42d]", "heuristic", "pullback_uptrend", _pullback_uptrend, 42, 22.0, True, 0),
        ("Pure 12-1m Momentum Top-5 (Passive DCA)", "12-1m Momentum (DCA)", "heuristic", "mom_12_1_passive", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][6, t, v], nan=-999.0))[::-1][:5]], 0, 0.0, True, 0),
        ("Pure 12-1m Momentum Top-5 [Active 42d, TSL22%]", "12-1m Momentum [42d, TSL22]", "heuristic", "mom_12_1_active", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][6, t, v], nan=-999.0))[::-1][:5]], 42, 22.0, True, 0),
        ("Pure 6m Sharpe Quality-Trend Top-5 [Active 42d, TSL22%]", "6m Sharpe Top-5 [42d]", "heuristic", "sharpe_6m_active", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][12, t, v], nan=-999.0))[::-1][:5]], 42, 22.0, True, 0),
        ("Calm-50% Low-Vol 12-1m Momentum Top-8 (Passive DCA)", "Calm-50% Mom k=8 (DCA)", "heuristic", "calm_mom_passive", _calm_mom(8), 0, 0.0, True, 0),
        ("Calm-50% Low-Vol 12-1m Momentum Top-5 [42d, TSL22%]", "Calm-50% Mom [42d, TSL22]", "heuristic", "calm_mom_active", _calm_mom(5), 42, 22.0, True, 0),
        ("Ultra-Low-Vol Calmest-20% Fortress Top-5 [63d, TSL20%]", "Ultra-LowVol 20% [63d]", "heuristic", "ultra_lowvol", _ultra_lowvol(5), 63, 20.0, True, 0),
        ("Near-52w-High Breakout Top-5 [Active 42d, TSL22%]", "52w-High Breakout [42d]", "heuristic", "high52w_breakout", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][11, t, v], nan=-999.0))[::-1][:5]], 42, 22.0, True, 0),
        ("Analytic 3-Factor Ranker (Sharpe+Mom+52wH) [k=5, 42d, TSL22%]", "Analytic 3-Factor [42d]", "heuristic", "analytic_multifactor", make_score_picker(analytic_mat, 5, 1.0), 42, 22.0, True, 0),

        # 3. SELL SCIENCE & EXIT MECHANICS (6)
        ("Monday 1d Dip-Buyer + 12m Stale-Lot Sweep", "1d Dip + 12m Stale Exit", "sell_science", "dip_stale_exit", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][0, t, v], nan=0.0))[:5]], 0, 0.0, True, 12),
        ("Calm-50% Momentum Top-8 + 12m Stale-Lot Sweep", "Calm Mom + 12m Stale Exit", "sell_science", "calm_mom_stale", _calm_mom(8), 0, 0.0, True, 12),
        ("Analytic 3-Factor + Keep-2.2x Buffer [k=5, 42d, TSL22%]", "3-Factor + Keep2.2x [42d]", "sell_science", "keep_cushion_factor", make_score_picker(analytic_mat, 5, 2.2), 42, 22.0, True, 0),
        ("12-1m Momentum + Wide 30% TSL Compounder [k=5, 63d]", "12-1m Mom + Wide TSL30%", "sell_science", "wide_tsl_compounder", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][6, t, v], nan=-999.0))[::-1][:5]], 63, 30.0, True, 0),
        ("12-1m Momentum + Tight 12% TSL Fast-Rotate [k=5, 21d]", "12-1m Mom + Tight TSL12%", "sell_science", "tight_tsl_reinvest", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][6, t, v], nan=-999.0))[::-1][:5]], 21, 12.0, True, 0),
        ("Analytic 3-Factor Slow Quarterly Rebal [k=5, 63d, TSL25%]", "3-Factor Slow Qtr [63d]", "sell_science", "quarterly_tax_aware", make_score_picker(analytic_mat, 5, 2.2), 63, 25.0, True, 0),

        # 4. WIC MACRO-CONDITIONED FACTORS (5)
        ("WIC VIX-Adaptive Factor Tilt (Mom vs Calm-Sharpe) [42d, TSL22%]", "WIC VIX-Adaptive [42d]", "wic_macro", "wic_vix_adaptive", _wic_vix_adaptive, 42, 22.0, True, 0),
        ("WIC Breadth-Thrust Rotational Ranker [k=5, 21d, TSL22%]", "WIC Breadth-Thrust [21d]", "wic_macro", "wic_breadth_thrust", _wic_breadth_thrust, 21, 22.0, True, 0),
        ("WIC Macro Stress Shield (VIX>28 LowVol20) [42d, TSL20%]", "WIC Stress Shield [42d]", "wic_macro", "wic_fortress_shield", _wic_fortress_shield, 42, 20.0, True, 0),
        ("WIC Yield/Credit Macro Stress Tilt [k=6, 42d, TSL22%]", "WIC Yield/Credit Tilt", "wic_macro", "wic_yield_credit_tilt", _wic_yield_credit_tilt, 42, 22.0, True, 0),
        ("WIC Panic Capitulation Buyer (VIX>30 Deep Dip) [21d, TSL25%]", "WIC Panic Buyer [21d]", "wic_macro", "wic_contrarian_panic", _wic_contrarian_panic, 21, 25.0, True, 0),

        # 5. REGIME SWITCHERS (6)
        ("Regime Switch: S&P Breadth-200 Bull Mom / Bear LowVol Dip [42d]", "Regime: Breadth200 Switch", "regime_switch", "reg_sma200_bull_bear", _reg_sma200_bull_bear, 42, 22.0, True, 0),
        ("Regime Switch: VIX-25 Crisis Defensive + Causal LGBM [42d]", "Regime: VIX25 + LGBM", "regime_switch", "reg_vix25_defensive", _reg_vix25_defensive, 42, 22.0, True, 0),
        ("Regime Switch: Crash Cash-Bunker (VIX>32 & Breadth<25%) [21d]", "Regime: Cash-Bunker", "regime_switch", "reg_cash_bunker", _reg_cash_bunker, 21, 20.0, True, 0),
        ("Regime Barbell: 3 Ultra-LowVol + 2 High-Mom Breakouts [42d]", "Regime: 3-LowVol/2-Mom", "regime_switch", "reg_barbell_core_sat", _reg_barbell, 42, 22.0, True, 0),
        ("Regime Hybrid: Causal 4-Tree Bull / Fortress Bear [k=5, 42d]", "Regime: Tree/Fortress k=5", "regime_switch", "reg_tree_to_fortress", _reg_tree_fortress(5), 42, 22.0, True, 0),
        ("Regime Hybrid: Causal 4-Tree Bull / Fortress Bear [k=4, 42d, TSL25%]", "Regime: Tree/Fortress k=4", "regime_switch", "reg_tree_to_fortress", _reg_tree_fortress(4), 42, 25.0, True, 0),

        # 6. CAUSAL GBDT / TREE ML SPECIALISTS (11 models across 5 distinct tree architectures)
        ("Causal Golden-7 WIC LightGBM [k=5, 42d, Keep2.2x, TSL22%]", "LGBM Golden-7 [k=5, 42d]", "gbdt_ml", "lgbm_golden7", make_score_picker(ml8[0], 5, 2.2), 42, 22.0, True, 0),
        ("Causal Golden-7 WIC LightGBM [k=4, 42d, Keep2.2x, TSL25%]", "LGBM Golden-7 [k=4, TSL25]", "gbdt_ml", "lgbm_golden7", make_score_picker(ml8[0], 4, 2.2), 42, 25.0, True, 0),
        ("Causal Golden-7 WIC LightGBM [k=5, 21d, TSL22%]", "LGBM Golden-7 [k=5, 21d]", "gbdt_ml", "lgbm_golden7", make_score_picker(ml8[0], 5, 1.0), 21, 22.0, True, 0),
        ("Causal Ortho-6 WIC LightGBM [k=5, 42d, Keep2.2x, TSL22%]", "LGBM Ortho-6 [k=5, 42d]", "gbdt_ml", "lgbm_ortho6", make_score_picker(ml8[1], 5, 2.2), 42, 22.0, True, 0),
        ("Causal Ortho-6 WIC LightGBM [k=5, 21d, TSL22%]", "LGBM Ortho-6 [k=5, 21d]", "gbdt_ml", "lgbm_ortho6", make_score_picker(ml8[1], 5, 1.0), 21, 22.0, True, 0),
        ("Causal Golden-8 Raw-60d LightGBM [k=5, 42d, Keep2.2x, TSL22%]", "LGBM Raw60d [k=5, 42d]", "gbdt_ml", "lgbm_golden8_raw60", make_score_picker(ml8[2], 5, 2.2), 42, 22.0, True, 0),
        ("Causal Golden-8 Raw-60d LightGBM [k=4, 42d, Keep2.2x, TSL25%]", "LGBM Raw60d [k=4, TSL25]", "gbdt_ml", "lgbm_golden8_raw60", make_score_picker(ml8[2], 4, 2.2), 42, 25.0, True, 0),
        ("Causal Fortress-7 HistGB [k=5, 42d, Keep2.2x, TSL22%]", "HistGB Fortress [k=5, 42d]", "gbdt_ml", "histgb_fortress", make_score_picker(ml8[3], 5, 2.2), 42, 22.0, True, 0),
        ("Causal Fortress-7 HistGB [k=5, 63d, Keep2.2x, TSL22%]", "HistGB Fortress [k=5, 63d]", "gbdt_ml", "histgb_fortress", make_score_picker(ml8[3], 5, 2.2), 63, 22.0, True, 0),
        ("Causal Fast-20d Horizon LightGBM [k=5, 21d, TSL20%]", "LGBM Fast-20d [21d]", "gbdt_ml", "lgbm_fast20d", make_score_picker(ml8[7], 5, 1.8), 21, 20.0, True, 0),
        ("Causal Fast-20d Horizon LightGBM [k=5, 42d, TSL22%]", "LGBM Fast-20d [42d]", "gbdt_ml", "lgbm_fast20d", make_score_picker(ml8[7], 5, 2.2), 42, 22.0, True, 0),

        # 7. CAUSAL PYTORCH NEURAL VSN-GRN SPECIALISTS (8 models across 4 distinct neural architectures)
        ("Causal PyTorch VSN-GRN d=24 Raw60 [k=5, 42d, Keep2.2x, TSL22%]", "PyTorch GRN-24 Raw [k=5]", "neural_grn", "grn_d24_raw60", make_score_picker(ml8[4], 5, 2.2), 42, 22.0, True, 0),
        ("Causal PyTorch VSN-GRN d=24 Raw60 [k=4, 42d, Keep2.2x, TSL25%]", "PyTorch GRN-24 Raw [k=4]", "neural_grn", "grn_d24_raw60", make_score_picker(ml8[4], 4, 2.2), 42, 25.0, True, 0),
        ("Causal PyTorch VSN-GRN d=24 Safe60 [k=5, 42d, Keep2.2x, TSL22%]", "PyTorch GRN-24 Safe [k=5]", "neural_grn", "grn_d24_safe60", make_score_picker(ml8[5], 5, 2.2), 42, 22.0, True, 0),
        ("Causal PyTorch VSN-GRN d=24 Safe60 [k=5, 21d, TSL22%]", "PyTorch GRN-24 Safe [21d]", "neural_grn", "grn_d24_safe60", make_score_picker(ml8[5], 5, 1.0), 21, 22.0, True, 0),
        ("Causal PyTorch Deep VSN-GRN d=32 [k=5, 42d, Keep2.2x, TSL22%]", "PyTorch Deep GRN-32 [k=5]", "neural_grn", "grn_d32_deep", make_score_picker(ml8[6], 5, 2.2), 42, 22.0, True, 0),
        ("Causal PyTorch Deep VSN-GRN d=32 [k=4, 42d, Keep2.2x, TSL25%]", "PyTorch Deep GRN-32 [k=4]", "neural_grn", "grn_d32_deep", make_score_picker(ml8[6], 4, 2.2), 42, 25.0, True, 0),
        ("Causal PyTorch 3-GRN Neural-Only Ensemble [k=5, 42d, Keep2.2x, TSL22%]", "PyTorch 3-GRN Trio [k=5]", "neural_grn", "neural_trio_ens", make_score_picker(nn3_mat, 5, 2.2), 42, 22.0, True, 0),
        ("Causal PyTorch 3-GRN Neural-Only Ensemble [k=4, 42d, Keep2.2x, TSL25%]", "PyTorch 3-GRN Trio [k=4]", "neural_grn", "neural_trio_ens", make_score_picker(nn3_mat, 4, 2.2), 42, 25.0, True, 0),

        # 8. CAUSAL MULTI-MODEL ENSEMBLES (14 models across 5 distinct ensemble archetypes)
        ("Causal 4-Tree GBDT-Only Ensemble [k=5, 42d, Keep2.2x, TSL22%]", "4-Tree GBDT Ens [k=5]", "ensemble", "tree_quad_ens", make_score_picker(tree4_mat, 5, 2.2), 42, 22.0, True, 0),
        ("Causal 4-Tree GBDT-Only Ensemble [k=4, 42d, Keep2.2x, TSL25%]", "4-Tree GBDT Ens [k=4]", "ensemble", "tree_quad_ens", make_score_picker(tree4_mat, 4, 2.2), 42, 25.0, True, 0),
        ("WF Ortho-Hepta Consensus [k=5, 42d, Keep2.2x, TSL22%] (Prod)", "WF Ortho-Hepta [k=5, Prod]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=5, disagree_pen=0.30, keep_mult=2.2), 42, 22.0, True, 0),
        ("WF Ortho-Hepta Consensus [k=4, 42d, Keep2.2x, TSL25%]", "WF Ortho-Hepta [k=4, TSL25]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=4, disagree_pen=0.30, keep_mult=2.2), 42, 25.0, True, 0),
        ("WF Ortho-Hepta Consensus [k=4, 42d, Keep2.2x, TSL22%]", "WF Ortho-Hepta [k=4, TSL22]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=4, disagree_pen=0.30, keep_mult=2.2), 42, 22.0, True, 0),
        ("WF Ortho-Hepta Consensus [k=5, 42d, Keep2.2x, TSL25%]", "WF Ortho-Hepta [k=5, TSL25]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=5, disagree_pen=0.30, keep_mult=2.2), 42, 25.0, True, 0),
        ("WF Ortho-Hepta Consensus [k=6, 42d, Keep2.2x, TSL22%]", "WF Ortho-Hepta [k=6, 42d]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=6, disagree_pen=0.30, keep_mult=2.2), 42, 22.0, True, 0),
        ("WF Ortho-Hepta Diversified [k=8, 42d, Keep2.2x, TSL22%]", "WF Ortho-Hepta [k=8, 42d]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=8, disagree_pen=0.30, keep_mult=2.2), 42, 22.0, True, 0),
        ("WF Ortho-Hepta Fast-21d [k=5, 21d, Keep2.2x, TSL22%]", "WF Ortho-Hepta [k=5, 21d]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=5, disagree_pen=0.30, keep_mult=2.2), 21, 22.0, True, 0),
        ("WF Ortho-Hepta Quarterly [k=5, 63d, Keep2.2x, TSL22%]", "WF Ortho-Hepta [k=5, 63d]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=5, disagree_pen=0.30, keep_mult=2.2), 63, 22.0, True, 0),
        ("WF Ortho-Hepta Unprotected [k=5, 42d, Keep2.2x, TSL0%]", "WF Ortho-Hepta [No TSL]", "ensemble", "wf_ortho_hepta", make_hepta_picker(hepta7, top_n=5, disagree_pen=0.30, keep_mult=2.2), 42, 0.0, True, 0),
        ("WF Ortho-Hepta EX-MEGACAP-9 (No Mag7/AVGO/AMD) [k=5, 42d, TSL22%]", "WF Hepta EX-MegaCap-9", "ensemble", "wf_hepta_ex_mag9", make_hepta_picker(hepta7, top_n=5, disagree_pen=0.30, keep_mult=2.2, excl_idx=mag9_set), 42, 22.0, True, 0),
        ("WF Hepta No-Disagreement-Penalty [lambda=0, k=5, 42d, TSL22%]", "WF Hepta [No Disagree Pen]", "ensemble", "wf_hepta_no_disagree", make_hepta_picker(hepta7, top_n=5, disagree_pen=0.0, keep_mult=2.2), 42, 22.0, True, 0),
        ("Hybrid 55% Causal Ortho-Hepta + 45% Analytic Factor [k=5, 42d, TSL22%]", "Hybrid ML + Analytic [k=5]", "ensemble", "hybrid_ml_factor", make_score_picker(hybrid_mat, 5, 2.2), 42, 22.0, True, 0),

        # 9. HIGH-BETA CHASERS & ANTI-PATTERNS (4)
        ("Wild-20% High-Vol 1m FOMO Momentum Chaser [k=4, 21d, No TSL]", "Wild-20% FOMO Chaser", "anti_pattern", "wild20_fomo_spike", _wild20_fomo, 21, 0.0, False, 0),
        ("Deep Falling-Knife Buyer (>25% Below SMA200) [k=4, 21d, No TSL]", "Falling-Knife (<SMA200)", "anti_pattern", "falling_knife_sma200", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][10, t, v], nan=0.0))[:4]], 21, 0.0, False, 0),
        ("Tight TSL-5% Cash-Trap on Causal Ortho-Hepta [k=5, 42d]", "Tight TSL-5% Cash Trap", "anti_pattern", "tight_tsl5_cash_trap", make_hepta_picker(hepta7, top_n=5, disagree_pen=0.30, keep_mult=1.0), 42, 5.0, False, 0),
        ("Weekly Hyper-Churn 5d Spike Flipper [k=3, 5d Rebal]", "5d Spike Weekly Flipper", "anti_pattern", "hyper_churn_weekly_flip", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][1, t, v], nan=-999.0))[::-1][:3]], 5, 0.0, False, 0),
    ]

    c_mon = u["cadence_masks"]["weekly_0"]
    c_fri = u["cadence_masks"]["weekly_4"]
    eval_active = c_fri | c_mon

    models = []
    for idx, (name, short_name, family, archetype, picker_fn, reb, tsl, tsl_re, stale_m) in enumerate(raw_defs, 1):
        em = eval_active if reb > 0 else c_mon
        picks_map = build_picks_map(u, picker_fn, em)
        models.append({
            "model_id": idx,
            "name": name,
            "short_name": short_name,
            "family": family,
            "archetype": archetype,
            "rebalance_days": reb,
            "tsl_pct": tsl,
            "tsl_reinvest": tsl_re,
            "stale_months": stale_m,
            "picks_map": picks_map,
        })
    return models


def simulate_continuous_meta_portfolio(
    u: dict,
    models_by_id: dict[int, dict],
    selected_ids_by_year: dict[int, list[int]],
    start_year: int = 2006,
    end_year: int = 2026,
    cost_bps: float = 8.0,
) -> dict:
    """
    Simulates a continuous multi-sleeve out-of-sample portfolio from Jan `start_year` through Nov `end_year`
    under the `$50 -> $500` career contribution ramp (`c_mon` weekly deposits).
    - At the start of each calendar year `Y`, total compounded portfolio equity is divided equally across
      `selected_ids_by_year[Y]` (e.g. `2000-2005`'s Top 5 models trade `2006`, etc.).
    - Sleeves that remain in the selection from year `Y-1` carry their existing stock shares forward
      (re-weighted cleanly to `1/K` of total equity, paying `8 bps` only on the net delta!).
    - Exiting sleeves liquidate paying `8 bps`, and newly entering sleeves deploy their `1/K` share
      into their active picks paying `8 bps`.
    Returns exact daily/monthly equity curves, XIRR %, Raw ROI %, and Max Drawdown %.
    """
    dates = u["dates"]
    prices = u["prices"]
    last_valid_p = u["last_valid_price"]
    c_mon = u["cadence_masks"]["weekly_0"]
    sched = u["schedules"]["ramp_50_500_exp"]
    n_stocks = prices.shape[1]
    cost_rate = cost_bps / 10000.0

    mask_span = (dates.year >= start_year) & (dates.year <= end_year)
    span_indices = np.where(mask_span)[0]
    start_t, end_t = int(span_indices[0]), int(span_indices[-1])

    # Active sleeves state: model_id -> dict(shares, peak_p, entry_t, avg_cost, cash, last_reb_t)
    sleeves: dict[int, dict] = {}
    current_year = -1

    cashflows = np.zeros(len(dates), dtype=np.float64)
    contributed = 0.0
    running_max = 0.0
    max_dd = 0.0
    daily_eq = np.zeros(end_t - start_t + 1, dtype=np.float64)
    daily_contrib = np.zeros(end_t - start_t + 1, dtype=np.float64)
    turnover_events = 0

    for step_i, t in enumerate(range(start_t, end_t + 1)):
        yr = int(dates[t].year)
        p_raw = prices[t]
        p_val = last_valid_p[t]

        # 1. Annual sleeve handover on the first trading day of each year!
        if yr != current_year:
            current_year = yr
            target_ids = list(selected_ids_by_year.get(yr, []))
            k_sleeves = max(1, len(target_ids))

            # Value all existing sleeves prior to handover
            total_eq = 0.0
            old_vals: dict[int, float] = {}
            for mid, st in sleeves.items():
                v = float(np.dot(st["shares"], p_val)) + st["cash"]
                old_vals[mid] = v
                total_eq += v

            new_sleeves: dict[int, dict] = {}
            if total_eq > 0.0:
                target_slot_eq = total_eq / k_sleeves
                # Liquidate dropped sleeves (8 bps on stock liquidation)
                liquidation_fees = 0.0
                for mid, st in sleeves.items():
                    if mid not in target_ids:
                        st_stock_val = float(np.dot(st["shares"], p_val))
                        liquidation_fees += st_stock_val * cost_rate
                        turnover_events += 1

                # Adjust retained sleeves & initialize newly entering sleeves
                net_pool_after_exit = max(0.0, total_eq - liquidation_fees)
                target_slot_eq = net_pool_after_exit / k_sleeves

                for mid in target_ids:
                    m_cfg = models_by_id[mid]
                    if mid in sleeves:
                        st = sleeves[mid]
                        cur_v = float(np.dot(st["shares"], p_val)) + st["cash"]
                        if cur_v > 0 and abs(cur_v - target_slot_eq) / max(cur_v, 1.0) > 0.01:
                            if target_slot_eq < cur_v:
                                # Trim proportionally
                                ratio = target_slot_eq / cur_v
                                trim_stock_val = float(np.dot(st["shares"], p_val)) * (1.0 - ratio)
                                fee = trim_stock_val * cost_rate
                                st["shares"] *= ratio
                                st["cash"] = max(0.0, target_slot_eq - fee - float(np.dot(st["shares"], p_val)))
                            else:
                                # Top up proportionally into currently held live positions (paying 8 bps only on added cash)
                                add_cash = target_slot_eq - cur_v
                                live_held = np.where((st["shares"] > 0) & np.isfinite(p_raw) & (p_raw >= MIN_BUY_PRICE))[0]
                                if len(live_held) > 0:
                                    net_add = add_cash * (1.0 - cost_rate)
                                    cur_held_val = float(np.dot(st["shares"][live_held], p_raw[live_held]))
                                    if cur_held_val > 0:
                                        scale_up = 1.0 + (net_add / cur_held_val)
                                        st["shares"][live_held] *= scale_up
                                    else:
                                        st["cash"] += add_cash
                                else:
                                    st["cash"] += add_cash
                        new_sleeves[mid] = st
                    else:
                        # Brand-new model sleeve entering at start of year Y: deploy immediately into latest causal picks!
                        st = {
                            "shares": np.zeros(n_stocks, dtype=np.float64),
                            "peak_p": np.zeros(n_stocks, dtype=np.float64),
                            "entry_t": np.full(n_stocks, -1, dtype=np.int32),
                            "avg_cost": np.zeros(n_stocks, dtype=np.float64),
                            "cash": target_slot_eq,
                            "last_reb_t": -999999,
                        }
                        cand_ts = [pt for pt in m_cfg["picks_map"].keys() if pt <= t]
                        if cand_ts and target_slot_eq > 0:
                            ch = m_cfg["picks_map"][max(cand_ts)]
                            ch = ch[np.isfinite(p_raw[ch]) & (p_raw[ch] >= MIN_BUY_PRICE)]
                            if len(ch) > 0:
                                invest_net = st["cash"] * (1.0 - cost_rate)
                                alloc = invest_net / len(ch)
                                st["shares"][ch] = alloc / p_raw[ch]
                                st["peak_p"][ch] = p_raw[ch]
                                st["entry_t"][ch] = t
                                st["avg_cost"][ch] = p_raw[ch]
                                st["cash"] = 0.0
                                st["last_reb_t"] = t
                        new_sleeves[mid] = st
            else:
                for mid in target_ids:
                    new_sleeves[mid] = {
                        "shares": np.zeros(n_stocks, dtype=np.float64),
                        "peak_p": np.zeros(n_stocks, dtype=np.float64),
                        "entry_t": np.full(n_stocks, -1, dtype=np.int32),
                        "avg_cost": np.zeros(n_stocks, dtype=np.float64),
                        "cash": 0.0,
                        "last_reb_t": -999999,
                    }
            sleeves = new_sleeves

        # 2. Weekly Monday contribution split equally across active sleeves
        is_deposit_day = bool(c_mon[t])
        if is_deposit_day and len(sleeves) > 0:
            amt = float(sched[t])
            contributed += amt
            cashflows[t] += amt
            per_sleeve = amt / len(sleeves)
            for st in sleeves.values():
                st["cash"] += per_sleeve

        # 3. Step each active model sleeve for trading day `t`
        day_total_eq = 0.0
        for mid, st in sleeves.items():
            m_cfg = models_by_id[mid]
            shares = st["shares"]
            picks_by_t = m_cfg["picks_map"]
            reb = m_cfg["rebalance_days"]
            tsl_pct = m_cfg["tsl_pct"]
            tsl_re = m_cfg["tsl_reinvest"]
            stale_m = m_cfg["stale_months"]

            # Delisting cash settlement
            delisted = np.where((shares > 0) & (~np.isfinite(p_raw)))[0]
            if len(delisted) > 0:
                st["cash"] += float(np.sum(shares[delisted] * p_val[delisted]))
                shares[delisted] = 0.0
                st["peak_p"][delisted] = 0.0

            if reb > 0:
                if tsl_pct > 0.0 and np.any(shares > 0):
                    sl_frac = tsl_pct / 100.0
                    h_idx = np.where(shares > 0)[0]
                    cp = p_val[h_idx]
                    st["peak_p"][h_idx] = np.maximum(st["peak_p"][h_idx], cp)
                    hit = h_idx[(cp > 0) & (cp <= st["peak_p"][h_idx] * (1.0 - sl_frac))]
                    if len(hit) > 0:
                        proc = float(np.sum(shares[hit] * cp[np.isin(h_idx, hit)])) * (1.0 - cost_rate)
                        shares[hit] = 0.0
                        st["peak_p"][hit] = 0.0
                        if tsl_re and t in picks_by_t:
                            ch_re = picks_by_t[t]
                            ch_re = ch_re[np.isfinite(p_raw[ch_re]) & (p_raw[ch_re] >= MIN_BUY_PRICE) & (~np.isin(ch_re, hit))]
                            if len(ch_re) > 0:
                                alloc = proc / len(ch_re)
                                shares[ch_re] += alloc / p_raw[ch_re]
                                st["peak_p"][ch_re] = np.maximum(st["peak_p"][ch_re], p_raw[ch_re])
                            else:
                                st["cash"] += proc
                        else:
                            st["cash"] += proc

                stock_val = float(np.dot(shares, p_val))
                net_eq = stock_val + st["cash"]
                if t in picks_by_t and net_eq > 0.0 and (t - st["last_reb_t"] >= reb or (stock_val == 0.0 and tsl_re)):
                    chosen = picks_by_t[t]
                    chosen = chosen[np.isfinite(p_raw[chosen]) & (p_raw[chosen] >= MIN_BUY_PRICE)]
                    new_shares = np.zeros(n_stocks, dtype=np.float64)
                    if len(chosen) > 0:
                        alloc = net_eq / len(chosen)
                        new_shares[chosen] = alloc / p_raw[chosen]
                    turnover = float(np.sum(np.abs(new_shares - shares) * p_val))
                    fee = turnover * cost_rate
                    scale = max(0.0, (net_eq - fee) / net_eq) if net_eq > 0 else 0.0
                    new_shares *= scale
                    newly = (new_shares > 0) & (shares == 0)
                    st["peak_p"][newly] = p_raw[newly]
                    st["shares"] = new_shares
                    st["cash"] = max(0.0, net_eq - fee - float(np.dot(new_shares, p_val)))
                    st["last_reb_t"] = t
                    net_eq = float(np.dot(st["shares"], p_val)) + st["cash"]
                day_total_eq += net_eq
            else:
                # Passive DCA sleeve (with optional stale exit)
                if stale_m > 0 and t in picks_by_t:
                    stale_days = int(round(stale_m * 21))
                    aged = np.where((shares > 0) & (st["entry_t"] >= 0) & ((t - st["entry_t"]) >= stale_days) & (st["avg_cost"] > 0))[0]
                    if len(aged) > 0:
                        rp = (p_val[aged] - st["avg_cost"][aged]) / st["avg_cost"][aged] * 100.0
                        hit = aged[np.abs(rp) <= 15.0]
                        if len(hit) > 0:
                            proc = float(np.sum(shares[hit] * p_val[hit])) * (1.0 - cost_rate)
                            shares[hit] = 0.0
                            st["cash"] += proc

                if st["cash"] > 0.0 and t in picks_by_t:
                    invest_pool = st["cash"]
                    st["cash"] = 0.0
                    chosen = picks_by_t[t]
                    chosen = chosen[np.isfinite(p_raw[chosen]) & (p_raw[chosen] >= MIN_BUY_PRICE)]
                    if len(chosen) > 0:
                        alloc = invest_pool / len(chosen)
                        add_sh = alloc / p_raw[chosen]
                        for idx_c, sh_c in zip(chosen, add_sh):
                            old_sh = shares[idx_c]
                            if old_sh <= 0:
                                st["entry_t"][idx_c] = t
                                st["avg_cost"][idx_c] = p_raw[idx_c]
                            else:
                                st["avg_cost"][idx_c] = (old_sh * st["avg_cost"][idx_c] + alloc) / (old_sh + sh_c)
                            shares[idx_c] = old_sh + sh_c
                    else:
                        st["cash"] = invest_pool
                day_total_eq += float(np.dot(shares, p_val)) + st["cash"]

        daily_eq[step_i] = day_total_eq
        daily_contrib[step_i] = contributed
        if day_total_eq > running_max:
            running_max = day_total_eq
        elif running_max > 0:
            dd = (day_total_eq - running_max) / running_max * 100.0
            if dd < max_dd:
                max_dd = dd

    final_val = float(daily_eq[-1])
    roi_pct = ((final_val - contributed) / contributed * 100.0) if contributed > 0 else 0.0
    xirr = compute_xirr(cashflows, dates, final_val, end_t)

    # Sample end-of-month series for crisp interactive Chart.js plotting
    span_dates = dates[start_t : end_t + 1]
    ym = span_dates.year * 100 + span_dates.month
    month_ends = np.where(np.r_[ym[:-1] != ym[1:], True])[0]
    monthly_dates = [span_dates[i].strftime("%Y-%m") for i in month_ends]
    monthly_values = [round(float(daily_eq[i]), 2) for i in month_ends]
    monthly_contrib = [round(float(daily_contrib[i]), 2) for i in month_ends]

    # Also compute year-by-year standalone annual return of the portfolio!
    annual_returns = {}
    for yr in range(start_year, end_year + 1):
        idx_y = np.where(span_dates.year == yr)[0]
        if len(idx_y) < 5:
            continue
        v_start = float(daily_eq[idx_y[0] - 1]) if idx_y[0] > 0 else 0.0
        v_end = float(daily_eq[idx_y[-1]])
        c_added = float(daily_contrib[idx_y[-1]] - (daily_contrib[idx_y[0] - 1] if idx_y[0] > 0 else 0.0))
        denom = v_start + 0.5 * c_added
        ann_ret = ((v_end - v_start - c_added) / denom * 100.0) if denom > 0 else 0.0
        annual_returns[str(yr)] = round(ann_ret, 2)

    return {
        "contributed": round(contributed, 2),
        "final_value": round(final_val, 2),
        "multiple": round(final_val / max(contributed, 1.0), 2),
        "roi_pct": round(roi_pct, 2),
        "xirr_pct": xirr,
        "max_dd_pct": round(max_dd, 2),
        "sleeve_turnovers": turnover_events,
        "monthly_dates": monthly_dates,
        "monthly_values": monthly_values,
        "monthly_contrib": monthly_contrib,
        "annual_returns_pct": annual_returns,
    }


def select_top_k(rows: list[dict], k: int = 5, distinct_archetypes: bool = True, metric: str = "roi_pct") -> list[dict]:
    sorted_rows = sorted(rows, key=lambda r: (r[metric], r["ex_top2_roi_pct"]), reverse=True)
    if not distinct_archetypes:
        return sorted_rows[:k]
    chosen = []
    seen_arch = set()
    for r in sorted_rows:
        if r["archetype"] in seen_arch:
            continue
        seen_arch.add(r["archetype"])
        chosen.append(r)
        if len(chosen) >= k:
            break
    return chosen


def main() -> None:
    t_all = time.time()
    u = load_clean_fresh_universe()
    ml8 = build_annual_causal_ml_tensors(u)
    models = build_68_tournament_models(u, ml8)
    models_by_id = {m["model_id"]: m for m in models}

    c_mon = u["cadence_masks"]["weekly_0"]
    sched_exp = u["schedules"]["ramp_50_500_exp"]
    dates = u["dates"]

    # Define the 22 Rolling 6-Year Windows: 2000-2005, 2001-2006, ..., 2021-2026
    windows_meta = []
    regime_tags = {
        2000: "Dot-Com Crash & Early Recovery",
        2001: "Post-Bubble Value & Cyclical Rebound",
        2002: "Bear Bottom to Housing Boom",
        2003: "Mid-2000s Bull -> 2008 GFC Shock",
        2004: "Peak Leverage -> GFC Crash & 2009 Rebound",
        2005: "Pre-GFC -> GFC -> Early QE Recovery",
        2006: "GFC Bear Market & V-Bottom",
        2007: "GFC Storm -> Post-Crisis Compounders",
        2008: "GFC Crash -> 5-Yr QE Bull Run",
        2009: "Generational 2009 Bottom -> ZIRP Bull",
        2010: "Zero-Rate Steady Secular Bull",
        2011: "Euro Debt Scare -> Cloud/Tech Rise",
        2012: "Low-Vol QE Expansion -> 2017 Melt-Up",
        2013: "Tech Expansion -> 2018 Fed Tightening",
        2014: "FAANG Era -> Pre-COVID Peak",
        2015: "2015 Chop -> 2020 COVID Crash & Rocket",
        2016: "Trump/Reflation -> COVID Liquidity Boom",
        2017: "Late Cycle -> COVID Boom -> 2022 Rate Bear",
        2018: "Volmageddon -> COVID -> Inflation Shock -> AI",
        2019: "COVID Shock -> 2022 Bear -> AI Supercycle",
        2020: "Pandemic Boom -> Rate Hike Bear -> AI Rally",
        2021: "Post-COVID Peak -> 2022 Bear -> 2023-26 AI Era",
    }

    for start_yr in range(2000, 2022):
        end_yr = start_yr + 5
        w_mask = (dates.year >= start_yr) & (dates.year <= end_yr)
        idx = np.where(w_mask)[0]
        windows_meta.append({
            "window_idx": start_yr - 2000 + 1,
            "label": f"{start_yr}–{end_yr}",
            "start_year": start_yr,
            "end_year": end_yr,
            "start_date": str(dates[int(idx[0])].date()),
            "end_date": str(dates[int(idx[-1])].date()),
            "start_t": int(idx[0]),
            "end_t": int(idx[-1]),
            "regime_tag": regime_tags.get(start_yr, ""),
        })

    print(f"3. Running {len(models)} Models x {len(windows_meta)} Rolling Windows = {len(models) * len(windows_meta):,} Causal Simulations...")
    t_sim = time.time()

    window_results = []
    for wm in windows_meta:
        st_t, en_t = wm["start_t"], wm["end_t"]
        rows = []
        bench_roi = 0.0
        bench_final = 0.0

        for m in models:
            res = simulate_ramp_interval(
                u,
                st_t,
                en_t,
                m["picks_map"],
                c_mon,
                sched_exp,
                rebalance_days=m["rebalance_days"],
                tsl_pct=m["tsl_pct"],
                tsl_reinvest=m["tsl_reinvest"],
                stale_months=m["stale_months"],
            )
            if m["model_id"] == 1:
                bench_roi = res["roi_pct"]
                bench_final = res["final_value"]

            rows.append({
                "model_id": m["model_id"],
                "name": m["name"],
                "short_name": m["short_name"],
                "family": m["family"],
                "archetype": m["archetype"],
                "rebalance_days": m["rebalance_days"],
                "tsl_pct": m["tsl_pct"],
                "contributed": res["contributed"],
                "final_value": res["final_value"],
                "multiple": res["multiple"],
                "roi_pct": res["roi_pct"],
                "ex_top2_roi_pct": res["ex_top2_roi_pct"],
                "xirr_pct": res["xirr_pct"],
                "max_dd_pct": res["max_dd_pct"],
            })

        # Add excess alpha over S&P 500 Equal-Weight in this exact window
        for r in rows:
            r["excess_roi_pct"] = round(r["roi_pct"] - bench_roi, 2)

        top5_distinct = select_top_k(rows, k=5, distinct_archetypes=True, metric="roi_pct")
        top5_all = select_top_k(rows, k=5, distinct_archetypes=False, metric="roi_pct")
        top5_extop2 = select_top_k(rows, k=5, distinct_archetypes=True, metric="ex_top2_roi_pct")

        # Locate Static Production WF Ortho-Hepta (model_id=47 -> let's find by exact short_name)
        prod_row = next(r for r in rows if r["short_name"] == "WF Ortho-Hepta [k=5, Prod]")

        window_results.append({
            **{k: v for k, v in wm.items() if k not in ("start_t", "end_t")},
            "contributed": rows[0]["contributed"],
            "sp500_ew_roi_pct": bench_roi,
            "sp500_ew_final_value": bench_final,
            "wf_hepta_prod_roi_pct": prod_row["roi_pct"],
            "wf_hepta_prod_final_value": prod_row["final_value"],
            "top5_distinct_avg_roi_pct": round(float(np.mean([x["roi_pct"] for x in top5_distinct])), 2),
            "top5_all_avg_roi_pct": round(float(np.mean([x["roi_pct"] for x in top5_all])), 2),
            "top5_distinct": top5_distinct,
            "top5_all": top5_all,
            "top5_extop2": top5_extop2,
            "all_models_ranked": sorted(rows, key=lambda x: x["roi_pct"], reverse=True),
        })

    print(f"   Completed {len(models) * len(windows_meta):,} rolling window simulations in {time.time() - t_sim:.1f}s!")

    # 4. Out-of-Sample Continuous "Ride Yesterday's Top-5" Meta-Portfolios (2006 - 2026)!
    # Window `2000-2005` (end_year=2005) selects the models traded in `2006`, ..., `2020-2025` selects `2026`!
    print("4. Simulating Continuous Out-of-Sample 'Ride Yesterday's Top-5' Curves (2006-01 to 2026-11)...")
    sel_distinct_by_yr: dict[int, list[int]] = {}
    sel_all_by_yr: dict[int, list[int]] = {}
    sel_top1_by_yr: dict[int, list[int]] = {}
    handover_log = []

    for wr in window_results:
        trade_yr = wr["end_year"] + 1
        if trade_yr > 2026:
            continue
        ids_dist = [x["model_id"] for x in wr["top5_distinct"]]
        ids_all = [x["model_id"] for x in wr["top5_all"]]
        sel_distinct_by_yr[trade_yr] = ids_dist
        sel_all_by_yr[trade_yr] = ids_all
        sel_top1_by_yr[trade_yr] = [ids_dist[0]]
        handover_log.append({
            "trade_year": trade_yr,
            "selected_from_window": wr["label"],
            "top5_distinct_names": [x["short_name"] for x in wr["top5_distinct"]],
            "top5_distinct_families": [x["family"] for x in wr["top5_distinct"]],
            "top1_name": wr["top5_distinct"][0]["short_name"],
        })

    id_ew = next(m["model_id"] for m in models if m["archetype"] == "ew_passive")
    id_dip = next(m["model_id"] for m in models if m["archetype"] == "dip_1d_passive")
    id_calm_mom = next(m["model_id"] for m in models if m["archetype"] == "calm_mom_active")
    id_hepta_prod = next(m["model_id"] for m in models if m["short_name"] == "WF Ortho-Hepta [k=5, Prod]")
    id_hepta_k4 = next(m["model_id"] for m in models if m["short_name"] == "WF Ortho-Hepta [k=4, TSL25]")

    years_06_26 = range(2006, 2027)
    oos_curves = {
        "ride_top5_distinct": {
            "label": "Ride Prior Window's Top-5 Models (Distinct Archetypes)",
            **simulate_continuous_meta_portfolio(u, models_by_id, sel_distinct_by_yr, 2006, 2026),
        },
        "ride_top5_all": {
            "label": "Ride Prior Window's Top-5 Models (All Variants Unrestricted)",
            **simulate_continuous_meta_portfolio(u, models_by_id, sel_all_by_yr, 2006, 2026),
        },
        "chase_top1": {
            "label": "Chase Prior Window's Single #1 Winner (100% Allocation)",
            **simulate_continuous_meta_portfolio(u, models_by_id, sel_top1_by_yr, 2006, 2026),
        },
        "static_hepta_prod": {
            "label": "Hold Static Causal WF Ortho-Hepta [k=5, 42d, TSL22%] (Monday Model)",
            **simulate_continuous_meta_portfolio(u, models_by_id, {y: [id_hepta_prod] for y in years_06_26}, 2006, 2026),
        },
        "static_hepta_k4": {
            "label": "Hold Static Causal WF Ortho-Hepta [k=4, 42d, TSL25%]",
            **simulate_continuous_meta_portfolio(u, models_by_id, {y: [id_hepta_k4] for y in years_06_26}, 2006, 2026),
        },
        "static_calm_mom": {
            "label": "Hold Best Non-ML Rule (Calm-50% 12-1m Mom [42d, TSL22%])",
            **simulate_continuous_meta_portfolio(u, models_by_id, {y: [id_calm_mom] for y in years_06_26}, 2006, 2026),
        },
        "static_dip_1d": {
            "label": "Hold Original Monday 1d Dip-Buyer (Passive DCA)",
            **simulate_continuous_meta_portfolio(u, models_by_id, {y: [id_dip] for y in years_06_26}, 2006, 2026),
        },
        "sp500_ew": {
            "label": "S&P 500 Equal-Weight Benchmark (Weekly DCA)",
            **simulate_continuous_meta_portfolio(u, models_by_id, {y: [id_ew] for y in years_06_26}, 2006, 2026),
        },
    }

    # Enrich handover_log with actual OOS return achieved in `trade_year` vs S&P 500!
    for h in handover_log:
        ty = str(h["trade_year"])
        h["ride_top5_yr_ret_pct"] = oos_curves["ride_top5_distinct"]["annual_returns_pct"].get(ty, 0.0)
        h["chase_top1_yr_ret_pct"] = oos_curves["chase_top1"]["annual_returns_pct"].get(ty, 0.0)
        h["static_hepta_yr_ret_pct"] = oos_curves["static_hepta_prod"]["annual_returns_pct"].get(ty, 0.0)
        h["sp500_ew_yr_ret_pct"] = oos_curves["sp500_ew"]["annual_returns_pct"].get(ty, 0.0)

    # 5. Compute Evolution Summary Stats (Podium Appearances & Era Regime Shifts)
    appearances_distinct: dict[str, dict] = {}
    family_share_by_window = []
    for wr in window_results:
        fam_counts: dict[str, int] = {}
        for rk_pos, item in enumerate(wr["top5_distinct"], 1):
            sn = item["short_name"]
            fam = item["family"]
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            if sn not in appearances_distinct:
                appearances_distinct[sn] = {
                    "model_id": item["model_id"],
                    "name": item["name"],
                    "short_name": sn,
                    "family": fam,
                    "archetype": item["archetype"],
                    "top5_count": 0,
                    "rank1_count": 0,
                    "avg_rank_when_top5": 0.0,
                    "windows_won": [],
                    "ranks_by_window": [None] * len(window_results),
                    "rois_by_window": [None] * len(window_results),
                }
            rec = appearances_distinct[sn]
            rec["top5_count"] += 1
            if rk_pos == 1:
                rec["rank1_count"] += 1
                rec["windows_won"].append(wr["label"])
            rec["avg_rank_when_top5"] += rk_pos
        family_share_by_window.append({
            "window": wr["label"],
            "family_counts": fam_counts,
        })

    # Fill full 22-window rank & ROI轨迹 for every model that EVER appeared in ANY Top-5 (distinct or unrestricted)!
    ever_top5_ids = set()
    for wr in window_results:
        for x in wr["top5_distinct"]:
            ever_top5_ids.add(x["model_id"])
        for x in wr["top5_all"]:
            ever_top5_ids.add(x["model_id"])

    model_trajectories = []
    for mid in sorted(ever_top5_ids):
        m_meta = models_by_id[mid]
        ranks_dist_22 = []
        ranks_all_22 = []
        rois_22 = []
        finals_22 = []
        top5_dist_cnt = 0
        top5_all_cnt = 0
        rank1_dist_cnt = 0

        for wr in window_results:
            # Unrestricted rank 1..68
            all_r = wr["all_models_ranked"]
            pos_all = next(i + 1 for i, x in enumerate(all_r) if x["model_id"] == mid)
            row_m = all_r[pos_all - 1]
            ranks_all_22.append(pos_all)
            rois_22.append(row_m["roi_pct"])
            finals_22.append(row_m["final_value"])
            if pos_all <= 5:
                top5_all_cnt += 1

            # Distinct-archetype rank (if it is the leader of its archetype in this window)
            dist_list = select_top_k(all_r, k=68, distinct_archetypes=True, metric="roi_pct")
            pos_dist = next((i + 1 for i, x in enumerate(dist_list) if x["model_id"] == mid), None)
            ranks_dist_22.append(pos_dist)
            if pos_dist is not None and pos_dist <= 5:
                top5_dist_cnt += 1
                if pos_dist == 1:
                    rank1_dist_cnt += 1

        model_trajectories.append({
            "model_id": mid,
            "name": m_meta["name"],
            "short_name": m_meta["short_name"],
            "family": m_meta["family"],
            "archetype": m_meta["archetype"],
            "top5_distinct_count": top5_dist_cnt,
            "top5_all_count": top5_all_cnt,
            "rank1_distinct_count": rank1_dist_cnt,
            "ranks_distinct_22": ranks_dist_22,
            "ranks_all_22": ranks_all_22,
            "rois_22": rois_22,
            "finals_22": finals_22,
        })

    model_trajectories.sort(key=lambda x: (x["top5_distinct_count"], x["rank1_distinct_count"], x["top5_all_count"]), reverse=True)

    # Also build unified Archetype Trajectories across all 38 distinct archetypes!
    ARCHETYPE_LABELS = {
        "wf_ortho_hepta": "WF Ortho-Hepta (7-Expert Consensus)",
        "wf_hepta_ex_mag9": "WF Ortho-Hepta EX-MegaCap-9",
        "wf_hepta_no_disagree": "WF Hepta [No Disagreement Pen]",
        "tree_quad_ens": "4-Tree GBDT Ensemble",
        "hybrid_ml_factor": "Hybrid ML + Analytic Factor",
        "neural_trio_ens": "PyTorch 3-GRN Neural Trio",
        "grn_d24_raw60": "PyTorch VSN-GRN d=24 (Raw60)",
        "grn_d24_safe60": "PyTorch VSN-GRN d=24 (Safe60)",
        "grn_d32_deep": "PyTorch Deep VSN-GRN d=32",
        "lgbm_golden7": "Causal Golden-7 WIC LightGBM",
        "lgbm_ortho6": "Causal Ortho-6 WIC LightGBM",
        "lgbm_golden8_raw60": "Causal Golden-8 Raw60 LightGBM",
        "histgb_fortress": "Causal Fortress-7 HistGB",
        "lgbm_fast20d": "Causal Fast-20d LightGBM",
        "wic_breadth_thrust": "WIC Breadth-Thrust Rotational",
        "wic_vix_adaptive": "WIC VIX-Adaptive Factor Tilt",
        "wic_fortress_shield": "WIC Macro Stress Shield",
        "wic_yield_credit_tilt": "WIC Yield/Credit Stress Tilt",
        "wic_contrarian_panic": "WIC Panic Capitulation Buyer",
        "reg_sma200_bull_bear": "Regime: Breadth-200 Bull/Bear",
        "reg_vix25_defensive": "Regime: VIX-25 Crisis + LGBM",
        "reg_cash_bunker": "Regime: Crash Cash-Bunker",
        "reg_barbell_core_sat": "Regime: 3-LowVol / 2-Mom Barbell",
        "reg_tree_to_fortress": "Regime: 4-Tree Bull / Fortress Bear",
    }
    ever_top5_archs = {x["archetype"] for wr in window_results for x in wr["top5_distinct"]}
    archetype_trajectories = []
    for arch in sorted(ever_top5_archs):
        sample_m = next(m for m in models if m["archetype"] == arch)
        ranks_22 = []
        rois_22 = []
        finals_22 = []
        winning_variants_22 = []
        t5_cnt = 0
        r1_cnt = 0
        for wr in window_results:
            dist_list = select_top_k(wr["all_models_ranked"], k=68, distinct_archetypes=True, metric="roi_pct")
            pos = next(i + 1 for i, x in enumerate(dist_list) if x["archetype"] == arch)
            row_a = dist_list[pos - 1]
            ranks_22.append(pos)
            rois_22.append(row_a["roi_pct"])
            finals_22.append(row_a["final_value"])
            winning_variants_22.append(row_a["short_name"])
            if pos <= 5:
                t5_cnt += 1
                if pos == 1:
                    r1_cnt += 1
        archetype_trajectories.append({
            "archetype": arch,
            "label": ARCHETYPE_LABELS.get(arch, sample_m["short_name"]),
            "family": sample_m["family"],
            "top5_count": t5_cnt,
            "rank1_count": r1_cnt,
            "ranks_22": ranks_22,
            "rois_22": rois_22,
            "finals_22": finals_22,
            "best_variant_by_window": winning_variants_22,
        })
    archetype_trajectories.sort(key=lambda x: (x["top5_count"], x["rank1_count"], float(np.mean(x["rois_22"]))), reverse=True)

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_models_tested": len(models),
        "total_distinct_archetypes": len({m["archetype"] for m in models}),
        "total_windows": len(window_results),
        "total_window_simulations": len(models) * len(window_results),
        "contribution_schedule": "ramp_50_500_exp ($50/wk in 2000 -> $500/wk in 2027)",
        "ranking_metric": "Pure Raw ROI % / Final Dollar Value (identical weekly Monday deposits)",
        "causal_guarantee": "100% Causal Expanding Walk-Forward (13 checkpoints 2001->2024 strictly <= cutoff minus 63d embargo, t>=260)",
        "models_catalog": [
            {k: v for k, v in m.items() if k != "picks_map"}
            for m in models
        ],
        "windows": [
            {k: v for k, v in wr.items() if k != "all_models_ranked"}
            for wr in window_results
        ],
        "archetype_trajectories": archetype_trajectories,
        "model_trajectories": model_trajectories,
        "family_share_by_window": family_share_by_window,
        "oos_2006_2026_curves": oos_curves,
        "oos_annual_handover_log": handover_log,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.time() - t_all:.1f}s total!")

    # Print crisp console digest!
    print("\n=== EVOLUTION OF TOP-5 DISTINCT MODELS ACROSS ALL 22 WINDOWS ($50->$500 RAMP, RAW ROI %) ===")
    for wr in window_results:
        t5_str = " | ".join([f"#{i+1} {x['short_name']} (+{x['roi_pct']:.0f}%)" for i, x in enumerate(wr["top5_distinct"])])
        print(f"  {wr['label']} [S&P EW {wr['sp500_ew_roi_pct']:+6.1f}%]: {t5_str}")

    print("\n=== MOST DOMINANT ARCHETYPES ACROSS ALL 22 WINDOWS (TOP-5 DISTINCT FINISHES) ===")
    for at in archetype_trajectories[:14]:
        print(
            f"  {at['label']:36s} [{at['family']:13s}] | Top-5 in {at['top5_count']:2d}/22 windows "
            f"(#1 in {at['rank1_count']:2d}/22 | Avg Window ROI: {np.mean(at['rois_22']):+6.1f}%)"
        )

    print("\n=== OUT-OF-SAMPLE 2006-2026 CONTINUOUS PERFORMANCE ($50->$500 RAMP, $252,295 CONTRIBUTED) ===")
    for key, c in oos_curves.items():
        print(
            f"  {c['label']:60s} | ${c['contributed']:,.0f} -> ${c['final_value']:>11,.0f} "
            f"({c['multiple']:5.2f}x | Raw ROI {c['roi_pct']:+8.1f}% | XIRR {c['xirr_pct']:5.2f}% | MaxDD {c['max_dd_pct']:6.2f}%)"
        )


if __name__ == "__main__":
    main()
