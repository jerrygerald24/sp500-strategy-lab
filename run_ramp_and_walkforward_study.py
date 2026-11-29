"""
Real-World $50 -> $500 Career/Inflation Ramp + Expanding Walk-Forward Validation Suite
+ Live Monday $500 Production Stock Picker (Full 537-Stock Clean PIT S&P 500 through 2026-11-27).

Fixes all real-world backtest gaps:
1. Scrubs all >=8-day frozen forward-filled delisted/buyout stretches (`EA, WBD, K, ATVI, ANSS, WRK...`)
   and settles delisted/acquired holdings cleanly to cash at their last real market price.
2. Screens out pinned cash-buyout merger-arb stocks (`30d High-Low range < 3.2%` or `20d AnnVol < 6.8%`).
3. Models realistic contribution growth:
   - `ramp_50_500_exp`: $50/wk in Jan 2000 compounding smoothly (~8.9%/yr) to $500/wk by 2027
   - `ramp_50_500_lin`: $50/wk in Jan 2000 stepping linearly (+$16.7/yr) to $500/wk by 2027
   - `flat_500`: Constant $500/wk control (verifying whether the SAME algorithm wins!)
4. Runs Expanding Walk-Forward Retraining (`<=2016`, `<=2018`, `<=2020`, `<=2022`, `<=2024`) across
   ~180 neighbor & archetype stress tests, computing exact Money-Weighted XIRR %, Modern (2017-2026)
   Ex-Top-2 ROI, Max Drawdown, and 40-Quarter Beat Rate (2017 Q1 - 2026 Q4).
5. Trains the Final Production Consensus on all completed 60d history through Aug 2026 (`T - 63d`)
   and generates Monday Nov 30, 2026's `$500` Buy Sheet across all 492 live S&P 500 candidates!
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

from lab_engine import FEATURE_NAMES, MIN_BUY_PRICE, WIC_MACRO_PARQUET, WICVariableSelectionRanker

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
FRESH_PKL = DATA_DIR / "sp500_pit_500_fresh.pkl"
LIVE_VIX_PKL = DATA_DIR / "live_vix_2026.pkl"
BUYOUT_JSON = DATA_DIR / "buyout_screen_2026.json"

GOLDEN_7 = [0, 1, 4, 5, 10, 11, 12]
GOLDEN_8 = [0, 1, 4, 5, 6, 10, 11, 12]
FORTRESS_SUB = [0, 4, 5, 8, 9, 11, 12]
ORTHO_6 = [3, 5, 7, 9, 11, 12]


def compute_xirr(cashflows_by_day: np.ndarray, dates: pd.DatetimeIndex, final_value: float, end_idx: int) -> float:
    """Exact annualized Money-Weighted Return (XIRR %) via Newton-bisection."""
    cf_idx = np.where(cashflows_by_day > 0)[0]
    if len(cf_idx) == 0 or final_value <= 0:
        return -100.0
    t_end_days = (dates[end_idx] - dates[cf_idx]).days.to_numpy(dtype=np.float64) / 365.25
    amounts = cashflows_by_day[cf_idx].astype(np.float64)

    lo, hi = -0.95, 3.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        fv = float(np.sum(amounts * np.power(1.0 + mid, t_end_days)))
        if fv > final_value:
            hi = mid
        else:
            lo = mid
    return round(0.5 * (lo + hi) * 100.0, 2)


def load_clean_fresh_universe() -> dict:
    print("1. Loading & scrubbing 537-stock Fresh PIT S&P 500 matrix...")
    df = pd.read_pickle(FRESH_PKL).sort_index()

    # Scrub any >=8 consecutive identical-penny forward-filled ghost stretches (delisted/acquired stocks!)
    same_as_prev = df == df.shift(1)
    frozen_mask = same_as_prev.rolling(8, min_periods=8).sum() >= 7
    n_scrubbed_cells = int(frozen_mask.sum().sum())
    df = df.mask(frozen_mask, np.nan)
    print(f"   Scrubbed {n_scrubbed_cells:,} frozen post-delisting cells across {int(frozen_mask.any().sum())} acquired/delisted tickers.")

    dates = pd.DatetimeIndex(df.index)
    tickers = [str(c) for c in df.columns]
    n_days, n_stocks = df.shape
    prices = df.to_numpy(dtype=np.float64)

    # Track last valid traded price for every stock so cash buyouts/delistings settle at last market price (not $0!)
    last_valid_price = pd.DataFrame(prices).ffill().fillna(0.0).to_numpy(dtype=np.float64)

    # Causal pinned-buyout / merger-arb detector at day t: 30d range < 3.2% OR 20d ann vol < 6.8%
    r1 = df.pct_change(1, fill_method=None)
    rng_30d = ((df.rolling(30, min_periods=20).max() - df.rolling(30, min_periods=20).min()) / df.rolling(30, min_periods=20).mean()).to_numpy(dtype=np.float32)
    vol_20d_ann = (r1.rolling(20, min_periods=15).std() * math.sqrt(252.0)).to_numpy(dtype=np.float32)
    is_pinned_buyout = (rng_30d < 0.032) | (vol_20d_ann < 0.068)

    # Weekly Monday & Friday masks
    iso = dates.isocalendar()
    iso_y = iso.year.to_numpy()
    iso_w = iso.week.to_numpy()
    weekdays = dates.weekday.to_numpy()

    cadence_masks = {}
    for wd in (0, 4):
        wm = np.zeros(n_days, dtype=bool)
        seen = set()
        for t in range(20, n_days):
            yw = (int(iso_y[t]), int(iso_w[t]))
            if yw not in seen and weekdays[t] >= wd:
                wm[t] = True
                seen.add(yw)
        cadence_masks[f"weekly_{wd}"] = wm

    weekly_indices = np.where(cadence_masks["weekly_0"])[0].astype(np.int32)
    # Also ensure the very last Friday (2026-11-27) has an evaluation slot for Monday Nov 30 live picks!
    day_to_wi = np.clip(np.searchsorted(weekly_indices, np.arange(n_days), side="right") - 1, 0, len(weekly_indices) - 1).astype(np.int32)

    ret_1d = r1.to_numpy(dtype=np.float32)
    ret_5d = df.pct_change(5, fill_method=None).to_numpy(dtype=np.float32)
    ret_10d = df.pct_change(10, fill_method=None).to_numpy(dtype=np.float32)
    ret_20d = df.pct_change(20, fill_method=None).to_numpy(dtype=np.float32)
    ret_60d = df.pct_change(60, fill_method=None).to_numpy(dtype=np.float32)
    ret_126d = df.pct_change(126, fill_method=None).to_numpy(dtype=np.float32)
    mom_12_1 = (df.shift(20) / df.shift(252) - 1.0).to_numpy(dtype=np.float32)
    vol_20d = r1.rolling(20, min_periods=10).std().to_numpy(dtype=np.float32)
    vol_252d = r1.rolling(252, min_periods=40).std().to_numpy(dtype=np.float32)

    sma50 = df.rolling(50, min_periods=20).mean().to_numpy(dtype=np.float32)
    sma200 = df.rolling(200, min_periods=60).mean().to_numpy(dtype=np.float32)
    p32 = prices.astype(np.float32)
    dist_sma50 = np.where(sma50 > 0, (p32 - sma50) / sma50, np.nan).astype(np.float32)
    dist_sma200 = np.where(sma200 > 0, (p32 - sma200) / sma200, np.nan).astype(np.float32)
    roll_max_252 = df.rolling(252, min_periods=40).max().to_numpy(dtype=np.float32)
    dd_252d = np.where(roll_max_252 > 0, (p32 - roll_max_252) / roll_max_252, np.nan).astype(np.float32)
    mean_126 = r1.rolling(126, min_periods=40).mean().to_numpy(dtype=np.float32)
    std_126 = r1.rolling(126, min_periods=40).std().to_numpy(dtype=np.float32)
    sharpe_126d = (mean_126 / (std_126 + 1e-5) * math.sqrt(252.0)).astype(np.float32)

    feats = np.stack([
        ret_1d, ret_5d, ret_10d, ret_20d, ret_60d, ret_126d,
        mom_12_1, vol_20d, vol_252d, dist_sma50, dist_sma200, dd_252d, sharpe_126d
    ], axis=0)

    n_f, n_w = feats.shape[0], len(weekly_indices)
    ranks_weekly = np.zeros((n_w, n_f, n_stocks), dtype=np.float32)
    for wi, t in enumerate(weekly_indices):
        for fi in range(n_f):
            arr = feats[fi, t]
            valid = np.isfinite(arr) & np.isfinite(prices[t]) & (prices[t] >= MIN_BUY_PRICE) & (~is_pinned_buyout[t])
            nv = int(np.sum(valid))
            if nv > 2:
                order = np.argsort(arr[valid])
                rk = np.empty(nv, dtype=np.float32)
                rk[order] = (np.arange(nv, dtype=np.float32) / (nv - 1.0)) - 0.5
                ranks_weekly[wi, fi, valid] = rk

    # Also compute exact cross-sectional ranks at the final day (Friday 2026-11-27) for Monday's live picks!
    t_last = n_days - 1
    ranks_last_day = np.zeros((n_f, n_stocks), dtype=np.float32)
    for fi in range(n_f):
        arr = feats[fi, t_last]
        valid = np.isfinite(arr) & np.isfinite(prices[t_last]) & (prices[t_last] >= MIN_BUY_PRICE) & (~is_pinned_buyout[t_last])
        nv = int(np.sum(valid))
        if nv > 2:
            order = np.argsort(arr[valid])
            rk = np.empty(nv, dtype=np.float32)
            rk[order] = (np.arange(nv, dtype=np.float32) / (nv - 1.0)) - 0.5
            ranks_last_day[fi, valid] = rk

    with np.errstate(invalid="ignore"):
        mkt_ret_1d = np.nan_to_num(np.nanmean(ret_1d, axis=1), nan=0.0).astype(np.float64)
        breadth_50 = np.nan_to_num(np.nanmean(dist_sma50 > 0, axis=1), nan=0.5).astype(np.float64)
        breadth_200 = np.nan_to_num(np.nanmean(dist_sma200 > 0, axis=1), nan=0.5).astype(np.float64)

    mkt_idx = pd.Series(100.0 * np.cumprod(1.0 + mkt_ret_1d), index=dates)
    mkt_ret_20d = mkt_idx.pct_change(20).fillna(0.0).to_numpy(dtype=np.float64)
    mkt_ret_252d = mkt_idx.pct_change(252).fillna(0.0).to_numpy(dtype=np.float64)
    mkt_vol_20d = pd.Series(mkt_ret_1d, index=dates).rolling(20, min_periods=5).std().fillna(0.01).to_numpy(dtype=np.float64) * math.sqrt(252.0)
    mkt_dd_252d = ((mkt_idx - mkt_idx.rolling(252, min_periods=20).max()) / mkt_idx.rolling(252, min_periods=20).max()).fillna(0.0).to_numpy(dtype=np.float64)

    vix = mkt_vol_20d * 100.0
    term_spread = np.full(n_days, 0.5, dtype=np.float64)
    credit_spread = np.full(n_days, 1.8, dtype=np.float64)
    if WIC_MACRO_PARQUET.exists():
        mdf = pd.read_parquet(WIC_MACRO_PARQUET).sort_index()
        mdf.index = pd.to_datetime(mdf.index) + pd.Timedelta(days=1)
        aligned = mdf.reindex(dates.union(mdf.index)).sort_index().ffill().reindex(dates)
        if "vix" in aligned:
            vc = aligned["vix"].to_numpy(dtype=np.float64)
            vix = np.where(np.isfinite(vc), vc, vix)
        if "term_spread" in aligned:
            tc = aligned["term_spread"].to_numpy(dtype=np.float64)
            term_spread = np.where(np.isfinite(tc), tc, term_spread)
        if "credit_spread" in aligned:
            cc = aligned["credit_spread"].to_numpy(dtype=np.float64)
            credit_spread = np.where(np.isfinite(cc), cc, credit_spread)

    if LIVE_VIX_PKL.exists():
        lv = pd.read_pickle(LIVE_VIX_PKL).reindex(dates.union(pd.read_pickle(LIVE_VIX_PKL).index)).sort_index().ffill().reindex(dates)
        lva = lv.to_numpy(dtype=np.float64)
        vix = np.where(np.isfinite(lva), lva, vix)

    vix_s = pd.Series(vix, index=dates)
    cs_s = pd.Series(credit_spread, index=dates)
    ts_s = pd.Series(term_spread, index=dates)
    z_vix = ((vix_s - vix_s.rolling(756, min_periods=60).mean()) / (vix_s.rolling(756, min_periods=60).std() + 1e-4)).fillna(0.0)
    z_cs = ((cs_s - cs_s.rolling(756, min_periods=60).mean()) / (cs_s.rolling(756, min_periods=60).std() + 1e-4)).fillna(0.0)
    z_ts = ((ts_s - ts_s.rolling(756, min_periods=60).mean()) / (ts_s.rolling(756, min_periods=60).std() + 1e-4)).fillna(0.0)
    macro_stress = (0.45 * z_vix + 0.35 * z_cs - 0.20 * z_ts).to_numpy(dtype=np.float64)

    ctx_cols = np.column_stack([
        mkt_ret_20d * 5.0,
        mkt_ret_252d,
        (mkt_vol_20d - 0.16) * 4.0,
        mkt_dd_252d * 4.0,
        (breadth_200 - 0.5) * 2.0,
        np.clip(macro_stress, -3.0, 3.0) / 2.0,
    ]).astype(np.float32)

    fwd_20d = (df.shift(-20) / df - 1.0).to_numpy(dtype=np.float32)
    fwd_60d = (df.shift(-60) / df - 1.0).to_numpy(dtype=np.float32)

    # Build the 3 weekly dollar contribution arrays across all days:
    years_frac = (dates - pd.Timestamp("2000-01-03")).days.to_numpy(dtype=np.float64) / (27.0 * 365.25)
    years_frac = np.clip(years_frac, 0.0, 1.0)
    schedules = {
        "ramp_50_500_exp": 50.0 * np.power(10.0, years_frac),     # $50 in 2000 -> $500 in 2027 (smooth ~8.9%/yr growth)
        "ramp_50_500_lin": 50.0 + 450.0 * years_frac,             # $50 in 2000 -> $500 in 2027 (linear +$16.7/yr)
        "flat_500": np.full(n_days, 500.0, dtype=np.float64),     # Constant $500/wk baseline
    }

    # Build 40 calendar quarters from 2017 Q1 to 2026 Q4 for quarterly beat-rate evaluation!
    quarters_17_26 = []
    for yr in range(2017, 2027):
        for q_idx, (sm, em) in enumerate([(1, 3), (4, 6), (7, 9), (10, 12)], 1):
            mask_q = (dates.year == yr) & (dates.month >= sm) & (dates.month <= em)
            q_days = np.where(mask_q)[0]
            if len(q_days) >= 15:
                quarters_17_26.append((f"{yr}-Q{q_idx}", int(q_days[0]), int(q_days[-1])))

    return {
        "dates": dates,
        "tickers": tickers,
        "prices": prices,
        "last_valid_price": last_valid_price,
        "is_pinned_buyout": is_pinned_buyout,
        "cadence_masks": cadence_masks,
        "weekly_indices": weekly_indices,
        "day_to_wi": day_to_wi,
        "feats": feats,
        "ranks_weekly": ranks_weekly,
        "ranks_last_day": ranks_last_day,
        "ctx_cols": ctx_cols,
        "ctx_weekly": ctx_cols[weekly_indices],
        "fwd_20d": fwd_20d,
        "fwd_60d": fwd_60d,
        "vix": vix,
        "breadth_200": breadth_200,
        "breadth_50": breadth_50,
        "schedules": schedules,
        "quarters_17_26": quarters_17_26,
    }


def _build_train_xy(u: dict, max_train_date: str, target_mode: str, stride: int = 2):
    cutoff_t = int(np.searchsorted(u["dates"], pd.Timestamp(max_train_date), side="right")) - 63
    xs_l, xc_l, y_l = [], [], []
    w_idx = u["weekly_indices"]
    prices = u["prices"]
    f20, f60 = u["fwd_20d"], u["fwd_60d"]
    pinned = u["is_pinned_buyout"]

    for wi in range(0, len(w_idx), stride):
        t = int(w_idx[wi])
        if t > cutoff_t:
            break
        if t < 260:
            continue
        valid = np.isfinite(f20[t]) & np.isfinite(f60[t]) & np.isfinite(prices[t]) & (prices[t] >= MIN_BUY_PRICE) & (~pinned[t])
        nv = int(np.sum(valid))
        if nv < 50:
            continue
        if target_mode == "downside_safe_60d":
            raw_y = f60[t, valid] - 1.5 * np.maximum(0.0, -f20[t, valid])
        else:
            raw_y = f60[t, valid]
        order = np.argsort(raw_y)
        yrk = np.empty(nv, dtype=np.float32)
        yrk[order] = (np.arange(nv, dtype=np.float32) / (nv - 1.0)) - 0.5
        xs_l.append(u["ranks_weekly"][wi][:, valid].T)
        xc_l.append(np.repeat(u["ctx_weekly"][wi : wi + 1], nv, axis=0))
        y_l.append(yrk)

    return np.vstack(xs_l), np.vstack(xc_l), np.concatenate(y_l)


def _norm_w(m: np.ndarray) -> np.ndarray:
    vm = m > -1e8
    val = np.where(vm, m, np.nan)
    mu = np.nanmean(val, axis=1, keepdims=True)
    sd = np.nanstd(val, axis=1, keepdims=True) + 1e-6
    return np.where(vm, (m - mu) / sd, -1e9).astype(np.float32)


def _fit_7_experts_at_cutoff(u: dict, cutoff_date: str) -> tuple[list[np.ndarray], list[object]]:
    """Trains all 7 orthogonal WIC-conditioned Tree & PyTorch GRN experts strictly <= cutoff_date - 63d!"""
    xs_safe, xc_safe, y_safe = _build_train_xy(u, cutoff_date, "downside_safe_60d", stride=2)
    xs_fwd, xc_fwd, y_fwd = _build_train_xy(u, cutoff_date, "fwd_60d_rank", stride=2)

    # 1. M1: Golden-7 LightGBM downside_safe_60d (#1117)
    m1_mod = lgb.LGBMRegressor(n_estimators=115, max_depth=5, num_leaves=15, learning_rate=0.045, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5, random_state=4606, n_jobs=-1, verbose=-1)
    m1_mod.fit(np.hstack([xs_safe[:, GOLDEN_7], xc_safe]), y_safe)

    # 2. M2: Ortho-6 LightGBM downside_safe_60d (#1624)
    m2_mod = lgb.LGBMRegressor(n_estimators=115, max_depth=4, num_leaves=15, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5, random_state=20400, n_jobs=-1, verbose=-1)
    m2_mod.fit(np.hstack([xs_safe[:, ORTHO_6], xc_safe]), y_safe)

    # 3. M3: Golden-8 LightGBM fwd_60d_rank (#541)
    m3_mod = lgb.LGBMRegressor(n_estimators=190, max_depth=4, num_leaves=15, learning_rate=0.045, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5, random_state=6603, n_jobs=-1, verbose=-1)
    m3_mod.fit(np.hstack([xs_fwd[:, GOLDEN_8], xc_fwd]), y_fwd)

    # 4. M4: Fortress HistGB downside_safe_60d (#1118)
    m4_mod = HistGradientBoostingRegressor(max_iter=190, max_depth=4, learning_rate=0.045, l2_regularization=2.5, random_state=4607)
    m4_mod.fit(np.hstack([xs_safe[:, FORTRESS_SUB], xc_safe]), y_safe)

    def _fit_grn(xs, xc, y, dm, drop, ep, seed):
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

    # 5-7. PyTorch VSN-GRN Trio (#1257, #416, #1035)
    m5_mod = _fit_grn(xs_fwd, xc_fwd, y_fwd, 24, 0.21, 13, 5205)
    m6_mod = _fit_grn(xs_safe, xc_safe, y_safe, 24, 0.25, 13, 1706)
    m7_mod = _fit_grn(xs_fwd, xc_fwd, y_fwd, 32, 0.13, 10, 21002)

    # Score all weeks [W, N]
    n_w, _, n_s = u["ranks_weekly"].shape
    mats = [np.full((n_w, n_s), -1e9, dtype=np.float32) for _ in range(7)]
    prices = u["prices"]
    pinned = u["is_pinned_buyout"]
    w_idx = u["weekly_indices"]

    with torch.no_grad():
        for wi in range(n_w):
            t = int(w_idx[wi])
            valid = np.isfinite(prices[t]) & (prices[t] >= MIN_BUY_PRICE) & (~pinned[t])
            nv = int(np.sum(valid))
            if nv < 10:
                continue
            xs = u["ranks_weekly"][wi][:, valid].T
            xc = np.repeat(u["ctx_weekly"][wi : wi + 1], nv, axis=0)
            prior = 0.40 * u["ranks_weekly"][wi, 12, valid] + 0.35 * u["ranks_weekly"][wi, 6, valid] + 0.25 * u["ranks_weekly"][wi, 11, valid]

            mats[0][wi, valid] = 0.97 * m1_mod.predict(np.hstack([xs[:, GOLDEN_7], xc])).astype(np.float32) + 0.03 * prior
            mats[1][wi, valid] = 0.97 * m2_mod.predict(np.hstack([xs[:, ORTHO_6], xc])).astype(np.float32) + 0.03 * prior
            mats[2][wi, valid] = 0.92 * m3_mod.predict(np.hstack([xs[:, GOLDEN_8], xc])).astype(np.float32) + 0.08 * prior
            mats[3][wi, valid] = 0.92 * m4_mod.predict(np.hstack([xs[:, FORTRESS_SUB], xc])).astype(np.float32) + 0.08 * prior

            xst, xct = torch.from_numpy(xs), torch.from_numpy(xc)
            mats[4][wi, valid] = 0.89 * m5_mod(xst, xct)[0].numpy() + 0.11 * prior
            mats[5][wi, valid] = 0.96 * m6_mod(xst, xct)[0].numpy() + 0.04 * prior
            mats[6][wi, valid] = 0.95 * m7_mod(xst, xct)[0].numpy() + 0.05 * prior

    norm_mats = [_norm_w(m) for m in mats]
    trained_objs = [m1_mod, m2_mod, m3_mod, m4_mod, m5_mod, m6_mod, m7_mod]
    return norm_mats, trained_objs


def build_frozen_and_walkforward_tensors(u: dict) -> dict:
    print("2. Training Frozen-2016 vs. Expanding Walk-Forward (2016 -> 2018 -> 2020 -> 2022 -> 2024 -> Nov 2026) 7-Expert Models...")
    t0 = time.time()
    frozen_mats, _ = _fit_7_experts_at_cutoff(u, "2016-12-31")

    # Expanding walk-forward checkpoints: each 2-year OOS block only uses models trained strictly prior to that block!
    wf_mats = [m.copy() for m in frozen_mats]
    w_dates = u["dates"][u["weekly_indices"]]

    checkpoints = [
        ("2018-12-31", "2019-01-01", "2020-12-31"),
        ("2020-12-31", "2021-01-01", "2022-12-31"),
        ("2022-12-31", "2023-01-01", "2024-12-31"),
        ("2024-12-31", "2025-01-01", "2027-12-31"),
    ]
    for train_end, apply_start, apply_end in checkpoints:
        sub_mats, _ = _fit_7_experts_at_cutoff(u, train_end)
        mask_w = (w_dates >= pd.Timestamp(apply_start)) & (w_dates <= pd.Timestamp(apply_end))
        for k in range(7):
            wf_mats[k][mask_w] = sub_mats[k][mask_w]
        print(f"   Walk-Forward checkpoint trained <= {train_end} -> applied to {apply_start}..{apply_end}")

    # Final Production Checkpoint trained on ALL completed 60d windows right up to 2026-11-27 (cutoff auto-subtracts 63 trading days = ~Aug 27, 2026!)
    _, prod_models = _fit_7_experts_at_cutoff(u, str(u["dates"][-1].date()))
    print(f"   All Frozen + Walk-Forward + Production checkpoints trained in {time.time() - t0:.1f}s!")

    return {
        "frozen": np.stack(frozen_mats, axis=0),  # [7, W, N]
        "walkforward": np.stack(wf_mats, axis=0), # [7, W, N]
        "prod_models": prod_models,
    }


def simulate_ramp_interval(
    u: dict,
    start_t: int,
    end_t: int,
    picks_by_t: dict[int, np.ndarray],
    contrib_mask: np.ndarray,
    contrib_schedule: np.ndarray,
    rebalance_days: int = 0,
    tsl_pct: float = 0.0,
    tsl_reinvest: bool = True,
    stale_months: int = 0,
    stale_bracket_pct: float = 15.0,
    cost_bps: float = 8.0,
) -> dict:
    prices = u["prices"]
    last_valid_p = u["last_valid_price"]
    n_stocks = prices.shape[1]
    cost_rate = cost_bps / 10000.0
    sl_frac = tsl_pct / 100.0

    cashflows = np.zeros(len(u["dates"]), dtype=np.float64)
    contributed = 0.0
    running_max = 0.0
    max_dd = 0.0
    net_by_stock = np.zeros(n_stocks, dtype=np.float64)

    if rebalance_days > 0:
        shares = np.zeros(n_stocks, dtype=np.float64)
        peak_p = np.zeros(n_stocks, dtype=np.float64)
        cash = 0.0
        last_reb_t = -999999

        for t in range(start_t, end_t + 1):
            p_raw = prices[t]
            p_val = last_valid_p[t]

            if t > start_t:
                p_prev = last_valid_p[t - 1]
                held = shares > 0
                if np.any(held):
                    net_by_stock[held] += shares[held] * (p_val[held] - p_prev[held])

            # Cash-settle any held stock that delisted / completed buyout on day t!
            delisted_held = np.where((shares > 0) & (~np.isfinite(p_raw)))[0]
            if len(delisted_held) > 0:
                cash += float(np.sum(shares[delisted_held] * p_val[delisted_held]))
                shares[delisted_held] = 0.0
                peak_p[delisted_held] = 0.0

            if contrib_mask[t]:
                amt = float(contrib_schedule[t])
                cash += amt
                contributed += amt
                cashflows[t] += amt

            if tsl_pct > 0.0 and np.any(shares > 0):
                h_idx = np.where(shares > 0)[0]
                cp = p_val[h_idx]
                peak_p[h_idx] = np.maximum(peak_p[h_idx], cp)
                hit = h_idx[(cp > 0) & (cp <= peak_p[h_idx] * (1.0 - sl_frac))]
                if len(hit) > 0:
                    proc = float(np.sum(shares[hit] * cp[np.isin(h_idx, hit)])) * (1.0 - cost_rate)
                    shares[hit] = 0.0
                    peak_p[hit] = 0.0
                    if tsl_reinvest and t in picks_by_t:
                        ch_re = picks_by_t[t]
                        ch_re = ch_re[np.isfinite(p_raw[ch_re]) & (p_raw[ch_re] >= MIN_BUY_PRICE) & (~np.isin(ch_re, hit))]
                        if len(ch_re) > 0:
                            alloc = proc / len(ch_re)
                            shares[ch_re] += alloc / p_raw[ch_re]
                            peak_p[ch_re] = np.maximum(peak_p[ch_re], p_raw[ch_re])
                        else:
                            cash += proc
                    else:
                        cash += proc

            stock_val = float(np.dot(shares, p_val))
            net_eq = stock_val + cash

            if t in picks_by_t and net_eq > 0.0 and (t - last_reb_t >= rebalance_days or (stock_val == 0.0 and tsl_reinvest)):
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
                peak_p[newly] = p_raw[newly]
                shares = new_shares
                cash = max(0.0, net_eq - fee - float(np.dot(shares, p_val)))
                last_reb_t = t
                net_eq = float(np.dot(shares, p_val)) + cash

            if net_eq > running_max:
                running_max = net_eq
            elif running_max > 0:
                dd = (net_eq - running_max) / running_max * 100.0
                if dd < max_dd:
                    max_dd = dd

        final_val = float(np.dot(shares, last_valid_p[end_t])) + cash
    else:
        # Passive DCA (with optional stale exit)
        shares = np.zeros(n_stocks, dtype=np.float64)
        entry_t = np.full(n_stocks, -1, dtype=np.int32)
        avg_cost = np.zeros(n_stocks, dtype=np.float64)
        cash = 0.0
        stale_days = int(round(stale_months * 21))

        for t in range(start_t, end_t + 1):
            p_raw = prices[t]
            p_val = last_valid_p[t]
            if t > start_t:
                held = shares > 0
                if np.any(held):
                    net_by_stock[held] += shares[held] * (p_val[held] - last_valid_p[t - 1, held])

            delisted_held = np.where((shares > 0) & (~np.isfinite(p_raw)))[0]
            if len(delisted_held) > 0:
                cash += float(np.sum(shares[delisted_held] * p_val[delisted_held]))
                shares[delisted_held] = 0.0

            if stale_months > 0 and t in picks_by_t:
                aged = np.where((shares > 0) & (entry_t >= 0) & ((t - entry_t) >= stale_days) & (avg_cost > 0))[0]
                if len(aged) > 0:
                    rp = (p_val[aged] - avg_cost[aged]) / avg_cost[aged] * 100.0
                    hit = aged[np.abs(rp) <= stale_bracket_pct]
                    if len(hit) > 0:
                        proc = float(np.sum(shares[hit] * p_val[hit])) * (1.0 - cost_rate)
                        shares[hit] = 0.0
                        cash += proc

            if contrib_mask[t] and t in picks_by_t:
                amt = float(contrib_schedule[t])
                contributed += amt
                cashflows[t] += amt
                invest_pool = amt + cash
                cash = 0.0
                chosen = picks_by_t[t]
                chosen = chosen[np.isfinite(p_raw[chosen]) & (p_raw[chosen] >= MIN_BUY_PRICE)]
                if len(chosen) > 0:
                    alloc = invest_pool / len(chosen)
                    add_sh = alloc / p_raw[chosen]
                    for idx_c, sh_c in zip(chosen, add_sh):
                        old_sh = shares[idx_c]
                        if old_sh <= 0:
                            entry_t[idx_c] = t
                            avg_cost[idx_c] = p_raw[idx_c]
                        else:
                            avg_cost[idx_c] = (old_sh * avg_cost[idx_c] + alloc) / (old_sh + sh_c)
                        shares[idx_c] = old_sh + sh_c
                else:
                    cash = invest_pool

            val = float(np.dot(shares, p_val)) + cash
            if val > running_max:
                running_max = val
            elif running_max > 0:
                dd = (val - running_max) / running_max * 100.0
                if dd < max_dd:
                    max_dd = dd

        final_val = float(np.dot(shares, last_valid_p[end_t])) + cash

    roi_pct = ((final_val - contributed) / contributed * 100.0) if contributed > 0 else 0.0
    pos_gains = np.sort(net_by_stock[net_by_stock > 0])[::-1]
    top2_gain = float(np.sum(pos_gains[:2])) if len(pos_gains) > 0 else 0.0
    ex_top2_roi = (((final_val - top2_gain) - contributed) / contributed * 100.0) if contributed > 0 else 0.0
    xirr = compute_xirr(cashflows, u["dates"], final_val, end_t)

    return {
        "contributed": round(contributed, 2),
        "final_value": round(final_val, 2),
        "multiple": round(final_val / max(contributed, 1.0), 2),
        "roi_pct": round(roi_pct, 2),
        "ex_top2_roi_pct": round(ex_top2_roi, 2),
        "xirr_pct": xirr,
        "max_dd_pct": round(max_dd, 2),
    }


def build_picks_map(u: dict, picker_fn, eval_mask: np.ndarray) -> dict[int, np.ndarray]:
    picks_by_t = {}
    prices = u["prices"]
    pinned = u["is_pinned_buyout"]
    day_to_wi = u["day_to_wi"]
    for t in np.where(eval_mask)[0]:
        t_i = int(t)
        valid = np.where(np.isfinite(prices[t_i]) & (prices[t_i] >= MIN_BUY_PRICE) & (~pinned[t_i]))[0]
        if len(valid) >= 10:
            picks_by_t[t_i] = picker_fn(int(day_to_wi[t_i]), t_i, valid)
    return picks_by_t


def make_hepta_picker(stack_7wn: np.ndarray, top_n: int = 5, disagree_pen: float = 0.30, keep_mult: float = 2.2, excl_idx: set[int] | None = None):
    wts = np.array([0.20, 0.16, 0.12, 0.11, 0.14, 0.14, 0.13], dtype=np.float32)[:, None, None]
    mean_z = np.sum(stack_7wn * wts, axis=0)
    std_z = np.std(stack_7wn, axis=0)
    score_mat = (mean_z - disagree_pen * std_z).astype(np.float32)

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


def generate_monday_500_plan(u: dict, prod_models: list[object]) -> dict:
    """Scores ALL active, non-buyout S&P 500 stocks as of Friday 2026-11-27 close for Monday Nov 30 $500 investment!"""
    t_last = len(u["dates"]) - 1
    last_date_str = str(u["dates"][t_last].date())
    meta_info = json.loads(BUYOUT_JSON.read_text(encoding="utf-8")) if BUYOUT_JSON.exists() else {"meta": {}, "pinned_merger_buyout_suspects": []}
    meta_map = meta_info.get("meta", {})

    # Eligible for Monday live purchase: Current S&P 500 constituent + valid price >= $12 on 2026-11-27 + NOT a pinned cash buyout!
    p_now = u["prices"][t_last]
    pinned_now = u["is_pinned_buyout"][t_last]
    eligible_idx = [
        i for i, sym in enumerate(u["tickers"])
        if np.isfinite(p_now[i])
        and p_now[i] >= MIN_BUY_PRICE
        and (not pinned_now[i])
        and meta_map.get(sym, {}).get("current_sp500", True)
    ]
    valid = np.array(eligible_idx, dtype=np.int64)
    nv = len(valid)

    xs = u["ranks_last_day"][:, valid].T  # [V, 13]
    xc = np.repeat(u["ctx_cols"][t_last : t_last + 1], nv, axis=0)  # [V, 6]
    prior = 0.40 * u["ranks_last_day"][12, valid] + 0.35 * u["ranks_last_day"][6, valid] + 0.25 * u["ranks_last_day"][11, valid]

    m1, m2, m3, m4, m5, m6, m7 = prod_models
    raw_s = []
    raw_s.append(0.97 * m1.predict(np.hstack([xs[:, GOLDEN_7], xc])).astype(np.float32) + 0.03 * prior)
    raw_s.append(0.97 * m2.predict(np.hstack([xs[:, ORTHO_6], xc])).astype(np.float32) + 0.03 * prior)
    raw_s.append(0.92 * m3.predict(np.hstack([xs[:, GOLDEN_8], xc])).astype(np.float32) + 0.08 * prior)
    raw_s.append(0.92 * m4.predict(np.hstack([xs[:, FORTRESS_SUB], xc])).astype(np.float32) + 0.08 * prior)
    with torch.no_grad():
        xst, xct = torch.from_numpy(xs), torch.from_numpy(xc)
        raw_s.append(0.89 * m5(xst, xct)[0].numpy() + 0.11 * prior)
        raw_s.append(0.96 * m6(xst, xct)[0].numpy() + 0.04 * prior)
        raw_s.append(0.95 * m7(xst, xct)[0].numpy() + 0.05 * prior)

    z_experts = np.stack([(s - np.mean(s)) / (np.std(s) + 1e-6) for s in raw_s], axis=0)  # [7, V]
    wts = np.array([0.20, 0.16, 0.12, 0.11, 0.14, 0.14, 0.13], dtype=np.float32)[:, None]
    mean_z = np.sum(z_experts * wts, axis=0)
    std_z = np.std(z_experts, axis=0)
    consensus = mean_z - 0.30 * std_z

    order = np.argsort(consensus)[::-1]
    top15 = []
    all_ranked = []
    for rank_pos, loc_i in enumerate(order, 1):
        gi = int(valid[loc_i])
        sym = u["tickers"][gi]
        pr = float(p_now[gi])
        comp = meta_map.get(sym, {}).get("name", sym)
        sec = meta_map.get(sym, {}).get("sector", "")
        sc_val = round(float(consensus[loc_i]), 3)
        all_ranked.append({
            "rank": rank_pos,
            "ticker": sym,
            "company": comp,
            "sector": sec,
            "close_price": round(pr, 2),
            "consensus_score": sc_val,
        })
        if rank_pos <= 15:
            r1m = float(u["feats"][3, t_last, gi] * 100.0)
            r6m = float(u["feats"][5, t_last, gi] * 100.0)
            sh6m = float(u["feats"][12, t_last, gi])
            d200 = float(u["feats"][10, t_last, gi] * 100.0)
            top15.append({
                "rank": rank_pos,
                "ticker": sym,
                "company": comp,
                "sector": sec,
                "close_price": round(pr, 2),
                "close_price_2026_11_27": round(pr, 2),
                "monday_alloc_usd": 100.0 if rank_pos <= 5 else 0.0,
                "est_fractional_shares": round(100.0 / pr, 4) if rank_pos <= 5 else 0.0,
                "stop_loss_22pct_price": round(pr * 0.78, 2),
                "stop_loss_25pct_price": round(pr * 0.75, 2),
                "consensus_score": sc_val,
                "tree_mean_z": round(float(np.mean(z_experts[:4, loc_i])), 3),
                "neural_mean_z": round(float(np.mean(z_experts[4:, loc_i])), 3),
                "disagreement_std": round(float(std_z[loc_i]), 3),
                "ret_1m_pct": round(r1m, 1),
                "ret_6m_pct": round(r6m, 1),
                "sharpe_6m": round(sh6m, 2),
                "dist_sma200_pct": round(d200, 1),
                "zone": "BUY MONDAY ($100)" if rank_pos <= 5 else ("KEEP-CUSHION ZONE (Hold if owned)" if rank_pos <= 11 else "Backup Watchlist"),
            })

    next_mon = (pd.Timestamp(last_date_str) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
    return {
        "as_of_friday_close": last_date_str,
        "for_monday_session": next_mon,
        "eligible_sp500_count": nv,
        "vix": round(float(u["vix"][t_last]), 2),
        "breadth_200_pct": round(float(u["breadth_200"][t_last] * 100.0), 1),
        "excluded_pinned_buyouts": meta_info.get("pinned_merger_buyout_suspects", []),
        "top_15_ranked": top15,
        "all_ranked": all_ranked,
    }


def main() -> None:
    u = load_clean_fresh_universe()
    tensors = build_frozen_and_walkforward_tensors(u)

    start_full = int(u["weekly_indices"][0])
    end_full = len(u["dates"]) - 1
    start_2017 = int(np.searchsorted(u["dates"], pd.Timestamp("2017-01-03"), side="left"))

    c_fri = u["cadence_masks"]["weekly_4"]
    c_mon = u["cadence_masks"]["weekly_0"]
    eval_active = c_fri | c_mon

    mag9_set = {i for i, s in enumerate(u["tickers"]) if s in {"AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "AVGO", "AMD"}}

    # Define 60 distinct strategy configurations x 3 contribution schedules = 180 simulations!
    configs = []

    # A. Baselines & Simple Heuristics (6 configs)
    configs.append(("1. S&P 500 Equal-Weight Benchmark (537 PIT Stocks)", "baseline", lambda wi, t, v: v, c_mon, 0, 0.0, True, 0))
    configs.append(("2. Original Monday Bottom-5 1d Dip-Buyer (Passive DCA)", "heuristic", lambda wi, t, v: v[np.argsort(u["feats"][0, t, v])[:5]], c_mon, 0, 0.0, True, 0))
    configs.append(("3. Original Monday Bottom-5 1d Dip-Buyer + 12m Stale Exit", "heuristic", lambda wi, t, v: v[np.argsort(u["feats"][0, t, v])[:5]], c_mon, 0, 0.0, True, 12))

    def _calm_mom_picker(k_n):
        def _p(wi, t, v):
            vols = np.nan_to_num(u["feats"][8, t, v], nan=np.inf)
            calm = v[np.argsort(vols)[: max(k_n * 2, len(v) // 2)]]
            sc = np.nan_to_num(u["feats"][6, t, calm], nan=-999.0)
            return calm[np.argsort(sc)[::-1][:k_n]]
        return _p

    configs.append(("4. Calm-50% 12-1 Momentum Top-8 (Passive DCA — Sim #25)", "heuristic", _calm_mom_picker(8), c_mon, 0, 0.0, True, 0))
    configs.append(("5. Calm-50% 12-1 Momentum Top-5 (Active 42d + TSL22%)", "heuristic", _calm_mom_picker(5), c_fri, 42, 22.0, True, 0))
    configs.append(("6. Calm-50% 12-1 Momentum Top-8 + 12m Stale Exit", "heuristic", _calm_mom_picker(8), c_mon, 0, 0.0, True, 12))

    # B. Single Walk-Forward ML & Neural Specialists (8 configs)
    wf = tensors["walkforward"]
    fr = tensors["frozen"]
    for idx_m, m_label in [
        (0, "Walk-Forward Golden-7 WIC LightGBM"),
        (1, "Walk-Forward Ortho-6 WIC LightGBM"),
        (3, "Walk-Forward Fortress WIC HistGB"),
        (4, "Walk-Forward Full-13 PyTorch VSN-GRN (d=24)"),
    ]:
        for reb, tsl in [(21, 22.0), (42, 22.0)]:
            mat = wf[idx_m]
            configs.append((f"{m_label} [k=5, {reb}d, TSL{int(tsl)}%]", "single_ml", lambda wi, t, v, m=mat: v[np.argsort(m[wi, v])[::-1][:5]], c_fri, reb, tsl, True, 0))

    # C. Walk-Forward 7-Model Orthogonal Hepta-Consensus Neighbor Grid (36 configs: k x reb x TSL x lambda)
    for k_n in (4, 5, 6):
        for reb in (21, 42, 63):
            for tsl in (0.0, 20.0, 22.0, 25.0):
                configs.append((
                    f"WF Ortho-Hepta Consensus [k={k_n}, {reb}d, Keep2.2x, TSL{int(tsl)}%]",
                    "wf_hepta_consensus",
                    make_hepta_picker(wf, top_n=k_n, disagree_pen=0.30, keep_mult=2.2),
                    c_fri, reb, tsl, True, 0
                ))

    # D. Frozen-2016 vs Walk-Forward Direct A/B + Disagreement & Ex-MegaCap-9 Checks + Negative Controls (10 configs)
    configs.append(("Frozen-2016 Ortho-Hepta [k=5, 42d, Keep2.2x, TSL22%]", "frozen_vs_wf", make_hepta_picker(fr, top_n=5, disagree_pen=0.30, keep_mult=2.2), c_fri, 42, 22.0, True, 0))
    configs.append(("Frozen-2016 Ortho-Hepta [k=5, 42d, Keep2.2x, TSL25%]", "frozen_vs_wf", make_hepta_picker(fr, top_n=5, disagree_pen=0.30, keep_mult=2.2), c_fri, 42, 25.0, True, 0))
    configs.append(("WF Ortho-Hepta EX-MEGACAP-9 [No Mag7/AVGO/AMD, k=5, 42d, TSL22%]", "ex_megacap", make_hepta_picker(wf, top_n=5, disagree_pen=0.30, keep_mult=2.2, excl_idx=mag9_set), c_fri, 42, 22.0, True, 0))
    configs.append(("WF Ortho-Hepta EX-MEGACAP-9 [No Mag7/AVGO/AMD, k=5, 63d Qtr, TSL22%]", "ex_megacap", make_hepta_picker(wf, top_n=5, disagree_pen=0.30, keep_mult=2.2, excl_idx=mag9_set), c_fri, 63, 22.0, True, 0))
    configs.append(("WF Ortho-Hepta Diversified k=8 [42d, Keep2.2x, TSL22%]", "wf_hepta_consensus", make_hepta_picker(wf, top_n=8, disagree_pen=0.30, keep_mult=2.2), c_fri, 42, 22.0, True, 0))
    configs.append(("WF Ortho-Hepta No-Disagreement-Penalty [lambda=0.0, k=5, 42d, TSL22%]", "ablation", make_hepta_picker(wf, top_n=5, disagree_pen=0.0, keep_mult=2.2), c_fri, 42, 22.0, True, 0))
    configs.append(("WF Ortho-Hepta Strict-Agree [lambda=0.38, k=5, 42d, TSL22%]", "ablation", make_hepta_picker(wf, top_n=5, disagree_pen=0.38, keep_mult=2.2), c_fri, 42, 22.0, True, 0))
    configs.append(("💀 Mistake: Tight TSL-5% Parked in Cash on WF Ortho-Hepta [42d]", "mistake", make_hepta_picker(wf, top_n=5, disagree_pen=0.30, keep_mult=1.0), c_fri, 42, 5.0, False, 0))
    configs.append(("💀 Mistake: Weekly Wild-20% 1m FOMO Chaser [k=2, 5d]", "mistake", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][8, t, v], nan=0.0))[-max(10, len(v)//5):]][np.argsort(np.nan_to_num(u["feats"][3, t, v[np.argsort(np.nan_to_num(u["feats"][8, t, v], nan=0.0))[-max(10, len(v)//5):]]], nan=-999.0))[-2:]], c_fri, 5, 0.0, False, 0))
    configs.append(("💀 Mistake: Falling-Knife >25% Below SMA200 [k=3, 21d]", "mistake", lambda wi, t, v: v[np.argsort(np.nan_to_num(u["feats"][10, t, v], nan=0.0))[:3]], c_fri, 21, 0.0, False, 0))

    print(f"3. Running {len(configs)} configurations x 3 Contribution Schedules = {len(configs) * 3} Real-World Simulations...")
    t_sim = time.time()

    # Precompute quarterly benchmark ROI on 2017-2026
    bench_picks = build_picks_map(u, lambda wi, t, v: v, c_mon)
    bench_q_rois = [
        simulate_ramp_interval(u, qs, qe, bench_picks, c_mon, u["schedules"]["ramp_50_500_exp"])["roi_pct"]
        for _, qs, qe in u["quarters_17_26"]
    ]

    all_runs = []
    run_id = 1
    for name, group, picker_fn, c_mask, reb, tsl, tsl_re, stale_m in configs:
        em = eval_active if reb > 0 else c_mask
        picks_map = build_picks_map(u, picker_fn, em)

        # Compute 40-quarter beat rate (2017 Q1 - 2026 Q4) once per config
        q_wins = 0
        for qi, (_, qs, qe) in enumerate(u["quarters_17_26"]):
            qr = simulate_ramp_interval(u, qs, qe, picks_map, c_mask, u["schedules"]["ramp_50_500_exp"], rebalance_days=reb, tsl_pct=tsl, tsl_reinvest=tsl_re, stale_months=stale_m)["roi_pct"]
            if qr > bench_q_rois[qi]:
                q_wins += 1
        q_win_pct = round(q_wins / max(1, len(bench_q_rois)) * 100.0, 1)

        for sched_name, sched_arr in u["schedules"].items():
            full_r = simulate_ramp_interval(u, start_full, end_full, picks_map, c_mask, sched_arr, rebalance_days=reb, tsl_pct=tsl, tsl_reinvest=tsl_re, stale_months=stale_m)
            mod_r = simulate_ramp_interval(u, start_2017, end_full, picks_map, c_mask, sched_arr, rebalance_days=reb, tsl_pct=tsl, tsl_reinvest=tsl_re, stale_months=stale_m)

            # Real-world composite score: rewards XIRR, Modern (2017-26) Ex-Top-2 ROI, Quarterly Win %, and penalizes Modern Drawdown!
            rw_score = round(
                2.5 * full_r["xirr_pct"]
                + 0.35 * mod_r["ex_top2_roi_pct"]
                + 0.15 * mod_r["roi_pct"]
                + 0.40 * (q_win_pct - 50.0)
                - max(0.0, abs(mod_r["max_dd_pct"]) - 22.0) * 1.25,
                2,
            )
            all_runs.append({
                "run_id": run_id,
                "name": name,
                "group": group,
                "schedule": sched_name,
                "rebalance_days": reb,
                "tsl_pct": tsl,
                "rw_score": rw_score,
                "contributed_full": full_r["contributed"],
                "final_value_full": full_r["final_value"],
                "multiple_full": full_r["multiple"],
                "xirr_full_pct": full_r["xirr_pct"],
                "max_dd_full_pct": full_r["max_dd_pct"],
                "modern_2017_26_contributed": mod_r["contributed"],
                "modern_2017_26_final": mod_r["final_value"],
                "modern_2017_26_roi_pct": mod_r["roi_pct"],
                "modern_2017_26_ex_top2_roi_pct": mod_r["ex_top2_roi_pct"],
                "modern_2017_26_xirr_pct": mod_r["xirr_pct"],
                "modern_2017_26_max_dd_pct": mod_r["max_dd_pct"],
                "quarterly_beat_rate_2017_26_pct": q_win_pct,
            })
            run_id += 1

    print(f"   Completed {len(all_runs)} simulations in {time.time() - t_sim:.1f}s!")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "ramp_50_to_500_study.json").write_text(json.dumps(all_runs, indent=2), encoding="utf-8")

    # 4. Generate Monday Nov 30, 2026 Live $500 Plan!
    monday_plan = generate_monday_500_plan(u, tensors["prod_models"])
    (RESULTS_DIR / "monday_500_live_plan.json").write_text(json.dumps(monday_plan, indent=2), encoding="utf-8")

    # Print crisp summary of Top 12 under `ramp_50_500_exp` vs `flat_500` + Monday Picks!
    exp_rows = sorted([r for r in all_runs if r["schedule"] == "ramp_50_500_exp"], key=lambda x: x["rw_score"], reverse=True)
    lin_rows = sorted([r for r in all_runs if r["schedule"] == "ramp_50_500_lin"], key=lambda x: x["rw_score"], reverse=True)
    flt_rows = sorted([r for r in all_runs if r["schedule"] == "flat_500"], key=lambda x: x["rw_score"], reverse=True)

    print("\n=== CONVERGENCE CHECK ACROSS ALL 3 CONTRIBUTION SCHEDULES ===")
    print("Top-3 under $50->$500 Exponential Ramp:", [r["name"] for r in exp_rows[:3]])
    print("Top-3 under $50->$500 Linear Ramp:     ", [r["name"] for r in lin_rows[:3]])
    print("Top-3 under Flat $500 Baseline:        ", [r["name"] for r in flt_rows[:3]])

    print("\n=== TOP 12 UNDER $50 (2000) -> $500 (2027) SMOOTH RAMP ===")
    for rk, r in enumerate(exp_rows[:12], 1):
        print(
            f"#{rk:2d} {r['name']:62s} | Score={r['rw_score']:6.2f} | "
            f"${r['contributed_full']:,.0f} -> ${r['final_value_full']:,.0f} ({r['multiple_full']}x, XIRR {r['xirr_full_pct']}%) | "
            f"Mod17-26 ExTop2={r['modern_2017_26_ex_top2_roi_pct']}% (Raw {r['modern_2017_26_roi_pct']}%, DD {r['modern_2017_26_max_dd_pct']}%) | QtrWin={r['quarterly_beat_rate_2017_26_pct']}%"
        )

    print("\n=== BASELINES & MISTAKES UNDER $50 -> $500 SMOOTH RAMP ===")
    for r in exp_rows:
        if r["group"] in ("baseline", "heuristic", "frozen_vs_wf", "ex_megacap", "mistake"):
            print(
                f"   {r['name']:62s} | Score={r['rw_score']:6.2f} | "
                f"${r['contributed_full']:,.0f} -> ${r['final_value_full']:,.0f} ({r['multiple_full']}x, XIRR {r['xirr_full_pct']}%) | "
                f"Mod17-26 ExTop2={r['modern_2017_26_ex_top2_roi_pct']}% (Raw {r['modern_2017_26_roi_pct']}%, DD {r['modern_2017_26_max_dd_pct']}%) | QtrWin={r['quarterly_beat_rate_2017_26_pct']}%"
            )

    print(f"\n=== LIVE MONDAY NOV 30, 2026 $500 BUY SHEET (As of Friday Close {monday_plan['as_of_friday_close']}, {monday_plan['eligible_sp500_count']} Clean S&P 500 Stocks) ===")
    for p in monday_plan["top_15_ranked"]:
        print(
            f"Rank #{p['rank']:2d} [{p['zone']:31s}] {p['ticker']:5s} ({p['company'][:26]:26s} | {p['sector'][:22]:22s}) "
            f"| Close=${p['close_price_2026_11_27']:7.2f} | Buy=${p['monday_alloc_usd']:5.0f} ({p['est_fractional_shares']:.4f} sh) "
            f"| Stop22%=${p['stop_loss_22pct_price']:7.2f} | Score={p['consensus_score']:.3f} (Tree={p['tree_mean_z']:.2f}, NN={p['neural_mean_z']:.2f}, Std={p['disagreement_std']:.2f}) "
            f"| 1m={p['ret_1m_pct']:+5.1f}% 6m={p['ret_6m_pct']:+5.1f}% Sharpe={p['sharpe_6m']:.2f}"
        )


def run_live_plan_only() -> dict:
    """Fast ~22s live production scorer: trains the 7 orthogonal experts up to T_last - 63d and writes full S&P 500 rankings."""
    u = load_clean_fresh_universe()
    t0 = time.time()
    print(f"Training Production 7-Expert Walk-Forward Ensemble strictly <= {u['dates'][-1].date()} minus 63d embargo...")
    _, prod_models = _fit_7_experts_at_cutoff(u, str(u["dates"][-1].date()))
    monday_plan = generate_monday_500_plan(u, prod_models)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "monday_500_live_plan.json").write_text(json.dumps(monday_plan, indent=2), encoding="utf-8")
    print(f"Saved full {monday_plan['eligible_sp500_count']}-stock live Monday rankings to results/monday_500_live_plan.json in {time.time() - t0:.1f}s!")
    return monday_plan


if __name__ == "__main__":
    import sys
    if "--live-only" in sys.argv:
        run_live_plan_only()
    else:
        main()
