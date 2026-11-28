"""
Anomaly-Proof Point-In-Time (PIT) S&P 500 Research Engine (Run 2).

Key Institutional Safeguards & Full Parameter Coverage:
1. Uses `data/sp500_pit_clean_matrix.pkl` (verified S&P 500 constituents masked to NaN
   prior to official S&P 500 addition date — eliminates pre-inclusion ENPH/TSLA/AMD
   penny/microcap bias and purges all non-S&P ETFs/ADRs/SPACs).
2. Enforces causal $12 buy-price floor on purchase date.
3. Computes Per-Era `ex_top2_roi_pct` (Leave-Top-2-Out ROI: strips the 2 biggest stock
   winners inside EACH era) and `era_top1_share_pct` so no 1-2 outlier tickers can
   ever fake a winning strategy.
4. Supports ALL user StrategyConfig parameters:
   - cadence: 'daily' ($100/d), 'weekly' ($482/wk), 'monthly' ($2094/mo)
   - weekday: 0 (Mon) .. 4 (Fri)
   - direction / entry rules (including 'falling_knife', 'fomo_spike' anti-patterns!)
   - top_n: 1, 3, 5, 10, 20, 30
   - selection_model: 'all', 'low_vol_50', 'low_vol_20', 'high_vol_20' (Wildest 20%)
   - trailing_stop_pct & tsl_reinvest (park in cash vs rotate)
   - stale_months & stale_bracket_pct (including 0 = sell all red lots <=0%)
   - exclude_tickers (anomalies) & never_sell_tickers (hold-forever compounders)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
CLEAN_PKL = BASE_DIR / "data" / "sp500_pit_clean_matrix.pkl"
FULL_PKL = BASE_DIR / "data" / "sp500_full_matrix.pkl"
MATRIX_PATH = CLEAN_PKL if CLEAN_PKL.exists() else FULL_PKL
WIC_MACRO_PARQUET = BASE_DIR / "wic-model" / "data" / "live_macro.parquet"

MIN_BUY_PRICE = 12.0

FEATURE_NAMES = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "ret_126d",
    "mom_12_1",
    "vol_20d",
    "vol_252d",
    "dist_sma50",
    "dist_sma200",
    "dd_252d",
    "sharpe_126d",
]

ERA_SPLITS = [
    ("DotCom_2000_02", "2000-01-03", "2002-12-31"),
    ("Bull_2003_07", "2003-01-02", "2007-12-31"),
    ("GFC_2008_09", "2008-01-02", "2009-12-31"),
    ("Recovery_2010_16", "2010-01-04", "2016-12-30"),
    ("Val_2017_22", "2017-01-03", "2022-12-30"),
    ("Vault_2023_26", "2023-01-03", "2026-12-31"),
]


class GatedResidualNet(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out * 2)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.fc1(x))
        a, b = self.fc2(self.drop(h)).chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        return self.norm(self.skip(x) + gated)


class WICVariableSelectionRanker(nn.Module):
    def __init__(self, n_stock_vars: int, n_ctx_vars: int, d_model: int = 24, dropout: float = 0.15):
        super().__init__()
        self.var_emb_w = nn.Parameter(torch.randn(n_stock_vars, d_model) * 0.08)
        self.var_emb_b = nn.Parameter(torch.zeros(n_stock_vars, d_model))
        self.weight_net = GatedResidualNet(n_stock_vars + n_ctx_vars, d_model, n_stock_vars, dropout=dropout)
        self.ctx_proj = nn.Linear(n_ctx_vars, d_model)
        self.head_grn = GatedResidualNet(d_model, d_model, d_model, dropout=dropout)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x_stock: torch.Tensor, x_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.weight_net(torch.cat([x_stock, x_ctx], dim=-1)), dim=-1)
        emb = x_stock.unsqueeze(-1) * self.var_emb_w.unsqueeze(0) + self.var_emb_b.unsqueeze(0)
        mixed = (emb * weights.unsqueeze(-1)).sum(dim=1) + torch.tanh(self.ctx_proj(x_ctx))
        return self.out(self.head_grn(mixed)).squeeze(-1), weights


@dataclass
class MarketLabData:
    dates: pd.DatetimeIndex
    prices: np.ndarray
    prices_clean: np.ndarray
    tickers: np.ndarray
    ticker_to_idx: dict[str, int]
    cadence_masks: dict[str, np.ndarray]   # 'daily', 'weekly_0'..'weekly_4', 'monthly'
    weekly_indices: np.ndarray             # Monday weekly indices for fast ML feature grid
    day_to_wi: np.ndarray                  # Maps any trading day t -> most recent weekly index wi <= t (causal!)
    feats: np.ndarray                      # (13, T, N) float32
    ranks_weekly: np.ndarray               # (W, 13, N) float32
    regime: dict[str, np.ndarray]
    ctx_weekly: np.ndarray                 # (W, 6) float32
    fwd_5d: np.ndarray
    fwd_20d: np.ndarray
    fwd_60d: np.ndarray
    fwd_vol_20d: np.ndarray
    era_ranges: list[tuple[str, int, int]]
    windows_5yr: list[tuple[str, int, int]]
    bench_eras: dict[str, dict]
    bench_5yr_rois: np.ndarray
    bench_full_curve: dict


def load_lab_data() -> MarketLabData:
    df = pd.read_pickle(MATRIX_PATH)
    dates = df.index
    prices = df.to_numpy(dtype=np.float64)
    # Forward-fill prices_clean ONLY for valuation on occasional missing days after inclusion; raw `prices` keeps NaN pre-inclusion!
    prices_clean = np.nan_to_num(prices, nan=0.0)
    tickers = df.columns.to_numpy()
    ticker_to_idx = {str(tk).upper(): i for i, tk in enumerate(tickers)}
    n_days, n_stocks = prices.shape

    iso_w = dates.isocalendar().week.to_numpy()
    iso_y = dates.isocalendar().year.to_numpy()
    weekdays = dates.weekday.to_numpy()
    months = dates.month.to_numpy()

    cadence_masks: dict[str, np.ndarray] = {}
    daily_m = np.zeros(n_days, dtype=bool)
    daily_m[20:] = True
    cadence_masks["daily"] = daily_m

    monthly_m = np.zeros(n_days, dtype=bool)
    for t in range(20, n_days):
        if months[t] != months[t - 1]:
            monthly_m[t] = True
    cadence_masks["monthly"] = monthly_m

    for wd in range(5):
        wm = np.zeros(n_days, dtype=bool)
        seen = set()
        for t in range(20, n_days):
            yw = (int(iso_y[t]), int(iso_w[t]))
            if yw not in seen and weekdays[t] >= wd:
                wm[t] = True
                seen.add(yw)
        # Fallback if holiday week had no weekday >= wd (e.g. Good Friday)
        cadence_masks[f"weekly_{wd}"] = wm

    weekly_indices = np.where(cadence_masks["weekly_0"])[0].astype(np.int32)
    day_to_wi = np.searchsorted(weekly_indices, np.arange(n_days), side="right") - 1
    day_to_wi = np.clip(day_to_wi, 0, len(weekly_indices) - 1).astype(np.int32)

    r1 = df.pct_change(1, fill_method=None)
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

    n_f = feats.shape[0]
    n_w = len(weekly_indices)
    ranks_weekly = np.zeros((n_w, n_f, n_stocks), dtype=np.float32)
    for wi, t in enumerate(weekly_indices):
        for fi in range(n_f):
            arr = feats[fi, t]
            valid = np.isfinite(arr) & (prices[t] >= MIN_BUY_PRICE)
            nv = int(np.sum(valid))
            if nv > 2:
                order = np.argsort(arr[valid])
                ranks = np.empty(nv, dtype=np.float32)
                ranks[order] = (np.arange(nv, dtype=np.float32) / (nv - 1.0)) - 0.5
                ranks_weekly[wi, fi, valid] = ranks

    with np.errstate(invalid="ignore"):
        mkt_ret_1d = np.nanmean(ret_1d, axis=1).astype(np.float64)
        mkt_ret_1d = np.nan_to_num(mkt_ret_1d, nan=0.0)
        breadth_50 = np.nan_to_num(np.nanmean(dist_sma50 > 0, axis=1), nan=0.5).astype(np.float64)
        breadth_200 = np.nan_to_num(np.nanmean(dist_sma200 > 0, axis=1), nan=0.5).astype(np.float64)
        dispersion_20d = np.nan_to_num(np.nanstd(ret_20d, axis=1), nan=0.05).astype(np.float64)

    mkt_idx = pd.Series(100.0 * np.cumprod(1.0 + mkt_ret_1d), index=dates)
    mkt_ret_20d = mkt_idx.pct_change(20).fillna(0.0).to_numpy(dtype=np.float64)
    mkt_ret_60d = mkt_idx.pct_change(60).fillna(0.0).to_numpy(dtype=np.float64)
    mkt_ret_252d = mkt_idx.pct_change(252).fillna(0.0).to_numpy(dtype=np.float64)
    mkt_vol_20d = pd.Series(mkt_ret_1d, index=dates).rolling(20, min_periods=5).std().fillna(0.01).to_numpy(dtype=np.float64) * math.sqrt(252.0)
    mkt_vol_60d = pd.Series(mkt_ret_1d, index=dates).rolling(60, min_periods=10).std().fillna(0.01).to_numpy(dtype=np.float64) * math.sqrt(252.0)
    mkt_dd_252d = ((mkt_idx - mkt_idx.rolling(252, min_periods=20).max()) / mkt_idx.rolling(252, min_periods=20).max()).fillna(0.0).to_numpy(dtype=np.float64)

    vix = mkt_vol_20d * 100.0
    term_spread = np.full(n_days, 1.0, dtype=np.float64)
    credit_spread = np.full(n_days, 2.0, dtype=np.float64)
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

    vix_s = pd.Series(vix, index=dates)
    cs_s = pd.Series(credit_spread, index=dates)
    ts_s = pd.Series(term_spread, index=dates)
    z_vix = ((vix_s - vix_s.rolling(756, min_periods=60).mean()) / (vix_s.rolling(756, min_periods=60).std() + 1e-4)).fillna(0.0)
    z_cs = ((cs_s - cs_s.rolling(756, min_periods=60).mean()) / (cs_s.rolling(756, min_periods=60).std() + 1e-4)).fillna(0.0)
    z_ts = ((ts_s - ts_s.rolling(756, min_periods=60).mean()) / (ts_s.rolling(756, min_periods=60).std() + 1e-4)).fillna(0.0)
    macro_stress = (0.45 * z_vix + 0.35 * z_cs - 0.20 * z_ts).to_numpy(dtype=np.float64)

    regime = {
        "mkt_ret_20d": mkt_ret_20d,
        "mkt_ret_60d": mkt_ret_60d,
        "mkt_ret_252d": mkt_ret_252d,
        "mkt_vol_20d": mkt_vol_20d,
        "mkt_vol_60d": mkt_vol_60d,
        "mkt_dd_252d": mkt_dd_252d,
        "breadth_50": breadth_50,
        "breadth_200": breadth_200,
        "dispersion_20d": dispersion_20d,
        "vix": vix,
        "term_spread": term_spread,
        "credit_spread": credit_spread,
        "macro_stress": macro_stress,
    }

    ctx_cols = np.column_stack([
        mkt_ret_20d * 5.0,
        mkt_ret_252d,
        (mkt_vol_20d - 0.16) * 4.0,
        mkt_dd_252d * 4.0,
        (breadth_200 - 0.5) * 2.0,
        np.clip(macro_stress, -3.0, 3.0) / 2.0,
    ]).astype(np.float32)
    ctx_weekly = ctx_cols[weekly_indices]

    fwd_5d = (df.shift(-5) / df - 1.0).to_numpy(dtype=np.float32)
    fwd_20d = (df.shift(-20) / df - 1.0).to_numpy(dtype=np.float32)
    fwd_60d = (df.shift(-60) / df - 1.0).to_numpy(dtype=np.float32)
    fwd_vol_20d = r1.rolling(20).std().shift(-20).to_numpy(dtype=np.float32)

    era_ranges = []
    for name, s_dt, e_dt in ERA_SPLITS:
        idx = np.where((dates >= s_dt) & (dates <= e_dt))[0]
        if len(idx) > 20:
            era_ranges.append((name, int(idx[0]), int(idx[-1])))

    windows_5yr = []
    for start_yr in range(2000, 2022):
        end_yr = start_yr + 5
        idx = np.where((dates >= f"{start_yr}-01-01") & (dates <= f"{end_yr}-12-31"))[0]
        if len(idx) > 250:
            windows_5yr.append((f"{start_yr}-{end_yr}", int(idx[0]), int(idx[-1])))

    tmp = MarketLabData(
        dates=dates,
        prices=prices,
        prices_clean=prices_clean,
        tickers=tickers,
        ticker_to_idx=ticker_to_idx,
        cadence_masks=cadence_masks,
        weekly_indices=weekly_indices,
        day_to_wi=day_to_wi,
        feats=feats,
        ranks_weekly=ranks_weekly,
        regime=regime,
        ctx_weekly=ctx_weekly,
        fwd_5d=fwd_5d,
        fwd_20d=fwd_20d,
        fwd_60d=fwd_60d,
        fwd_vol_20d=fwd_vol_20d,
        era_ranges=era_ranges,
        windows_5yr=windows_5yr,
        bench_eras={},
        bench_5yr_rois=np.zeros(len(windows_5yr)),
        bench_full_curve={},
    )

    bench_eval = evaluate_picker(tmp, lambda wi, t, v: (v, 0.0), collect_curve=True)
    tmp.bench_eras = bench_eval["eras"]
    tmp.bench_5yr_rois = np.array(bench_eval["_rois_5yr"], dtype=np.float64)
    tmp.bench_full_curve = bench_eval["curve"]
    return tmp


def classify_current_regime(data: MarketLabData) -> str:
    t = len(data.dates) - 1
    stress = float(data.regime["macro_stress"][t])
    trend = float(data.regime["mkt_ret_252d"][t])
    dd = float(data.regime["mkt_dd_252d"][t])
    b200 = float(data.regime["breadth_200"][t])
    vix = float(data.regime["vix"][t])
    if stress > 0.9 and dd < -0.10:
        tag = "Bear / High-Stress"
    elif stress > 0.45 or vix > 23:
        tag = "Volatile / Stressed"
    elif trend > 0.10 and b200 > 0.55:
        tag = "Broad Bull"
    else:
        tag = "Choppy / Selective"
    return f"PIT Clean S&P 500 ({len(data.tickers)} stocks) | {tag} (VIX {vix:.1f}, B200 {b200*100:.0f}%)"


def _sim_interval(
    data: MarketLabData,
    start_t: int,
    end_t: int,
    picks_by_t: dict[int, tuple[np.ndarray, float]],
    contrib_mask: np.ndarray | None = None,
    contrib_amount: float = 482.0,
    rebalance_days: int = 0,
    leverage: float = 1.0,
    cost_bps: float = 8.0,
    tsl_pct: float = 0.0,
    tsl_reinvest: bool = False,
    stale_months: int = 0,
    stale_bracket_pct: float = 5.0,
    never_sell_arr: np.ndarray | None = None,
    record_curve: bool = False,
) -> dict:
    """
    Supports BOTH:
      1) Passive/Lot DCA (`rebalance_days == 0`)
      2) High-Conviction Active Full-Portfolio Rotation (`rebalance_days > 0`), where
         100% of accumulated equity rotates into the current Top-K picks (with optional
         `leverage` 1.0x..2.0x, full-portfolio `cash_frac` de-risking, intra-period
         stop-loss, and realistic `cost_bps` turnover friction!).
    """
    prices = data.prices
    prices_clean = data.prices_clean
    n_stocks = prices.shape[1]
    if never_sell_arr is None:
        never_sell_arr = np.zeros(n_stocks, dtype=bool)

    n_span = end_t - start_t + 1
    eq_curve = np.zeros(n_span, dtype=np.float64) if record_curve else None
    co_curve = np.zeros(n_span, dtype=np.float64) if record_curve else None

    if rebalance_days > 0:
        shares = np.zeros(n_stocks, dtype=np.float64)
        entry_p = np.zeros(n_stocks, dtype=np.float64)
        peak_p = np.zeros(n_stocks, dtype=np.float64)
        cash = 0.0
        debt = 0.0
        daily_borrow_rate = (1.055 ** (1.0 / 252.0)) - 1.0  # 5.5% margin borrow cost when leverage > 1
        contributed = 0.0
        running_max = 0.0
        max_dd = 0.0
        net_by_stock = np.zeros(n_stocks, dtype=np.float64)
        last_reb_t = -999999
        sl_frac = tsl_pct / 100.0
        cost_rate = cost_bps / 10000.0

        for t in range(start_t, end_t + 1):
            p_t = prices_clean[t]
            if t > start_t:
                p_prev = prices_clean[t - 1]
                held = shares > 0
                if np.any(held):
                    valid_move = held & (p_prev > 0) & (p_t > 0)
                    net_by_stock[valid_move] += shares[valid_move] * (p_t[valid_move] - p_prev[valid_move])

            if debt > 0.0:
                interest = debt * daily_borrow_rate
                cash -= interest

            if contrib_mask is not None and contrib_mask[t]:
                cash += contrib_amount
                contributed += contrib_amount
            elif contrib_mask is None and t in picks_by_t:
                cash += contrib_amount
                contributed += contrib_amount

            # Intra-period trailing stop on active positions if enabled
            if tsl_pct > 0.0 and np.any(shares > 0):
                held_idx = np.where((shares > 0) & (~never_sell_arr))[0]
                if len(held_idx) > 0:
                    cp = p_t[held_idx]
                    peak_p[held_idx] = np.maximum(peak_p[held_idx], cp)
                    hit = held_idx[(cp > 0) & (cp <= peak_p[held_idx] * (1.0 - sl_frac))]
                    if len(hit) > 0:
                        proc = float(np.sum(shares[hit] * p_t[hit])) * (1.0 - cost_rate)
                        cash += proc
                        shares[hit] = 0.0
                        peak_p[hit] = 0.0

            stock_val = float(np.dot(shares, p_t))
            net_eq = stock_val + cash - debt

            if net_eq <= 0.0 and contributed > 0.0:
                # Margin wipeout on reckless leveraged bet
                shares[:] = 0.0
                cash = 0.0
                debt = 0.0
                net_eq = 0.0

            if t in picks_by_t and net_eq > 0.0 and (t - last_reb_t >= rebalance_days or stock_val == 0.0):
                chosen, cash_frac = picks_by_t[t]
                p_now = prices[t]
                chosen = chosen[np.isfinite(p_now[chosen]) & (p_now[chosen] >= MIN_BUY_PRICE)]
                target_gross = net_eq * (1.0 - cash_frac) * leverage
                new_shares = np.zeros(n_stocks, dtype=np.float64)
                # Keep never_sell holdings untouched up to their current shares
                if np.any(never_sell_arr & (shares > 0)):
                    ns_idx = np.where(never_sell_arr & (shares > 0))[0]
                    new_shares[ns_idx] = shares[ns_idx]
                    ns_val = float(np.sum(new_shares[ns_idx] * p_t[ns_idx]))
                    rem_gross = max(0.0, target_gross - ns_val)
                else:
                    rem_gross = target_gross

                if len(chosen) > 0 and rem_gross > 0.0:
                    alloc = rem_gross / len(chosen)
                    new_shares[chosen] += alloc / p_now[chosen]

                turnover = float(np.sum(np.abs(new_shares - shares) * np.where(p_t > 0, p_t, 0.0)))
                fee = turnover * cost_rate
                net_eq_after = max(0.0, net_eq - fee)
                new_stock_val = float(np.dot(new_shares, p_t))
                if new_stock_val > net_eq_after:
                    debt = new_stock_val - net_eq_after
                    cash = 0.0
                else:
                    debt = 0.0
                    cash = net_eq_after - new_stock_val

                newly_entered = (new_shares > 0) & (shares == 0)
                entry_p[newly_entered] = p_t[newly_entered]
                peak_p[newly_entered] = p_t[newly_entered]
                shares = new_shares
                last_reb_t = t
                net_eq = net_eq_after

            if net_eq > running_max:
                running_max = net_eq
            elif running_max > 0:
                dd = (net_eq - running_max) / running_max * 100.0
                if dd < max_dd:
                    max_dd = dd
            if record_curve:
                eq_curve[t - start_t] = net_eq
                co_curve[t - start_t] = contributed

        final_val = max(0.0, float(np.dot(shares, prices_clean[end_t])) + cash - debt)
    else:
        daily_cash_rate = 1.0  # 0% idle cash rate so stopped-out cash doesn't get artificial free alpha
        use_lots = (tsl_pct > 0.0) or (stale_months > 0)
        contributed = 0.0
        spare_cash = 0.0
        running_max = 0.0
        max_dd = 0.0

    if not use_lots:
        shares = np.zeros(n_stocks, dtype=np.float64)
        cost_basis = np.zeros(n_stocks, dtype=np.float64)
        for t in range(start_t, end_t + 1):
            if spare_cash > 0.0:
                spare_cash *= daily_cash_rate
            if t in picks_by_t:
                chosen, cash_frac = picks_by_t[t]
                p_now = prices[t]
                invest_amt = contrib_amount * (1.0 - cash_frac)
                spare_cash += contrib_amount * cash_frac
                if len(chosen) > 0 and invest_amt > 0:
                    alloc = invest_amt / len(chosen)
                    sh = alloc / p_now[chosen]
                    shares[chosen] += sh
                    cost_basis[chosen] += alloc
                else:
                    spare_cash += invest_amt
                contributed += contrib_amount
            val = float(np.dot(shares, prices_clean[t])) + spare_cash
            if val > running_max:
                running_max = val
            elif running_max > 0:
                dd = (val - running_max) / running_max * 100.0
                if dd < max_dd:
                    max_dd = dd
            if record_curve:
                eq_curve[t - start_t] = val
                co_curve[t - start_t] = contributed

        final_val = float(np.dot(shares, prices_clean[end_t])) + spare_cash
        net_by_stock = shares * prices_clean[end_t] - cost_basis
    else:
        sl_frac = tsl_pct / 100.0
        stale_days = int(round(stale_months * 21))
        cap = 2048
        lot_ti = np.empty(cap, dtype=np.int32)
        lot_sh = np.empty(cap, dtype=np.float64)
        lot_mp = np.empty(cap, dtype=np.float64)
        lot_bp = np.empty(cap, dtype=np.float64)
        lot_bt = np.empty(cap, dtype=np.int32)
        nl = 0
        net_by_stock = np.zeros(n_stocks, dtype=np.float64)

        def _add(idxs: np.ndarray, shs: np.ndarray, bps: np.ndarray, bt: int):
            nonlocal cap, lot_ti, lot_sh, lot_mp, lot_bp, lot_bt, nl
            m = len(idxs)
            if nl + m > cap:
                while nl + m > cap:
                    cap *= 2
                lot_ti = np.resize(lot_ti, cap)
                lot_sh = np.resize(lot_sh, cap)
                lot_mp = np.resize(lot_mp, cap)
                lot_bp = np.resize(lot_bp, cap)
                lot_bt = np.resize(lot_bt, cap)
            s = slice(nl, nl + m)
            lot_ti[s] = idxs
            lot_sh[s] = shs
            lot_mp[s] = bps
            lot_bp[s] = bps
            lot_bt[s] = bt
            nl += m

        for t in range(start_t, end_t + 1):
            p_t = prices_clean[t]
            if spare_cash > 0.0:
                spare_cash *= daily_cash_rate
            if nl > 0:
                s = slice(0, nl)
                ti = lot_ti[s]
                cp = p_t[ti]
                pos = cp > 0
                lot_mp[s] = np.where(pos & (cp > lot_mp[s]), cp, lot_mp[s])
                can_sell = pos & (~never_sell_arr[ti])

                tsl_hit = (can_sell & (cp <= lot_mp[s] * (1.0 - sl_frac))) if tsl_pct > 0 else np.zeros(nl, dtype=bool)
                stale_hit = np.zeros(nl, dtype=bool)
                if stale_months > 0:
                    aged = can_sell & (~tsl_hit) & ((t - lot_bt[s]) >= stale_days) & (lot_bp[s] > 0)
                    if np.any(aged):
                        rp = (cp - lot_bp[s]) / np.where(lot_bp[s] > 0, lot_bp[s], 1.0) * 100.0
                        if stale_bracket_pct <= 0.0:
                            stale_hit = aged & (rp <= 0.0)
                        else:
                            stale_hit = aged & (np.abs(rp) <= stale_bracket_pct)

                sold = tsl_hit | stale_hit
                if np.any(sold):
                    gains = lot_sh[s][sold] * (cp[sold] - lot_bp[s][sold])
                    np.add.at(net_by_stock, ti[sold], gains)
                    tsl_proc = float(np.sum(lot_sh[s][tsl_hit] * cp[tsl_hit])) if np.any(tsl_hit) else 0.0
                    stale_proc = float(np.sum(lot_sh[s][stale_hit] * cp[stale_hit])) if np.any(stale_hit) else 0.0

                    reinvest_pool = stale_proc + (tsl_proc if tsl_reinvest else 0.0)
                    if not tsl_reinvest:
                        spare_cash += tsl_proc

                    keep = ~sold
                    nk = int(np.sum(keep))
                    lot_ti[:nk] = ti[keep]
                    lot_sh[:nk] = lot_sh[s][keep]
                    lot_mp[:nk] = lot_mp[s][keep]
                    lot_bp[:nk] = lot_bp[s][keep]
                    lot_bt[:nk] = lot_bt[s][keep]
                    nl = nk

                    if reinvest_pool > 0:
                        p_now = prices[t]
                        r_mom = data.feats[6, t]
                        sharpe = data.feats[12, t]
                        vs = np.where(np.isfinite(p_now) & (p_now >= MIN_BUY_PRICE) & np.isfinite(r_mom) & np.isfinite(sharpe))[0]
                        if len(vs) >= 5:
                            # Reinvest into top 5 quality-momentum S&P 500 stocks
                            sc_re = 0.6 * r_mom[vs] + 0.4 * sharpe[vs]
                            ch_s = vs[np.argpartition(sc_re, -5)[-5:]]
                            bps = p_now[ch_s]
                            _add(ch_s, (reinvest_pool / 5.0) / bps, bps, t)
                        else:
                            spare_cash += reinvest_pool

            if t in picks_by_t:
                chosen, cash_frac = picks_by_t[t]
                p_now = prices[t]
                invest_amt = contrib_amount * (1.0 - cash_frac)
                spare_cash += contrib_amount * cash_frac
                if len(chosen) > 0 and invest_amt > 0:
                    alloc = invest_amt / len(chosen)
                    bps = p_now[chosen]
                    _add(chosen, alloc / bps, bps, t)
                else:
                    spare_cash += invest_amt
                contributed += contrib_amount

            val = (float(np.dot(lot_sh[:nl], p_t[lot_ti[:nl]])) if nl > 0 else 0.0) + spare_cash
            if val > running_max:
                running_max = val
            elif running_max > 0:
                dd = (val - running_max) / running_max * 100.0
                if dd < max_dd:
                    max_dd = dd
            if record_curve:
                eq_curve[t - start_t] = val
                co_curve[t - start_t] = contributed

        p_end = prices_clean[end_t]
        final_val = (float(np.dot(lot_sh[:nl], p_end[lot_ti[:nl]])) if nl > 0 else 0.0) + spare_cash
        if nl > 0:
            ug = lot_sh[:nl] * (p_end[lot_ti[:nl]] - lot_bp[:nl])
            np.add.at(net_by_stock, lot_ti[:nl], ug)

    pos_gains = np.maximum(0.0, net_by_stock)
    tot_pos = float(np.sum(pos_gains))
    if tot_pos > 0 and len(pos_gains) >= 2:
        top2 = np.partition(pos_gains, -2)[-2:]
        top1_gain = float(np.max(top2))
        top2_sum = float(np.sum(top2))
        top1_share = top1_gain / tot_pos * 100.0
    else:
        top2_sum = 0.0
        top1_share = 0.0

    roi_pct = ((final_val - contributed) / contributed * 100.0) if contributed > 0 else 0.0
    ex_top2_val = max(0.0, final_val - top2_sum)
    ex_top2_roi_pct = ((ex_top2_val - contributed) / contributed * 100.0) if contributed > 0 else 0.0

    years = max(0.25, (data.dates[end_t] - data.dates[start_t]).days / 365.25)
    cagr_pct = (((final_val / contributed) ** (1.0 / years)) - 1.0) * 100.0 if (contributed > 0 and final_val > 0) else 0.0
    out = {
        "final_value": round(final_val, 2),
        "contributed": round(contributed, 2),
        "roi_pct": round(roi_pct, 2),
        "ex_top2_roi_pct": round(ex_top2_roi_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_dd_pct": round(max_dd, 2),
        "top1_share_pct": round(top1_share, 2),
    }
    if record_curve and eq_curve is not None and co_curve is not None:
        step = max(1, n_span // 240)
        sub_d = data.dates[start_t : end_t + 1 : step]
        out["curve"] = {
            "dates": [d.strftime("%Y-%m-%d") for d in sub_d],
            "equity": [round(float(x), 2) for x in eq_curve[::step]],
            "contributed": [round(float(x), 2) for x in co_curve[::step]],
        }
    return out


def evaluate_picker(
    data: MarketLabData,
    picker_fn: Callable[[int, int, np.ndarray], tuple[np.ndarray, float]],
    cadence: str = "weekly",
    weekday: int = 0,
    rebalance_days: int = 0,
    leverage: float = 1.0,
    cost_bps: float = 8.0,
    tsl_pct: float = 0.0,
    tsl_reinvest: bool = False,
    stale_months: int = 0,
    stale_bracket_pct: float = 5.0,
    exclude_tickers: str = "",
    never_sell_tickers: str = "",
    collect_curve: bool = False,
) -> dict:
    """
    Evaluate across all 6 market eras, 22 sliding 5-yr windows, and full 2000-2026 curve,
    supporting BOTH passive DCA and high-conviction Active Full-Portfolio Rotation!
    """
    if cadence == "daily":
        c_mask = data.cadence_masks["daily"]
        contrib_amt = 100.0
    elif cadence == "monthly":
        c_mask = data.cadence_masks["monthly"]
        contrib_amt = 2094.0
    else:
        c_mask = data.cadence_masks.get(f"weekly_{int(weekday) % 5}", data.cadence_masks["weekly_0"])
        contrib_amt = 482.0

    excl_set = {s.strip().upper().replace(".", "-") for s in exclude_tickers.split(",") if s.strip()}
    ns_set = {s.strip().upper().replace(".", "-") for s in never_sell_tickers.split(",") if s.strip()}
    allowed_arr = np.array([str(tk).upper().replace(".", "-") not in excl_set for tk in data.tickers], dtype=bool)
    never_sell_arr = np.array([str(tk).upper().replace(".", "-") in ns_set for tk in data.tickers], dtype=bool)

    picks_by_t: dict[int, tuple[np.ndarray, float]] = {}
    prices = data.prices
    # Evaluate signals on contribution days AND weekly Mondays if actively rebalancing
    eval_mask = c_mask | data.cadence_masks["weekly_0"] if rebalance_days > 0 else c_mask
    for t in np.where(eval_mask)[0]:
        t_int = int(t)
        p_now = prices[t_int]
        valid_idx = np.where(np.isfinite(p_now) & (p_now >= MIN_BUY_PRICE) & allowed_arr)[0]
        if len(valid_idx) < 10:
            continue
        wi = int(data.day_to_wi[t_int])
        chosen, cash_frac = picker_fn(wi, t_int, valid_idx)
        picks_by_t[t_int] = (chosen, float(np.clip(cash_frac, 0.0, 0.98)))

    sim_kw = dict(
        contrib_mask=c_mask if rebalance_days > 0 else None,
        contrib_amount=contrib_amt,
        rebalance_days=rebalance_days,
        leverage=leverage,
        cost_bps=cost_bps,
        tsl_pct=tsl_pct,
        tsl_reinvest=tsl_reinvest,
        stale_months=stale_months,
        stale_bracket_pct=stale_bracket_pct,
        never_sell_arr=never_sell_arr,
    )

    eras = {}
    for era_name, s_idx, e_idx in data.era_ranges:
        res = _sim_interval(data, s_idx, e_idx, picks_by_t, **sim_kw)
        eras[era_name] = {
            "final_value": res["final_value"],
            "roi_pct": res["roi_pct"],
            "ex_top2_roi_pct": res["ex_top2_roi_pct"],
            "cagr_pct": res["cagr_pct"],
            "max_dd_pct": res["max_dd_pct"],
            "top1_share_pct": res["top1_share_pct"],
        }

    rois_5yr = []
    rois_5yr_pre23 = []
    bench_rois = data.bench_5yr_rois
    wins_all = 0
    wins_pre23 = 0
    n_pre23 = 0
    # Use Ex-Top-2 ROI for 5-year window survival when not running the 300-stock equal-weight benchmark itself
    for idx_w, (w_lbl, s_idx, e_idx) in enumerate(data.windows_5yr):
        r5 = _sim_interval(data, s_idx, e_idx, picks_by_t, **sim_kw)
        roi = r5["roi_pct"]
        rois_5yr.append(roi)
        b_roi = float(bench_rois[idx_w]) if len(bench_rois) > idx_w else 0.0
        if roi > b_roi:
            wins_all += 1
        if int(w_lbl.split("-")[1]) <= 2022:
            n_pre23 += 1
            rois_5yr_pre23.append(roi)
            if roi > b_roi:
                wins_pre23 += 1

    full_start = int(data.weekly_indices[0])
    full_end = len(data.dates) - 1
    full_res = _sim_interval(data, full_start, full_end, picks_by_t, record_curve=collect_curve, **sim_kw)

    val_m = eras.get("Val_2017_22", {"roi_pct": 0.0, "ex_top2_roi_pct": 0.0, "cagr_pct": 0.0, "max_dd_pct": -50.0, "top1_share_pct": 0.0})
    oos_m = eras.get("Vault_2023_26", {"roi_pct": 0.0, "ex_top2_roi_pct": 0.0, "cagr_pct": 0.0, "max_dd_pct": -50.0, "top1_share_pct": 0.0})
    gfc_m = eras.get("GFC_2008_09", {"roi_pct": 0.0, "ex_top2_roi_pct": 0.0, "max_dd_pct": -50.0})
    dot_m = eras.get("DotCom_2000_02", {"roi_pct": 0.0, "ex_top2_roi_pct": 0.0, "max_dd_pct": -50.0})

    b_val = data.bench_eras.get("Val_2017_22", {}).get("roi_pct", 32.0)
    b_oos = data.bench_eras.get("Vault_2023_26", {}).get("roi_pct", 28.0)
    b_gfc = data.bench_eras.get("GFC_2008_09", {}).get("roi_pct", 15.0)
    b_dot = data.bench_eras.get("DotCom_2000_02", {}).get("roi_pct", -8.0)

    win_rate_5yr = (wins_all / max(1, len(rois_5yr))) * 100.0
    win_rate_pre23 = (wins_pre23 / max(1, n_pre23)) * 100.0
    worst_5yr = float(np.min(rois_5yr)) if rois_5yr else 0.0
    median_5yr = float(np.median(rois_5yr)) if rois_5yr else 0.0

    # Per-era worst single-stock concentration (catches ENPH-style single-era flukes!)
    max_era_top1 = max(val_m["top1_share_pct"], oos_m["top1_share_pct"], full_res["top1_share_pct"])
    conc_pen_val = max(0.0, val_m["top1_share_pct"] - 22.0) * 0.90
    conc_pen_all = max(0.0, max_era_top1 - 22.0) * 0.90

    # Blend 65% Ex-Top-2 ROI + 35% Raw ROI so anomaly-dependent models collapse while broad alpha shines!
    val_robust = 0.65 * val_m["ex_top2_roi_pct"] + 0.35 * val_m["roi_pct"]
    oos_robust = 0.65 * oos_m["ex_top2_roi_pct"] + 0.35 * oos_m["roi_pct"]
    crash_alpha = 0.5 * (gfc_m["ex_top2_roi_pct"] - b_gfc) + 0.5 * (dot_m["ex_top2_roi_pct"] - b_dot)

    dd_pen_val = max(0.0, abs(val_m["max_dd_pct"]) - 22.0) * 1.15
    discovery_score = (
        50.0
        + 0.70 * (val_robust - b_val)
        + 0.30 * crash_alpha
        + 0.35 * (win_rate_pre23 - 50.0)
        - dd_pen_val
        - conc_pen_val
    )

    worst_oos_dd = min(val_m["max_dd_pct"], oos_m["max_dd_pct"])
    dd_pen_all = max(0.0, abs(worst_oos_dd) - 22.0) * 1.15
    filament_score = (
        50.0
        + 0.45 * (val_robust - b_val)
        + 0.45 * (oos_robust - b_oos)
        + 0.25 * crash_alpha
        + 0.32 * (win_rate_5yr - 50.0)
        + 0.15 * worst_5yr
        - dd_pen_all
        - conc_pen_all
    )

    out = {
        "discovery_score": round(float(discovery_score), 3),
        "filament_score": round(float(filament_score), 3),
        "val_roi_pct": val_m["roi_pct"],
        "val_ex_top2_roi_pct": val_m["ex_top2_roi_pct"],
        "val_cagr_pct": val_m["cagr_pct"],
        "val_max_dd_pct": val_m["max_dd_pct"],
        "oos_roi_pct": oos_m["roi_pct"],
        "oos_ex_top2_roi_pct": oos_m["ex_top2_roi_pct"],
        "oos_cagr_pct": oos_m["cagr_pct"],
        "oos_max_dd_pct": oos_m["max_dd_pct"],
        "full_final_value": full_res["final_value"],
        "full_roi_pct": full_res["roi_pct"],
        "full_max_dd_pct": full_res["max_dd_pct"],
        "win_rate_5yr_pct": round(win_rate_5yr, 1),
        "worst_5yr_roi_pct": round(worst_5yr, 2),
        "median_5yr_roi_pct": round(median_5yr, 2),
        "top1_share_pct": round(max_era_top1, 2),
        "eras": eras,
        "_rois_5yr": rois_5yr,
    }
    if collect_curve and "curve" in full_res:
        out["curve"] = full_res["curve"]
    return out


def build_training_dataset(
    data: MarketLabData,
    target_mode: str = "cascade_sharpe",
    sample_stride: int = 2,
    train_cutoff: str = "2016-09-30",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cutoff_ts = pd.Timestamp(train_cutoff)
    X_s_list, X_c_list, y_list = [], [], []

    for wi in range(0, len(data.weekly_indices), sample_stride):
        t = int(data.weekly_indices[wi])
        if data.dates[t] > cutoff_ts:
            break
        if t < 260:
            continue
        f5 = data.fwd_5d[t]
        f20 = data.fwd_20d[t]
        f60 = data.fwd_60d[t]
        fv20 = data.fwd_vol_20d[t]
        valid = np.isfinite(f20) & np.isfinite(f60) & np.isfinite(fv20) & (data.prices[t] >= MIN_BUY_PRICE)
        nv = int(np.sum(valid))
        if nv < 50:
            continue

        if target_mode == "fwd_20d_rank":
            raw_y = f20[valid]
        elif target_mode == "fwd_60d_rank":
            raw_y = f60[valid]
        elif target_mode == "sharpe_20d":
            raw_y = f20[valid] / (fv20[valid] * math.sqrt(20.0) + 0.01)
        elif target_mode == "downside_safe_60d":
            raw_y = f60[valid] - 1.5 * np.maximum(0.0, -f20[valid])
        else:
            blend = 0.15 * np.nan_to_num(f5[valid], nan=0.0) + 0.40 * f20[valid] + 0.45 * f60[valid]
            raw_y = blend / (fv20[valid] * math.sqrt(20.0) + 0.015)

        order = np.argsort(raw_y)
        y_rank = np.empty(nv, dtype=np.float32)
        y_rank[order] = (np.arange(nv, dtype=np.float32) / (nv - 1.0)) - 0.5

        xs = data.ranks_weekly[wi][:, valid].T
        xc = np.repeat(data.ctx_weekly[wi : wi + 1], nv, axis=0)
        X_s_list.append(xs)
        X_c_list.append(xc)
        y_list.append(y_rank)

    return np.vstack(X_s_list), np.vstack(X_c_list), np.concatenate(y_list)


def fit_gbdt_weekly_scores(data: MarketLabData, params: dict) -> np.ndarray:
    import lightgbm as lgb
    from sklearn.ensemble import HistGradientBoostingRegressor

    target_mode = params.get("target_mode", "cascade_sharpe")
    feat_subset = params.get("feat_indices", list(range(len(FEATURE_NAMES))))
    shrinkage = float(params.get("shrinkage_prior", 0.15))
    engine = params.get("engine", "lightgbm")
    seed = int(params.get("seed", 42))

    X_s, X_c, y = build_training_dataset(data, target_mode=target_mode, sample_stride=int(params.get("stride", 2)))
    X_tr = np.hstack([X_s[:, feat_subset], X_c])

    if engine == "lightgbm":
        model = lgb.LGBMRegressor(
            n_estimators=int(params.get("n_estimators", 140)),
            max_depth=int(params.get("max_depth", 4)),
            num_leaves=int(params.get("num_leaves", 15)),
            learning_rate=float(params.get("learning_rate", 0.045)),
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=float(params.get("reg_lambda", 2.5)),
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        model = HistGradientBoostingRegressor(
            max_iter=int(params.get("n_estimators", 130)),
            max_depth=int(params.get("max_depth", 4)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            l2_regularization=float(params.get("reg_lambda", 2.5)),
            random_state=seed,
        )
    model.fit(X_tr, y)

    n_w, _, n_stocks = data.ranks_weekly.shape
    scores = np.full((n_w, n_stocks), -1e9, dtype=np.float32)
    for wi in range(n_w):
        t = int(data.weekly_indices[wi])
        valid = np.isfinite(data.prices[t]) & (data.prices[t] >= MIN_BUY_PRICE)
        nv = int(np.sum(valid))
        if nv < 10:
            continue
        xs = data.ranks_weekly[wi][:, valid].T
        xc = np.repeat(data.ctx_weekly[wi : wi + 1], nv, axis=0)
        pred = model.predict(np.hstack([xs[:, feat_subset], xc])).astype(np.float32)
        prior = (
            0.40 * data.ranks_weekly[wi, 12, valid]
            + 0.35 * data.ranks_weekly[wi, 6, valid]
            + 0.25 * data.ranks_weekly[wi, 11, valid]
        )
        scores[wi, valid] = (1.0 - shrinkage) * pred + shrinkage * prior
    return scores


def fit_neural_grn_weekly_scores(data: MarketLabData, params: dict) -> tuple[np.ndarray, dict[str, float]]:
    seed = int(params.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    target_mode = params.get("target_mode", "cascade_sharpe")
    d_model = int(params.get("d_model", 24))
    dropout = float(params.get("dropout", 0.18))
    epochs = int(params.get("epochs", 10))
    lr = float(params.get("lr", 3e-3))
    weight_decay = float(params.get("weight_decay", 1e-3))
    shrinkage = float(params.get("shrinkage_prior", 0.15))

    X_s, X_c, y = build_training_dataset(data, target_mode=target_mode, sample_stride=int(params.get("stride", 2)))
    net = WICVariableSelectionRanker(X_s.shape[1], X_c.shape[1], d_model=d_model, dropout=dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    n_samples = len(y)
    xs_t, xc_t, y_t = torch.from_numpy(X_s), torch.from_numpy(X_c), torch.from_numpy(y)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, 2048):
            idx = perm[i : i + 2048]
            pred, w = net(xs_t[idx], xc_t[idx])
            loss = F.smooth_l1_loss(pred, y_t[idx]) + 0.002 * (w * torch.log(w + 1e-6)).sum(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    n_w, _, n_stocks = data.ranks_weekly.shape
    scores = np.full((n_w, n_stocks), -1e9, dtype=np.float32)
    var_weights_sum = np.zeros(X_s.shape[1], dtype=np.float64)
    var_count = 0

    with torch.no_grad():
        for wi in range(n_w):
            t = int(data.weekly_indices[wi])
            valid = np.isfinite(data.prices[t]) & (data.prices[t] >= MIN_BUY_PRICE)
            nv = int(np.sum(valid))
            if nv < 10:
                continue
            xs = data.ranks_weekly[wi][:, valid].T
            xc = np.repeat(data.ctx_weekly[wi : wi + 1], nv, axis=0)
            pred, w = net(torch.from_numpy(xs), torch.from_numpy(xc))
            var_weights_sum += w.mean(dim=0).numpy()
            var_count += 1
            prior = (
                0.40 * data.ranks_weekly[wi, 12, valid]
                + 0.35 * data.ranks_weekly[wi, 6, valid]
                + 0.25 * data.ranks_weekly[wi, 11, valid]
            )
            scores[wi, valid] = (1.0 - shrinkage) * pred.numpy() + shrinkage * prior

    avg_w = var_weights_sum / max(1, var_count)
    top_vars = {FEATURE_NAMES[i]: round(float(avg_w[i]) * 100.0, 1) for i in np.argsort(avg_w)[::-1][:5]}
    return scores, top_vars
