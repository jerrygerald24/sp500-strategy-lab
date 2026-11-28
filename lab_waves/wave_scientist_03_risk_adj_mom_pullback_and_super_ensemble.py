"""
Scientist Wave 03 — Risk-Adjusted Momentum, Secular Pullback Timing & Super-Ensembles.

Scientist Audit at Sim #341 (Iteration 2):
1. Sci02 swept 14 of the Top 15 spots overall!
   - New #1 Champion: Sim #151 ('Sci02: 12-1 Mom Top-4 + 9m WideStale(±20%)') reached
     Score 209.16 (Val +442.1%, Vault +68.6%), and Sim #146 hit +69.9% Vault ROI!
   - Neural+LGBM Tail Fusions (#158, #160, #157) scored 180.4–184.3 with 95.5%–100.0%
     win rates across all 22 sliding 5-year windows!
2. Diagnosis of Remaining Weakness:
   - Every Top-15 model still suffers a -50% to -52% Max Drawdown during COVID 2020 / 2022
     because raw 12-1 Momentum loads into parabolic high-beta flyers right before regime breaks.
   - Trailing Stop-Loss hurt long-term ROI because exited cash stayed in 3% spare_cash permanently.

New Hypotheses in Scientist Wave 03 (20 Experiments):
A) Risk-Adjusted ("Smooth") Compounder Momentum: ranking by `mom_12_1 / vol_252d` and
   `mom_12_1 + sharpe_126d + dd_252d_resilience` so secular winners (LLY, MSFT, COST, AVGO, PGR)
   beat speculative blow-offs with shallower drawdowns, paired with WideStale (±20% to ±30%).
B) "Buy the Pullback Inside a 12-Month Uptrend": among the Top-30 secular 12-1 Momentum leaders
   above SMA200, buy the 4-5 names with the sharpest 5-day/10-day dip (`-ret_5d`), avoiding
   chasing weekly overbought spikes!
C) Multi-Horizon Neural + LightGBM + Smooth-Momentum Super-Ensembles trained strictly <=2016
   with extreme-volatility tail exclusion (dropping only the wildest 10-15% lottery stocks while
   keeping the top 85-90% of S&P 500 growth leaders!).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lab_engine import WICVariableSelectionRanker

_W3_CACHE: dict[str, np.ndarray] = {}


def _make_smooth_mom_pullback_picker(data, params: dict):
    top_n = int(params.get("top_n", 5))
    drop_wildest_pct = float(params.get("drop_wildest_pct", 0.10))
    w_mom12 = float(params.get("w_mom12", 0.55))
    w_mom6 = float(params.get("w_mom6", 0.20))
    w_sharpe = float(params.get("w_sharpe", 0.25))
    w_dur = float(params.get("w_dur", 0.15))
    pullback_bonus = float(params.get("pullback_5d_bonus", 0.0))
    top_pond = int(params.get("top_pond", 0))
    vix_cash_th = float(params.get("vix_cash_th", 999.0))
    vix_cash = float(params.get("vix_cash", 0.0))

    v252 = data.feats[8]
    d200 = data.feats[10]
    vix = data.regime["vix"]

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        cand = valid_idx
        # Require structural uptrend (above or near 200d SMA) when available
        if t >= 60:
            up = cand[np.isfinite(d200[t, cand]) & (d200[t, cand] > -0.03)]
            if len(up) >= max(top_n * 2, 20):
                cand = up

        # Trim ONLY the top 10-15% hyper-volatile lottery stocks (keeps NVDA/AVGO/LLY, drops distressed meme spikes)
        if drop_wildest_pct > 0.0 and t >= 40 and len(cand) > 30:
            keep_k = max(top_n * 2, int(len(cand) * (1.0 - drop_wildest_pct)))
            if keep_k < len(cand):
                vols = np.nan_to_num(v252[t, cand], nan=np.inf)
                cand = cand[np.argpartition(vols, keep_k)[:keep_k]]

        rk = data.ranks_weekly[wi]
        # Smooth compounder momentum score
        base_sc = (
            w_mom12 * rk[6, cand]
            + w_mom6 * rk[5, cand]
            + w_sharpe * rk[12, cand]
            + w_dur * rk[11, cand]
        )

        if top_pond > 0 and len(cand) > top_pond and pullback_bonus != 0.0:
            # Two-stage: take top `top_pond` secular momentum leaders, then buy the best 5d pullbacks among them!
            pond_idx = cand[np.argpartition(base_sc, -top_pond)[-top_pond:]]
            pb_sc = 0.55 * (w_mom12 * rk[6, pond_idx] + w_sharpe * rk[12, pond_idx]) - pullback_bonus * rk[1, pond_idx]
            k = min(top_n, len(pond_idx))
            chosen = pond_idx[np.argpartition(pb_sc, -k)[-k:]]
        else:
            tot_sc = base_sc - pullback_bonus * rk[1, cand]
            k = min(top_n, len(cand))
            chosen = cand[np.argpartition(tot_sc, -k)[-k:]]

        cf = vix_cash if vix[t] >= vix_cash_th else 0.0
        return chosen, cf

    return _picker


def _build_super_ensemble_scores(data, seed: int = 3001) -> np.ndarray:
    key = f"super_{seed}"
    if key in _W3_CACHE:
        return _W3_CACHE[key]

    cutoff_ts = pd.Timestamp("2016-09-30")
    X_s_list, X_c_list, y_list = [], [], []
    v252 = data.feats[8]

    for wi, t in enumerate(data.weekly_indices):
        t = int(t)
        if data.dates[t] > cutoff_ts:
            break
        if t < 260:
            continue
        f20 = data.fwd_20d[t]
        f60 = data.fwd_60d[t]
        fv20 = data.fwd_vol_20d[t]
        valid = np.where(np.isfinite(f20) & np.isfinite(f60) & np.isfinite(fv20) & (data.prices[t] > 0))[0]
        if len(valid) < 80:
            continue

        # Drop wildest 12% lottery stocks, then take Top-35 smooth compounders + Bottom-15 quality pullbacks
        keep_k = int(len(valid) * 0.88)
        calm_enough = valid[np.argpartition(np.nan_to_num(v252[t, valid], nan=np.inf), keep_k)[:keep_k]]
        rk = data.ranks_weekly[wi]
        comp_score = 0.55 * rk[6, calm_enough] + 0.30 * rk[12, calm_enough] + 0.15 * rk[11, calm_enough]
        pb_score = 0.60 * rk[12, calm_enough] - 0.40 * rk[1, calm_enough]
        c1 = calm_enough[np.argpartition(comp_score, -35)[-35:]]
        c2 = calm_enough[np.argpartition(pb_score, -15)[-15:]]
        cand = np.unique(np.concatenate([c1, c2]))

        xs = rk[:, cand].T
        xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)
        # Risk-aware multi-horizon target: 30% 20d + 70% 60d minus crash penalty
        raw_y = (0.30 * f20[cand] + 0.70 * f60[cand]) - 0.85 * np.maximum(0.0, -f20[cand])
        order = np.argsort(raw_y)
        yr = np.empty(len(cand), dtype=np.float32)
        yr[order] = (np.arange(len(cand), dtype=np.float32) / max(1, len(cand) - 1)) - 0.5

        X_s_list.append(xs)
        X_c_list.append(xc)
        y_list.append(yr)

    X_s = np.vstack(X_s_list)
    X_c = np.vstack(X_c_list)
    y = np.concatenate(y_list)

    gbm = lgb.LGBMRegressor(
        n_estimators=190, max_depth=4, num_leaves=15, learning_rate=0.035,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=3.5,
        random_state=seed, n_jobs=-1, verbose=-1,
    )
    gbm.fit(np.hstack([X_s, X_c]), y)

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = WICVariableSelectionRanker(X_s.shape[1], X_c.shape[1], d_model=32, dropout=0.16)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-3)
    xs_t, xc_t, y_t = torch.from_numpy(X_s), torch.from_numpy(X_c), torch.from_numpy(y)
    net.train()
    for _ in range(14):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 1024):
            idx = perm[i : i + 1024]
            pred, _ = net(xs_t[idx], xc_t[idx])
            loss = F.smooth_l1_loss(pred, y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    n_w, _, n_stocks = data.ranks_weekly.shape
    scores = np.full((n_w, n_stocks), -1e9, dtype=np.float32)
    with torch.no_grad():
        for wi, t in enumerate(data.weekly_indices):
            t = int(t)
            valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0))[0]
            if len(valid) < 40:
                continue
            keep_k = max(20, int(len(valid) * 0.88))
            calm_enough = valid[np.argpartition(np.nan_to_num(v252[t, valid], nan=np.inf), keep_k)[:keep_k]]
            rk = data.ranks_weekly[wi]
            comp_score = 0.55 * rk[6, calm_enough] + 0.30 * rk[12, calm_enough] + 0.15 * rk[11, calm_enough]
            pb_score = 0.60 * rk[12, calm_enough] - 0.40 * rk[1, calm_enough]
            k35 = min(35, len(calm_enough))
            k15 = min(15, len(calm_enough))
            cand = np.unique(np.concatenate([
                calm_enough[np.argpartition(comp_score, -k35)[-k35:]],
                calm_enough[np.argpartition(pb_score, -k15)[-k15:]],
            ]))
            xs = rk[:, cand].T
            xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)
            p_gbm = gbm.predict(np.hstack([xs, xc])).astype(np.float32)
            p_nn, _ = net(torch.from_numpy(xs), torch.from_numpy(xc))
            prior = 0.60 * rk[6, cand] + 0.25 * rk[12, cand] + 0.15 * rk[11, cand]
            scores[wi, cand] = 0.40 * p_gbm + 0.35 * p_nn.numpy() + 0.25 * prior

    _W3_CACHE[key] = scores
    return scores


def _make_super_ensemble_picker(data, params: dict):
    sc_mat = _build_super_ensemble_scores(data, int(params.get("seed", 3001)))
    top_n = int(params.get("top_n", 5))
    pb_tilt = float(params.get("pullback_tilt", 0.0))
    vix_th = float(params.get("vix_cash_th", 999.0))
    vix_cf = float(params.get("vix_cash", 0.0))
    vix = data.regime["vix"]

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        sc = sc_mat[wi, valid_idx]
        ok = sc > -1e8
        cand = valid_idx[ok] if np.any(ok) else valid_idx
        vals = sc[ok].copy() if np.any(ok) else np.zeros(len(valid_idx), dtype=np.float32)
        if pb_tilt != 0.0:
            vals = vals - pb_tilt * data.ranks_weekly[wi, 1, cand]
        k = min(top_n, len(cand))
        cf = vix_cf if vix[t] >= vix_th else 0.0
        return cand[np.argpartition(vals, -k)[-k:]], cf

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # Group A: 8 Smooth Risk-Adjusted Momentum + Pullback Entry + WideStale Models
    smooth_cfgs = [
        ("SmoothMom [DropWild12%, Mom+Sharpe+Dur, k=4] + 9m Stale(±20%)", 4, 0.12, 0.60, 0.20, 0.25, 0.15, 0.0, 0, 9, 20.0, 999, 0.0),
        ("SmoothMom [DropWild15%, Mom+Sharpe+Dur, k=5] + 9m Stale(±22%)", 5, 0.15, 0.55, 0.20, 0.30, 0.20, 0.0, 0, 9, 22.0, 999, 0.0),
        ("SmoothMom [DropWild10%, PureMom+Sharpe, k=4] + 9m Stale(±25%)", 4, 0.10, 0.70, 0.15, 0.25, 0.05, 0.0, 0, 9, 25.0, 999, 0.0),
        ("UptrendPond30 -> Buy 5d Pullback [k=4, DropWild10%] + 9m Stale(±20%)", 4, 0.10, 0.65, 0.20, 0.25, 0.10, 0.50, 30, 9, 20.0, 999, 0.0),
        ("UptrendPond25 -> Buy 5d Pullback [k=5, DropWild12%] + 9m Stale(±22%)", 5, 0.12, 0.65, 0.20, 0.25, 0.10, 0.60, 25, 9, 22.0, 999, 0.0),
        ("UptrendPond20 -> Buy 5d Pullback [k=4, NoWildDrop] + 9m Stale(±24%)", 4, 0.0, 0.75, 0.15, 0.20, 0.0, 0.55, 20, 9, 24.0, 999, 0.0),
        ("SmoothMom [DropWild15%, k=5] + VIX>30 Cash45 + 9m Stale(±20%)", 5, 0.15, 0.60, 0.20, 0.25, 0.20, 0.15, 0, 9, 20.0, 30.0, 0.45),
        ("SmoothMom [NoWildDrop, HighMom+Pullback, k=4] + 8m Stale(±28%)", 4, 0.0, 0.80, 0.20, 0.15, 0.0, 0.20, 0, 8, 28.0, 999, 0.0),
    ]
    for title, k, dw, wm12, wm6, ws, wd, pb, pond, sm, sb, vth, vcf in smooth_cfgs:
        specs.append({
            "name": f"Sci03: {title}",
            "family": "wic_macro",
            "callable_factory": _make_smooth_mom_pullback_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "smooth_mom_pullback",
                "top_n": k,
                "drop_wildest_pct": dw,
                "w_mom12": wm12,
                "w_mom6": wm6,
                "w_sharpe": ws,
                "w_dur": wd,
                "pullback_5d_bonus": pb,
                "top_pond": pond,
                "stale_months": sm,
                "stale_bracket_pct": sb,
                "vix_cash_th": vth,
                "vix_cash": vcf,
            },
            "rationale": "Tests risk-adjusted compounder momentum + buying 5d pullbacks inside top secular uptrends + wide-bracket stale rotation.",
        })

    # Group B: 8 WIC Super-Ensembles (LightGBM + PyTorch VSN-GRN + Compounder Prior, DropWild12%)
    ens_cfgs = [
        ("SuperEnsemble [LGBM+GRN+Prior, k=4] + 9m Stale(±20%)", 4, 0.0, 9, 20.0, 999, 0.0, 3001),
        ("SuperEnsemble [LGBM+GRN+Prior, k=5] + 9m Stale(±22%)", 5, 0.0, 9, 22.0, 999, 0.0, 3001),
        ("SuperEnsemble [LGBM+GRN+Prior + PullbackTilt, k=4] + 9m Stale(±22%)", 4, 0.12, 9, 22.0, 999, 0.0, 3001),
        ("SuperEnsemble [LGBM+GRN+Prior + PullbackTilt, k=5] + 8m Stale(±20%)", 5, 0.15, 8, 20.0, 999, 0.0, 3001),
        ("SuperEnsemble [LGBM+GRN+Prior, k=6] + VIX>30 Cash40 + 9m Stale(±20%)", 6, 0.10, 9, 20.0, 30.0, 0.40, 3002),
        ("SuperEnsemble [Seed2, k=4] + 9m Stale(±26%)", 4, 0.08, 9, 26.0, 999, 0.0, 3002),
        ("SuperEnsemble [Seed2, k=5] + 10m Stale(±24%)", 5, 0.0, 10, 24.0, 999, 0.0, 3002),
        ("SuperEnsemble [Seed3, k=3 Concentrated] + 9m Stale(±22%)", 3, 0.10, 9, 22.0, 999, 0.0, 3003),
    ]
    for title, k, pbt, sm, sb, vth, vcf, sd in ens_cfgs:
        specs.append({
            "name": f"Sci03: {title}",
            "family": "ensemble",
            "callable_factory": _make_super_ensemble_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "super_ensemble_v3",
                "top_n": k,
                "pullback_tilt": pbt,
                "stale_months": sm,
                "stale_bracket_pct": sb,
                "vix_cash_th": vth,
                "vix_cash": vcf,
                "seed": sd,
            },
            "rationale": "Blends LightGBM (40%) + PyTorch VSN-GRN (35%) + WIC Compounder Prior (25%) after trimming wildest 12% lottery stocks.",
        })

    # Group C: 4 Extreme-Stale & Basket-Size Boundary Probes on 12-1 Momentum
    for k, sm, sb in [(3, 9, 22.0), (4, 8, 25.0), (4, 9, 28.0), (5, 9, 30.0)]:
        specs.append({
            "name": f"Sci03: 12-1 Mom Top-{k} + {sm}m WideStale(±{int(sb)}%)",
            "family": "heuristic",
            "params": {
                "mode": "single_feature",
                "feature": "mom_12_1",
                "feat_idx": 6,
                "sign": 1.0,
                "top_n": k,
                "low_vol_keep": 1.0,
                "min_dist_sma200": None,
                "stale_months": sm,
                "stale_bracket_pct": sb,
            },
            "rationale": f"Probes wider stale bracket (±{sb}%) and basket concentration k={k} around #151's new record.",
        })

    note = (
        "SCIENTIST WAVE 03 — AUDIT AT SIM #341:\n"
        "Sci02 swept 14 of the Top 15 overall! Sim #151 ('12-1 Mom Top-4 + 9m WideStale(±20%)') set a new record "
        "at Score 209.16 (Val +442.1%, Vault +68.6%), and Neural+LGBM Tail Fusions (#158, #157) hit 95.5%-100% 5-Yr Win Rates.\n"
        "Next target: attack the -50% COVID/2022 Max Drawdown while pushing Score > 215 by trimming ONLY the wildest 10-15% "
        "speculative lottery stocks, buying 5d pullbacks inside Top-25 secular 12m uptrends, and fusing LightGBM + PyTorch GRN + WIC Prior."
    )
    return specs, note
