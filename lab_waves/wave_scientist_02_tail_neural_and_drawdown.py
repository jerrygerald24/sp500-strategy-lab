"""
Scientist Wave 02 — Regime-Skewed Tail Ensembles & Wide-Bracket Stale Rotation.

Insights from Sims #101–#145 (Sci01):
1. Sci01 Tail-LGBM (#126, #128, #129, #130, #127) took 5 of the Top 9 spots overall
   and achieved a 100.0% win rate across ALL 22 sliding 5-year windows (2000-2026)!
2. Why #22 ('12-1 Mom + 9m Stale') still led in 2023-26 Vault (+68.2% vs +43.7%):
   - In strong bull trends (breadth_200 > 0.50), pooling 25 dip-losers alongside 25
     momentum-leaders occasionally picked value traps over secular compounders.
   - Conditioning the candidate pool on market regime (Top-35 Momentum in bull tapes,
     Bottom-35 Quality Oversold in washout tapes) gives the ML/Neural ranker the right pond!
3. Why Stale Rotation (±5%) worked—and why ±15% to ±25% should work even better:
   - With stale_bracket_pct=5%, a stock down -18% after 9 months is NOT rotated (it sits
     as a dead bag-holder), whereas winners up +50% rightly keep compounding.
   - Widening stale_bracket_pct to 15%-25% flushes sluggish & moderate losers into fresh
     leaders while still letting >+25% multi-baggers run!
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lab_engine import WICVariableSelectionRanker


_W2_CACHE: dict[str, np.ndarray] = {}


def _get_regime_skewed_candidates(data, t: int, valid: np.ndarray) -> np.ndarray:
    mom12 = data.feats[6, t]
    mom6 = data.feats[5, t]
    r5 = data.feats[1, t]
    sharpe = data.feats[12, t]
    b200 = data.regime["breadth_200"][t]
    vix = data.regime["vix"][t]

    v = valid[np.isfinite(mom12[valid]) & np.isfinite(r5[valid]) & np.isfinite(sharpe[valid])]
    if len(v) < 40:
        return valid

    if vix > 27.0 or b200 < 0.38:
        # Stressed / washout tape: 30 oversold dips + 15 high-Sharpe fortresses
        k1 = min(30, len(v) // 2)
        k2 = min(15, len(v) // 3)
        c1 = v[np.argpartition(r5[v], k1)[:k1]]
        c2 = v[np.argpartition(sharpe[v], -k2)[-k2:]]
        return np.unique(np.concatenate([c1, c2]))
    else:
        # Healthy bull tape: 30 12-1 momentum + 15 6m momentum + 10 quality pullbacks
        k1 = min(30, len(v) // 2)
        k2 = min(15, len(v) // 3)
        c1 = v[np.argpartition(mom12[v], -k1)[-k1:]]
        c2 = v[np.argpartition(mom6[v], -k2)[-k2:]]
        pb_score = sharpe[v] - 2.0 * r5[v]
        c3 = v[np.argpartition(pb_score, -10)[-10:]]
        return np.unique(np.concatenate([c1, c2, c3]))


def _build_tail_scores(data, engine: str, target_mode: str, seed: int) -> np.ndarray:
    key = f"{engine}_{target_mode}_{seed}"
    if key in _W2_CACHE:
        return _W2_CACHE[key]

    cutoff_ts = pd.Timestamp("2016-09-30")
    X_s_list, X_c_list, y_list = [], [], []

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

        cand = _get_regime_skewed_candidates(data, t, valid)
        xs = data.ranks_weekly[wi][:, cand].T
        xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)

        if target_mode == "blend_20_60":
            raw_y = 0.30 * f20[cand] + 0.70 * f60[cand]
        elif target_mode == "calmar_60":
            raw_y = f60[cand] - 1.25 * np.maximum(0.0, -f20[cand])
        else:
            raw_y = (0.40 * f20[cand] + 0.60 * f60[cand]) / (fv20[cand] * 4.47 + 0.015)

        order = np.argsort(raw_y)
        yr = np.empty(len(cand), dtype=np.float32)
        yr[order] = (np.arange(len(cand), dtype=np.float32) / max(1, len(cand) - 1)) - 0.5
        X_s_list.append(xs)
        X_c_list.append(xc)
        y_list.append(yr)

    X_s = np.vstack(X_s_list)
    X_c = np.vstack(X_c_list)
    y = np.concatenate(y_list)

    n_w, _, n_stocks = data.ranks_weekly.shape
    scores = np.full((n_w, n_stocks), -1e9, dtype=np.float32)

    if engine == "lgbm":
        model = lgb.LGBMRegressor(
            n_estimators=180,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.038,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=3.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(np.hstack([X_s, X_c]), y)
        for wi, t in enumerate(data.weekly_indices):
            t = int(t)
            valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0))[0]
            if len(valid) < 30:
                continue
            cand = _get_regime_skewed_candidates(data, t, valid)
            xs = data.ranks_weekly[wi][:, cand].T
            xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)
            scores[wi, cand] = model.predict(np.hstack([xs, xc])).astype(np.float32)
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = WICVariableSelectionRanker(X_s.shape[1], X_c.shape[1], d_model=32, dropout=0.15)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1.5e-3)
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
        with torch.no_grad():
            for wi, t in enumerate(data.weekly_indices):
                t = int(t)
                valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0))[0]
                if len(valid) < 30:
                    continue
                cand = _get_regime_skewed_candidates(data, t, valid)
                xs = data.ranks_weekly[wi][:, cand].T
                xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)
                pred, _ = net(torch.from_numpy(xs), torch.from_numpy(xc))
                scores[wi, cand] = pred.numpy()

    _W2_CACHE[key] = scores
    return scores


def _make_skewed_tail_picker(data, params: dict):
    eng = params["engine"]
    tm = params["target_mode"]
    sd = int(params["seed"])
    if eng == "fusion":
        s1 = _build_tail_scores(data, "lgbm", tm, sd)
        s2 = _build_tail_scores(data, "neural", tm, sd + 50)
        sc_mat = np.where((s1 > -1e8) & (s2 > -1e8), 0.55 * s1 + 0.45 * s2, np.maximum(s1, s2))
    else:
        sc_mat = _build_tail_scores(data, eng, tm, sd)

    top_n = int(params.get("top_n", 5))
    mom_prior_w = float(params.get("mom_prior_weight", 0.0))

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        sc = sc_mat[wi, valid_idx]
        ok = sc > -1e8
        cand = valid_idx[ok] if np.any(ok) else valid_idx
        vals = sc[ok].copy() if np.any(ok) else np.zeros(len(valid_idx), dtype=np.float32)
        if mom_prior_w > 0.0:
            vals = (1.0 - mom_prior_w) * vals + mom_prior_w * data.ranks_weekly[wi, 6, cand]
        k = min(top_n, len(cand))
        return cand[np.argpartition(vals, -k)[-k:]], 0.0

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # 1) Test Wide-Bracket Stale Rotation on Pure 12-1 & 6m+12m Momentum (#22 upgrades!)
    for stale_m, bracket, k, tsl in [
        (9, 15.0, 5, 0.0),
        (9, 22.0, 5, 0.0),
        (6, 15.0, 5, 0.0),
        (12, 20.0, 5, 0.0),
        (9, 15.0, 5, 28.0),
        (9, 20.0, 4, 0.0),
    ]:
        specs.append({
            "name": f"Sci02: 12-1 Mom Top-{k} + {stale_m}m WideStale(±{int(bracket)}%)" + (f" + TSL{int(tsl)}%" if tsl else ""),
            "family": "heuristic",
            "params": {
                "mode": "single_feature",
                "feature": "mom_12_1",
                "feat_idx": 6,
                "sign": 1.0,
                "top_n": k,
                "low_vol_keep": 1.0,
                "min_dist_sma200": None,
                "stale_months": stale_m,
                "stale_bracket_pct": bracket,
                "tsl_pct": tsl,
            },
            "rationale": f"Tests wider stale bracket (±{bracket}%) so moderate losers (-6% to -{bracket}%) also rotate into fresh Top-5 leaders.",
        })

    # 2) Regime-Skewed Tail LightGBM, PyTorch VSN-GRN, and Neural+LGBM Fusion + Wide Stale Rotation
    fusion_cfgs = [
        ("RegimeTail LGBM [blend_20_60, k=5] + 9m Stale(±15%)", "lgbm", "blend_20_60", 5, 0.20, 9, 15.0, 901),
        ("RegimeTail LGBM [calmar_60, k=5] + 9m Stale(±15%)", "lgbm", "calmar_60", 5, 0.25, 9, 15.0, 902),
        ("RegimeTail LGBM [sharpe_mix, k=5] + 9m Stale(±20%)", "lgbm", "sharpe_mix", 5, 0.20, 9, 20.0, 903),
        ("RegimeTail PyTorch-GRN [blend_20_60, k=5] + 9m Stale(±15%)", "neural", "blend_20_60", 5, 0.20, 9, 15.0, 904),
        ("RegimeTail PyTorch-GRN [calmar_60, k=5] + 9m Stale(±20%)", "neural", "calmar_60", 5, 0.25, 9, 20.0, 905),
        ("Neural+LGBM Tail Fusion [blend_20_60, k=5] + 9m Stale(±15%)", "fusion", "blend_20_60", 5, 0.20, 9, 15.0, 906),
        ("Neural+LGBM Tail Fusion [blend_20_60, k=5] + 9m Stale(±22%)", "fusion", "blend_20_60", 5, 0.30, 9, 22.0, 906),
        ("Neural+LGBM Tail Fusion [calmar_60, k=5] + 9m Stale(±18%)", "fusion", "calmar_60", 5, 0.25, 9, 18.0, 907),
        ("Neural+LGBM Tail Fusion [calmar_60, k=6] + 6m Stale(±15%)", "fusion", "calmar_60", 6, 0.25, 6, 15.0, 907),
        ("Neural+LGBM Tail Fusion [sharpe_mix, k=5] + 12m Stale(±20%)", "fusion", "sharpe_mix", 5, 0.20, 12, 20.0, 908),
    ]
    for title, eng, tm, k, mpw, sm, sb, sd in fusion_cfgs:
        fam = "ensemble" if eng == "fusion" else ("neural_grn" if eng == "neural" else "gbdt_ml")
        specs.append({
            "name": f"Sci02: {title}",
            "family": fam,
            "callable_factory": _make_skewed_tail_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "regime_skewed_tail",
                "engine": eng,
                "target_mode": tm,
                "top_n": k,
                "mom_prior_weight": mpw,
                "stale_months": sm,
                "stale_bracket_pct": sb,
                "seed": sd,
            },
            "rationale": "Selects from Momentum leaders in healthy breadth tapes and Oversold Quality dips in washout tapes, fused with Wide-Bracket Stale Rotation.",
        })

    note = (
        "SCIENTIST WAVE 02 — BUILDING ON SCI01 BREAKTHROUGH:\n"
        "Sci01 Tail-LGBM (#126, #128, #129, #130, #127) captured 5 of the Top 9 spots overall with a 100% 5-year window win rate!\n"
        "Next two structural hypotheses:\n"
        "1) Regime-Skewed Candidate Pool: Feed LightGBM + PyTorch VSN-GRN Momentum leaders during broad uptrends and Oversold Quality dips during high-VIX washouts.\n"
        "2) Wide-Bracket Stale Rotation (±15% to ±22%): Rotate moderate bag-holders (-6% to -22%) into fresh leaders instead of only flat ±5% lots."
    )
    return specs, note
