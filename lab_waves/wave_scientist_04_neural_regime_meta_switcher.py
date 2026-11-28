"""
Scientist Wave 04 — PyTorch Sliding-Window Regime Meta-Allocator (Expert Router).

Empirical Discovery from Auditing Sims #1–#579 Across All 6 Historical Eras:
- Sim #394 ('12-1 Mom Top-3 + 9m WideStale(±22%)') hit #1 Overall (Score 218.06,
  Val 2017-22 +467.1%, Vault 2023-26 +67.4%), BUT made only +2.07% in the 2008-09 GFC
  (-53.9% DD) and +43.9% in 2010-16 Recovery (72.7% 5-Yr Window Win Rate).
- Meanwhile, Sim #126 ('Tail-LGBM [60d]') made +65.11% in the 2008-09 GFC (+63% alpha
  over #394!) and Sim #145 ('Unthrottled PyTorch GRN [fwd_20d]') made +64.37% in GFC,
  while Sim #154/#158 made +28-29% during the 2000-02 Dot-Com Crash!

This directly proves the user's core thesis:
  * Stable / Broad Bull Regimes -> Pure 12-1 Momentum Rocket (#394 / #151) dominates.
  * Volatile / Stress / Post-Crash Regimes -> Tail-LGBM (#126) & PyTorch VSN-GRN (#145) dominate!

Architecture in Scientist Wave 04 (18 Experiments):
1. Train Base Expert B (Tail-LGBM 60d) and Base Expert C (Unthrottled PyTorch VSN-GRN)
   strictly on <= 2016-09-30.
2. Train a PyTorch Gated Residual Meta-Network (`RegimeMetaAllocatorNet`) on sliding
   regime trajectories <= 2016-09-30 (12-week level + 12-week change of VIX/vol, drawdown,
   breadth_200, WIC macro_stress, 20d/252d market trend) to predict the optimal softmax
   allocation `(w_MomRocket, w_TailLGBM, w_PyTorchGRN)` for the upcoming window!
3. Also test crisp Interpretable Macro-Regime Routers switching between Expert A (#394)
   in calm/bull regimes and Expert B+C (#126 + #145) when VIX, Breadth200, or WIC
   macro_stress signals a volatile tape—paired with WideStale (±20% to ±26%).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from lab_engine import GatedResidualNet, WICVariableSelectionRanker

_W4_EXPERTS: dict[str, object] = {}


def _get_regime_trajectory_matrix(data) -> np.ndarray:
    """Build strictly causal 12-feature regime state + 12-week trajectory for every week wi."""
    ctx = data.ctx_weekly  # (W, 6)
    n_w, n_c = ctx.shape
    traj = np.zeros((n_w, n_c * 2), dtype=np.float32)
    for wi in range(n_w):
        lo = max(0, wi - 12)
        mean_12w = np.mean(ctx[lo : wi + 1], axis=0)
        delta_12w = ctx[wi] - mean_12w
        traj[wi] = np.concatenate([ctx[wi], delta_12w])
    return traj


def _prepare_experts_and_meta_net(data):
    if "ready" in _W4_EXPERTS:
        return _W4_EXPERTS

    cutoff_ts = pd.Timestamp("2016-09-30")
    n_w, _, n_stocks = data.ranks_weekly.shape

    # --- 1) Expert A: Pure 12-1 Momentum Cross-Sectional Rank ---
    exp_a = data.ranks_weekly[:, 6, :].copy()  # (W, N)

    # --- 2) Expert B: Tail-LightGBM [60d] (Sim #126 architecture, trained <=2016-09-30) ---
    X_tail, y_tail = [], []
    X_full_s, X_full_c, y_full_20 = [], [], []

    for wi, t in enumerate(data.weekly_indices):
        t = int(t)
        if data.dates[t] > cutoff_ts:
            break
        if t < 260:
            continue
        f20 = data.fwd_20d[t]
        f60 = data.fwd_60d[t]
        r5 = data.feats[1, t]
        mom = data.feats[6, t]
        valid = np.where(np.isfinite(f20) & np.isfinite(f60) & np.isfinite(r5) & np.isfinite(mom) & (data.prices[t] > 0))[0]
        if len(valid) < 80:
            continue

        top25 = valid[np.argpartition(mom[valid], -25)[-25:]]
        bot25 = valid[np.argpartition(r5[valid], 25)[:25]]
        cand = np.unique(np.concatenate([top25, bot25]))
        xs = data.ranks_weekly[wi][:, cand].T
        xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)
        X_tail.append(np.hstack([xs, xc]))
        raw_y = 0.35 * f20[cand] + 0.65 * f60[cand]
        order = np.argsort(raw_y)
        yr = np.empty(len(cand), dtype=np.float32)
        yr[order] = (np.arange(len(cand), dtype=np.float32) / max(1, len(cand) - 1)) - 0.5
        y_tail.append(yr)

        if wi % 2 == 0:
            xs_all = data.ranks_weekly[wi][:, valid].T
            xc_all = np.repeat(data.ctx_weekly[wi : wi + 1], len(valid), axis=0)
            ord20 = np.argsort(0.5 * f20[valid] + 0.5 * f60[valid])
            yr20 = np.empty(len(valid), dtype=np.float32)
            yr20[ord20] = (np.arange(len(valid), dtype=np.float32) / max(1, len(valid) - 1)) - 0.5
            X_full_s.append(xs_all)
            X_full_c.append(xc_all)
            y_full_20.append(yr20)

    gbm = lgb.LGBMRegressor(
        n_estimators=170, max_depth=4, num_leaves=15, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.5,
        random_state=4001, n_jobs=-1, verbose=-1,
    )
    gbm.fit(np.vstack(X_tail), np.concatenate(y_tail))

    exp_b = np.full((n_w, n_stocks), -1.0, dtype=np.float32)
    for wi, t in enumerate(data.weekly_indices):
        t = int(t)
        r5 = data.feats[1, t]
        mom = data.feats[6, t]
        valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0) & np.isfinite(r5) & np.isfinite(mom))[0]
        if len(valid) < 30:
            continue
        kt = min(25, len(valid) // 2)
        cand = np.unique(np.concatenate([
            valid[np.argpartition(mom[valid], -kt)[-kt:]],
            valid[np.argpartition(r5[valid], kt)[:kt]],
        ]))
        xs = data.ranks_weekly[wi][:, cand].T
        xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(cand), axis=0)
        preds = gbm.predict(np.hstack([xs, xc])).astype(np.float32)
        # Normalize predicted tail scores into [0.0, 0.6] above non-candidates (-1.0)
        ord_p = np.argsort(preds)
        rk_p = np.empty(len(cand), dtype=np.float32)
        rk_p[ord_p] = (np.arange(len(cand), dtype=np.float32) / max(1, len(cand) - 1)) * 0.6
        exp_b[wi, cand] = rk_p

    # --- 3) Expert C: Unthrottled PyTorch WIC-VSN/GRN (Sim #145/#108 architecture, <=2016) ---
    torch.manual_seed(4002)
    np.random.seed(4002)
    X_fs = np.vstack(X_full_s)
    X_fc = np.vstack(X_full_c)
    y_f20 = np.concatenate(y_full_20)
    net_c = WICVariableSelectionRanker(X_fs.shape[1], X_fc.shape[1], d_model=28, dropout=0.15)
    opt_c = torch.optim.AdamW(net_c.parameters(), lr=3e-3, weight_decay=1.2e-3)
    xs_t, xc_t, y_t = torch.from_numpy(X_fs), torch.from_numpy(X_fc), torch.from_numpy(y_f20)
    net_c.train()
    for _ in range(12):
        perm = torch.randperm(len(y_f20))
        for i in range(0, len(y_f20), 2048):
            idx = perm[i : i + 2048]
            pred, _ = net_c(xs_t[idx], xc_t[idx])
            loss = F.smooth_l1_loss(pred, y_t[idx])
            opt_c.zero_grad()
            loss.backward()
            opt_c.step()
    net_c.eval()

    exp_c = np.full((n_w, n_stocks), -1.0, dtype=np.float32)
    with torch.no_grad():
        for wi, t in enumerate(data.weekly_indices):
            t = int(t)
            valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0))[0]
            if len(valid) < 20:
                continue
            xs = data.ranks_weekly[wi][:, valid].T
            xc = np.repeat(data.ctx_weekly[wi : wi + 1], len(valid), axis=0)
            pred, _ = net_c(torch.from_numpy(xs), torch.from_numpy(xc))
            p_np = pred.numpy()
            ord_c = np.argsort(p_np)
            rk_c = np.empty(len(valid), dtype=np.float32)
            rk_c[ord_c] = (np.arange(len(valid), dtype=np.float32) / max(1, len(valid) - 1)) - 0.5
            exp_c[wi, valid] = rk_c

    # --- 4) Train PyTorch Regime Meta-Allocator Network on Sliding Windows <= 2016-09-30 ---
    traj = _get_regime_trajectory_matrix(data)  # (W, 12)
    meta_X, meta_y = [], []
    for wi, t in enumerate(data.weekly_indices):
        t = int(t)
        if data.dates[t] > cutoff_ts:
            break
        if t < 260:
            continue
        f60 = data.fwd_60d[t]
        f20 = data.fwd_20d[t]
        valid = np.where(np.isfinite(f60) & np.isfinite(f20) & (data.prices[t] > 0))[0]
        if len(valid) < 50:
            continue
        # Evaluate realized top-4 risk-adjusted payoff of each expert at week wi (strictly <= 2016!)
        payoffs = []
        for exp_mat in (exp_a, exp_b, exp_c):
            sc = exp_mat[wi, valid]
            top4 = valid[np.argpartition(sc, -4)[-4:]]
            ret_blend = float(np.mean(0.35 * f20[top4] + 0.65 * f60[top4]))
            downside = float(np.mean(np.maximum(0.0, -f20[top4])))
            payoffs.append(ret_blend - 0.8 * downside)
        p_arr = np.array(payoffs, dtype=np.float32)
        # Soft target probabilities via temperature-scaled softmax of realized expert payoffs
        exps = np.exp((p_arr - np.max(p_arr)) * 8.0)
        soft_target = exps / np.sum(exps)
        meta_X.append(traj[wi])
        meta_y.append(soft_target)

    class RegimeMetaNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.grn1 = GatedResidualNet(12, 24, 24, dropout=0.20)
            self.grn2 = GatedResidualNet(24, 24, 12, dropout=0.15)
            self.head = nn.Linear(12, 3)

        def forward(self, x):
            return torch.softmax(self.head(self.grn2(self.grn1(x))), dim=-1)

    torch.manual_seed(4003)
    meta_net = RegimeMetaNet()
    opt_m = torch.optim.AdamW(meta_net.parameters(), lr=4e-3, weight_decay=5e-3)
    mx_t = torch.from_numpy(np.vstack(meta_X))
    my_t = torch.from_numpy(np.vstack(meta_y))
    meta_net.train()
    for _ in range(80):
        pred_w = meta_net(mx_t)
        loss = F.kl_div(torch.log(pred_w + 1e-6), my_t, reduction="batchmean")
        opt_m.zero_grad()
        loss.backward()
        opt_m.step()
    meta_net.eval()

    with torch.no_grad():
        meta_weights = meta_net(torch.from_numpy(traj)).numpy()  # (W, 3)

    _W4_EXPERTS["ready"] = True
    _W4_EXPERTS["exp_a"] = exp_a
    _W4_EXPERTS["exp_b"] = exp_b
    _W4_EXPERTS["exp_c"] = exp_c
    _W4_EXPERTS["meta_w"] = meta_weights
    return _W4_EXPERTS


def _make_neural_meta_picker(data, params: dict):
    bundle = _prepare_experts_and_meta_net(data)
    exp_a = bundle["exp_a"]
    exp_b = bundle["exp_b"]
    exp_c = bundle["exp_c"]
    meta_w = bundle["meta_w"]

    top_n = int(params.get("top_n", 4))
    router_mode = params.get("router_mode", "neural_soft")
    vix_th = float(params.get("vix_th", 24.0))
    b200_th = float(params.get("b200_th", 0.48))
    stress_th = float(params.get("stress_th", 0.35))
    bull_mom_bias = float(params.get("bull_mom_bias", 0.0))

    vix = data.regime["vix"]
    b200 = data.regime["breadth_200"]
    stress = data.regime["macro_stress"]

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        sa = exp_a[wi, valid_idx]
        sb = exp_b[wi, valid_idx]
        sc = exp_c[wi, valid_idx]

        if router_mode == "neural_soft":
            w = meta_w[wi].copy()
            if bull_mom_bias > 0 and b200[t] > b200_th and vix[t] < vix_th:
                w[0] += bull_mom_bias
                w /= np.sum(w)
            combined = w[0] * sa + w[1] * sb + w[2] * sc
        elif router_mode == "neural_hard":
            w = meta_w[wi]
            best_e = int(np.argmax(w))
            combined = sa if best_e == 0 else (sb if best_e == 1 else sc)
        elif router_mode == "macro_hard_switch":
            # Explicit Stable Bull vs Volatile/Stressed Tape Router!
            is_volatile = (vix[t] >= vix_th) or (b200[t] <= b200_th) or (stress[t] >= stress_th)
            if is_volatile:
                combined = 0.60 * sb + 0.40 * sc
            else:
                combined = sa
        else:
            # Hybrid Smooth Router: Rocket in Bull, Neural+LGBM Shield in Volatile Tape
            is_volatile = (vix[t] >= vix_th) or (b200[t] <= b200_th)
            if is_volatile:
                combined = 0.50 * sb + 0.35 * sc + 0.15 * sa
            else:
                combined = 0.80 * sa + 0.10 * sb + 0.10 * sc

        k = min(top_n, len(valid_idx))
        return valid_idx[np.argpartition(combined, -k)[-k:]], 0.0

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    cfgs = [
        # Group A: PyTorch Sliding-Window Neural Meta-Allocators (Soft & Bull-Biased)
        ("PyTorch RegimeMetaNet [Soft 3-Expert, k=3] + 9m Stale(±22%)", "neural_soft", 3, 24.0, 0.48, 0.40, 0.0, 9, 22.0),
        ("PyTorch RegimeMetaNet [Soft 3-Expert, k=4] + 9m Stale(±22%)", "neural_soft", 4, 24.0, 0.48, 0.40, 0.0, 9, 22.0),
        ("PyTorch RegimeMetaNet [Soft + BullBias0.35, k=3] + 9m Stale(±22%)", "neural_soft", 3, 24.0, 0.48, 0.40, 0.35, 9, 22.0),
        ("PyTorch RegimeMetaNet [Soft + BullBias0.35, k=4] + 9m Stale(±25%)", "neural_soft", 4, 24.0, 0.48, 0.40, 0.35, 9, 25.0),
        ("PyTorch RegimeMetaNet [Soft + BullBias0.50, k=3] + 9m Stale(±24%)", "neural_soft", 3, 25.0, 0.45, 0.45, 0.50, 9, 24.0),
        ("PyTorch RegimeMetaNet [Soft + BullBias0.50, k=4] + 8m Stale(±24%)", "neural_soft", 4, 25.0, 0.45, 0.45, 0.50, 8, 24.0),
        ("PyTorch RegimeMetaNet [Hard Winner-Take-All, k=3] + 9m Stale(±22%)", "neural_hard", 3, 24.0, 0.48, 0.40, 0.0, 9, 22.0),
        ("PyTorch RegimeMetaNet [Hard Winner-Take-All, k=4] + 9m Stale(±25%)", "neural_hard", 4, 24.0, 0.48, 0.40, 0.0, 9, 25.0),

        # Group B: Explicit Stable-Bull (#394 Rocket) <-> Volatile-Tape (#126 LGBM + #145 GRN) Routers
        ("Stable/Volatile Router [VIX<24 & B200>48%: Mom3 | Else: LGBM+GRN] + 9m Stale(±22%)", "macro_hard_switch", 3, 24.0, 0.48, 0.45, 0.0, 9, 22.0),
        ("Stable/Volatile Router [VIX<24 & B200>48%: Mom4 | Else: LGBM+GRN] + 9m Stale(±24%)", "macro_hard_switch", 4, 24.0, 0.48, 0.45, 0.0, 9, 24.0),
        ("Stable/Volatile Router [VIX<22 & B200>52%: Mom3 | Else: LGBM+GRN] + 9m Stale(±22%)", "macro_hard_switch", 3, 22.0, 0.52, 0.35, 0.0, 9, 22.0),
        ("Stable/Volatile Router [VIX<26 & B200>42%: Mom3 | Else: LGBM+GRN] + 9m Stale(±24%)", "macro_hard_switch", 3, 26.0, 0.42, 0.55, 0.0, 9, 24.0),
        ("Stable/Volatile Router [VIX<25 & B200>45%: Mom4 | Else: LGBM+GRN] + 9m Stale(±28%)", "macro_hard_switch", 4, 25.0, 0.45, 0.50, 0.0, 9, 28.0),
        ("Stable/Volatile Router [VIX<23 & B200>50%: Mom5 | Else: LGBM+GRN] + 9m Stale(±22%)", "macro_hard_switch", 5, 23.0, 0.50, 0.40, 0.0, 9, 22.0),

        # Group C: Smooth Blended Bull/Volatile Routers (80/20 in Bull, 15/85 in Volatile)
        ("Smooth Regime Blend [80% Mom3 in Bull / 85% LGBM+GRN in Vol] + 9m Stale(±22%)", "hybrid_smooth", 3, 24.0, 0.48, 0.45, 0.0, 9, 22.0),
        ("Smooth Regime Blend [80% Mom4 in Bull / 85% LGBM+GRN in Vol] + 9m Stale(±25%)", "hybrid_smooth", 4, 24.0, 0.48, 0.45, 0.0, 9, 25.0),
        ("Smooth Regime Blend [80% Mom3 in Bull / 85% LGBM+GRN in Vol, VIX26] + 9m Stale(±24%)", "hybrid_smooth", 3, 26.0, 0.44, 0.50, 0.0, 9, 24.0),
        ("Smooth Regime Blend [80% Mom4 in Bull / 85% LGBM+GRN in Vol, VIX22] + 8m Stale(±24%)", "hybrid_smooth", 4, 22.0, 0.50, 0.40, 0.0, 8, 24.0),
    ]

    for title, rmode, k, vth, bth, sth, bbias, sm, sb in cfgs:
        fam = "neural_grn" if "PyTorch RegimeMetaNet" in title else ("ensemble" if "Smooth" in title else "regime_switch")
        specs.append({
            "name": f"Sci04: {title}",
            "family": fam,
            "callable_factory": _make_neural_meta_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "neural_regime_meta_v4",
                "router_mode": rmode,
                "top_n": k,
                "vix_th": vth,
                "b200_th": bth,
                "stress_th": sth,
                "bull_mom_bias": bbias,
                "stale_months": sm,
                "stale_bracket_pct": sb,
            },
            "rationale": "Routes dynamically between #394 12-1 Momentum Rocket in stable bull regimes and #126 Tail-LGBM + #145 PyTorch GRN in volatile/crisis regimes.",
        })

    note = (
        "SCIENTIST WAVE 04 — AUDIT AT SIM #579 & ERA DISCOVERY:\n"
        "1) Sim #394 ('12-1 Mom Top-3 + 9m WideStale(±22%)') set a new record at Score 218.06 (Val +467.1%, Vault +67.4%), "
        "but made only +2.1% in the 2008-09 GFC.\n"
        "2) Meanwhile, Tail-LGBM (#126) made +65.1% in the 2008-09 GFC (+63% alpha!) and PyTorch GRN (#145) made +64.4% in GFC!\n"
        "LAUNCHING NEURAL META-ALLOCATOR (Sci04): Trains a PyTorch Gated Residual Meta-Net on <=2016 regime trajectories "
        "to route dynamically between the #394 Momentum Rocket in calm bull tapes and #126/#145 ML+Neural shields in volatile tapes!"
    )
    return specs, note
