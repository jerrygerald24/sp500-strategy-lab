"""
Scientist Wave 05 — WIC Temporal Sequence (LSTM+Attention) Router & Threshold Gradient Exploration.

Breakthrough Audit at Sim #816 (Check-In #4):
1. Sci04 smashed the all-time lab record!
   - NEW #1 CHAMPION: Sim #648 ('Stable/Volatile Router [VIX<26 & B200>42%: Mom3 | Else: LGBM+GRN] + 9m Stale(±24%)')
     reached Score 225.37, Val +437.7%, Vault +64.1%, 2008-09 GFC +69.87% (up from +2.07%!),
     and a 100.0% win rate across ALL 22 sliding 5-year windows (2000-2026)!
   - Sim #641/#639/#643 (PyTorch RegimeMetaNet) all cleared Score 201-205+ with 100% 5-Yr Win Rates!

2. Clear Monotonic Gradient Discovered in Sci04:
   - VIX<22 & B200>52% (#647) -> Score 214.95
   - VIX<24 & B200>48% (#645) -> Score 218.35
   - VIX<26 & B200>42% (#648) -> Score 225.37 (edge of grid!)
   Staying in the Momentum Rocket through minor bull-market pullbacks and switching to the
   Tail-LGBM + PyTorch GRN Crisis Harvester only when genuine stress hits (VIX >= 27-32 or
   Breadth200 <= 32%-40%) monotonically improved both Val and Vault returns while keeping 100% 5-Yr wins!

Hypotheses in Scientist Wave 05 (20 Experiments):
A) Follow the Threshold Gradient beyond VIX=26 / B200=42% -> test VIX in [27, 28, 30, 32]
   and Breadth200 in [0.33, 0.36, 0.39, 0.42] with Stale(±22% to ±27%).
B) Upgrade Bull Expert A with Momentum Acceleration (`0.80 * mom_12_1 + 0.20 * mom_6m - 0.08 * ret_5d`)
   so bull entries buy accelerating compounders on minor 5-day red pullbacks.
C) True WIC Temporal Sequence Meta-Network (PyTorch LSTM + Interpretable Temporal Attention + GRN
   over 16-week macro/volatility sequences, trained strictly <=2016-09-30).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from lab_engine import GatedResidualNet
from lab_waves.wave_scientist_04_neural_regime_meta_switcher import _prepare_experts_and_meta_net

_W5_TFT_CACHE: dict[str, np.ndarray] = {}


class TemporalAttentionMetaRouter(nn.Module):
    """WIC Model-B inspired LSTM + Temporal Self-Attention + GRN over 16-week regime sequences."""

    def __init__(self, n_ctx: int = 6, d_model: int = 24):
        super().__init__()
        self.lstm = nn.LSTM(n_ctx, d_model, num_layers=1, batch_first=True)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.grn = GatedResidualNet(d_model, d_model, 16, dropout=0.15)
        self.out = nn.Linear(16, 3)

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        # seq_x: (B, L, C)
        h, _ = self.lstm(seq_x)  # (B, L, D)
        q = self.q_proj(h[:, -1:, :])  # query = current week (B, 1, D)
        k = self.k_proj(h)             # keys = 16-week history (B, L, D)
        v = self.v_proj(h)
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (h.size(-1) ** 0.5), dim=-1)
        ctx_vec = torch.bmm(attn, v).squeeze(1) + h[:, -1, :]
        return torch.softmax(self.out(self.grn(ctx_vec)), dim=-1)


def _get_tft_meta_weights(data, seq_len: int = 16, temp: float = 10.0, seed: int = 5001) -> np.ndarray:
    key = f"tft_{seq_len}_{temp}_{seed}"
    if key in _W5_TFT_CACHE:
        return _W5_TFT_CACHE[key]

    bundle = _prepare_experts_and_meta_net(data)
    exp_a, exp_b, exp_c = bundle["exp_a"], bundle["exp_b"], bundle["exp_c"]
    ctx = data.ctx_weekly
    n_w, n_c = ctx.shape

    seqs = np.zeros((n_w, seq_len, n_c), dtype=np.float32)
    for wi in range(n_w):
        for j in range(seq_len):
            src = max(0, wi - (seq_len - 1 - j))
            seqs[wi, j] = ctx[src]

    cutoff_ts = pd.Timestamp("2016-09-30")
    tr_X, tr_y = [], []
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
        payoffs = []
        for em in (exp_a, exp_b, exp_c):
            sc = em[wi, valid]
            top3 = valid[np.argpartition(sc, -3)[-3:]]
            payoffs.append(float(np.mean(0.30 * f20[top3] + 0.70 * f60[top3])))
        pa = np.array(payoffs, dtype=np.float32)
        ex = np.exp((pa - np.max(pa)) * temp)
        tr_X.append(seqs[wi])
        tr_y.append(ex / np.sum(ex))

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TemporalAttentionMetaRouter(n_c, d_model=24)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=4e-3)
    xt = torch.from_numpy(np.stack(tr_X, axis=0))
    yt = torch.from_numpy(np.stack(tr_y, axis=0))

    model.train()
    for _ in range(90):
        pw = model(xt)
        loss = F.kl_div(torch.log(pw + 1e-6), yt, reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        all_w = model(torch.from_numpy(seqs)).numpy()

    _W5_TFT_CACHE[key] = all_w
    return all_w


def _make_wave5_router_picker(data, params: dict):
    bundle = _prepare_experts_and_meta_net(data)
    exp_a, exp_b, exp_c = bundle["exp_a"], bundle["exp_b"], bundle["exp_c"]

    mode = params["sub_mode"]
    top_n = int(params.get("top_n", 3))
    vix_th = float(params.get("vix_th", 28.0))
    b200_th = float(params.get("b200_th", 0.38))
    stress_th = float(params.get("stress_th", 0.65))
    accel_6m = float(params.get("accel_6m", 0.0))
    pb_5d = float(params.get("pb_5d", 0.0))
    lgbm_share = float(params.get("lgbm_share", 0.65))

    vix = data.regime["vix"]
    b200 = data.regime["breadth_200"]
    stress = data.regime["macro_stress"]

    tft_w = _get_tft_meta_weights(data, seed=int(params.get("seed", 5001))) if "tft" in mode else None

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        rk = data.ranks_weekly[wi]
        # Bull Rocket (optionally enhanced with 6m acceleration & 5d pullback entry)
        sa = exp_a[wi, valid_idx]
        if accel_6m != 0.0 or pb_5d != 0.0:
            sa = (1.0 - accel_6m) * sa + accel_6m * rk[5, valid_idx] - pb_5d * rk[1, valid_idx]

        sb = exp_b[wi, valid_idx]
        sc = exp_c[wi, valid_idx]
        crisis_shield = lgbm_share * sb + (1.0 - lgbm_share) * sc

        if mode == "gradient_switch":
            is_crisis = (vix[t] >= vix_th) or (b200[t] <= b200_th) or (stress[t] >= stress_th)
            scores = crisis_shield if is_crisis else sa
        elif mode == "tft_soft":
            w = tft_w[wi]
            scores = w[0] * sa + w[1] * sb + w[2] * sc
        else:
            # TFT + Macro Crisis Guardrail: TFT weights in uncertain regimes, pure Bull Rocket when tape is clearly calm
            is_crisis = (vix[t] >= vix_th) or (b200[t] <= b200_th)
            if is_crisis:
                w = tft_w[wi]
                scores = 0.70 * crisis_shield + 0.30 * (w[0] * sa + w[1] * sb + w[2] * sc)
            else:
                w = tft_w[wi]
                scores = (0.65 + 0.35 * w[0]) * sa + 0.35 * (w[1] * sb + w[2] * sc)

        k = min(top_n, len(valid_idx))
        return valid_idx[np.argpartition(scores, -k)[-k:]], 0.0

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # Group A: 10 Threshold-Gradient Explorations Beyond #648 (VIX 27-32, B200 33-42%, Accel/Pullback)
    grad_cfgs = [
        ("Router [VIX<27.5 & B200>39%: Mom3 | Else: LGBM+GRN] + 9m Stale(±24%)", 3, 27.5, 0.39, 0.65, 0.0, 0.0, 0.65, 9, 24.0),
        ("Router [VIX<28.5 & B200>37%: Mom3 | Else: LGBM+GRN] + 9m Stale(±24%)", 3, 28.5, 0.37, 0.75, 0.0, 0.0, 0.65, 9, 24.0),
        ("Router [VIX<30.0 & B200>35%: Mom3 | Else: LGBM+GRN] + 9m Stale(±24%)", 3, 30.0, 0.35, 0.85, 0.0, 0.0, 0.65, 9, 24.0),
        ("Router [VIX<32.0 & B200>33%: Mom3 | Else: LGBM+GRN] + 9m Stale(±24%)", 3, 32.0, 0.33, 1.00, 0.0, 0.0, 0.70, 9, 24.0),
        ("Router [VIX<28.0 & B200>38%: Mom3 | Else: 75%LGBM+25%GRN] + 9m Stale(±26%)", 3, 28.0, 0.38, 0.70, 0.0, 0.0, 0.75, 9, 26.0),
        ("Router [VIX<27.0 & B200>40%: Mom3+Accel6m | Else: LGBM+GRN] + 9m Stale(±24%)", 3, 27.0, 0.40, 0.65, 0.20, 0.0, 0.65, 9, 24.0),
        ("Router [VIX<28.0 & B200>38%: Mom3+Accel6m+5dDip | Else: LGBM+GRN] + 9m Stale(±24%)", 3, 28.0, 0.38, 0.70, 0.18, 0.08, 0.65, 9, 24.0),
        ("Router [VIX<28.0 & B200>38%: Mom4 | Else: LGBM+GRN] + 9m Stale(±25%)", 4, 28.0, 0.38, 0.70, 0.0, 0.0, 0.65, 9, 25.0),
        ("Router [VIX<29.0 & B200>36%: Mom4+Accel6m | Else: LGBM+GRN] + 9m Stale(±26%)", 4, 29.0, 0.36, 0.80, 0.15, 0.05, 0.65, 9, 26.0),
        ("Router [VIX<26.5 & B200>41%: Mom3 | Else: LGBM+GRN] + 8m Stale(±24%)", 3, 26.5, 0.41, 0.60, 0.0, 0.0, 0.65, 8, 24.0),
    ]
    for title, k, vth, bth, sth, acc, pb, lsh, sm, sb in grad_cfgs:
        specs.append({
            "name": f"Sci05: {title}",
            "family": "regime_switch",
            "callable_factory": _make_wave5_router_picker,
            "params": {
                "mode": "custom_callable",
                "sub_mode": "gradient_switch",
                "top_n": k,
                "vix_th": vth,
                "b200_th": bth,
                "stress_th": sth,
                "accel_6m": acc,
                "pb_5d": pb,
                "lgbm_share": lsh,
                "stale_months": sm,
                "stale_bracket_pct": sb,
            },
            "rationale": f"Explores the monotonic threshold gradient beyond #648 (VIX<{vth}, Breadth200>{bth}).",
        })

    # Group B: 10 PyTorch LSTM + Temporal Attention Sequence Meta-Routers (WIC Model-B style)
    tft_cfgs = [
        ("WIC Temporal-Attention LSTM Router [Pure Soft, k=3] + 9m Stale(±24%)", "tft_soft", 3, 28.0, 0.38, 0.0, 0.0, 9, 24.0, 5001),
        ("WIC Temporal-Attention LSTM Router [Pure Soft, k=4] + 9m Stale(±24%)", "tft_soft", 4, 28.0, 0.38, 0.0, 0.0, 9, 24.0, 5001),
        ("WIC Temporal-Attention LSTM Router [Pure Soft + Accel6m, k=3] + 9m Stale(±24%)", "tft_soft", 3, 28.0, 0.38, 0.18, 0.06, 9, 24.0, 5002),
        ("WIC Temporal-Attention LSTM + CrisisGuard [VIX27/B39, k=3] + 9m Stale(±24%)", "tft_guarded", 3, 27.0, 0.39, 0.0, 0.0, 9, 24.0, 5001),
        ("WIC Temporal-Attention LSTM + CrisisGuard [VIX28.5/B37, k=3] + 9m Stale(±24%)", "tft_guarded", 3, 28.5, 0.37, 0.0, 0.0, 9, 24.0, 5001),
        ("WIC Temporal-Attention LSTM + CrisisGuard [VIX30/B35, k=3] + 9m Stale(±25%)", "tft_guarded", 3, 30.0, 0.35, 0.0, 0.0, 9, 25.0, 5001),
        ("WIC Temporal-Attention LSTM + CrisisGuard [VIX28/B38 + Accel, k=3] + 9m Stale(±24%)", "tft_guarded", 3, 28.0, 0.38, 0.18, 0.06, 9, 24.0, 5002),
        ("WIC Temporal-Attention LSTM + CrisisGuard [VIX28/B38, k=4] + 9m Stale(±25%)", "tft_guarded", 4, 28.0, 0.38, 0.0, 0.0, 9, 25.0, 5002),
        ("WIC Temporal-Attention LSTM + CrisisGuard [VIX27.5/B39, k=3] + 8m Stale(±23%)", "tft_guarded", 3, 27.5, 0.39, 0.12, 0.0, 8, 23.0, 5003),
        ("WIC Temporal-Attention LSTM + CrisisGuard [VIX29/B36, k=3] + 10m Stale(±26%)", "tft_guarded", 3, 29.0, 0.36, 0.0, 0.0, 10, 26.0, 5003),
    ]
    for title, smode, k, vth, bth, acc, pb, sm, sb, sd in tft_cfgs:
        specs.append({
            "name": f"Sci05: {title}",
            "family": "neural_grn",
            "callable_factory": _make_wave5_router_picker,
            "params": {
                "mode": "custom_callable",
                "sub_mode": smode,
                "top_n": k,
                "vix_th": vth,
                "b200_th": bth,
                "stress_th": 0.70,
                "accel_6m": acc,
                "pb_5d": pb,
                "lgbm_share": 0.65,
                "stale_months": sm,
                "stale_bracket_pct": sb,
                "seed": sd,
            },
            "rationale": "Uses a PyTorch LSTM + Temporal Self-Attention + GRN over 16-week regime sequences (trained <=2016) to weight Momentum vs ML/Neural Crisis Shields.",
        })

    note = (
        "SCIENTIST WAVE 05 — AUDIT AT SIM #816:\n"
        "Sci04 shattered the lab record! Sim #648 ('Stable/Volatile Router [VIX<26 & B200>42%: Mom3 | Else: LGBM+GRN] + 9m Stale(±24%)') "
        "hit Score 225.37, lifting 2008-09 GFC ROI from +2.1% -> +69.9% and achieving a 100.0% win rate across ALL 22 sliding 5-year windows!\n"
        "Wave 05 explores the clear monotonic gradient beyond VIX=26/B200=42% AND deploys a WIC-style PyTorch LSTM + Temporal Self-Attention "
        "Sequence Router over 16-week macro/volatility histories."
    )
    return specs, note
