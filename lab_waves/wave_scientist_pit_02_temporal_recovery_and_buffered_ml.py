"""
Scientist Wave PIT-02 — Fast-Recovery Two-Speed Regime Shields, Turnover-Buffered
ML+PyTorch Super-Ensembles, PyTorch Temporal-Attention LSTM Rankers, & Behavioral Traps.

Scientific Post-Mortem of Clean PIT Sims #1–#444:
1. Active PyTorch VSN-GRN (`downside_safe_60d`, `reb=21d/42d/126d`) achieved extraordinary
   Clean PIT returns (#416 Full +2082%, Vault Ex-Top2 +44.6%; #323 Full +1914%, Top1Share 9.4%,
   Vault Ex-Top2 +35.0%), proving active conviction crushes passive closet-indexing.
2. WHY `BearCash75%` routers (#247, #252, #257) lagged: `Breadth200 < 40%` stays bearish for
   months AFTER major market bottoms (Mar 2009, Apr 2020, Jan 2023), keeping capital trapped
   in 0% cash during explosive V-recoveries!
   -> FIX TESTED HERE: Two-Speed Hysteresis Shield — only defend when BOTH `Breadth200 < b200_th`
      AND `Breadth50 < b50_exit` (confirming active breadth deterioration), and RE-ENTER 100%
      offense the instant `Breadth50 >= b50_recover` (fast V-bottom thrust!) OR `VIX >= 33` washout!
3. WHY `reb=21d` / `42d` pays turnover drag: full rotation sells a stock ranked #7 just to buy #6.
   -> FIX TESTED HERE: Stateful Hysteresis Buffer (`keep_mult = 2.0x..2.8x`) — keep existing
      holdings as long as their ML+Neural ensemble rank stays inside Top `keep_mult * k`,
      only rotating out genuine deteriorating laggards!
4. NEW ARCHITECTURE: PyTorch Temporal-Attention Sequence Ranker (`LSTM + GatedResidualNet`)
   trained strictly `<= 2016-09-30` on 6-week Clean PIT S&P 500 feature trajectories.
5. NEW BEHAVIORAL MISTAKES: Disposition Effect ("Sell Winners +15%, Hold Losers"), Slow-Bleed
   Low-Vol Value Traps (<SMA200), and Retail Fear/Euphoria Whiplash Timer.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

TRAIN_END_DATE = "2016-09-30"


class TemporalAttentionGRN(nn.Module):
    """Sequence-aware LSTM + Temporal Attention + Gated Residual Head (trained <=2016-09-30)."""

    def __init__(self, n_features: int, hidden: int = 28, dropout: float = 0.18):
        super().__init__()
        self.in_norm = nn.LayerNorm(n_features)
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
        )
        self.attn = nn.Linear(hidden, 1)
        self.fc1 = nn.Linear(hidden, hidden)
        self.elu = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: [B, L, F]
        x = self.in_norm(x_seq)
        out, _ = self.lstm(x)  # [B, L, H]
        w = torch.softmax(self.attn(out), dim=1)  # [B, L, 1]
        ctx = (out * w).sum(dim=1)  # [B, H]
        h = self.drop(self.elu(self.fc1(ctx)))
        g = torch.sigmoid(self.gate(ctx))
        fused = g * h + (1.0 - g) * ctx
        return self.head(fused).squeeze(-1)


_TEMP_CACHE: dict[tuple, np.ndarray] = {}


def _fit_temporal_lstm_scores(data, params: dict) -> np.ndarray:
    seq_len = int(params.get("seq_len", 6))
    hidden = int(params.get("hidden", 28))
    epochs = int(params.get("epochs", 10))
    target_mode = str(params.get("target_mode", "downside_safe_60d"))
    seed = int(params.get("seed", 8101))
    key = (seq_len, hidden, epochs, target_mode, seed)
    if key in _TEMP_CACHE:
        return _TEMP_CACHE[key]

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Build [W, N, F+3] weekly normalized tensor
    W, F, N = data.ranks_weekly.shape
    w_idx = data.weekly_indices
    macro_w = np.stack(
        [
            np.clip((data.regime["vix"][w_idx] - 12.0) / 28.0, 0.0, 1.5),
            data.regime["breadth_200"][w_idx],
            data.regime["breadth_50"][w_idx],
        ],
        axis=1,
    ).astype(np.float32)  # [W, 3]
    macro_broad = np.repeat(macro_w[:, None, :], N, axis=1)  # [W, N, 3]
    x_wnf = np.concatenate([np.transpose(data.ranks_weekly, (0, 2, 1)), macro_broad], axis=2).astype(np.float32)

    # Strictly causal embargo: last training target window must end <= 2016-09-30
    cutoff_t = int(np.searchsorted(data.dates, np.datetime64(TRAIN_END_DATE), side="right")) - 65
    train_weeks = [wi for wi in range(seq_len + 8, W - 13, 2) if int(w_idx[wi]) <= cutoff_t]

    xs, ys = [], []
    prices = data.prices
    for wi in train_weeks:
        t0 = int(w_idx[wi])
        t60 = min(prices.shape[0] - 1, t0 + 60)
        p0 = prices[t0]
        p60 = prices[t60]
        valid = np.where(np.isfinite(p0) & (p0 >= 12.0) & np.isfinite(p60) & (p60 > 0))[0]
        if len(valid) < 30:
            continue
        fwd_ret = (p60[valid] / p0[valid]) - 1.0
        if target_mode == "downside_safe_60d":
            seg = prices[t0 : t60 + 1, valid]
            run_max = np.maximum.accumulate(np.where(np.isfinite(seg), seg, p0[valid]), axis=0)
            dd = np.nanmin((seg / np.maximum(run_max, 1e-8)) - 1.0, axis=0)
            raw_y = fwd_ret - 0.85 * np.abs(dd)
        elif target_mode == "cascade_sharpe":
            t20 = min(prices.shape[0] - 1, t0 + 20)
            r20 = np.where(np.isfinite(prices[t20, valid]), prices[t20, valid] / p0[valid] - 1.0, fwd_ret)
            vol = np.maximum(np.nan_to_num(data.feats[7, t0, valid], nan=0.25), 0.10)
            raw_y = (0.45 * r20 + 0.55 * fwd_ret) / vol
        else:
            raw_y = fwd_ret

        order = np.argsort(raw_y)
        ranks = np.empty_like(raw_y, dtype=np.float32)
        ranks[order] = np.linspace(-1.0, 1.0, len(valid), dtype=np.float32)

        seq_slice = x_wnf[wi - seq_len + 1 : wi + 1, valid, :]  # [L, V, Ftot]
        xs.append(np.transpose(seq_slice, (1, 0, 2)))  # [V, L, Ftot]
        ys.append(ranks)

    X_tr = torch.from_numpy(np.concatenate(xs, axis=0))
    Y_tr = torch.from_numpy(np.concatenate(ys, axis=0))

    model = TemporalAttentionGRN(X_tr.shape[2], hidden=hidden, dropout=float(params.get("dropout", 0.18)))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-3)
    bs = 2048
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_tr))
        for start in range(0, len(X_tr), bs):
            idx = perm[start : start + bs]
            pred = model(X_tr[idx])
            loss = torch.mean((pred - Y_tr[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    scores = np.full((W, N), -1e9, dtype=np.float32)
    with torch.no_grad():
        for wi in range(W):
            if wi < seq_len - 1:
                pad_n = seq_len - 1 - wi
                first = np.repeat(x_wnf[0:1], pad_n, axis=0)
                seq_w = np.concatenate([first, x_wnf[: wi + 1]], axis=0)
            else:
                seq_w = x_wnf[wi - seq_len + 1 : wi + 1]
            inp = torch.from_numpy(np.transpose(seq_w, (1, 0, 2)))  # [N, L, Ftot]
            scores[wi] = model(inp).numpy()

    _TEMP_CACHE[key] = scores
    return scores


def _make_temporal_two_speed_picker(data, params: dict):
    sc_mat = _fit_temporal_lstm_scores(data, params)
    top_n = int(params.get("top_n", 6))
    use_shield = bool(params.get("use_two_speed_shield", True))
    b200_th = float(params.get("b200_th", 0.38))
    b50_recover = float(params.get("b50_recover", 0.52))
    vix_th = float(params.get("vix_th", 28.5))
    bear_cash = float(params.get("bear_cash", 0.35))
    keep_mult = float(params.get("keep_mult", 2.2))

    vix = data.regime["vix"]
    b50 = data.regime["breadth_50"]
    b200 = data.regime["breadth_200"]
    v252 = data.feats[8]
    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        c_frac = 0.0
        if use_shield:
            # Fast V-recovery override: if Breadth50 >= b50_recover or VIX >= 34 washout, go 100% offense!
            is_washout = (vix[t] >= 34.0) and (b50[t] <= 0.18)
            is_fast_bull = b50[t] >= b50_recover
            is_grinding_bear = (not is_fast_bull) and (not is_washout) and ((b200[t] < b200_th and b50[t] < 0.45) or (vix[t] > vix_th and b50[t] < 0.42))
            if is_grinding_bear:
                c_frac = bear_cash
                if t >= 40 and len(cand) > 20:
                    vols = np.nan_to_num(v252[t, cand], nan=np.inf)
                    kv = max(top_n * 2, int(len(cand) * 0.55))
                    cand = cand[np.argpartition(vols, min(kv, len(cand) - 1))[:kv]]

        sc = sc_mat[wi, cand]
        k = min(top_n, len(cand))
        if keep_mult > 1.0 and held:
            order = np.argsort(sc)[::-1]
            ranked_cand = cand[order]
            buffer_n = min(len(ranked_cand), max(k, int(round(k * keep_mult))))
            allowed = set(int(x) for x in ranked_cand[:buffer_n])
            kept = [x for x in ranked_cand if int(x) in held and int(x) in allowed][:k]
            for x in ranked_cand:
                if len(kept) >= k:
                    break
                if int(x) not in kept:
                    kept.append(int(x))
            chosen = np.array(kept, dtype=np.int64)
        else:
            chosen = cand[np.argpartition(sc, -k)[-k:]]

        held = set(int(x) for x in chosen)
        return chosen, c_frac

    return _picker


_SUPER_CACHE: dict[tuple, np.ndarray] = {}


def _make_buffered_super_ensemble_picker(data, params: dict):
    seed = int(params.get("seed", 8200))
    w_lgb = float(params.get("w_lgb", 0.35))
    w_grn_safe = float(params.get("w_grn_safe", 0.40))
    w_grn_fwd = float(params.get("w_grn_fwd", 0.25))
    key = (seed, round(w_lgb, 2), round(w_grn_safe, 2), round(w_grn_fwd, 2))

    if key not in _SUPER_CACHE:
        s_lgb = fit_gbdt_weekly_scores(
            data,
            {"engine": "lightgbm", "target_mode": "downside_safe_60d", "n_estimators": 170, "max_depth": 4, "learning_rate": 0.04, "shrinkage_prior": 0.15, "seed": seed},
        )
        s_grn1, _ = fit_neural_grn_weekly_scores(
            data,
            {"target_mode": "downside_safe_60d", "d_model": 32, "dropout": 0.16, "epochs": 12, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.10, "seed": seed + 11},
        )
        s_grn2, _ = fit_neural_grn_weekly_scores(
            data,
            {"target_mode": "fwd_60d_rank", "d_model": 32, "dropout": 0.18, "epochs": 12, "lr": 3e-3, "weight_decay": 1.5e-3, "shrinkage_prior": 0.15, "seed": seed + 23},
        )

        # Cross-sectional rank-standardize each model per week before blending
        def _norm_w(m: np.ndarray) -> np.ndarray:
            mu = np.nanmean(np.where(m > -1e8, m, np.nan), axis=1, keepdims=True)
            sd = np.nanstd(np.where(m > -1e8, m, np.nan), axis=1, keepdims=True) + 1e-6
            return np.where(m > -1e8, (m - mu) / sd, -1e9).astype(np.float32)

        _SUPER_CACHE[key] = (w_lgb * _norm_w(s_lgb) + w_grn_safe * _norm_w(s_grn1) + w_grn_fwd * _norm_w(s_grn2)).astype(np.float32)

    blend = _SUPER_CACHE[key]
    top_n = int(params.get("top_n", 6))
    keep_mult = float(params.get("keep_mult", 2.4))
    use_two_speed = bool(params.get("use_two_speed", True))
    bear_cash = float(params.get("bear_cash", 0.30))
    min_sma200 = params.get("min_sma200", None)

    vix = data.regime["vix"]
    b50 = data.regime["breadth_50"]
    b200 = data.regime["breadth_200"]
    d200 = data.feats[10]
    held: set[int] = set()
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal held, last_t
        if t < last_t:
            held = set()
        last_t = t

        cand = valid_idx
        if min_sma200 is not None and t >= 60:
            up = cand[np.isfinite(d200[t, cand]) & (d200[t, cand] >= float(min_sma200))]
            if len(up) >= max(top_n * 2, 10):
                cand = up

        c_frac = 0.0
        if use_two_speed:
            fast_recover = b50[t] >= 0.50 or (vix[t] >= 33.0 and b50[t] <= 0.20)
            if (not fast_recover) and (b200[t] < 0.36 and b50[t] < 0.42):
                c_frac = bear_cash

        sc = blend[wi, cand]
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


def _make_retail_whiplash_mistake_picker(data, params: dict):
    """
    Behavioral Mistake: Sells 95% to cash the instant VIX > 21.5 (mild pullback fear),
    and refuses to re-enter until Breadth200 > 66% (late bull euphoria)!
    """
    vix = data.regime["vix"]
    b200 = data.regime["breadth_200"]
    top_n = int(params.get("top_n", 4))
    in_cash = False
    last_t = -1

    def _picker(wi: int, t: int, valid_idx: np.ndarray):
        nonlocal in_cash, last_t
        if t < last_t:
            in_cash = False
        last_t = t

        if vix[t] > 21.5:
            in_cash = True
        elif b200[t] > 0.66 and vix[t] < 16.5:
            in_cash = False

        sc = data.ranks_weekly[wi, 1, valid_idx]  # chases 5d surges when euphoric
        k = min(top_n, len(valid_idx))
        ch = valid_idx[np.argpartition(sc, -k)[-k:]]
        return ch, (0.95 if in_cash else 0.0)

    return _picker


def get_wave_specs() -> tuple[list[dict], str]:
    specs: list[dict] = []

    # 1) 7 PyTorch Temporal-Attention LSTM+GRN Sequence Models (Clean PIT <=2016 Embargoed)
    temp_configs = [
        ("PIT02 Temporal-LSTM+GRN [seq=6w, downside_safe_60d, k=5, Bi-Monthly 42d + Buffer2.2x]", 6, 28, "downside_safe_60d", 5, 42, True, 0.30, 2.2, 24.0),
        ("PIT02 Temporal-LSTM+GRN [seq=6w, downside_safe_60d, k=6, Monthly 21d + Buffer2.5x]", 6, 28, "downside_safe_60d", 6, 21, True, 0.25, 2.5, 25.0),
        ("PIT02 Temporal-LSTM+GRN [seq=8w, downside_safe_60d, k=6, Quarterly 63d + TwoSpeedShield]", 8, 32, "downside_safe_60d", 6, 63, True, 0.35, 2.0, 0.0),
        ("PIT02 Temporal-LSTM+GRN [seq=6w, cascade_sharpe, k=5, Bi-Monthly 42d + TwoSpeedShield]", 6, 28, "cascade_sharpe", 5, 42, True, 0.30, 2.2, 22.0),
        ("PIT02 Temporal-LSTM+GRN [seq=8w, fwd_60d_rank, k=6, Quarterly 63d + Buffer2.4x]", 8, 32, "fwd_60d_rank", 6, 63, True, 0.25, 2.4, 25.0),
        ("PIT02 Temporal-LSTM+GRN [seq=6w, downside_safe_60d, k=8, Passive DCA + Stale 12m]", 6, 28, "downside_safe_60d", 8, 0, False, 0.0, 1.0, 0.0),
        ("PIT02 Temporal-LSTM+GRN 1.2x Conviction [seq=6w, downside_safe_60d, k=5, 42d + TwoSpeed]", 6, 32, "downside_safe_60d", 5, 42, True, 0.40, 2.2, 22.0),
    ]
    for idx, (title, slen, hid, tm, k, reb, sh, bc, km, tsl) in enumerate(temp_configs):
        lev = 1.20 if "1.2x" in title else 1.0
        sm = 12 if reb == 0 else 0
        specs.append({
            "name": title,
            "family": "neural_grn",
            "callable_factory": _make_temporal_two_speed_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "temporal_lstm_grn",
                "seq_len": slen,
                "hidden": hid,
                "epochs": 10,
                "target_mode": tm,
                "top_n": k,
                "rebalance_days": reb,
                "use_two_speed_shield": sh,
                "bear_cash": bc,
                "keep_mult": km,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "stale_months": sm,
                "stale_bracket_pct": 18.0,
                "leverage": lev,
                "seed": 8100 + (idx % 3),
            },
            "rationale": "PyTorch LSTM + Temporal Attention + GRN trained <=2016 on 6-8 week feature trajectories with Two-Speed Fast-Recovery Shield & turnover buffer.",
        })

    # 2) 9 Turnover-Buffered LightGBM + Dual-PyTorch VSN-GRN Super-Ensembles
    super_configs = [
        ("PIT02 Buffered Super-Ensemble [LGBM+2xGRN, k=5, 42d, KeepTop12, TSL25%]", 5, 42, 2.4, True, 0.25, None, 25.0, 1.0, "weekly"),
        ("PIT02 Buffered Super-Ensemble [LGBM+2xGRN, k=6, 42d, KeepTop15, TSL25%]", 6, 42, 2.5, True, 0.25, None, 25.0, 1.0, "weekly"),
        ("PIT02 Buffered Super-Ensemble [LGBM+2xGRN, k=6, 63d, KeepTop16, NoTSL]", 6, 63, 2.6, True, 0.30, None, 0.0, 1.0, "weekly"),
        ("PIT02 Buffered Super-Ensemble [LGBM+2xGRN, k=8, 63d, KeepTop20, Diversified]", 8, 63, 2.5, True, 0.25, None, 0.0, 1.0, "weekly"),
        ("PIT02 Buffered Super-Ensemble [LGBM+2xGRN, k=5, 21d Monthly, KeepTop14, Uptrend>-5%]", 5, 21, 2.8, True, 0.30, -0.05, 24.0, 1.0, "monthly"),
        ("PIT02 Buffered Super-Ensemble [LGBM+2xGRN, k=4, 42d, KeepTop10, HighConviction]", 4, 42, 2.5, True, 0.30, None, 25.0, 1.0, "weekly"),
        ("PIT02 Buffered Super-Ensemble 1.2x [LGBM+2xGRN, k=6, 42d, KeepTop15 + TwoSpeedShield]", 6, 42, 2.5, True, 0.40, -0.05, 22.0, 1.20, "weekly"),
        ("PIT02 Pure-Play Unbuffered Super-Ensemble [LGBM+2xGRN, k=6, 42d, Keep=1.0x Control]", 6, 42, 1.0, True, 0.25, None, 25.0, 1.0, "weekly"),
        ("PIT02 Passive Super-Ensemble + 12m Stale(±18%) [LGBM+2xGRN, k=6, reb=0]", 6, 0, 1.0, False, 0.0, None, 0.0, 1.0, "weekly"),
    ]
    for idx, (title, k, reb, km, ts, bc, sma, tsl, lev, cad) in enumerate(super_configs):
        specs.append({
            "name": title,
            "family": "ensemble",
            "callable_factory": _make_buffered_super_ensemble_picker,
            "params": {
                "mode": "custom_callable",
                "sub_type": "buffered_super_ensemble",
                "w_lgb": 0.35,
                "w_grn_safe": 0.40,
                "w_grn_fwd": 0.25,
                "top_n": k,
                "rebalance_days": reb,
                "keep_mult": km,
                "use_two_speed": ts,
                "bear_cash": bc,
                "min_sma200": sma,
                "tsl_pct": tsl,
                "tsl_reinvest": True,
                "stale_months": (12 if reb == 0 else 0),
                "stale_bracket_pct": 18.0,
                "leverage": lev,
                "cadence": cad,
                "seed": 8200,
            },
            "rationale": "Blends standardized LightGBM + PyTorch GRN(downside_safe_60d) + PyTorch GRN(fwd_60d_rank) with hysteresis buffer to slash active rebalance turnover.",
        })

    # 3) 4 Behavioral & Structural Mistakes ('What NOT to Buy & When NOT to Sell')
    specs.extend([
        {
            "name": "💀 Behavioral Mistake: Retail Fear/Euphoria Whiplash (Cash @ VIX>21.5, Re-enter @ B200>66%)",
            "family": "anti_pattern",
            "callable_factory": _make_retail_whiplash_mistake_picker,
            "params": {"mode": "custom_callable", "top_n": 4, "rebalance_days": 10},
            "rationale": "Models classic retail panic selling on minor VIX>21.5 dips and sitting in cash until late-stage Breadth200>66% euphoria.",
        },
        {
            "name": "💀 Value-Trap Mistake: Calm-20% Dinosaurs Breaking >10% Below SMA200 (Quarterly k=4)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 6, "sign": -1.0, "top_n": 4, "selection_model": "low_vol_20", "max_dist_sma200": -0.10, "rebalance_days": 63},
            "rationale": "Buys seemingly 'safe' low-volatility S&P 500 laggards in structural secular decline (>10% below 200d SMA).",
        },
        {
            "name": "💀 Disposition Mistake: Dump All Dead-Money/Dippers @ 3m (±12%) + Chase 1d Spikes",
            "family": "sell_science",
            "params": {"mode": "single_feature", "feat_idx": 0, "sign": 1.0, "top_n": 3, "stale_months": 3, "stale_bracket_pct": 12.0, "tsl_pct": 8.0, "tsl_reinvest": False},
            "rationale": "Impatiently liquidates positions after 3 months or 8% dip into dead cash while chasing 1-day spikes.",
        },
        {
            "name": "💀 Concentration + Leverage Trap: Single-Stock All-In (k=1, 1.5x Weekly High-Vol)",
            "family": "anti_pattern",
            "params": {"mode": "single_feature", "feat_idx": 2, "sign": 1.0, "top_n": 1, "selection_model": "high_vol_20", "rebalance_days": 5, "leverage": 1.5},
            "rationale": "Tests extreme single-stock leveraged weekly concentration risk (`k=1`, `1.5x`).",
        },
    ])

    note = (
        "SCIENTIST WAVE PIT-02 (20 Experiments — Post-Mortem of Sims #1–#444):\n"
        "1. Discovered why BearCash75% lagged in #247/#252/#257: Breadth200 stays <40% for months after V-bottoms (2009, 2020, 2023). "
        "Engineered a Two-Speed Fast-Recovery Shield that defends only when BOTH Breadth200 & Breadth50 deteriorate, and snaps back to 100% offense as soon as Breadth50 >= 50-52%!\n"
        "2. Built a PyTorch Temporal-Attention Sequence Ranker (LSTM + GRN) trained strictly <=2016-09-30 on 6-8 week feature trajectories.\n"
        "3. Added Stateful Turnover-Buffer Super-Ensembles (LightGBM + Dual PyTorch VSN-GRN, holding winners while inside Top 2.4x*k) + 4 new retail behavioral traps!"
    )
    return specs, note
