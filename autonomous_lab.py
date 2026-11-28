"""
Autonomous 1,000-Simulation Research Lab Runner (6-Hour Edison Loop).

Executes Waves of strategy, regime-switching, WIC-macro, LightGBM/GBDT,
PyTorch Neural Variable-Selection/GRN, and Ensemble experiments.
Streams EVERY individual simulation (#1, #2, #3...) immediately to
data/lab_experiments.jsonl so http://127.0.0.1:8000/lab updates live!
Also hot-loads custom Scientist wave plugins placed in lab_waves/*.py.
"""
from __future__ import annotations

import importlib.util
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from lab_engine import (
    FEATURE_NAMES,
    MarketLabData,
    classify_current_regime,
    evaluate_picker,
    fit_gbdt_weekly_scores,
    fit_neural_grn_weekly_scores,
    load_lab_data,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WAVES_DIR = BASE_DIR / "lab_waves"
try:
    WAVES_DIR.mkdir(exist_ok=True)
except OSError:
    pass

EXP_PATH = DATA_DIR / "lab_experiments.jsonl"
CHAMP_PATH = DATA_DIR / "lab_champions.json"
NOTES_PATH = DATA_DIR / "lab_notebook.jsonl"
STATUS_PATH = DATA_DIR / "lab_status.json"
LEADERBOARD_MD = BASE_DIR / "LAB_LEADERBOARD.md"


def make_score_picker(
    data: MarketLabData,
    score_fn,
    top_n: int = 5,
    low_vol_keep: float = 1.0,
    min_dist_sma200: float | None = None,
    bear_cash_frac: float = 0.0,
    bear_breadth_thresh: float = 0.35,
    bear_stress_thresh: float = 0.9,
):
    """Wrap a cross-sectional score function into a fast weekly picker with optional regime gates."""
    vol_252 = data.feats[8]
    dist_200 = data.feats[10]
    b200 = data.regime["breadth_200"]
    stress = data.regime["macro_stress"]

    def _picker(wi: int, t: int, valid_idx: np.ndarray) -> tuple[np.ndarray, float]:
        cand = valid_idx
        if min_dist_sma200 is not None and t >= 60:
            d2 = dist_200[t, cand]
            safe = cand[np.isfinite(d2) & (d2 >= min_dist_sma200)]
            if len(safe) >= max(top_n, 8):
                cand = safe
        if low_vol_keep < 0.999 and t >= 40:
            v = vol_252[t, cand]
            keep_k = max(top_n, int(len(cand) * low_vol_keep))
            if keep_k < len(cand):
                cand = cand[np.argpartition(np.nan_to_num(v, nan=np.inf), keep_k)[:keep_k]]

        sc = score_fn(wi, t, cand)
        finite = np.isfinite(sc)
        cand = cand[finite]
        sc = sc[finite]
        if len(cand) == 0:
            return np.array([], dtype=np.int32), 1.0

        k = min(top_n, len(cand))
        chosen = cand[np.argpartition(sc, -k)[-k:]]

        cash_frac = 0.0
        if bear_cash_frac > 0.0:
            if b200[t] < bear_breadth_thresh or stress[t] > bear_stress_thresh:
                cash_frac = bear_cash_frac
        return chosen, cash_frac

    return _picker


def build_wave_1_baselines_and_heuristics() -> list[dict]:
    """Wave 1 (Sims 1-25): Core Benchmarks & Heuristic Grid (Dip vs Momentum vs Low-Vol vs Exits)."""
    specs = [
        {"name": "S&P 500 Equal-Weight Benchmark", "family": "baseline", "params": {"mode": "equal_weight"}, "rationale": "Transparent baseline every strategy & ML model must beat."},
        {"name": "Calm-50% Equal-Weight Sleeve", "family": "baseline", "params": {"mode": "equal_low_vol", "keep": 0.50}, "rationale": "Tests low-volatility anomaly without stock picking."},
        {"name": "Calm-20% Equal-Weight Sleeve (~80 Stocks)", "family": "baseline", "params": {"mode": "equal_low_vol", "keep": 0.20}, "rationale": "Ultra-calm defensive S&P 500 sleeve."},
    ]
    # Classic dip & momentum heuristics
    configs = [
        ("Weekly Dip Top-5 (5d Losers)", 1, -1.0, 5, 1.0, None, 0.0, 0),
        ("Weekly Dip Top-10 (5d Losers)", 1, -1.0, 10, 1.0, None, 0.0, 0),
        ("Weekly Momentum Top-5 (5d Gainers)", 1, 1.0, 5, 1.0, None, 0.0, 0),
        ("Monthly Dip Top-5 (20d Losers)", 3, -1.0, 5, 1.0, None, 0.0, 0),
        ("6-Month Momentum Top-5 (126d)", 5, 1.0, 5, 1.0, None, 0.0, 0),
        ("Academic 12-1 Momentum Top-5", 6, 1.0, 5, 1.0, None, 0.0, 0),
        ("Academic 12-1 Momentum Top-10", 6, 1.0, 10, 1.0, None, 0.0, 0),
        ("Quality Sharpe-6m Top-5", 12, 1.0, 5, 1.0, None, 0.0, 0),
        ("Quality Sharpe-6m Top-10", 12, 1.0, 10, 1.0, None, 0.0, 0),
        ("Safe Dip-5 (5d Losers, > -15% SMA200)", 1, -1.0, 5, 1.0, -0.15, 0.0, 0),
        ("Uptrend Pullback Dip-5 (5d Losers above SMA200)", 1, -1.0, 5, 1.0, 0.0, 0.0, 0),
        ("Calm-50% Dip Top-5 (5d Losers)", 1, -1.0, 5, 0.50, None, 0.0, 0),
        ("Calm-20% Dip Top-5 (5d Losers)", 1, -1.0, 5, 0.20, None, 0.0, 0),
        ("Calm-50% 12-1 Momentum Top-5", 6, 1.0, 5, 0.50, None, 0.0, 0),
        ("Calm-20% Quality Sharpe Top-5", 12, 1.0, 5, 0.20, None, 0.0, 0),
        ("Safe Dip-5 + 20% Trailing Stop", 1, -1.0, 5, 1.0, -0.15, 20.0, 0),
        ("Safe Dip-5 + 12m Stale Rotation (±5%)", 1, -1.0, 5, 1.0, -0.15, 0.0, 12),
        ("12-1 Momentum Top-5 + 25% Trailing Stop", 6, 1.0, 5, 1.0, None, 25.0, 0),
        ("12-1 Momentum Top-5 + 9m Stale Rotation", 6, 1.0, 5, 1.0, None, 0.0, 9),
        ("Uptrend Pullback Dip-10 + Calm-50%", 1, -1.0, 10, 0.50, 0.0, 0.0, 0),
        ("20d Oversold Pullback in Uptrend (SMA200>0)", 3, -1.0, 5, 0.50, 0.0, 0.0, 0),
        ("Durability Shallow-Drawdown Top-10", 11, 1.0, 10, 0.50, None, 0.0, 0),
    ]
    for title, fi, sign, k, lv, sma_min, tsl, stale in configs:
        specs.append({
            "name": title,
            "family": "heuristic",
            "params": {
                "mode": "single_feature",
                "feature": FEATURE_NAMES[fi],
                "feat_idx": fi,
                "sign": sign,
                "top_n": k,
                "low_vol_keep": lv,
                "min_dist_sma200": sma_min,
                "tsl_pct": tsl,
                "stale_months": stale,
            },
            "rationale": f"Tests {FEATURE_NAMES[fi]} ({'high' if sign>0 else 'contrarian'}) k={k}, low_vol={lv}, sma200_floor={sma_min}, TSL={tsl}%, Stale={stale}m.",
        })
    return specs


def build_wave_2_regime_switchers() -> list[dict]:
    """Wave 2 (Sims 26-50): Market Regime State-Machines (Bull vs Choppy vs Bear/Volatile)."""
    specs = []
    # Combinations of Bull Offense + Bear Defense + Trigger Thresholds
    bull_modes = [
        ("UptrendDip5", {"feat": 1, "sign": -1.0, "sma200": 0.0, "lv": 1.0}),
        ("Mom12_1_Top5", {"feat": 6, "sign": 1.0, "sma200": 0.0, "lv": 1.0}),
        ("QualityMomBlend", {"blend": [(12, 0.5), (6, 0.3), (1, -0.2)], "sma200": -0.05, "lv": 0.65}),
        ("SafeDip20d", {"feat": 3, "sign": -1.0, "sma200": -0.05, "lv": 0.60}),
        ("SharpePullback", {"blend": [(12, 0.65), (1, -0.35)], "sma200": 0.0, "lv": 0.70}),
    ]
    bear_modes = [
        ("Calm20_Durability", {"blend": [(11, 0.6), (12, 0.4)], "lv": 0.20, "cash": 0.0}),
        ("Calm20_HalfCash", {"blend": [(11, 0.6), (12, 0.4)], "lv": 0.20, "cash": 0.45}),
        ("LowVol_OversoldCapitulation", {"blend": [(3, -0.5), (11, 0.5)], "lv": 0.30, "cash": 0.0}),
        ("QualityFortress_30Cash", {"blend": [(12, 0.5), (11, 0.5)], "lv": 0.25, "cash": 0.30}),
        ("PureDefensiveCash70", {"blend": [(11, 1.0)], "lv": 0.20, "cash": 0.70}),
    ]
    idx = 0
    for b_name, b_cfg in bull_modes:
        for d_name, d_cfg in bear_modes:
            b_thresh = [0.40, 0.45, 0.50][idx % 3]
            vix_thresh = [22.0, 25.0, 28.0][(idx // 3) % 3]
            top_n = 5 if idx % 2 == 0 else 8
            specs.append({
                "name": f"RegimeSwitch: {b_name} -> {d_name} (B200<{int(b_thresh*100)}% / VIX>{int(vix_thresh)})",
                "family": "regime_switch",
                "params": {
                    "mode": "regime_switch",
                    "bull": b_cfg,
                    "bear": d_cfg,
                    "breadth_thresh": b_thresh,
                    "vix_thresh": vix_thresh,
                    "top_n": top_n,
                    "tsl_pct": 0.0 if idx % 3 != 2 else 22.0,
                },
                "rationale": f"Switches from {b_name} in healthy breadth/vol tapes to {d_name} when Breadth200 < {b_thresh:.2f} or VIX > {vix_thresh}.",
            })
            idx += 1
    return specs


def build_wave_3_wic_macro_durability() -> list[dict]:
    """Wave 3 (Sims 51-75): WIC Long-Horizon Durability + Macro-Stress Conditional Factor Models."""
    rng = random.Random(303)
    specs = []
    presets = [
        ("WIC Classic Prior (Durability+Quality+Mom-Vol)", {12: 0.35, 11: 0.30, 6: 0.25, 8: -0.25, 1: -0.15}, 0.0, 8, 0.70),
        ("WIC Compounder Pullback (High Sharpe + 5d Dip)", {12: 0.45, 11: 0.25, 9: 0.15, 1: -0.35, 8: -0.15}, 0.0, 5, 0.60),
        ("WIC Compounder Pullback Top-8", {12: 0.45, 11: 0.25, 6: 0.20, 1: -0.35, 8: -0.20}, -0.05, 8, 0.65),
        ("WIC Macro-Adaptive Tilt (Stress Shifts Mom->Quality)", "macro_adaptive_1", -0.05, 6, 0.60),
        ("WIC Yield-Curve & Credit-Spread Defender", "macro_adaptive_2", -0.10, 8, 0.50),
    ]
    for name, weights, sma_f, k, lv in presets:
        specs.append({
            "name": name,
            "family": "wic_macro",
            "params": {"mode": "wic_factor", "weights": weights, "min_dist_sma200": sma_f, "top_n": k, "low_vol_keep": lv},
            "rationale": "Applies WIC rank-normalized durability, rolling Sharpe, and macro-stress conditioning.",
        })

    # 20 randomized WIC conditional factor-macro hybrids
    for i in range(20):
        w_sharpe = round(rng.uniform(0.15, 0.55), 2)
        w_dur = round(rng.uniform(0.10, 0.45), 2)
        w_mom = round(rng.uniform(-0.10, 0.45), 2)
        w_dip5 = round(rng.uniform(-0.45, 0.05), 2)
        w_dip20 = round(rng.uniform(-0.30, 0.10), 2)
        w_vol = round(rng.uniform(-0.40, -0.05), 2)
        stress_shift = round(rng.uniform(0.15, 0.60), 2)
        k = rng.choice([5, 6, 8, 10])
        lv = rng.choice([0.40, 0.55, 0.70, 0.85, 1.0])
        sma_f = rng.choice([None, -0.15, -0.05, 0.0])
        cash_b = rng.choice([0.0, 0.0, 0.25, 0.40])
        specs.append({
            "name": f"WIC Macro-Factor Hybrid v{i+1} (Q{w_sharpe}/D{w_dur}/Dip{abs(w_dip5)}/k{k})",
            "family": "wic_macro",
            "params": {
                "mode": "wic_factor",
                "weights": {"12": w_sharpe, "11": w_dur, "6": w_mom, "1": w_dip5, "3": w_dip20, "8": w_vol},
                "stress_quality_boost": stress_shift,
                "min_dist_sma200": sma_f,
                "top_n": k,
                "low_vol_keep": lv,
                "bear_cash_frac": cash_b,
            },
            "rationale": f"WIC rank composite shifting +{stress_shift} toward durability/low-vol when WIC macro_stress > 0.5.",
        })
    return specs


def build_wave_4_gbdt_ml() -> list[dict]:
    """Wave 4 (Sims 76-100): Embargoed LightGBM & HistGB Cross-Sectional Rankers (Trained <=2016)."""
    rng = random.Random(404)
    targets = ["cascade_sharpe", "sharpe_20d", "downside_safe_60d", "fwd_60d_rank", "fwd_20d_rank"]
    specs = []
    for i in range(25):
        eng = "lightgbm" if i % 3 != 2 else "histgb"
        t_mode = targets[i % len(targets)]
        shrink = round(rng.choice([0.0, 0.15, 0.25, 0.40, 0.55]), 2)
        depth = rng.choice([3, 4, 5])
        n_est = rng.choice([90, 140, 200])
        lr = rng.choice([0.03, 0.05, 0.07])
        k = rng.choice([5, 6, 8, 10])
        lv = rng.choice([0.50, 0.65, 0.80, 1.0])
        sma_f = rng.choice([None, -0.10, 0.0])
        cash_b = rng.choice([0.0, 0.20, 0.35])
        # Feature subset selection
        if i % 4 == 0:
            f_idx = list(range(len(FEATURE_NAMES)))
        elif i % 4 == 1:
            f_idx = [1, 3, 6, 7, 8, 10, 11, 12]  # Core dip + mom + vol + durability + sharpe
        elif i % 4 == 2:
            f_idx = [0, 1, 2, 3, 7, 9, 10, 12]   # Short-horizon pullback + trend quality
        else:
            f_idx = [4, 5, 6, 8, 10, 11, 12]     # Long-horizon compounder features
        specs.append({
            "name": f"{eng.upper()} Ranker v{i+1} [{t_mode}, shrink={shrink}, k={k}]",
            "family": "gbdt_ml",
            "params": {
                "mode": "gbdt_ml",
                "engine": eng,
                "target_mode": t_mode,
                "shrinkage_prior": shrink,
                "max_depth": depth,
                "n_estimators": n_est,
                "learning_rate": lr,
                "feat_indices": f_idx,
                "top_n": k,
                "low_vol_keep": lv,
                "min_dist_sma200": sma_f,
                "bear_cash_frac": cash_b,
                "seed": 1000 + i,
            },
            "rationale": f"Strictly trained on 2000-2016 ({t_mode}), embargoed before 2017, WIC prior shrinkage={shrink}.",
        })
    return specs


def build_wave_5_neural_grn() -> list[dict]:
    """Wave 5 (Sims 101-125): PyTorch WIC Variable-Selection + Gated Residual Neural Nets."""
    rng = random.Random(505)
    targets = ["cascade_sharpe", "downside_safe_60d", "sharpe_20d", "fwd_60d_rank"]
    specs = []
    for i in range(25):
        t_mode = targets[i % len(targets)]
        d_model = rng.choice([16, 24, 32, 48])
        drop = rng.choice([0.10, 0.18, 0.25, 0.32])
        epochs = rng.choice([8, 12, 16])
        shrink = rng.choice([0.0, 0.20, 0.35, 0.50])
        k = rng.choice([5, 7, 8, 10])
        lv = rng.choice([0.50, 0.70, 0.85, 1.0])
        sma_f = rng.choice([None, -0.10, 0.0])
        cash_b = rng.choice([0.0, 0.25, 0.40])
        specs.append({
            "name": f"PyTorch WIC-VSN/GRN Net v{i+1} [d={d_model}, {t_mode}, k={k}]",
            "family": "neural_grn",
            "params": {
                "mode": "neural_grn",
                "target_mode": t_mode,
                "d_model": d_model,
                "dropout": drop,
                "epochs": epochs,
                "lr": rng.choice([2e-3, 3.5e-3, 5e-3]),
                "weight_decay": rng.choice([5e-4, 2e-3, 5e-3]),
                "shrinkage_prior": shrink,
                "top_n": k,
                "low_vol_keep": lv,
                "min_dist_sma200": sma_f,
                "bear_cash_frac": cash_b,
                "seed": 2000 + i,
            },
            "rationale": f"PyTorch Variable Selection Network + Gated Residual Net trained <=2016 ({t_mode}), learning regime-conditional feature weights.",
        })
    return specs


def execute_spec(data: MarketLabData, spec: dict, score_cache: dict[int, np.ndarray], sim_id: int, collect_curve: bool = False) -> dict:
    p = spec["params"]
    mode = p.get("mode", "single_feature")
    tsl_pct = float(p.get("tsl_pct", 0.0))
    stale_months = int(p.get("stale_months", 0))
    stale_bracket = float(p.get("stale_bracket_pct", 5.0))
    extra_meta = {}

    if mode == "equal_weight":
        picker = lambda wi, t, valid_idx: (valid_idx, 0.0)
    elif mode == "equal_low_vol":
        keep = float(p.get("keep", 0.50))
        v252 = data.feats[8]
        def picker(wi: int, t: int, valid_idx: np.ndarray):
            if t < 40:
                return valid_idx, 0.0
            v = v252[t, valid_idx]
            k = max(10, int(len(valid_idx) * keep))
            ch = valid_idx[np.argpartition(np.nan_to_num(v, nan=np.inf), k)[:k]]
            return ch, 0.0
    elif mode == "single_feature":
        fi = int(p["feat_idx"])
        sign = float(p.get("sign", 1.0))
        fmat = data.feats[fi]
        picker = make_score_picker(
            data,
            lambda wi, t, cand: sign * fmat[t, cand],
            top_n=int(p.get("top_n", 5)),
            low_vol_keep=float(p.get("low_vol_keep", 1.0)),
            min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
    elif mode == "regime_switch":
        b_cfg = p["bull"]
        d_cfg = p["bear"]
        b_th = float(p.get("breadth_thresh", 0.45))
        v_th = float(p.get("vix_thresh", 25.0))
        top_n = int(p.get("top_n", 5))
        b200 = data.regime["breadth_200"]
        vix = data.regime["vix"]
        v252 = data.feats[8]
        d200 = data.feats[10]

        def _score_sub(wi: int, cand: np.ndarray, sub: dict) -> np.ndarray:
            if "blend" in sub:
                acc = np.zeros(len(cand), dtype=np.float32)
                for fi, wt in sub["blend"]:
                    acc += float(wt) * data.ranks_weekly[wi, int(fi), cand]
                return acc
            return float(sub["sign"]) * data.ranks_weekly[wi, int(sub["feat"]), cand]

        def picker(wi: int, t: int, valid_idx: np.ndarray):
            is_bear = (b200[t] < b_th) or (vix[t] > v_th)
            active = d_cfg if is_bear else b_cfg
            cand = valid_idx
            sma_min = active.get("sma200")
            if sma_min is not None and t >= 60:
                safe = cand[np.isfinite(d200[t, cand]) & (d200[t, cand] >= float(sma_min))]
                if len(safe) >= max(top_n, 8):
                    cand = safe
            lv = float(active.get("lv", 1.0))
            if lv < 0.999 and t >= 40:
                keep_k = max(top_n, int(len(cand) * lv))
                if keep_k < len(cand):
                    cand = cand[np.argpartition(np.nan_to_num(v252[t, cand], nan=np.inf), keep_k)[:keep_k]]
            sc = _score_sub(wi, cand, active)
            k = min(top_n, len(cand))
            chosen = cand[np.argpartition(sc, -k)[-k:]]
            return chosen, float(active.get("cash", 0.0)) if is_bear else 0.0

    elif mode == "wic_factor":
        weights = p["weights"]
        stress_boost = float(p.get("stress_quality_boost", 0.25))
        stress = data.regime["macro_stress"]
        ts_arr = data.regime["term_spread"]

        def _wic_score(wi: int, t: int, cand: np.ndarray) -> np.ndarray:
            s_val = stress[t]
            if weights == "macro_adaptive_1":
                if s_val > 0.5:
                    return 0.50 * data.ranks_weekly[wi, 12, cand] + 0.40 * data.ranks_weekly[wi, 11, cand] - 0.30 * data.ranks_weekly[wi, 8, cand]
                return 0.35 * data.ranks_weekly[wi, 12, cand] + 0.35 * data.ranks_weekly[wi, 6, cand] - 0.30 * data.ranks_weekly[wi, 1, cand]
            if weights == "macro_adaptive_2":
                inv_curve = ts_arr[t] < 0.0
                if inv_curve or s_val > 0.4:
                    return 0.55 * data.ranks_weekly[wi, 11, cand] + 0.35 * data.ranks_weekly[wi, 12, cand] - 0.25 * data.ranks_weekly[wi, 7, cand]
                return 0.40 * data.ranks_weekly[wi, 6, cand] + 0.35 * data.ranks_weekly[wi, 12, cand] - 0.25 * data.ranks_weekly[wi, 3, cand]

            acc = np.zeros(len(cand), dtype=np.float32)
            for k_str, wt in weights.items():
                acc += float(wt) * data.ranks_weekly[wi, int(k_str), cand]
            if s_val > 0.5:
                acc += stress_boost * (0.6 * data.ranks_weekly[wi, 11, cand] - 0.4 * data.ranks_weekly[wi, 8, cand])
            return acc

        picker = make_score_picker(
            data,
            _wic_score,
            top_n=int(p.get("top_n", 6)),
            low_vol_keep=float(p.get("low_vol_keep", 0.70)),
            min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
    elif mode == "gbdt_ml":
        sc_mat = fit_gbdt_weekly_scores(data, p)
        score_cache[sim_id] = sc_mat
        picker = make_score_picker(
            data,
            lambda wi, t, cand: sc_mat[wi, cand],
            top_n=int(p.get("top_n", 6)),
            low_vol_keep=float(p.get("low_vol_keep", 0.75)),
            min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
    elif mode == "neural_grn":
        sc_mat, top_vars = fit_neural_grn_weekly_scores(data, p)
        score_cache[sim_id] = sc_mat
        extra_meta["learned_var_weights_pct"] = top_vars
        picker = make_score_picker(
            data,
            lambda wi, t, cand: sc_mat[wi, cand],
            top_n=int(p.get("top_n", 6)),
            low_vol_keep=float(p.get("low_vol_keep", 0.75)),
            min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
    elif mode == "ensemble":
        parent_ids = p.get("parent_ids", [])
        avail = [score_cache[pid] for pid in parent_ids if pid in score_cache]
        if avail:
            blend_mat = np.mean(np.stack(avail, axis=0), axis=0)
        else:
            blend_mat = fit_gbdt_weekly_scores(data, p)
        score_cache[sim_id] = blend_mat
        picker = make_score_picker(
            data,
            lambda wi, t, cand: blend_mat[wi, cand],
            top_n=int(p.get("top_n", 6)),
            low_vol_keep=float(p.get("low_vol_keep", 0.65)),
            min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
            bear_breadth_thresh=float(p.get("bear_breadth_thresh", 0.35)),
        )
    elif mode == "custom_callable" and callable(spec.get("callable_factory")):
        picker = spec["callable_factory"](data, p)
    else:
        raise ValueError(f"Unknown spec mode: {mode}")

    res = evaluate_picker(
        data,
        picker,
        tsl_pct=tsl_pct,
        stale_months=stale_months,
        stale_bracket_pct=stale_bracket,
        collect_curve=collect_curve,
    )
    if extra_meta:
        p = {**p, **extra_meta}
    return {**res, "params": p}


def evolve_next_wave(wave_num: int, history: list[dict], cached_ids: list[int]) -> tuple[list[dict], str]:
    """
    Adaptive Scientist Evolution Engine (strictly guided by pre-2023 discovery_score!).
    Diagnoses winning families/hyperparameters on <=2022 data and proposes 25 new experiments:
      - Cross-bred Regime + WIC Macro models
      - Mutated LightGBM / HistGB rankers around top discovery winners
      - Mutated PyTorch WIC Variable-Selection Neural Nets
      - Multi-Model Ensembles combining diverse top-scoring parents
    """
    rng = random.Random(10000 + wave_num * 97)
    ranked_pre23 = sorted(history, key=lambda x: float(x.get("discovery_score", 0.0)), reverse=True)
    top10 = ranked_pre23[:10]
    fam_means: dict[str, list[float]] = {}
    for e in history:
        fam_means.setdefault(e["family"], []).append(float(e.get("discovery_score", 0.0)))
    best_fam = max(fam_means.items(), key=lambda kv: np.mean(kv[1]))[0] if fam_means else "wic_macro"

    specs: list[dict] = []

    # 1) 7 Mutated children of Top-10 pre-2023 winners
    for i in range(7):
        parent = rng.choice(top10)
        pp = dict(parent.get("params", {}))
        fam = parent["family"]
        if fam in ("baseline", "heuristic"):
            # Upgrade heuristic into a regime-protected WIC hybrid
            fi = int(pp.get("feat_idx", 12))
            sgn = float(pp.get("sign", 1.0))
            k = rng.choice([4, 5, 6, 8, 10])
            lv = rng.choice([0.35, 0.50, 0.65, 0.80])
            sma_f = rng.choice([-0.10, -0.03, 0.0, 0.02])
            cash_b = rng.choice([0.0, 0.20, 0.35, 0.50])
            specs.append({
                "name": f"Evo-W{wave_num}.{i+1}: Protected {FEATURE_NAMES[fi]} + Quality Gate (k={k})",
                "family": "wic_macro",
                "params": {
                    "mode": "wic_factor",
                    "weights": {str(fi): 0.50 * sgn, "12": 0.35, "11": 0.25, "8": -0.20},
                    "stress_quality_boost": round(rng.uniform(0.2, 0.6), 2),
                    "top_n": k,
                    "low_vol_keep": lv,
                    "min_dist_sma200": sma_f,
                    "bear_cash_frac": cash_b,
                    "tsl_pct": rng.choice([0.0, 0.0, 18.0, 25.0]),
                    "stale_months": rng.choice([0, 0, 6, 12]),
                },
                "rationale": f"Evolved from Sim #{parent['sim_id']} by adding WIC durability/Sharpe protection and stress gate.",
            })
        else:
            child_p = json.loads(json.dumps(pp))
            child_p.pop("learned_var_weights_pct", None)
            child_p["top_n"] = rng.choice([4, 5, 6, 7, 8, 10, 12])
            child_p["low_vol_keep"] = round(np.clip(float(child_p.get("low_vol_keep", 0.7)) + rng.uniform(-0.18, 0.18), 0.25, 1.0), 2)
            child_p["min_dist_sma200"] = rng.choice([None, -0.12, -0.05, 0.0, 0.03])
            child_p["bear_cash_frac"] = rng.choice([0.0, 0.15, 0.30, 0.45])
            child_p["tsl_pct"] = rng.choice([0.0, 0.0, 20.0, 28.0])
            child_p["stale_months"] = rng.choice([0, 0, 8, 12])
            child_p["seed"] = wave_num * 100 + i
            if "shrinkage_prior" in child_p:
                child_p["shrinkage_prior"] = round(np.clip(float(child_p["shrinkage_prior"]) + rng.uniform(-0.15, 0.15), 0.0, 0.65), 2)
            specs.append({
                "name": f"Evo-W{wave_num}.{i+1}: Mutated #{parent['sim_id']} (k={child_p['top_n']}, lv={child_p['low_vol_keep']})",
                "family": fam,
                "params": child_p,
                "rationale": f"Refines pre-2023 top performer Sim #{parent['sim_id']} ({parent['name']}) with mutated risk/universe gates.",
            })

    # 2) 6 New LightGBM / HistGB Feature-Interaction Explorers
    targets = ["cascade_sharpe", "downside_safe_60d", "sharpe_20d", "fwd_60d_rank", "fwd_20d_rank"]
    for i in range(6):
        f_sub = sorted(rng.sample(range(len(FEATURE_NAMES)), k=rng.randint(6, 13)))
        t_mode = rng.choice(targets)
        eng = rng.choice(["lightgbm", "lightgbm", "histgb"])
        shrink = round(rng.uniform(0.05, 0.50), 2)
        k = rng.choice([4, 5, 6, 8, 10])
        specs.append({
            "name": f"ML-W{wave_num}.{i+1}: {eng.upper()} [{t_mode}, {len(f_sub)}f, k={k}]",
            "family": "gbdt_ml",
            "params": {
                "mode": "gbdt_ml",
                "engine": eng,
                "target_mode": t_mode,
                "feat_indices": f_sub,
                "n_estimators": rng.choice([100, 150, 220]),
                "max_depth": rng.choice([3, 4, 5]),
                "learning_rate": rng.choice([0.025, 0.04, 0.06]),
                "reg_lambda": rng.choice([1.0, 3.0, 6.0]),
                "shrinkage_prior": shrink,
                "top_n": k,
                "low_vol_keep": rng.choice([0.40, 0.55, 0.70, 0.85, 1.0]),
                "min_dist_sma200": rng.choice([None, -0.08, 0.0]),
                "bear_cash_frac": rng.choice([0.0, 0.20, 0.35]),
                "seed": wave_num * 300 + i,
            },
            "rationale": f"Wave {wave_num} ML subspace search over features {[FEATURE_NAMES[j] for j in f_sub[:4]]}... on <=2016 data.",
        })

    # 3) 5 PyTorch WIC Variable-Selection Neural Net Variants
    for i in range(5):
        t_mode = rng.choice(targets)
        dm = rng.choice([16, 24, 32, 48])
        k = rng.choice([5, 6, 8, 10])
        specs.append({
            "name": f"NeuralGRN-W{wave_num}.{i+1}: VSN-d{dm} [{t_mode}, k={k}]",
            "family": "neural_grn",
            "params": {
                "mode": "neural_grn",
                "target_mode": t_mode,
                "d_model": dm,
                "dropout": round(rng.uniform(0.10, 0.35), 2),
                "epochs": rng.choice([9, 13, 17]),
                "lr": rng.choice([2e-3, 3e-3, 4.5e-3]),
                "weight_decay": rng.choice([5e-4, 2e-3, 6e-3]),
                "shrinkage_prior": round(rng.uniform(0.05, 0.45), 2),
                "top_n": k,
                "low_vol_keep": rng.choice([0.45, 0.65, 0.80, 1.0]),
                "min_dist_sma200": rng.choice([None, -0.08, 0.0]),
                "bear_cash_frac": rng.choice([0.0, 0.25, 0.40]),
                "seed": wave_num * 500 + i,
            },
            "rationale": f"Wave {wave_num} PyTorch Variable-Selection GRN testing nonlinear regime × stock interactions.",
        })

    # 4) 4 Regime-Switching & WIC Macro Contrarian/Momentum Hybrids
    for i in range(4):
        b_th = round(rng.uniform(0.32, 0.52), 2)
        v_th = round(rng.uniform(21.0, 29.0), 1)
        k = rng.choice([5, 6, 8])
        specs.append({
            "name": f"RegimeMacro-W{wave_num}.{i+1}: Breadth<{int(b_th*100)}%/VIX>{int(v_th)} Switch (k={k})",
            "family": "regime_switch",
            "params": {
                "mode": "regime_switch",
                "bull": {
                    "blend": [
                        (12, round(rng.uniform(0.2, 0.6), 2)),
                        (6, round(rng.uniform(0.1, 0.5), 2)),
                        (1, round(rng.uniform(-0.45, -0.05), 2)),
                    ],
                    "sma200": rng.choice([-0.05, 0.0, 0.03]),
                    "lv": rng.choice([0.60, 0.80, 1.0]),
                },
                "bear": {
                    "blend": [
                        (11, round(rng.uniform(0.35, 0.70), 2)),
                        (12, round(rng.uniform(0.20, 0.50), 2)),
                        (3, round(rng.uniform(-0.35, 0.10), 2)),
                    ],
                    "lv": rng.choice([0.20, 0.30, 0.40]),
                    "cash": rng.choice([0.0, 0.25, 0.45, 0.60]),
                },
                "breadth_thresh": b_th,
                "vix_thresh": v_th,
                "top_n": k,
                "tsl_pct": rng.choice([0.0, 20.0]),
            },
            "rationale": "Dynamic bull/bear state machine blending compounder pullback in bull tapes with low-vol durability in stressed tapes.",
        })

    # 5) 3 Multi-Model Rank Ensembles (combining best cached ML + Neural models)
    top_ml_ids = [e["sim_id"] for e in ranked_pre23 if e["sim_id"] in cached_ids][:8]
    for i in range(3):
        chosen_parents = rng.sample(top_ml_ids, k=min(len(top_ml_ids), rng.randint(2, 4))) if len(top_ml_ids) >= 2 else []
        k = rng.choice([5, 6, 8, 10])
        specs.append({
            "name": f"Ensemble-W{wave_num}.{i+1}: Rank-Blend {chosen_parents} (k={k})",
            "family": "ensemble",
            "params": {
                "mode": "ensemble",
                "parent_ids": chosen_parents,
                "top_n": k,
                "low_vol_keep": rng.choice([0.50, 0.65, 0.80]),
                "min_dist_sma200": rng.choice([-0.08, 0.0]),
                "bear_cash_frac": rng.choice([0.0, 0.20, 0.35]),
                "bear_breadth_thresh": rng.choice([0.32, 0.38]),
            },
            "rationale": f"WIC-style rank-average ensemble combining top pre-2023 ML & Neural models {chosen_parents} so model errors cancel.",
        })

    top3_str = ", ".join([f"#{e['sim_id']} {e['name']} (Val {e['val_roi_pct']}%, DD {e['val_max_dd_pct']}%)" for e in top10[:3]])
    hypothesis = (
        f"Pre-2023 leading family so far: '{best_fam}'. Top validation models: {top3_str}.\n"
        f"Next wave tests 7 targeted mutations of top winners, 6 LightGBM feature-subspace rankers, "
        f"5 PyTorch Variable-Selection GRNs, 4 Breadth/VIX regime switchers, and 3 multi-model ensembles."
    )
    return specs, hypothesis


def load_pending_custom_wave(completed_custom_files: set[str]) -> tuple[str | None, list[dict], str]:
    """Check lab_waves/wave_*.py for custom Scientist-authored experiments."""
    for p in sorted(WAVES_DIR.glob("wave_*.py")):
        if p.name in completed_custom_files:
            continue
        spec_mod = importlib.util.spec_from_file_location(p.stem, p)
        if spec_mod and spec_mod.loader:
            mod = importlib.util.module_from_spec(spec_mod)
            spec_mod.loader.exec_module(mod)
            if hasattr(mod, "get_wave_specs"):
                specs, note = mod.get_wave_specs()
                return p.name, specs, note
    return None, [], ""


def update_champions_and_markdown(data: MarketLabData, history: list[dict], score_cache: dict[int, np.ndarray]):
    if not history:
        return
    top5 = sorted(history, key=lambda x: float(x.get("filament_score", -1e9)), reverse=True)[:5]
    dates = data.bench_full_curve.get("dates", [])
    series = []
    for e in top5:
        curve = e.get("_curve")
        if not curve and "spec_obj" in e:
            try:
                re_eval = execute_spec(data, e["spec_obj"], score_cache, e["sim_id"], collect_curve=True)
                curve = re_eval.get("curve")
                e["_curve"] = curve
            except Exception:
                curve = None
        if curve and curve.get("equity"):
            series.append({
                "label": f"#{e['sim_id']} {e['name']} (Score {e['filament_score']:.1f})",
                "values": curve["equity"],
                "is_benchmark": False,
                "is_cash": False,
            })

    if data.bench_full_curve.get("equity"):
        series.append({
            "label": "S&P 500 Equal-Weight Benchmark",
            "values": data.bench_full_curve["equity"],
            "is_benchmark": True,
            "is_cash": False,
        })
        series.append({
            "label": "Cash Contributed ($500/wk)",
            "values": data.bench_full_curve["contributed"],
            "is_benchmark": False,
            "is_cash": True,
        })

    CHAMP_PATH.write_text(json.dumps({"dates": dates, "series": series}), encoding="utf-8")

    # Write clean GitHub-synced Markdown summary
    top15 = sorted(history, key=lambda x: float(x.get("filament_score", -1e9)), reverse=True)[:15]
    lines = [
        "# Autonomous 1,000-Simulation Strategy & ML Leaderboard",
        "",
        f"- **Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Total Simulations Completed:** {len(history)}",
        f"- **Current #1 Glowing Lightbulb:** Sim #{top15[0]['sim_id']} — **{top15[0]['name']}** (Score `{top15[0]['filament_score']}`, Val 2017–22 `{top15[0]['val_roi_pct']}%`, Vault 2023–26 `{top15[0]['oos_roi_pct']}%`, 5-Yr Win Rate `{top15[0]['win_rate_5yr_pct']}%`)",
        "",
        "| Rank | Sim # | Strategy / ML Model | Family | Score | Val 17–22 ROI | Vault 23–26 ROI | Worst OOS DD | 5-Yr Win % |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, e in enumerate(top15, 1):
        wdd = min(float(e["val_max_dd_pct"]), float(e["oos_max_dd_pct"]))
        lines.append(
            f"| {rank} | #{e['sim_id']} | {e['name']} | `{e['family']}` | **{e['filament_score']:.2f}** | {e['val_roi_pct']}% | {e['oos_roi_pct']}% | {wdd:.1f}% | {e['win_rate_5yr_pct']}% |"
        )
    LEADERBOARD_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_notebook(wave: int, title: str, body: str):
    rec = {
        "wave": wave,
        "title": title,
        "body": body,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }
    with NOTES_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    start_wall = time.time()
    max_hours = 6.0
    min_target_runs = 1000

    print("[Lab] Loading 2000-2026 S&P 500 matrix & WIC macro features...")
    data = load_lab_data()
    regime_str = classify_current_regime(data)
    print(f"[Lab] Ready! {len(data.dates)} days x {len(data.tickers)} stocks | {regime_str}")

    history: list[dict] = []
    if EXP_PATH.exists():
        with EXP_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        history.append(json.loads(line))
                    except Exception:
                        pass

    sim_id = (max(int(e["sim_id"]) for e in history) + 1) if history else 1
    wave_num = (max(int(e.get("wave", 1)) for e in history) + 1) if history else 1
    score_cache: dict[int, np.ndarray] = {}
    completed_custom: set[str] = set()
    done_marker = WAVES_DIR / "completed.json"
    if done_marker.exists():
        try:
            completed_custom = set(json.loads(done_marker.read_text(encoding="utf-8")))
        except Exception:
            completed_custom = set()

    while True:
        elapsed_hr = (time.time() - start_wall) / 3600.0
        if elapsed_hr >= max_hours and len(history) >= min_target_runs:
            break

        custom_file, custom_specs, custom_note = load_pending_custom_wave(completed_custom)
        if custom_file and custom_specs:
            specs = custom_specs
            focus = f"Scientist Custom Wave ({custom_file})"
            append_notebook(wave_num, f"Wave {wave_num} — Custom Scientist Hypothesis ({custom_file})", custom_note)
            completed_custom.add(custom_file)
            done_marker.write_text(json.dumps(sorted(completed_custom)), encoding="utf-8")
        elif wave_num == 1:
            specs = build_wave_1_baselines_and_heuristics()
            focus = "Wave 1: S&P Baselines & Heuristic Grid"
            append_notebook(1, "Wave 1 — Baselines & Pure Heuristics", "Establishing the S&P 500 Equal-Weight & Low-Vol benchmarks across all 6 market eras (2000-2026) and testing pure Dip-Buying, Momentum, 12-1 Momentum, Sharpe, Trailing Stops, and Stale-Share Rotation.")
        elif wave_num == 2:
            specs = build_wave_2_regime_switchers()
            focus = "Wave 2: Bull/Bear Regime State-Machines"
            append_notebook(2, "Wave 2 — Market Regime Switchers", "Testing conditional state-machines that switch from offensive pullback/momentum in healthy breadth tapes to low-vol durability & cash buffers when Breadth200 or VIX signals market stress.")
        elif wave_num == 3:
            specs = build_wave_3_wic_macro_durability()
            focus = "Wave 3: WIC Durability & Macro-Stress Hybrids"
            append_notebook(3, "Wave 3 — WIC Factor & Macro-Stress Hybrids", "Integrating WIC's rank-normalized durability (252d drawdown resilience), rolling Sharpe, yield-curve term_spread, and corporate credit_spread stress shifts.")
        elif wave_num == 4:
            specs = build_wave_4_gbdt_ml()
            focus = "Wave 4: Embargoed LightGBM & HistGB Rankers"
            append_notebook(4, "Wave 4 — Cross-Sectional Gradient-Boosted ML", "Training LightGBM & HistGradientBoosting models strictly on 2000-2016 (embargoed before 2017) across multi-horizon risk-adjusted targets with WIC prior shrinkage.")
        elif wave_num == 5:
            specs = build_wave_5_neural_grn()
            focus = "Wave 5: PyTorch WIC Variable-Selection Neural Nets"
            append_notebook(5, "Wave 5 — PyTorch WIC Variable-Selection + GRN", "Training PyTorch VariableSelectionNetwork + GatedResidualNetwork models on <=2016 data to learn regime-conditioned nonlinear feature weights.")
        else:
            specs, hyp = evolve_next_wave(wave_num, history, list(score_cache.keys()))
            focus = f"Wave {wave_num}: Adaptive ML/Neural Evolution"
            append_notebook(wave_num, f"Wave {wave_num} — Evolutionary & Multi-Model Synthesis", hyp)

        wave_results = []
        best_score_before = max((float(e["filament_score"]) for e in history), default=-1e9)

        for spec in specs:
            elapsed_min = round((time.time() - start_wall) / 60.0, 1)
            runs_this_session = max(1, len(history))
            rate_hr = int(round(runs_this_session / max(0.02, (time.time() - start_wall) / 3600.0)))
            STATUS_PATH.write_text(json.dumps({
                "state": "running",
                "current_wave": wave_num,
                "current_sim": sim_id,
                "current_focus": focus,
                "current_regime": regime_str,
                "target_runs": max(min_target_runs, ((len(history) // 250) + 1) * 250 if len(history) >= 950 else min_target_runs),
                "elapsed_min": elapsed_min,
                "rate_per_hour": rate_hr,
            }), encoding="utf-8")

            try:
                eval_out = execute_spec(data, spec, score_cache, sim_id, collect_curve=False)
            except Exception as exc:
                print(f"[Lab] Sim #{sim_id} failed: {exc}")
                continue

            # Keep score_cache bounded in RAM (top 25 pre-2023 ML/Neural models)
            if len(score_cache) > 28:
                keep_ids = {
                    e["sim_id"]
                    for e in sorted(history, key=lambda x: float(x.get("discovery_score", 0.0)), reverse=True)[:22]
                }
                keep_ids.add(sim_id)
                for old_id in list(score_cache.keys()):
                    if old_id not in keep_ids:
                        score_cache.pop(old_id, None)

            is_new_top5 = len(history) < 5 or eval_out["filament_score"] >= sorted([float(x["filament_score"]) for x in history], reverse=True)[min(4, len(history) - 1)]
            if is_new_top5:
                curve_eval = execute_spec(data, spec, score_cache, sim_id, collect_curve=True)
                curve_obj = curve_eval.get("curve")
            else:
                curve_obj = None

            rec = {
                "sim_id": sim_id,
                "wave": wave_num,
                "name": spec["name"],
                "family": spec["family"],
                "rationale": spec.get("rationale", ""),
                "summary": f"Val17-22: {eval_out['val_roi_pct']}% | Vault23-26: {eval_out['oos_roi_pct']}% | 5YrWin: {eval_out['win_rate_5yr_pct']}%",
                "discovery_score": eval_out["discovery_score"],
                "filament_score": eval_out["filament_score"],
                "val_roi_pct": eval_out["val_roi_pct"],
                "val_cagr_pct": eval_out["val_cagr_pct"],
                "val_max_dd_pct": eval_out["val_max_dd_pct"],
                "oos_roi_pct": eval_out["oos_roi_pct"],
                "oos_cagr_pct": eval_out["oos_cagr_pct"],
                "oos_max_dd_pct": eval_out["oos_max_dd_pct"],
                "full_final_value": eval_out["full_final_value"],
                "full_roi_pct": eval_out["full_roi_pct"],
                "full_max_dd_pct": eval_out["full_max_dd_pct"],
                "win_rate_5yr_pct": eval_out["win_rate_5yr_pct"],
                "worst_5yr_roi_pct": eval_out["worst_5yr_roi_pct"],
                "median_5yr_roi_pct": eval_out["median_5yr_roi_pct"],
                "top1_share_pct": eval_out["top1_share_pct"],
                "eras": eval_out["eras"],
                "params": eval_out["params"],
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            with EXP_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            rec_mem = {**rec, "_curve": curve_obj, "spec_obj": spec}
            history.append(rec_mem)
            wave_results.append(rec)

            if is_new_top5 or sim_id % 10 == 0:
                update_champions_and_markdown(data, history, score_cache)

            # After initial fast 75-sim burst, pace gently (~180-220 sims/hr) so CPU stays cool over 6 hours
            if sim_id > 75 and len(history) >= min_target_runs:
                time.sleep(12.0)
            elif sim_id > 75:
                time.sleep(2.5)

            sim_id += 1

        if wave_results:
            best_w = max(wave_results, key=lambda x: float(x["filament_score"]))
            worst_w = min(wave_results, key=lambda x: float(x["filament_score"]))
            broke_record = float(best_w["filament_score"]) > best_score_before
            rec_tag = "NEW ALL-TIME CHAMPION!" if broke_record else "Completed"
            postmortem = (
                f"[{rec_tag}] Best in Wave {wave_num}: Sim #{best_w['sim_id']} '{best_w['name']}' "
                f"(Score {best_w['filament_score']:.2f}, Val {best_w['val_roi_pct']}%, Vault {best_w['oos_roi_pct']}%, 5YrWin {best_w['win_rate_5yr_pct']}%).\n"
                f"Weakest filament in wave: Sim #{worst_w['sim_id']} '{worst_w['name']}' (Score {worst_w['filament_score']:.2f}, Val DD {worst_w['val_max_dd_pct']}%)."
            )
            append_notebook(wave_num, f"Wave {wave_num} Post-Mortem ({len(wave_results)} sims)", postmortem)
            update_champions_and_markdown(data, history, score_cache)

        wave_num += 1

    STATUS_PATH.write_text(json.dumps({
        "state": "completed",
        "current_wave": wave_num - 1,
        "current_sim": sim_id - 1,
        "current_focus": f"Completed {len(history)} simulations!",
        "current_regime": regime_str,
        "target_runs": len(history),
        "elapsed_min": round((time.time() - start_wall) / 60.0, 1),
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
