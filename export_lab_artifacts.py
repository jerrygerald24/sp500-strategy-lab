"""
Exports all live simulation values, champion curves, Scientist notebook logs,
and concrete 2026 stock predictions/rankings from the Top Anomaly-Proof Champions
+ Top ML/Neural/Regime/WIC models into `results/` so they are continuously backed up to GitHub.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def copy_fast_logs() -> int:
    """Mirror live JSONL/JSON lab artifacts into results/ for GitHub backup."""
    try:
        RESULTS_DIR.mkdir(exist_ok=True)
    except OSError:
        pass

    for fname in ("lab_experiments.jsonl", "lab_notebook.jsonl", "lab_champions.json", "lab_status.json"):
        src = DATA_DIR / fname
        if src.exists():
            shutil.copyfile(src, RESULTS_DIR / fname)

    exp_file = DATA_DIR / "lab_experiments.jsonl"
    if not exp_file.exists():
        return 0
    with exp_file.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _build_picker_for_exp(exp: dict, by_id: dict[int, dict], data, custom_factories: dict, sc_cache: dict):
    from autonomous_lab import make_score_picker
    from lab_engine import fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores

    p = exp.get("params", {})
    mode = p.get("mode", "single_feature")
    top_n = int(p.get("top_n", 6))
    sel_model = str(p.get("selection_model", "all"))
    sim_id = int(exp["sim_id"])

    if exp["name"] in custom_factories or mode == "custom_callable":
        fn = custom_factories.get(exp["name"])
        if fn is not None:
            return fn(data, p), None
        raise ValueError(f"Custom factory not found for {exp['name']}")

    if mode == "gbdt_ml":
        if sim_id not in sc_cache:
            sc_cache[sim_id] = fit_gbdt_weekly_scores(data, p)
        sc_mat = sc_cache[sim_id]
        picker = make_score_picker(
            data, lambda wi, t, cand, m=sc_mat: m[wi, cand], top_n=top_n,
            selection_model=sel_model, min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
        return picker, sc_mat

    if mode == "neural_grn":
        if sim_id not in sc_cache:
            sc_mat, _ = fit_neural_grn_weekly_scores(data, p)
            sc_cache[sim_id] = sc_mat
        sc_mat = sc_cache[sim_id]
        picker = make_score_picker(
            data, lambda wi, t, cand, m=sc_mat: m[wi, cand], top_n=top_n,
            selection_model=sel_model, min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
        return picker, sc_mat

    if mode == "ensemble":
        mats = []
        for pid in p.get("parent_ids", []):
            pid = int(pid)
            if pid in sc_cache:
                mats.append(sc_cache[pid])
            elif pid in by_id:
                _, p_mat = _build_picker_for_exp(by_id[pid], by_id, data, custom_factories, sc_cache)
                if p_mat is not None:
                    mats.append(p_mat)
        blend_mat = np.mean(np.stack(mats, axis=0), axis=0) if mats else fit_gbdt_weekly_scores(data, p)
        sc_cache[sim_id] = blend_mat
        picker = make_score_picker(
            data, lambda wi, t, cand, m=blend_mat: m[wi, cand], top_n=top_n,
            selection_model=sel_model, min_dist_sma200=p.get("min_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
        return picker, blend_mat

    if mode == "single_feature":
        fi = int(p.get("feat_idx", 6))
        sgn = float(p.get("sign", 1.0))
        picker = make_score_picker(
            data, lambda wi, t, cand, fi=fi, sgn=sgn: sgn * data.feats[fi, t, cand],
            top_n=top_n, selection_model=sel_model,
            min_dist_sma200=p.get("min_dist_sma200"), max_dist_sma200=p.get("max_dist_sma200"),
            bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
        return picker, None

    if mode == "wic_factor":
        weights = p.get("weights", {"6": 0.45, "12": 0.35, "11": 0.20})
        stress_boost = float(p.get("stress_quality_boost", 0.25))
        stress = data.regime["macro_stress"]
        ts_arr = data.regime["term_spread"]

        def _wic_sc(wi: int, t: int, cand: np.ndarray) -> np.ndarray:
            s_val = stress[t]
            if weights == "macro_adaptive_1":
                if s_val > 0.5:
                    return 0.50 * data.ranks_weekly[wi, 12, cand] + 0.40 * data.ranks_weekly[wi, 11, cand] - 0.25 * data.ranks_weekly[wi, 8, cand]
                return 0.40 * data.ranks_weekly[wi, 12, cand] + 0.40 * data.ranks_weekly[wi, 6, cand] - 0.20 * data.ranks_weekly[wi, 1, cand]
            if weights == "macro_adaptive_2":
                if ts_arr[t] < 0.0 or s_val > 0.45:
                    return 0.50 * data.ranks_weekly[wi, 11, cand] + 0.40 * data.ranks_weekly[wi, 12, cand] - 0.20 * data.ranks_weekly[wi, 7, cand]
                return 0.45 * data.ranks_weekly[wi, 6, cand] + 0.35 * data.ranks_weekly[wi, 12, cand] - 0.20 * data.ranks_weekly[wi, 3, cand]
            acc = np.zeros(len(cand), dtype=np.float32)
            for k_str, wt in weights.items():
                acc += float(wt) * data.ranks_weekly[wi, int(k_str), cand]
            if s_val > 0.5:
                acc += stress_boost * (0.6 * data.ranks_weekly[wi, 11, cand] - 0.4 * data.ranks_weekly[wi, 8, cand])
            return acc

        picker = make_score_picker(
            data, _wic_sc, top_n=top_n, selection_model=sel_model,
            min_dist_sma200=p.get("min_dist_sma200"), bear_cash_frac=float(p.get("bear_cash_frac", 0.0)),
        )
        return picker, None

    if mode == "regime_switch":
        b_cfg = p["bull"]
        d_cfg = p["bear"]
        b_th = float(p.get("breadth_thresh", 0.42))
        v_th = float(p.get("vix_thresh", 26.0))
        b200 = data.regime["breadth_200"]
        vix = data.regime["vix"]
        v252 = data.feats[8]
        d200 = data.feats[10]

        def _reg_picker(wi: int, t: int, valid_idx: np.ndarray):
            is_bear = (b200[t] < b_th) or (vix[t] > v_th)
            active = d_cfg if is_bear else b_cfg
            cand = valid_idx
            sma_min = active.get("sma200")
            if sma_min is not None and t >= 60:
                safe = cand[np.isfinite(d200[t, cand]) & (d200[t, cand] >= float(sma_min))]
                if len(safe) >= max(top_n, 6):
                    cand = safe
            sm_sub = active.get("sel", "all")
            if sm_sub != "all" and t >= 40 and len(cand) > 12:
                vols = np.nan_to_num(v252[t, cand], nan=np.inf)
                frac = 0.50 if sm_sub == "low_vol_50" else (0.20 if sm_sub == "low_vol_20" else 0.80)
                kv = max(top_n, int(len(cand) * frac))
                if kv < len(cand):
                    cand = cand[np.argpartition(vols, kv)[:kv]]
            if "blend" in active:
                sc = np.zeros(len(cand), dtype=np.float32)
                for fi, wt in active["blend"]:
                    sc += float(wt) * data.ranks_weekly[wi, int(fi), cand]
            else:
                sc = float(active["sign"]) * data.ranks_weekly[wi, int(active["feat"]), cand]
            k = min(top_n, len(cand))
            ch = cand[np.argpartition(sc, -k)[-k:]]
            ch = ch[np.argsort(sc[np.isin(cand, ch)])[::-1]] if len(ch) > 1 else ch
            return ch, float(active.get("cash", 0.0)) if is_bear else 0.0

        return _reg_picker, None

    return (lambda wi, t, valid_idx: (valid_idx[:top_n], 0.0)), None


def export_model_predictions() -> None:
    """
    Evaluate the current Top Clean PIT Champions (Top-4 overall + Top-1 from each
    ML/Neural/Regime/WIC/Ensemble family) to persist concrete 2026 stock picks to GitHub.
    """
    exp_file = DATA_DIR / "lab_experiments.jsonl"
    if not exp_file.exists():
        return
    rows = []
    with exp_file.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    if not rows:
        return

    by_id = {int(r["sim_id"]): r for r in rows}
    by_score = sorted(rows, key=lambda x: float(x.get("filament_score", -1e9)), reverse=True)
    selected: dict[int, dict] = {}
    for r in by_score[:4]:
        selected[int(r["sim_id"])] = r
    for fam in ("gbdt_ml", "neural_grn", "regime_switch", "wic_macro", "ensemble", "heuristic"):
        fam_rows = [r for r in by_score if r.get("family") == fam]
        if fam_rows:
            selected[int(fam_rows[0]["sim_id"])] = fam_rows[0]

    from lab_engine import classify_current_regime, load_lab_data

    data = load_lab_data()
    tickers = data.tickers
    last_weeks = list(range(max(0, len(data.weekly_indices) - 8), len(data.weekly_indices)))
    as_of_date = data.dates[-1].strftime("%Y-%m-%d")
    regime_now = classify_current_regime(data)

    custom_factories: dict[str, object] = {}
    waves_dir = BASE_DIR / "lab_waves"
    if waves_dir.exists():
        for p in sorted(waves_dir.glob("wave_*.py")):
            try:
                spec_m = importlib.util.spec_from_file_location(p.stem, p)
                if spec_m and spec_m.loader:
                    mod = importlib.util.module_from_spec(spec_m)
                    spec_m.loader.exec_module(mod)
                    if hasattr(mod, "get_wave_specs"):
                        w_specs, _ = mod.get_wave_specs()
                        for ws in w_specs:
                            if "callable_factory" in ws:
                                custom_factories[ws["name"]] = ws["callable_factory"]
            except Exception:
                continue

    predictions_out = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe": "Point-in-Time Clean S&P 500 (304 verified constituents, $12 buy floor, pre-inclusion masked)",
        "market_data_through": as_of_date,
        "current_regime": regime_now,
        "total_simulations_evaluated": len(rows),
        "models": [],
    }

    md_lines = [
        "# Anomaly-Proof Clean S&P 500 Model Predictions & 2026 Stock Picks",
        "",
        f"- **Generated:** {predictions_out['generated_at']}",
        f"- **Universe:** `304` Verified Point-in-Time S&P 500 Constituents (`$12` floor; pre-inclusion microcaps & ETFs/ADRs/SPACs purged)",
        f"- **Data Through:** `{as_of_date}` | **Regime:** {regime_now}",
        f"- **Simulations Audited:** {len(rows)}",
        "",
    ]

    sc_cache: dict[int, np.ndarray] = {}
    for sim_id, exp in sorted(selected.items(), key=lambda kv: float(kv[1]["filament_score"]), reverse=True):
        p = exp.get("params", {})
        recent_picks = []
        try:
            picker, sc_mat = _build_picker_for_exp(exp, by_id, data, custom_factories, sc_cache)
            for wi in last_weeks:
                t = int(data.weekly_indices[wi])
                valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] >= 12.0))[0]
                ch, c_frac = picker(wi, t, valid)
                if sc_mat is not None and len(ch) > 1:
                    ch = ch[np.argsort(sc_mat[wi, ch])[::-1]]
                entry = {
                    "date": data.dates[t].strftime("%Y-%m-%d"),
                    "tickers": [str(tickers[i]) for i in ch],
                    "cash_reserve_pct": round(float(c_frac) * 100.0, 1),
                }
                if sc_mat is not None:
                    entry["scores"] = [round(float(sc_mat[wi, i]), 4) for i in ch]
                recent_picks.append(entry)
        except Exception as exc:
            recent_picks.append({"error": str(exc)})

        model_entry = {
            "sim_id": sim_id,
            "name": exp["name"],
            "family": exp["family"],
            "filament_score": exp["filament_score"],
            "full_26yr_roi_pct": exp.get("full_roi_pct"),
            "val_2017_22_ex_top2_roi_pct": exp.get("val_ex_top2_roi_pct"),
            "val_2017_22_raw_roi_pct": exp.get("val_roi_pct"),
            "vault_2023_26_ex_top2_roi_pct": exp.get("oos_ex_top2_roi_pct"),
            "vault_2023_26_raw_roi_pct": exp.get("oos_roi_pct"),
            "win_rate_5yr_pct": exp.get("win_rate_5yr_pct"),
            "top1_profit_share_pct": exp.get("top1_share_pct"),
            "params": p,
            "recent_weekly_predictions": recent_picks,
        }
        predictions_out["models"].append(model_entry)

        latest_p = recent_picks[-1] if recent_picks else {}
        md_lines.append(f"## Sim #{sim_id}: {exp['name']} (`{exp['family']}`)")
        md_lines.append(
            f"- **Score:** `{exp['filament_score']}` | **Full 26-Yr ROI:** `{exp.get('full_roi_pct')}%` | "
            f"**Val Ex-Top2:** `{exp.get('val_ex_top2_roi_pct')}%` (Raw `{exp.get('val_roi_pct')}%`) | "
            f"**Vault 23–26 Ex-Top2:** `{exp.get('oos_ex_top2_roi_pct')}%` (Raw `{exp.get('oos_roi_pct')}%`) | "
            f"**5-Yr Win Rate:** `{exp.get('win_rate_5yr_pct')}%`"
        )
        if "tickers" in latest_p:
            md_lines.append(
                f"- **Latest Clean S&P 500 Picks ({latest_p['date']}):** `{', '.join(latest_p['tickers'])}` "
                f"(Rebalance: `{p.get('rebalance_days', 0)}d`, Cash Shield: `{latest_p.get('cash_reserve_pct', 0)}%`)"
            )
        md_lines.append("")

    (RESULTS_DIR / "model_predictions_2026.json").write_text(json.dumps(predictions_out, indent=2), encoding="utf-8")
    (RESULTS_DIR / "top_models_picks_2026.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    n = copy_fast_logs()
    export_model_predictions()
    print(f"Exported {n} Clean PIT experiments + 2026 model predictions to results/")
