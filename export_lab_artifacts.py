"""
Exports all live simulation values, champion curves, Scientist notebook logs,
and concrete 2026 stock predictions/rankings from the Top Champions + Top ML/Neural
models into `results/` so they are continuously backed up to GitHub.
"""
from __future__ import annotations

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


def export_model_predictions() -> None:
    """
    Evaluate the current Top Champions (overall + best GBDT ML + best PyTorch Neural GRN
    + best Regime Switcher + best WIC Macro) to extract and persist their concrete
    2026 weekly stock predictions & current portfolio picks.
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

    # Select Top-3 overall + Top-1 from each ML/Regime/WIC/Neural family
    by_score = sorted(rows, key=lambda x: float(x.get("filament_score", -1e9)), reverse=True)
    selected: dict[int, dict] = {}
    for r in by_score[:3]:
        selected[int(r["sim_id"])] = r
    for fam in ("gbdt_ml", "neural_grn", "regime_switch", "wic_macro"):
        fam_rows = [r for r in by_score if r.get("family") == fam]
        if fam_rows:
            selected[int(fam_rows[0]["sim_id"])] = fam_rows[0]

    from lab_engine import classify_current_regime, fit_gbdt_weekly_scores, fit_neural_grn_weekly_scores, load_lab_data
    import importlib.util

    data = load_lab_data()
    tickers = data.tickers
    last_weeks = list(range(max(0, len(data.weekly_indices) - 8), len(data.weekly_indices)))
    as_of_date = data.dates[-1].strftime("%Y-%m-%d")
    regime_now = classify_current_regime(data)

    # Load any custom wave modules in case a champion came from a custom Scientist wave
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
        "market_data_through": as_of_date,
        "current_regime": regime_now,
        "total_simulations_evaluated": len(rows),
        "models": [],
    }

    md_lines = [
        "# Saved Model Predictions & Current 2026 Stock Picks",
        "",
        f"- **Generated:** {predictions_out['generated_at']}",
        f"- **Data Through:** `{as_of_date}` | **Regime:** {regime_now}",
        f"- **Simulations Audited:** {len(rows)}",
        "",
    ]

    for sim_id, exp in sorted(selected.items(), key=lambda kv: float(kv[1]["filament_score"]), reverse=True):
        p = exp.get("params", {})
        mode = p.get("mode", "single_feature")
        top_n = int(p.get("top_n", 5))
        recent_picks = []

        try:
            if exp["name"] in custom_factories:
                picker = custom_factories[exp["name"]](data, p)
                for wi in last_weeks:
                    t = int(data.weekly_indices[wi])
                    valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0))[0]
                    ch, c_frac = picker(wi, t, valid)
                    recent_picks.append({
                        "date": data.dates[t].strftime("%Y-%m-%d"),
                        "tickers": [str(tickers[i]) for i in ch],
                        "cash_reserve_pct": round(float(c_frac) * 100.0, 1),
                    })
            elif mode == "gbdt_ml":
                sc_mat = fit_gbdt_weekly_scores(data, p)
                for wi in last_weeks:
                    t = int(data.weekly_indices[wi])
                    valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0))[0]
                    sc = sc_mat[wi, valid]
                    ch = valid[np.argpartition(sc, -top_n)[-top_n:]]
                    ch = ch[np.argsort(sc_mat[wi, ch])[::-1]]
                    recent_picks.append({
                        "date": data.dates[t].strftime("%Y-%m-%d"),
                        "tickers": [str(tickers[i]) for i in ch],
                        "scores": [round(float(sc_mat[wi, i]), 4) for i in ch],
                        "cash_reserve_pct": round(float(p.get("bear_cash_frac", 0.0)) * 100.0, 1),
                    })
            elif mode == "neural_grn":
                sc_mat, var_w = fit_neural_grn_weekly_scores(data, p)
                for wi in last_weeks:
                    t = int(data.weekly_indices[wi])
                    valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0))[0]
                    sc = sc_mat[wi, valid]
                    ch = valid[np.argpartition(sc, -top_n)[-top_n:]]
                    ch = ch[np.argsort(sc_mat[wi, ch])[::-1]]
                    recent_picks.append({
                        "date": data.dates[t].strftime("%Y-%m-%d"),
                        "tickers": [str(tickers[i]) for i in ch],
                        "scores": [round(float(sc_mat[wi, i]), 4) for i in ch],
                        "learned_feature_weights_pct": var_w,
                    })
            else:
                from autonomous_lab import make_score_picker
                if mode == "single_feature":
                    fi = int(p.get("feat_idx", 6))
                    sgn = float(p.get("sign", 1.0))
                    picker = make_score_picker(
                        data,
                        lambda wi, t, cand, fi=fi, sgn=sgn: sgn * data.feats[fi, t, cand],
                        top_n=top_n,
                        low_vol_keep=float(p.get("low_vol_keep", 1.0)),
                        min_dist_sma200=p.get("min_dist_sma200"),
                    )
                else:
                    # Fallback generic rank score for regime_switch / wic_factor
                    from autonomous_lab import execute_spec
                    picker = None
                if picker is not None:
                    for wi in last_weeks:
                        t = int(data.weekly_indices[wi])
                        valid = np.where(np.isfinite(data.prices[t]) & (data.prices[t] > 0))[0]
                        ch, c_frac = picker(wi, t, valid)
                        recent_picks.append({
                            "date": data.dates[t].strftime("%Y-%m-%d"),
                            "tickers": [str(tickers[i]) for i in ch],
                            "cash_reserve_pct": round(float(c_frac) * 100.0, 1),
                        })
        except Exception as exc:
            recent_picks.append({"error": str(exc)})

        model_entry = {
            "sim_id": sim_id,
            "name": exp["name"],
            "family": exp["family"],
            "filament_score": exp["filament_score"],
            "val_2017_22_roi_pct": exp["val_roi_pct"],
            "vault_2023_26_roi_pct": exp["oos_roi_pct"],
            "win_rate_5yr_pct": exp["win_rate_5yr_pct"],
            "params": p,
            "recent_weekly_predictions": recent_picks,
        }
        predictions_out["models"].append(model_entry)

        latest_p = recent_picks[-1] if recent_picks else {}
        md_lines.append(f"## Sim #{sim_id}: {exp['name']} (`{exp['family']}`)")
        md_lines.append(f"- **Score:** `{exp['filament_score']}` | **Val 17–22:** `{exp['val_roi_pct']}%` | **Vault 23–26:** `{exp['oos_roi_pct']}%` | **5-Yr Win Rate:** `{exp['win_rate_5yr_pct']}%`")
        if "tickers" in latest_p:
            md_lines.append(f"- **Latest Picks ({latest_p['date']}):** `{', '.join(latest_p['tickers'])}` (Cash Reserve: `{latest_p.get('cash_reserve_pct', 0)}%`)")
        md_lines.append("")

    (RESULTS_DIR / "model_predictions_2026.json").write_text(json.dumps(predictions_out, indent=2), encoding="utf-8")
    (RESULTS_DIR / "top_models_picks_2026.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    n = copy_fast_logs()
    export_model_predictions()
    print(f"Exported {n} experiments + model predictions to results/")
