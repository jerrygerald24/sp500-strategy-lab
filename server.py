import csv
import io
import json
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FRESH_PKL = BASE_DIR / "data" / "sp500_pit_500_fresh.pkl"
CLEAN_PKL = BASE_DIR / "data" / "sp500_pit_clean_matrix.pkl"
FULL_PKL = BASE_DIR / "data" / "sp500_full_matrix.pkl"
TEN_YR_PKL = BASE_DIR / "data" / "sp500_10yr_matrix.pkl"
MATRIX_PKL = FRESH_PKL if FRESH_PKL.exists() else (CLEAN_PKL if CLEAN_PKL.exists() else (FULL_PKL if FULL_PKL.exists() else TEN_YR_PKL))


def _resolve_lab_path(filename: str) -> Path:
    data_p = BASE_DIR / "data" / filename
    res_p = BASE_DIR / "results" / filename
    return data_p if data_p.exists() else res_p


LAB_EXP_PATH = _resolve_lab_path("lab_experiments.jsonl")
LAB_CHAMP_PATH = _resolve_lab_path("lab_champions.json")
LAB_NOTES_PATH = _resolve_lab_path("lab_notebook.jsonl")
LAB_STATUS_PATH = _resolve_lab_path("lab_status.json")
RAMP_STUDY_PATH = BASE_DIR / "results" / "ramp_50_to_500_study.json"
MONDAY_PLAN_PATH = BASE_DIR / "results" / "monday_500_live_plan.json"
FORWARD_LEDGER_PATH = BASE_DIR / "results" / "live_forward_ledger.jsonl"
ROLLING_EVO_PATH = BASE_DIR / "results" / "rolling_5yr_evolution.json"
TAX_SMART_PATH = BASE_DIR / "results" / "tax_smart_study.json"
NEWS_SENTIMENT_PATH = BASE_DIR / "results" / "news_sentiment_live.json"

app = FastAPI(title="S&P 500 Strategy Lab & Autonomous Research Engine")

# Global cached price matrix (2000-2026 full matrix)
PRICE_DF = pd.read_pickle(MATRIX_PKL)
DATES = PRICE_DF.index
PRICES = PRICE_DF.to_numpy(dtype=np.float64)
TICKERS = PRICE_DF.columns.to_numpy()
# Precompute 252-day rolling daily return volatility once for fast low-vol filtering
VOL_252D = PRICE_DF.pct_change(1, fill_method=None).rolling(252, min_periods=20).std().to_numpy(dtype=np.float64)


class StrategyConfig(BaseModel):
    cadence: str = "daily"          # "daily", "weekly", or "monthly"
    direction: str = "top"          # "top", "bottom", or "benchmark"
    top_n: int = 1                  # 1, 5, 10
    lookback: int = 1               # 1, 5, 20, 60 trading days
    amount: float = 100.0           # $ per contribution
    weekday: int = 0                # 0=Mon..4=Fri
    trailing_stop_pct: float = 0.0  # 0 = Never Sell; >0 = sell lot when it drops X% from post-buy max price
    stale_months: int = 0           # 0 = Disabled; >0 = sell lot if held >= X months and within stale_bracket_pct
    stale_bracket_pct: float = 5.0  # Flat bracket (+/- B% return) for stale exit
    exclude_tickers: str = ""       # Comma-separated tickers to exclude completely
    never_sell_tickers: str = ""    # Comma-separated tickers never sold even on TSL/Stale exit
    start_date: str | None = None   # Optional YYYY-MM-DD
    end_date: str | None = None     # Optional YYYY-MM-DD
    selection_model: str = "all"    # "all", "low_vol_50", "low_vol_20"


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/lab", response_class=HTMLResponse)
def serve_lab():
    lab_file = BASE_DIR / "lab.html"
    if not lab_file.exists():
        return HTMLResponse("<h3>Autonomous Lab UI is initializing...</h3>")
    return lab_file.read_text(encoding="utf-8")


@app.get("/sell-strategy", response_class=HTMLResponse)
def serve_sell_strategy():
    return (BASE_DIR / "sell_strategy.html").read_text(encoding="utf-8")


@app.get("/portfolio", response_class=HTMLResponse)
def serve_portfolio():
    return (BASE_DIR / "portfolio.html").read_text(encoding="utf-8")


@app.get("/evolution", response_class=HTMLResponse)
def serve_evolution():
    evo_file = BASE_DIR / "evolution.html"
    if not evo_file.exists():
        return HTMLResponse("<h3>Rolling 5-Year Model Evolution UI is initializing...</h3>")
    return evo_file.read_text(encoding="utf-8")


@app.get("/tax", response_class=HTMLResponse)
def serve_tax():
    tax_file = BASE_DIR / "tax.html"
    if not tax_file.exists():
        return HTMLResponse("<h3>Tax-Smart 366-Day Visual Simulator is initializing...</h3>")
    return tax_file.read_text(encoding="utf-8")


@app.get("/scripts", response_class=HTMLResponse)
def serve_scripts_guide():
    guide_file = BASE_DIR / "scripts_guide.html"
    if not guide_file.exists():
        return HTMLResponse("<h3>Python Scripts Guide is initializing...</h3>")
    return guide_file.read_text(encoding="utf-8")


@app.get("/api/dataset-info")
def api_dataset_info():
    return {
        "source": MATRIX_PKL.name,
        "start_date": DATES[0].strftime("%Y-%m-%d"),
        "end_date": DATES[-1].strftime("%Y-%m-%d"),
        "trading_days": int(len(DATES)),
        "num_stocks": int(len(TICKERS)),
    }


@app.get("/api/portfolio")
def api_portfolio():
    import sqlite3
    db_path = BASE_DIR / "portfolio.db"
    monday_plan = {}
    if MONDAY_PLAN_PATH.exists():
        try:
            monday_plan = json.loads(MONDAY_PLAN_PATH.read_text(encoding="utf-8"))
        except Exception:
            monday_plan = {}

    if not db_path.exists():
        return {
            "summary": {
                "total_invested": 0,
                "current_value": 0,
                "open_value": 0,
                "sold_proceeds": 0,
                "profit": 0,
                "roi_pct": 0,
                "open_count": 0,
                "sold_count": 0,
                "last_rebalance_date": "",
            },
            "monday_plan": monday_plan,
            "lots": [],
            "transactions": [],
        }
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    lots = [dict(r) for r in conn.execute("SELECT * FROM lots ORDER BY status ASC, appreciation_pct DESC").fetchall()]
    txs = [dict(r) for r in conn.execute("SELECT * FROM transactions ORDER BY id DESC").fetchall()]
    last_reb = ""
    try:
        r_st = conn.execute("SELECT value FROM tracker_state WHERE key = 'last_rebalance_date'").fetchone()
        if r_st:
            last_reb = str(r_st[0])
    except Exception:
        pass
    conn.close()

    sum_buys = sum(float(t["total_value"]) for t in txs if t["action"] == "BUY")
    sum_sells = sum(float(t["total_value"]) for t in txs if t["action"] == "SELL")
    if not txs and lots:
        sum_buys = sum(float(l["shares"]) * float(l["buy_price"]) for l in lots)
        sum_sells = sum(float(l["shares"]) * float(l["sell_price"] or 0) for l in lots if l["status"] == "SOLD")

    net_cash_invested = max(0.0, sum_buys - sum_sells)
    open_val = sum(float(l["shares"]) * float(l["current_price"]) for l in lots if l["status"] == "OPEN")
    profit = open_val + sum_sells - sum_buys
    roi_pct = (profit / net_cash_invested * 100.0) if net_cash_invested > 0 else 0.0
    return {
        "summary": {
            "total_invested": round(net_cash_invested, 2),
            "current_value": round(open_val, 2),
            "open_value": round(open_val, 2),
            "sold_proceeds": round(sum_sells, 2),
            "profit": round(profit, 2),
            "roi_pct": round(roi_pct, 2),
            "open_count": sum(1 for l in lots if l["status"] == "OPEN"),
            "sold_count": sum(1 for l in lots if l["status"] == "SOLD"),
            "last_rebalance_date": last_reb,
        },
        "monday_plan": monday_plan,
        "lots": lots,
        "transactions": txs,
    }


SELL_STRATEGY_CACHE = None


@app.get("/api/sell-strategy")
def api_sell_strategy():
    global SELL_STRATEGY_CACHE
    if SELL_STRATEGY_CACHE is None:
        from sell_strategy import run_stop_loss_backtest
        SELL_STRATEGY_CACHE = run_stop_loss_backtest(PRICE_DF)
    return SELL_STRATEGY_CACHE


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


@app.get("/api/lab/state")
def api_lab_state(since_id: int = 0):
    exps = _read_jsonl(LAB_EXP_PATH)
    notes = _read_jsonl(LAB_NOTES_PATH)
    status = {}
    if LAB_STATUS_PATH.exists():
        try:
            status = json.loads(LAB_STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            status = {}
    champions = {}
    if LAB_CHAMP_PATH.exists():
        try:
            champions = json.loads(LAB_CHAMP_PATH.read_text(encoding="utf-8"))
        except Exception:
            champions = {}

    # Compact experiment list for fast UI rendering even at 1,000+ experiments
    compact = []
    best_so_far = -1e9
    best_exp = None
    family_counts: dict[str, int] = {}
    for e in exps:
        score = float(e.get("filament_score", 0.0))
        if score > best_so_far:
            best_so_far = score
            best_exp = e
        fam = e.get("family", "heuristic")
        family_counts[fam] = family_counts.get(fam, 0) + 1
        if int(e.get("sim_id", 0)) > since_id:
            compact.append({
                "sim_id": e.get("sim_id"),
                "wave": e.get("wave", 1),
                "name": e.get("name"),
                "family": fam,
                "filament_score": round(score, 3),
                "best_so_far": round(best_so_far, 3),
                "val_roi_pct": e.get("val_roi_pct", 0.0),
                "val_ex_top2_roi_pct": e.get("val_ex_top2_roi_pct", e.get("val_roi_pct", 0.0)),
                "val_cagr_pct": e.get("val_cagr_pct", 0.0),
                "val_max_dd_pct": e.get("val_max_dd_pct", 0.0),
                "oos_roi_pct": e.get("oos_roi_pct", 0.0),
                "oos_ex_top2_roi_pct": e.get("oos_ex_top2_roi_pct", e.get("oos_roi_pct", 0.0)),
                "oos_cagr_pct": e.get("oos_cagr_pct", 0.0),
                "oos_max_dd_pct": e.get("oos_max_dd_pct", 0.0),
                "full_roi_pct": e.get("full_roi_pct", 0.0),
                "full_max_dd_pct": e.get("full_max_dd_pct", 0.0),
                "win_rate_5yr_pct": e.get("win_rate_5yr_pct", 0.0),
                "worst_5yr_roi_pct": e.get("worst_5yr_roi_pct", 0.0),
                "top1_share_pct": e.get("top1_share_pct", 0.0),
                "summary": e.get("summary", ""),
                "timestamp": e.get("timestamp", ""),
            })

    return {
        "total_runs": len(exps),
        "target_runs": status.get("target_runs", 1000),
        "status": status,
        "best": best_exp,
        "family_counts": family_counts,
        "experiments": compact,
        "champions": champions,
        "notebook": list(reversed(notes)),
    }


@app.get("/api/lab/experiment/{sim_id}")
def api_lab_experiment(sim_id: int):
    for e in _read_jsonl(LAB_EXP_PATH):
        if int(e.get("sim_id", -1)) == sim_id:
            return e
    raise HTTPException(status_code=404, detail=f"Simulation #{sim_id} not found")


@app.get("/api/lab/predictions")
def api_lab_predictions():
    pred_path = BASE_DIR / "results" / "model_predictions_2026.json"
    if not pred_path.exists():
        return {}
    try:
        return json.loads(pred_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@app.get("/api/lab/ramp-study")
def api_lab_ramp_study():
    runs = []
    monday_plan = {}
    ledger = _read_jsonl(FORWARD_LEDGER_PATH)
    if RAMP_STUDY_PATH.exists():
        try:
            runs = json.loads(RAMP_STUDY_PATH.read_text(encoding="utf-8"))
        except Exception:
            runs = []
    if MONDAY_PLAN_PATH.exists():
        try:
            monday_plan = json.loads(MONDAY_PLAN_PATH.read_text(encoding="utf-8"))
        except Exception:
            monday_plan = {}
    return {
        "total_phase3_runs": len(runs),
        "runs": runs,
        "monday_plan": monday_plan,
        "forward_ledger": ledger,
    }


@app.get("/api/lab/rolling-evolution")
def api_lab_rolling_evolution():
    if not ROLLING_EVO_PATH.exists():
        return {"ready": False}
    try:
        data = json.loads(ROLLING_EVO_PATH.read_text(encoding="utf-8"))
        data["ready"] = True
        return data
    except Exception as exc:
        return {"ready": False, "error": str(exc)}


@app.get("/api/lab/tax-smart")
def api_lab_tax_smart():
    if not TAX_SMART_PATH.exists():
        return {"ready": False}
    try:
        data = json.loads(TAX_SMART_PATH.read_text(encoding="utf-8"))
        data["ready"] = True
        return data
    except Exception as exc:
        return {"ready": False, "error": str(exc)}


@app.get("/api/news-sentiment")
def api_news_sentiment():
    if not NEWS_SENTIMENT_PATH.exists():
        return {"ready": False, "items": []}
    try:
        data = json.loads(NEWS_SENTIMENT_PATH.read_text(encoding="utf-8"))
        data["ready"] = True
        return data
    except Exception as exc:
        return {"ready": False, "error": str(exc), "items": []}


@app.post("/api/news-sentiment/refresh")
def api_news_sentiment_refresh():
    try:
        from local_news_sentiment import run_news_radar
        data = run_news_radar(max_ranked=12)
        data["ready"] = True
        return data
    except Exception as exc:
        return {"ready": False, "error": str(exc), "items": []}


class StrategyExportItem(BaseModel):
    name: str
    config: StrategyConfig


@app.post("/api/simulate")
def simulate(cfg: StrategyConfig):
    return _run_sim(cfg, collect_trades=False)


def _run_sim(cfg: StrategyConfig, collect_trades: bool = False):
    mask = np.ones(len(DATES), dtype=bool)
    if cfg.start_date:
        mask &= DATES >= pd.Timestamp(cfg.start_date)
    if cfg.end_date:
        mask &= DATES <= pd.Timestamp(cfg.end_date)
    dates = DATES[mask]
    prices = PRICES[mask]
    vols_mat = VOL_252D[mask]
    n_days, n_stocks = prices.shape
    lookback = max(1, cfg.lookback)
    if n_days <= lookback:
        return {
            "dates": [], "equity": [], "contributed": [],
            "metrics": {"final_value": 0, "holdings_value": 0, "spare_cash": 0, "lots_sold": 0, "total_contributed": 0, "profit": 0, "roi_pct": 0, "cagr_pct": 0, "max_drawdown_pct": 0},
            "transactions": [], "lots": []
        }

    shares = np.zeros(n_stocks, dtype=np.float64)
    contributed = 0.0

    if cfg.cadence == "weekly":
        iso_weeks = dates.isocalendar().week.to_numpy()
        iso_years = dates.isocalendar().year.to_numpy()
        weekdays = dates.weekday.to_numpy()
        contrib_mask = np.zeros(n_days, dtype=bool)
        seen_weeks = set()
        for t in range(lookback, n_days):
            yw = (int(iso_years[t]), int(iso_weeks[t]))
            if yw not in seen_weeks and weekdays[t] >= cfg.weekday:
                contrib_mask[t] = True
                seen_weeks.add(yw)
    elif cfg.cadence == "monthly":
        months = dates.month.to_numpy()
        contrib_mask = np.zeros(n_days, dtype=bool)
        contrib_mask[lookback:] = True
        month_change = np.empty(n_days, dtype=bool)
        month_change[0] = True
        month_change[1:] = months[1:] != months[:-1]
        contrib_mask = contrib_mask & month_change
    else:
        contrib_mask = np.zeros(n_days, dtype=bool)
        contrib_mask[lookback:] = True

    equity_curve = np.zeros(n_days, dtype=np.float64)
    contrib_curve = np.zeros(n_days, dtype=np.float64)
    spare_cash = 0.0
    daily_cash_rate = 1.03 ** (1.0 / 252.0)
    lots_sold = 0
    use_trailing = cfg.trailing_stop_pct > 0
    use_stale = cfg.stale_months > 0
    stale_days = int(round(cfg.stale_months * 21)) if use_stale else 0
    track_lots = use_trailing or use_stale or collect_trades
    sl_frac = cfg.trailing_stop_pct / 100.0
    excl_set = {s.strip().upper() for s in cfg.exclude_tickers.split(",") if s.strip()}
    never_sell_set = {s.strip().upper() for s in cfg.never_sell_tickers.split(",") if s.strip()}
    allowed_mask = np.array([str(t).upper() not in excl_set for t in TICKERS], dtype=bool)
    never_sell_arr = np.array([str(t).upper() in never_sell_set for t in TICKERS], dtype=bool)

    prices_clean = np.nan_to_num(prices, nan=0.0)

    # Vectorized lot storage when not collecting string-heavy trade logs
    if track_lots and not collect_trades:
        cap = 4096
        lot_tidx = np.empty(cap, dtype=np.int32)
        lot_sh = np.empty(cap, dtype=np.float64)
        lot_maxp = np.empty(cap, dtype=np.float64)
        lot_bp = np.empty(cap, dtype=np.float64)
        lot_bt = np.empty(cap, dtype=np.int32)
        n_lots = 0

        def _append_lots(idxs, shs, bp, bt):
            nonlocal cap, lot_tidx, lot_sh, lot_maxp, lot_bp, lot_bt, n_lots
            m = len(idxs)
            if n_lots + m > cap:
                while n_lots + m > cap:
                    cap *= 2
                lot_tidx = np.resize(lot_tidx, cap)
                lot_sh = np.resize(lot_sh, cap)
                lot_maxp = np.resize(lot_maxp, cap)
                lot_bp = np.resize(lot_bp, cap)
                lot_bt = np.resize(lot_bt, cap)
            s = slice(n_lots, n_lots + m)
            lot_tidx[s] = idxs
            lot_sh[s] = shs
            lot_maxp[s] = bp
            lot_bp[s] = bp
            lot_bt[s] = bt
            n_lots += m

        for t in range(lookback, n_days):
            p_t = prices_clean[t]
            p_now = prices[t]
            if spare_cash > 0:
                spare_cash *= daily_cash_rate

            if (use_trailing or use_stale) and n_lots > 0:
                s = slice(0, n_lots)
                ti = lot_tidx[s]
                cp = p_t[ti]
                pos = cp > 0
                lot_maxp[s] = np.where(pos & (cp > lot_maxp[s]), cp, lot_maxp[s])
                can_sell = pos & (~never_sell_arr[ti])

                tsl_hit = np.zeros(n_lots, dtype=bool)
                if use_trailing:
                    tsl_hit = can_sell & (cp <= lot_maxp[s] * (1.0 - sl_frac))

                stale_hit = np.zeros(n_lots, dtype=bool)
                if use_stale:
                    aged = can_sell & (~tsl_hit) & ((t - lot_bt[s]) >= stale_days) & (lot_bp[s] > 0)
                    if np.any(aged):
                        ret_pct = (cp - lot_bp[s]) / np.where(lot_bp[s] > 0, lot_bp[s], 1.0) * 100.0
                        if cfg.stale_bracket_pct == 0:
                            stale_hit = aged & (ret_pct <= 0.0)
                        else:
                            stale_hit = aged & (np.abs(ret_pct) <= cfg.stale_bracket_pct)

                sold_mask = tsl_hit | stale_hit
                if np.any(sold_mask):
                    tsl_proc = float(np.sum(lot_sh[s][tsl_hit] * cp[tsl_hit])) if np.any(tsl_hit) else 0.0
                    stale_proc = float(np.sum(lot_sh[s][stale_hit] * cp[stale_hit])) if np.any(stale_hit) else 0.0
                    spare_cash += tsl_proc
                    lots_sold += int(np.sum(sold_mask))

                    keep = ~sold_mask
                    n_keep = int(np.sum(keep))
                    lot_tidx[:n_keep] = ti[keep]
                    lot_sh[:n_keep] = lot_sh[s][keep]
                    lot_maxp[:n_keep] = lot_maxp[s][keep]
                    lot_bp[:n_keep] = lot_bp[s][keep]
                    lot_bt[:n_keep] = lot_bt[s][keep]
                    n_lots = n_keep

                    if stale_proc > 0:
                        lb_t = max(0, t - stale_days)
                        p_lb = prices[lb_t]
                        valid_s = (~np.isnan(p_now)) & (~np.isnan(p_lb)) & (p_lb > 0) & (p_now > 0) & allowed_mask
                        if np.any(valid_s):
                            v_idx = np.where(valid_s)[0]
                            rets_s = (p_now[v_idx] - p_lb[v_idx]) / p_lb[v_idx]
                            k_s = min(5, len(v_idx))
                            chosen_s = v_idx[np.argpartition(rets_s, -k_s)[-k_s:]]
                            alloc_s = stale_proc / k_s
                            bp_s = p_now[chosen_s]
                            _append_lots(chosen_s, alloc_s / bp_s, bp_s, t)
                        else:
                            spare_cash += stale_proc

            if contrib_mask[t]:
                if cfg.direction == "benchmark":
                    valid = (~np.isnan(p_now)) & (p_now > 0) & allowed_mask
                    if np.any(valid):
                        v_idx = np.where(valid)[0]
                        alloc = cfg.amount / len(v_idx)
                        bp_v = p_now[v_idx]
                        _append_lots(v_idx, alloc / bp_v, bp_v, t)
                        contributed += cfg.amount
                else:
                    p_prev = prices[t - lookback]
                    valid = (~np.isnan(p_now)) & (~np.isnan(p_prev)) & (p_prev > 0) & (p_now > 0) & allowed_mask
                    if np.any(valid):
                        valid_idx = np.where(valid)[0]
                        if cfg.selection_model in ("low_vol_50", "low_vol_20") and t >= 20:
                            vols = vols_mat[t, valid_idx]
                            keep_frac = 0.50 if cfg.selection_model == "low_vol_50" else 0.20
                            keep_n = max(cfg.top_n, int(len(valid_idx) * keep_frac))
                            if keep_n < len(valid_idx):
                                calm_pos = np.argpartition(np.nan_to_num(vols, nan=np.inf), keep_n)[:keep_n]
                                valid_idx = valid_idx[calm_pos]
                        valid_rets = (p_now[valid_idx] - p_prev[valid_idx]) / p_prev[valid_idx]
                        k = min(cfg.top_n, len(valid_idx))
                        if cfg.direction == "top":
                            chosen = valid_idx[np.argpartition(valid_rets, -k)[-k:]]
                        else:
                            chosen = valid_idx[np.argpartition(valid_rets, k)[:k]]
                        alloc = cfg.amount / k
                        bp_c = p_now[chosen]
                        _append_lots(chosen, alloc / bp_c, bp_c, t)
                        contributed += cfg.amount

            holdings_val = float(np.dot(lot_sh[:n_lots], p_t[lot_tidx[:n_lots]])) if n_lots > 0 else 0.0
            equity_curve[t] = holdings_val + spare_cash
            contrib_curve[t] = contributed

        lots = []
        transactions = []
        closed_lots = []
    else:
        never_sell_idx = {i for i, flag in enumerate(never_sell_arr) if flag}
        lots = []
        transactions = []
        closed_lots = []

        for t in range(lookback, n_days):
            p_t = prices_clean[t]
            p_now = prices[t]
            d_str = dates[t].strftime("%Y-%m-%d") if collect_trades else ""

            if spare_cash > 0:
                spare_cash *= daily_cash_rate

            if (use_trailing or use_stale) and lots:
                running_holdings = sum(l[1] * p_t[l[0]] for l in lots) if collect_trades else 0.0
                remaining_lots = []
                stale_proceeds = 0.0
                for lot in lots:
                    t_idx, lot_shares, max_p, b_date, b_price, b_t = lot
                    curr_p = p_t[t_idx]
                    if curr_p > 0:
                        if curr_p > max_p:
                            max_p = curr_p
                        sell_reason = None
                        if t_idx not in never_sell_idx:
                            if use_trailing and curr_p <= max_p * (1.0 - sl_frac):
                                sell_reason = "tsl"
                            elif use_stale and (t - b_t) >= stale_days and b_price > 0:
                                ret_pct = (curr_p - b_price) / b_price * 100.0
                                if (ret_pct <= 0.0) if cfg.stale_bracket_pct == 0 else (abs(ret_pct) <= cfg.stale_bracket_pct):
                                    sell_reason = "stale"
                        if sell_reason:
                            proceeds = lot_shares * curr_p
                            if sell_reason == "stale":
                                stale_proceeds += proceeds
                            else:
                                spare_cash += proceeds
                            running_holdings -= proceeds
                            lots_sold += 1
                            if collect_trades:
                                appr = (curr_p - b_price) / b_price * 100.0 if b_price > 0 else 0.0
                                ticker = str(TICKERS[t_idx])
                                action_lbl = "Sold (Stale)" if sell_reason == "stale" else "Sold"
                                transactions.append([d_str, ticker, action_lbl, round(float(lot_shares), 6), round(float(curr_p), 2), round(float(proceeds), 2), round(float(running_holdings + spare_cash + stale_proceeds), 2)])
                                closed_lots.append([b_date, ticker, round(float(lot_shares), 6), round(float(b_price), 2), round(float(curr_p), 2), round(float(appr), 2), "SOLD", d_str])
                            continue
                    remaining_lots.append([t_idx, lot_shares, max_p, b_date, b_price, b_t])
                lots = remaining_lots

                if stale_proceeds > 0:
                    lb_t = max(0, t - stale_days)
                    p_lb = prices[lb_t]
                    valid_s = ~np.isnan(p_now) & ~np.isnan(p_lb) & (p_lb > 0) & (p_now > 0) & allowed_mask
                    if np.any(valid_s):
                        v_idx = np.where(valid_s)[0]
                        rets_s = (p_now[v_idx] - p_lb[v_idx]) / p_lb[v_idx]
                        k_s = min(5, len(v_idx))
                        chosen_s = v_idx[np.argpartition(rets_s, -k_s)[-k_s:]]
                        alloc_s = stale_proceeds / k_s
                        running_val = (sum(l[1] * p_t[l[0]] for l in lots) + spare_cash) if collect_trades else 0.0
                        for idx in chosen_s:
                            sh = alloc_s / p_now[idx]
                            lots.append([int(idx), sh, p_now[idx], d_str, p_now[idx], t])
                            if collect_trades:
                                trade_val = sh * p_now[idx]
                                running_val += trade_val
                                transactions.append([d_str, str(TICKERS[idx]), "Reinvested (Top 5)", round(float(sh), 6), round(float(p_now[idx]), 2), round(float(trade_val), 2), round(float(running_val), 2)])
                    else:
                        spare_cash += stale_proceeds

            if contrib_mask[t]:
                if cfg.direction == "benchmark":
                    valid = ~np.isnan(p_now) & (p_now > 0) & allowed_mask
                    if np.any(valid):
                        alloc = cfg.amount / np.sum(valid)
                        if track_lots:
                            running_val = (sum(l[1] * p_t[l[0]] for l in lots) + spare_cash) if collect_trades else 0.0
                            for idx in np.where(valid)[0]:
                                sh = alloc / p_now[idx]
                                lots.append([int(idx), sh, p_now[idx], d_str, p_now[idx], t])
                                if collect_trades:
                                    trade_val = sh * p_now[idx]
                                    running_val += trade_val
                                    transactions.append([d_str, str(TICKERS[idx]), "Bought", round(float(sh), 6), round(float(p_now[idx]), 2), round(float(trade_val), 2), round(float(running_val), 2)])
                        else:
                            shares[valid] += alloc / p_now[valid]
                        contributed += cfg.amount
                else:
                    p_prev = prices[t - lookback]
                    valid = ~np.isnan(p_now) & ~np.isnan(p_prev) & (p_prev > 0) & (p_now > 0) & allowed_mask
                    if np.any(valid):
                        valid_idx = np.where(valid)[0]
                        if cfg.selection_model in ("low_vol_50", "low_vol_20") and t >= 20:
                            vols = vols_mat[t, valid_idx]
                            keep_frac = 0.50 if cfg.selection_model == "low_vol_50" else 0.20
                            keep_n = max(cfg.top_n, int(len(valid_idx) * keep_frac))
                            if keep_n < len(valid_idx):
                                calm_pos = np.argpartition(np.nan_to_num(vols, nan=np.inf), keep_n)[:keep_n]
                                valid_idx = valid_idx[calm_pos]
                        valid_rets = (p_now[valid_idx] - p_prev[valid_idx]) / p_prev[valid_idx]
                        k = min(cfg.top_n, len(valid_idx))
                        if cfg.direction == "top":
                            chosen = valid_idx[np.argpartition(valid_rets, -k)[-k:]]
                        else:
                            chosen = valid_idx[np.argpartition(valid_rets, k)[:k]]
                        alloc = cfg.amount / k
                        if track_lots:
                            running_val = (sum(l[1] * p_t[l[0]] for l in lots) + spare_cash) if collect_trades else 0.0
                            for idx in chosen:
                                sh = alloc / p_now[idx]
                                lots.append([int(idx), sh, p_now[idx], d_str, p_now[idx], t])
                                if collect_trades:
                                    trade_val = sh * p_now[idx]
                                    running_val += trade_val
                                    transactions.append([d_str, str(TICKERS[idx]), "Bought", round(float(sh), 6), round(float(p_now[idx]), 2), round(float(trade_val), 2), round(float(running_val), 2)])
                        else:
                            shares[chosen] += alloc / p_now[chosen]
                        contributed += cfg.amount

            if track_lots:
                holdings_val = sum(lot[1] * p_t[lot[0]] for lot in lots)
            else:
                holdings_val = float(np.dot(shares, p_t))
            equity_curve[t] = holdings_val + spare_cash
            contrib_curve[t] = contributed

    start_idx = lookback
    eq = equity_curve[start_idx:]
    co = contrib_curve[start_idx:]
    dt = dates[start_idx:]

    final_val = float(eq[-1])
    total_inv = float(co[-1])
    profit = final_val - total_inv
    roi_pct = (profit / total_inv * 100.0) if total_inv > 0 else 0.0
    years = (dt[-1] - dt[0]).days / 365.25
    cagr_pct = (((final_val / total_inv) ** (1.0 / years)) - 1.0) * 100.0 if (total_inv > 0 and years > 0 and final_val > 0) else 0.0

    running_max = np.maximum.accumulate(eq)
    dd = np.where(running_max > 0, (eq - running_max) / running_max * 100.0, 0.0)
    max_dd = float(np.min(dd))

    step = max(1, len(dt) // 300)
    result = {
        "dates": [d.strftime("%Y-%m-%d") for d in dt[::step]],
        "equity": [round(float(x), 2) for x in eq[::step]],
        "contributed": [round(float(x), 2) for x in co[::step]],
        "metrics": {
            "final_value": round(final_val, 2),
            "holdings_value": round(final_val - spare_cash, 2),
            "spare_cash": round(spare_cash, 2),
            "lots_sold": lots_sold,
            "total_contributed": round(total_inv, 2),
            "profit": round(profit, 2),
            "roi_pct": round(roi_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "max_drawdown_pct": round(max_dd, 2),
        }
    }
    if collect_trades:
        p_last = np.nan_to_num(prices[-1], nan=0.0)
        all_lots = list(closed_lots)
        for lot in lots:
            t_idx, lot_shares, _, b_date, b_price, _ = lot
            curr_p = p_last[t_idx]
            appr = (curr_p - b_price) / b_price * 100.0 if b_price > 0 else 0.0
            all_lots.append([b_date, str(TICKERS[t_idx]), round(float(lot_shares), 6), round(float(b_price), 2), round(float(curr_p), 2), round(float(appr), 2), "OPEN", ""])
        result["transactions"] = transactions
        result["lots"] = all_lots
    return result


@app.post("/api/export/transactions")
def export_transactions(items: list[StrategyExportItem]):
    from collections import defaultdict
    cols_per_strat = ["Strategy", "Date", "Share", "Action", "No of Shares", "Price", "Total Price", "Portfolio Value"]
    strat_by_date = []
    all_dates = set()
    for item in items:
        if item.config.direction == "benchmark":
            continue
        res = _run_sim(item.config, collect_trades=True)
        by_date = defaultdict(list)
        for row in res["transactions"]:
            by_date[row[0]].append([item.name] + row)
            all_dates.add(row[0])
        strat_by_date.append(by_date)

    buf = io.StringIO()
    writer = csv.writer(buf)
    if strat_by_date:
        header = []
        for i in range(len(strat_by_date)):
            if i > 0:
                header.append("")
            header.extend(cols_per_strat)
        writer.writerow(header)

        empty_block = [""] * len(cols_per_strat)
        for d in sorted(all_dates):
            max_on_day = max(len(s[d]) for s in strat_by_date)
            for k in range(max_on_day):
                row_out = []
                for i, s in enumerate(strat_by_date):
                    if i > 0:
                        row_out.append("")
                    row_out.extend(s[d][k] if k < len(s[d]) else empty_block)
                writer.writerow(row_out)
    else:
        writer.writerow(cols_per_strat)

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=transactions.csv"},
    )


@app.post("/api/export/lots")
def export_lots(items: list[StrategyExportItem]):
    rows = []
    for item in items:
        if item.config.direction == "benchmark":
            continue
        res = _run_sim(item.config, collect_trades=True)
        for row in res["lots"]:
            rows.append([item.name] + row)
    rows.sort(key=lambda r: r[6], reverse=True)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Strategy", "Buy Date", "Share", "No of Shares", "Share Bought Price", "Current or Sold Price", "% Appreciation", "Status", "Sold Date"])
    writer.writerows(rows)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=lots_performance.csv"},
    )
