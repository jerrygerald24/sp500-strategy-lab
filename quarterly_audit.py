"""
Live Forward Signal Ledger & Quarterly Performance Scorecard (`quarterly_audit.py`).

Usage:
  1. Record a new Monday / Bi-Monthly $500 signal snapshot into `results/live_forward_ledger.jsonl`:
       python quarterly_audit.py --record
  2. Grade all recorded live snapshots against SPY & RSP (Equal-Weight S&P 500) and check 22% stops:
       python quarterly_audit.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
PLAN_JSON = RESULTS_DIR / "monday_500_live_plan.json"
LEDGER_JSONL = RESULTS_DIR / "live_forward_ledger.jsonl"
SCORECARD_MD = BASE_DIR / "QUARTERLY_SCORECARD.md"

# Ethical exclusions matching portfolio_tracker.py (tobacco / alcohol / cannabis)
ETHICAL_EXCLUDED = {"TLRY", "CGC", "ACB", "CRON", "SNDL", "OGI", "MO", "PM", "BTI", "STZ", "BF-B", "TAP", "SAM", "DEO"}


def record_latest_plan() -> None:
    if not PLAN_JSON.exists():
        print("No monday_500_live_plan.json found yet. Run `run_ramp_and_walkforward_study.py` first.")
        return

    plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
    as_of = plan["as_of_friday_close"]

    existing = []
    if LEDGER_JSONL.exists():
        existing = [json.loads(x) for x in LEDGER_JSONL.read_text(encoding="utf-8").splitlines() if x.strip()]
        if any(r.get("signal_date") == as_of for r in existing):
            print(f"Snapshot for {as_of} already recorded in {LEDGER_JSONL.name}.")
            return

    # Select Top 5 respecting ethical exclusions from portfolio_tracker.py
    clean_picks = [p for p in plan["top_15_ranked"] if p["ticker"] not in ETHICAL_EXCLUDED][:5]
    bench_dl = yf.download(["SPY", "RSP"], start=as_of, progress=False, auto_adjust=False)
    closes = bench_dl["Close"] if isinstance(bench_dl.columns, pd.MultiIndex) else bench_dl
    spy_p = float(closes["SPY"].dropna().iloc[0]) if "SPY" in closes and not closes["SPY"].dropna().empty else 0.0
    rsp_p = float(closes["RSP"].dropna().iloc[0]) if "RSP" in closes and not closes["RSP"].dropna().empty else 0.0

    entry = {
        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "signal_date": as_of,
        "for_monday": plan.get("for_monday_session", ""),
        "budget_usd": 500.0,
        "spy_entry": round(spy_p, 2),
        "rsp_entry": round(rsp_p, 2),
        "picks": [
            {
                "ticker": p["ticker"],
                "company": p["company"],
                "entry_price": p["close_price_2026_11_27"],
                "alloc_usd": 100.0,
                "shares": round(100.0 / p["close_price_2026_11_27"], 4),
                "stop_22pct": p["stop_loss_22pct_price"],
            }
            for p in clean_picks
        ],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    with LEDGER_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"Recorded live forward snapshot for {as_of}: {[p['ticker'] for p in clean_picks]}")


def audit_ledger() -> None:
    if not LEDGER_JSONL.exists():
        print("Initializing ledger from latest Monday plan...")
        record_latest_plan()
    if not LEDGER_JSONL.exists():
        return

    rows = [json.loads(x) for x in LEDGER_JSONL.read_text(encoding="utf-8").splitlines() if x.strip()]
    all_tickers = sorted({p["ticker"] for r in rows for p in r["picks"]} | {"SPY", "RSP"})
    earliest = min(r["signal_date"] for r in rows)

    dl = yf.download(all_tickers, start=earliest, progress=False, auto_adjust=False)
    closes = dl["Close"] if isinstance(dl.columns, pd.MultiIndex) else dl
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    latest_dt = str(closes.index[-1].date())

    lines = [
        "# Quarterly & Live Forward Model Audit Scorecard",
        "",
        f"- **Evaluated Through:** `{latest_dt}`",
        f"- **Recorded Forward Snapshots:** `{len(rows)}`",
        "- **Rule:** Compare each locked pre-Monday `$500` Top-5 cohort against `SPY` (Cap-Weight S&P 500) and `RSP` (Equal-Weight S&P 500), and flag any `22%` trailing stop triggers.",
        "",
        "| Signal Date | Cohort Picks ($100 x 5) | Basket Return | SPY Return | RSP Return | Alpha vs RSP | Stop Alerts |",
        "|---|---|---:|---:|---:|---:|---|",
    ]

    for r in rows:
        s_dt = pd.Timestamp(r["signal_date"])
        sub = closes.loc[closes.index >= s_dt]
        p_rets = []
        alerts = []
        for p in r["picks"]:
            tk = p["ticker"]
            ep = float(p["entry_price"])
            if tk in sub and not sub[tk].dropna().empty and ep > 0:
                series_tk = sub[tk].dropna()
                cur_p = float(series_tk.iloc[-1])
                peak_p = float(series_tk.max())
                dd_from_peak = (cur_p - peak_p) / peak_p * 100.0
                if dd_from_peak <= -22.0:
                    alerts.append(f"⚠️ {tk} ({dd_from_peak:.1f}% from peak)")
                p_rets.append((cur_p - ep) / ep * 100.0)
            else:
                p_rets.append(0.0)

        basket_ret = sum(p_rets) / max(1, len(p_rets))
        spy_ret = ((float(sub["SPY"].dropna().iloc[-1]) / r["spy_entry"]) - 1.0) * 100.0 if r.get("spy_entry", 0) > 0 and "SPY" in sub else 0.0
        rsp_ret = ((float(sub["RSP"].dropna().iloc[-1]) / r["rsp_entry"]) - 1.0) * 100.0 if r.get("rsp_entry", 0) > 0 and "RSP" in sub else 0.0
        alpha = basket_ret - rsp_ret
        tks_str = ", ".join(p["ticker"] for p in r["picks"])
        alert_str = "; ".join(alerts) if alerts else "✅ All Clear"
        lines.append(f"| `{r['signal_date']}` | `{tks_str}` | **{basket_ret:+.2f}%** | {spy_ret:+.2f}% | {rsp_ret:+.2f}% | **{alpha:+.2f}%** | {alert_str} |")

    SCORECARD_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {SCORECARD_MD.name} through {latest_dt}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Record latest Monday $500 plan into live ledger")
    args = parser.parse_args()
    if args.record:
        record_latest_plan()
    audit_ledger()
