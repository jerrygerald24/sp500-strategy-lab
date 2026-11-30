"""
Live S&P 500 Walk-Forward Orthogonal Hepta-Consensus Portfolio Tracker (`portfolio_tracker.py`).

Implements the exact Phase-3 Production Buy + Hold-Cushion + Sell + Reinvest Engine:
  - Model: Walk-Forward 7-Expert Tree + PyTorch VSN-GRN Consensus [Mean - 0.30*Std, k=5, 42d, Keep 2.2x, TSL 22%]
  - Buying Rule: Weekly $500 ($100 x 5 base + 100% of any stop-loss / rank-decay / buyout sale proceeds), $12 min price floor, ethical & merger-arb buyout exclusions.
  - 4-Trigger Selling & Reinvestment Engine:
      1. -22% Trailing Disaster Stop (checked EVERY run from post-buy peak close -> sold & reinvested into active Top-5)
      2. Merger-Arb / Pinned Cash-Buyout or Delisting Exit (30d high-low range < 3.2% or 20d vol < 6.8% -> sold & reinvested)
      3. 42-Trading-Day (~2-Month) Rank-Decay Exit (Keep 2.2x = Ranks #1..#11 kept; Rank #12+ sold & 100% reinvested)
      4. 42-Trading-Day Winner Trim / 20% Slot Re-Equalization (optional --no-trim-winners flag for taxable accounts)
  - Supports --dry-run preview, SQLite lot/transaction tracking (portfolio.db), Alpaca Paper/Live execution (--execute-alpaca), Quarterly Scorecard sync, and Google Sheets sync.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "portfolio.db"
PLAN_JSON = BASE_DIR / "results" / "monday_500_live_plan.json"
NEWS_JSON = BASE_DIR / "results" / "news_sentiment_live.json"
CREDS_PATH = BASE_DIR / "google_credentials.json"
DEFAULT_SHEET_NAME = os.environ.get("GOOGLE_SHEET_NAME", "SP500_Weekly_Portfolio")

# Core Quantitative Parameters (Sim #1766 / Phase-3 Run #97 Production Spec)
TOP_K = 5
KEEP_MULTIPLIER = 2.2
KEEP_RANK_MAX = int(round(TOP_K * KEEP_MULTIPLIER))  # Top 11 Hold Cushion
REBALANCE_TRADING_DAYS = 42                          # ~2 months (8-9 weeks)
TRAILING_STOP_PCT = 0.22                             # -22% disaster stop from post-buy peak close
MIN_BUY_PRICE = 12.00                                # $12 minimum stock share price floor (blocks penny traps)
MIN_ORDER_USD = 1.00                                 # $1 minimum Alpaca fractional order notional
DEFAULT_WEEKLY_BUDGET = 500.0                        # Default weekly budget ($100 x 5; override via --budget)

# Ethical exclusions (cannabis, tobacco, alcohol)
EXCLUDED_TICKERS = {
    "TLRY", "CGC", "ACB", "CRON", "SNDL", "OGI",
    "MO", "PM", "BTI", "STZ", "BF-B", "TAP", "SAM", "DEO",
}


def get_alpaca_client():
    """Return an Alpaca TradingClient using .env, env vars, or Windows User registry, or None if not configured."""
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

    ak = os.environ.get("ALPACA_API_KEY")
    sk = os.environ.get("ALPACA_SECRET_KEY")
    paper_str = os.environ.get("ALPACA_PAPER")
    if (not ak or not sk) and os.name == "nt":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment")
            ak = ak or winreg.QueryValueEx(k, "ALPACA_API_KEY")[0]
            sk = sk or winreg.QueryValueEx(k, "ALPACA_SECRET_KEY")[0]
            if paper_str is None:
                try:
                    paper_str = winreg.QueryValueEx(k, "ALPACA_PAPER")[0]
                except FileNotFoundError:
                    pass
        except Exception:
            return None
    if not ak or not sk:
        return None
    # Alpaca API keys strictly encode environment by prefix: "PK..." = Paper API, "AK..." = Live API.
    # Always match endpoint to key prefix when standard PK/AK prefix is present so mismatched ALPACA_PAPER never causes 401!
    ak_up = ak.strip().upper()
    if ak_up.startswith("PK"):
        is_paper = True
    elif ak_up.startswith("AK"):
        is_paper = False
    elif paper_str is not None:
        is_paper = paper_str.strip().lower() == "true"
    else:
        is_paper = True
    from alpaca.trading.client import TradingClient
    return TradingClient(ak, sk, paper=is_paper)


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS lots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            buy_date TEXT NOT NULL,
            bucket TEXT NOT NULL,
            ticker TEXT NOT NULL,
            shares REAL NOT NULL,
            buy_price REAL NOT NULL,
            max_price REAL NOT NULL,
            current_price REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            sell_date TEXT,
            sell_price REAL,
            appreciation_pct REAL NOT NULL DEFAULT 0.0,
            sell_reason TEXT DEFAULT '',
            live_rank INTEGER DEFAULT 0,
            stop_price REAL DEFAULT 0.0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tx_date TEXT NOT NULL,
            bucket TEXT NOT NULL,
            ticker TEXT NOT NULL,
            action TEXT NOT NULL,
            shares REAL NOT NULL,
            price REAL NOT NULL,
            total_value REAL NOT NULL,
            reason TEXT DEFAULT ''
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tracker_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)
    # Safe column migrations for any older DB files
    lot_cols = {r[1] for r in conn.execute("PRAGMA table_info(lots)").fetchall()}
    if "sell_reason" not in lot_cols:
        conn.execute("ALTER TABLE lots ADD COLUMN sell_reason TEXT DEFAULT ''")
    if "live_rank" not in lot_cols:
        conn.execute("ALTER TABLE lots ADD COLUMN live_rank INTEGER DEFAULT 0")
    if "stop_price" not in lot_cols:
        conn.execute("ALTER TABLE lots ADD COLUMN stop_price REAL DEFAULT 0.0")

    tx_cols = {r[1] for r in conn.execute("PRAGMA table_info(transactions)").fetchall()}
    if "reason" not in tx_cols:
        conn.execute("ALTER TABLE transactions ADD COLUMN reason TEXT DEFAULT ''")
    conn.commit()


def _get_state(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    row = conn.execute("SELECT value FROM tracker_state WHERE key = ?", (key,)).fetchone()
    return str(row[0]) if row else default


def _set_state(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO tracker_state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def load_or_refresh_hepta_plan(force_refresh: bool = False, allow_auto_refresh: bool = True) -> dict:
    """Load `results/monday_500_live_plan.json`, refreshing data + 7-expert rankings if requested or stale."""
    needs_score = force_refresh or (not PLAN_JSON.exists())
    plan = {}
    if PLAN_JSON.exists() and not force_refresh:
        plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
        if "all_ranked" not in plan:
            needs_score = True
        elif allow_auto_refresh:
            as_of = pd.Timestamp(plan["as_of_friday_close"])
            age_days = (pd.Timestamp(datetime.now().date()) - as_of).days
            if age_days > 4:
                print(f"[Signals] Plan as_of={plan['as_of_friday_close']} is {age_days}d old -> refreshing S&P 500 data & 7-expert model...")
                force_refresh = True
                needs_score = True

    if force_refresh:
        subprocess.run([sys.executable, str(BASE_DIR / "refresh_sp500_and_buyouts.py")], check=True)
    if needs_score:
        subprocess.run([sys.executable, str(BASE_DIR / "run_ramp_and_walkforward_study.py"), "--live-only"], check=True)
        plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))

    return plan


def load_news_red_flags(allow_live_scan: bool = True) -> dict[str, str]:
    """
    Loads Gemma 4B Hard Red Flags (`ticker -> red_flag_reason`) across Top-12 candidates from `results/news_sentiment_live.json`.
    If missing or >18 hours old (and `allow_live_scan=True`), triggers a fresh Top-12 Gemma 4B Yahoo News scan.
    """
    data = None
    if NEWS_JSON.exists():
        try:
            loaded = json.loads(NEWS_JSON.read_text(encoding="utf-8"))
            gen_str = loaded.get("generated_at", "")
            if gen_str:
                age_hours = (datetime.now() - datetime.strptime(gen_str, "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600.0
                if age_hours <= 18.0 or not allow_live_scan:
                    data = loaded
            elif not allow_live_scan:
                data = loaded
        except Exception:
            data = None

    if data is None and allow_live_scan:
        try:
            from local_news_sentiment import run_news_radar
            data = run_news_radar(max_ranked=12)
        except Exception as exc:
            print(f"[Gemma 4B News Shield] Warning: live scan unavailable ({exc}); proceeding without news filter.")
            return {}

    if not data:
        return {}

    flagged: dict[str, str] = {}
    for item in data.get("items", []):
        rf = str(item.get("red_flag", "None")).strip()
        if rf and rf != "None":
            flagged[str(item["ticker"])] = rf
    return flagged


def fetch_live_market_snapshot(tickers: list[str]) -> tuple[dict[str, float], set[str], dict[str, pd.Series]]:
    """
    Fetch recent ~3 months of unadjusted daily Close/High/Low prices to:
      1. Get latest tradable price per ticker
      2. Detect any newly-pinned cash-buyout stocks (30d high-low range < 3.2% or 20d ann vol < 6.8%)
      3. Return full daily close series per ticker so `max_price` tracks true daily high-water marks since `buy_date`!
    """
    if not tickers:
        return {}, set(), {}
    dl = yf.download(sorted(set(tickers)), period="3mo", interval="1d", progress=False, auto_adjust=False, threads=True)
    if dl.empty:
        return {}, set(), {}

    if isinstance(dl.columns, pd.MultiIndex):
        closes = dl["Close"]
        highs = dl["High"] if "High" in dl else closes
        lows = dl["Low"] if "Low" in dl else closes
    else:
        closes = dl[["Close"]].rename(columns={"Close": tickers[0]}) if "Close" in dl else dl
        highs = closes
        lows = closes

    latest_prices: dict[str, float] = {}
    live_pinned_buyouts: set[str] = set()
    close_history: dict[str, pd.Series] = {}

    for sym in tickers:
        if sym not in closes:
            continue
        s = closes[sym].dropna()
        if s.empty:
            continue
        # Guard against frozen post-delisting flat-fill (>=8 identical closes at tail)
        if len(s) >= 8 and float(s.iloc[-8:].max() - s.iloc[-8:].min()) == 0.0:
            continue
        last_p = float(s.iloc[-1])
        if last_p <= 0 or not math.isfinite(last_p):
            continue
        s_clean = s.copy()
        s_clean.index = pd.to_datetime(s_clean.index).tz_localize(None).normalize()
        latest_prices[sym] = last_p
        close_history[sym] = s_clean

        if len(s) >= 30:
            h30 = float(highs[sym].dropna().iloc[-30:].max()) if sym in highs else float(s.iloc[-30:].max())
            l30 = float(lows[sym].dropna().iloc[-30:].min()) if sym in lows else float(s.iloc[-30:].min())
            rng_30d = (h30 - l30) / last_p if last_p > 0 else 1.0
            vol_20d = float(s.pct_change().iloc[-20:].std() * math.sqrt(252.0))
            if rng_30d < 0.032 or vol_20d < 0.068:
                live_pinned_buyouts.add(sym)

    return latest_prices, live_pinned_buyouts, close_history


def select_target_top5(
    all_ranked: list[dict],
    kept_tickers: list[str],
    excluded_today: set[str],
    live_prices: dict[str, float],
    max_per_sector: int = 0,
) -> list[dict]:
    """
    Build the 5 active target holdings:
      1. Retain surviving currently-owned tickers still inside Keep-Cushion Ranks #1..#11 (ordered by best rank).
      2. Fill remaining slots up to k=5 from highest-ranked eligible S&P 500 stocks (#1, #2, ...).
    """
    by_ticker = {r["ticker"]: r for r in all_ranked}
    chosen: list[dict] = []
    sector_counts: dict[str, int] = {}

    # Step 1: Keep surviving winners inside Ranks #1..#11 (skipping any stock blocked for new buys today)
    kept_sorted = sorted(
        [t for t in kept_tickers if t in by_ticker and int(by_ticker[t]["rank"]) <= KEEP_RANK_MAX and t not in excluded_today],
        key=lambda t: int(by_ticker[t]["rank"]),
    )
    for t in kept_sorted[:TOP_K]:
        info = by_ticker[t]
        sec = info.get("sector", "") or "Other"
        chosen.append(info)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # Step 2: Fill remaining slots up to TOP_K=5 from top consensus ranks
    for r in all_ranked:
        if len(chosen) >= TOP_K:
            break
        sym = r["ticker"]
        if any(c["ticker"] == sym for c in chosen):
            continue
        if sym in EXCLUDED_TICKERS or sym in excluded_today:
            continue
        px = live_prices.get(sym, float(r.get("close_price", 0.0)))
        if not math.isfinite(px) or px < MIN_BUY_PRICE:
            continue
        sec = r.get("sector", "") or "Other"
        if max_per_sector > 0 and sector_counts.get(sec, 0) >= max_per_sector:
            continue
        chosen.append(r)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    return chosen


def _submit_alpaca_sell(alpaca, ticker: str, shares: float) -> bool:
    if not alpaca or shares <= 0:
        return True
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
    try:
        order = alpaca.submit_order(
            MarketOrderRequest(symbol=ticker, qty=round(shares, 6), side=OrderSide.SELL, time_in_force=TimeInForce.DAY)
        )
        print(f"  [Alpaca] SELL {ticker} ({round(shares, 6)} sh) -> {order.status}")
        return True
    except Exception as exc:
        print(f"  [Alpaca] SELL FAILED for {ticker}: {exc} (keeping lot OPEN)")
        return False


def _submit_alpaca_buy(alpaca, ticker: str, dollar_amt: float) -> bool:
    if not alpaca or dollar_amt < MIN_ORDER_USD:
        return True
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
    try:
        order = alpaca.submit_order(
            MarketOrderRequest(symbol=ticker, notional=round(dollar_amt, 2), side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
        )
        print(f"  [Alpaca] BUY  {ticker} (${round(dollar_amt, 2):.2f} notional) -> {order.status}")
        return True
    except Exception as exc:
        print(f"  [Alpaca] BUY FAILED for {ticker}: {exc}")
        return False


def run_weekly_cycle(
    weekly_budget: float = DEFAULT_WEEKLY_BUDGET,
    dry_run: bool = False,
    execute_alpaca: bool = False,
    force_rebalance: bool = False,
    refresh_signals: bool = False,
    max_per_sector: int = 0,
    no_trim_winners: bool = True,
    tax_smart_366: bool = True,
    tax_smart_min_days: int = 240,
    stops_only: bool = False,
    use_news_red_flags: bool = True,
) -> dict:
    """
    SECURITY INVARIANT: This function ONLY submits stock BUY and SELL market orders on Alpaca.
    It NEVER calls bank/ACH/funding/transfer APIs (deposits/withdrawals are 100% manual in Alpaca UI)
    and NEVER borrows on margin (caps `weekly_budget` strictly at settled account `cash`).
    """
    if stops_only:
        weekly_budget = 0.0
        force_rebalance = False
    if tax_smart_366:
        no_trim_winners = True
    plan = load_or_refresh_hepta_plan(force_refresh=refresh_signals, allow_auto_refresh=(not stops_only))
    news_red_flags = load_news_red_flags(allow_live_scan=(not stops_only)) if use_news_red_flags else {}
    all_ranked = plan.get("all_ranked") or plan.get("top_15_ranked", [])
    rank_map = {r["ticker"]: int(r["rank"]) for r in all_ranked}
    plan_pinned = {b["ticker"] for b in plan.get("excluded_pinned_buyouts", [])}

    alpaca = get_alpaca_client() if (execute_alpaca and not dry_run) else None
    today_str = datetime.now().strftime("%Y-%m-%d")

    # Enforce strict cash-only cap (never borrow margin if account cash < weekly_budget!)
    if alpaca is not None and weekly_budget > 0:
        try:
            avail_cash = max(0.0, float(alpaca.get_account().cash))
            if avail_cash < weekly_budget:
                print(f"[Cash Guardrail] Alpaca cash is ${avail_cash:.2f} (< ${weekly_budget:.2f}) — capping new buys at ${avail_cash:.2f} (zero margin, zero bank transfer).")
                weekly_budget = round(avail_cash, 2)
        except Exception as exc:
            print(f"[Cash Guardrail] Warning checking Alpaca cash: {exc}")

    # On Tue-Fri --stops-only runs, skip live order placement if US stock market is closed today (e.g., holiday)
    if stops_only and alpaca is not None:
        try:
            if not alpaca.get_clock().is_open:
                print(f"[DailyStopLossGuard] US market is currently closed ({today_str}) — skipping live order execution.")
                return {
                    "date": today_str,
                    "signal_as_of": plan.get("as_of_friday_close", ""),
                    "stops_only": True,
                    "market_closed": True,
                    "is_rebalance_day": False,
                    "bdays_since_rebalance": 0,
                    "weekly_budget": 0.0,
                    "reinvested_proceeds": 0.0,
                    "total_deployed": 0.0,
                    "excluded_buyouts": sorted(plan_pinned),
                    "sells": [],
                    "buys": [],
                    "keep_cushion_6_to_11": [],
                }
        except Exception as exc:
            print(f"[DailyStopLossGuard] Warning checking market clock: {exc}")

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    open_rows = conn.execute(
        "SELECT id, buy_date, bucket, ticker, shares, buy_price, max_price, current_price FROM lots WHERE status = 'OPEN' ORDER BY id ASC"
    ).fetchall()
    open_tickers = sorted({r[3] for r in open_rows})
    candidate_tickers = [r["ticker"] for r in all_ranked[:30]]
    live_prices, live_pinned, close_history = fetch_live_market_snapshot(sorted(set(open_tickers) | set(candidate_tickers)))
    pinned_buyouts = plan_pinned | live_pinned

    # Determine whether today is a scheduled 42-trading-day (~2-month) Rebalance Monday
    last_reb_str = _get_state(conn, "last_rebalance_date", "")
    bdays_since_reb = 0
    if last_reb_str:
        bdays_since_reb = max(0, len(pd.bdate_range(pd.Timestamp(last_reb_str), pd.Timestamp(today_str))) - 1)
    is_rebalance_day = False if stops_only else bool(force_rebalance or (open_rows and bdays_since_reb >= REBALANCE_TRADING_DAYS))

    sells_executed: list[dict] = []
    sold_today_tickers: set[str] = set()
    reinvest_pool = 0.0
    surviving_lots: list[dict] = []

    # =========================================================================
    # STEP 1: Check Daily Emergency Exits (-22% Stop-Loss & Merger Buyout)
    #         + Monday 42-Day Rank-Decay / 366-Day Tax Graduation Exits
    # =========================================================================
    for lot_id, buy_date, bucket, ticker, shares, buy_price, max_price, last_known_p in open_rows:
        live_rk = rank_map.get(ticker, 999)
        has_live = ticker in live_prices
        curr_p = live_prices.get(ticker, float(last_known_p or buy_price))

        # True Daily High-Water Mark: inspect all daily closes since `buy_date` so mid-week peaks are never missed!
        hist_peak = curr_p
        if ticker in close_history:
            s_since = close_history[ticker].loc[pd.Timestamp(buy_date):]
            if not s_since.empty:
                hist_peak = max(hist_peak, float(s_since.max()))
        new_max = max(float(max_price), curr_p, hist_peak)
        stop_22_p = round(new_max * (1.0 - TRAILING_STOP_PCT), 2)
        appr_pct = ((curr_p - buy_price) / buy_price * 100.0) if buy_price > 0 else 0.0

        sell_reason = ""
        held_cal_days = max(0, (pd.Timestamp(today_str) - pd.Timestamp(buy_date)).days)
        if not has_live:
            sell_reason = "DELISTED_CASH_SETTLE"
        elif ticker in pinned_buyouts:
            sell_reason = "BUYOUT_EXIT"
        elif curr_p <= new_max * (1.0 - TRAILING_STOP_PCT):
            sell_reason = "TSL_22%"
        elif (not stops_only) and tax_smart_366 and live_rk > KEEP_RANK_MAX and held_cal_days >= 366:
            # Tax-Smart Graduation (Mondays): Stale lot crossed 366+ calendar days -> Long-Term Capital Gains exit!
            sell_reason = f"LT_366D_STALE_#{live_rk}"
        elif is_rebalance_day and live_rk > KEEP_RANK_MAX:
            if tax_smart_366 and appr_pct > 0.0 and (tax_smart_min_days <= held_cal_days < 366):
                # Tax-Smart Shield: Profitable stale lot (<366d) stays protected until Day 366 (-22% crash stop stays active!)
                sell_reason = ""
            else:
                sell_reason = f"RANK_DECAY_#{live_rk}"

        if sell_reason:
            proceeds = round(shares * curr_p, 2)
            ok = True if dry_run else _submit_alpaca_sell(alpaca, ticker, shares)
            if ok:
                sells_executed.append({
                    "id": lot_id,
                    "ticker": ticker,
                    "bucket": bucket,
                    "reason": sell_reason,
                    "live_rank": live_rk,
                    "buy_date": buy_date,
                    "buy_price": round(buy_price, 2),
                    "max_price": round(new_max, 2),
                    "sell_price": round(curr_p, 2),
                    "shares": round(shares, 6),
                    "proceeds": proceeds,
                    "appr_pct": round(appr_pct, 2),
                })
                reinvest_pool += proceeds
                sold_today_tickers.add(ticker)
                if not dry_run:
                    conn.execute(
                        "UPDATE lots SET current_price=?, max_price=?, status='SOLD', sell_date=?, sell_price=?, appreciation_pct=?, sell_reason=?, live_rank=?, stop_price=? WHERE id=?",
                        (curr_p, new_max, today_str, curr_p, appr_pct, sell_reason, live_rk, stop_22_p, lot_id),
                    )
                    conn.execute(
                        "INSERT INTO transactions (tx_date, bucket, ticker, action, shares, price, total_value, reason) VALUES (?, ?, ?, 'SELL', ?, ?, ?, ?)",
                        (today_str, bucket, ticker, shares, curr_p, proceeds, sell_reason),
                    )
        else:
            # HOLD lot: ONLY update mark-to-market price, post-buy peak, live rank, and stop price (NO sell order!)
            surviving_lots.append({
                "id": lot_id,
                "buy_date": buy_date,
                "bucket": bucket,
                "ticker": ticker,
                "shares": float(shares),
                "buy_price": float(buy_price),
                "max_price": new_max,
                "curr_p": curr_p,
                "live_rank": live_rk,
                "stop_22_p": stop_22_p,
                "appr_pct": appr_pct,
            })
            if not dry_run:
                conn.execute(
                    "UPDATE lots SET current_price=?, max_price=?, appreciation_pct=?, live_rank=?, stop_price=? WHERE id=?",
                    (curr_p, new_max, appr_pct, live_rk, stop_22_p, lot_id),
                )

    # =========================================================================
    # STEP 2: Select Active Top-5 Target Stocks (Keep #1..#11 Cushion + Top Ranks)
    # =========================================================================
    # 31-day IRS Wash-Sale Cooldown: block re-buying any ticker sold at a loss within the past 31 calendar days
    recent_loss_rows = conn.execute(
        "SELECT DISTINCT ticker, sell_date FROM lots WHERE status = 'SOLD' AND appreciation_pct < 0 AND sell_date IS NOT NULL"
    ).fetchall()
    wash_sale_blocked = {
        sym for sym, s_dt in recent_loss_rows
        if 0 <= (pd.Timestamp(today_str) - pd.Timestamp(s_dt)).days <= 31
    }

    surviving_tickers = sorted({l["ticker"] for l in surviving_lots})
    excluded_today = sold_today_tickers | pinned_buyouts | EXCLUDED_TICKERS | wash_sale_blocked | set(news_red_flags.keys())
    target_5 = select_target_top5(
        all_ranked=all_ranked,
        kept_tickers=surviving_tickers,
        excluded_today=excluded_today,
        live_prices=live_prices,
        max_per_sector=max_per_sector,
    )

    # =========================================================================
    # STEP 3: Optional 42-Day Winner Trim (Re-equalize oversized slots to 20%)
    #         + Deploy Weekly $500 + 100% of Sold Reinvestment Pool
    # =========================================================================
    held_val_by_ticker: dict[str, float] = {}
    for l in surviving_lots:
        held_val_by_ticker[l["ticker"]] = held_val_by_ticker.get(l["ticker"], 0.0) + l["shares"] * l["curr_p"]

    buy_orders: list[dict] = []
    if is_rebalance_day and surviving_lots and len(target_5) > 0:
        surviving_target_val = sum(held_val_by_ticker.get(t["ticker"], 0.0) for t in target_5)
        total_equity_target = surviving_target_val + weekly_budget + reinvest_pool
        slot_target_usd = total_equity_target / len(target_5)

        if not no_trim_winners:
            for t_info in target_5:
                sym = t_info["ticker"]
                cur_val = held_val_by_ticker.get(sym, 0.0)
                excess_usd = cur_val - slot_target_usd
                if excess_usd >= MIN_ORDER_USD * 2.0:
                    px = live_prices.get(sym, float(t_info["close_price"]))
                    shares_to_trim = excess_usd / px
                    lots_sym = [l for l in surviving_lots if l["ticker"] == sym and l["shares"] > 0]
                    trimmed_sh_total = 0.0
                    for l in lots_sym:
                        if shares_to_trim <= 1e-7:
                            break
                        take_sh = min(l["shares"], shares_to_trim)
                        if not dry_run:
                            if not _submit_alpaca_sell(alpaca, sym, take_sh):
                                break
                            if take_sh >= l["shares"] - 1e-7:
                                conn.execute(
                                    "UPDATE lots SET status='SOLD', sell_date=?, sell_price=?, sell_reason='REBALANCE_TRIM_20%' WHERE id=?",
                                    (today_str, px, l["id"]),
                                )
                                l["shares"] = 0.0
                            else:
                                rem_sh = l["shares"] - take_sh
                                conn.execute("UPDATE lots SET shares=? WHERE id=?", (rem_sh, l["id"]))
                                conn.execute(
                                    """INSERT INTO lots (buy_date, bucket, ticker, shares, buy_price, max_price, current_price,
                                       status, sell_date, sell_price, appreciation_pct, sell_reason, live_rank, stop_price)
                                       VALUES (?, ?, ?, ?, ?, ?, ?, 'SOLD', ?, ?, ?, 'REBALANCE_TRIM_20%', ?, ?)""",
                                    (l["buy_date"], l["bucket"], sym, take_sh, l["buy_price"], l["max_price"], px,
                                     today_str, px, l["appr_pct"], l["live_rank"], l["stop_22_p"]),
                                )
                                l["shares"] = rem_sh
                            conn.execute(
                                "INSERT INTO transactions (tx_date, bucket, ticker, action, shares, price, total_value, reason) VALUES (?, ?, ?, 'SELL', ?, ?, ?, 'REBALANCE_TRIM_20%')",
                                (today_str, l["bucket"], sym, take_sh, px, round(take_sh * px, 2)),
                            )
                        trimmed_sh_total += take_sh
                        shares_to_trim -= take_sh

                    if trimmed_sh_total > 0:
                        trim_proc = round(trimmed_sh_total * px, 2)
                        reinvest_pool += trim_proc
                        held_val_by_ticker[sym] = max(0.0, cur_val - trim_proc)
                        sells_executed.append({
                            "id": "TRIM",
                            "ticker": sym,
                            "bucket": "WF-Hepta",
                            "reason": "REBALANCE_TRIM_20%",
                            "live_rank": int(t_info["rank"]),
                            "buy_date": "FIFO",
                            "buy_price": 0.0,
                            "max_price": round(px, 2),
                            "sell_price": round(px, 2),
                            "shares": round(trimmed_sh_total, 6),
                            "proceeds": trim_proc,
                            "appr_pct": 0.0,
                        })

        # Allocate cash + reinvest_pool across underweight / new Top-5 slots proportionally to deficit
        total_cash_to_deploy = weekly_budget + reinvest_pool
        deficits = {
            t["ticker"]: max(0.0, slot_target_usd - held_val_by_ticker.get(t["ticker"], 0.0))
            for t in target_5
        }
        sum_def = sum(deficits.values())
        for t_info in target_5:
            sym = t_info["ticker"]
            alloc_usd = (total_cash_to_deploy * (deficits[sym] / sum_def)) if sum_def > 0 else (total_cash_to_deploy / len(target_5))
            if alloc_usd >= MIN_ORDER_USD:
                buy_orders.append((t_info, round(alloc_usd, 2), "REBALANCE_42D_BUY"))
    else:
        # Normal Weekly Monday DCA (+ immediate reinvestment of any -22% stop-loss or buyout proceeds!)
        total_cash_to_deploy = weekly_budget + reinvest_pool
        if len(target_5) > 0 and total_cash_to_deploy >= MIN_ORDER_USD:
            per_stock = round(total_cash_to_deploy / len(target_5), 2)
            if stops_only:
                reason_tag = "DAILY_STOP_REINVEST"
            elif reinvest_pool > 0:
                reason_tag = "WEEKLY_DCA+REINVEST"
            else:
                reason_tag = "WEEKLY_MONDAY_DCA"
            for t_info in target_5:
                if per_stock >= MIN_ORDER_USD:
                    buy_orders.append((t_info, per_stock, reason_tag))

    buy_picks: list[dict] = []
    for t_info, alloc_usd, reason_tag in buy_orders:
        sym = t_info["ticker"]
        px = live_prices.get(sym, float(t_info["close_price"]))
        if px < MIN_BUY_PRICE:
            continue
        shares = alloc_usd / px
        stop_22 = round(px * (1.0 - TRAILING_STOP_PCT), 2)
        rk = int(t_info["rank"])
        bucket_lbl = f"Hepta #{rk}"
        ok = True if dry_run else _submit_alpaca_buy(alpaca, sym, alloc_usd)
        if ok:
            buy_picks.append({
                "bucket": bucket_lbl,
                "rank": rk,
                "ticker": sym,
                "company": t_info.get("company", sym),
                "sector": t_info.get("sector", ""),
                "consensus_score": t_info.get("consensus_score", 0.0),
                "price": round(px, 2),
                "stop_22pct_price": stop_22,
                "shares": round(shares, 6),
                "cost": round(alloc_usd, 2),
                "reason": reason_tag,
            })
            if not dry_run:
                conn.execute(
                    """INSERT INTO lots (buy_date, bucket, ticker, shares, buy_price, max_price, current_price,
                       status, appreciation_pct, sell_reason, live_rank, stop_price)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN', 0.0, '', ?, ?)""",
                    (today_str, bucket_lbl, sym, shares, px, px, px, rk, stop_22),
                )
                conn.execute(
                    "INSERT INTO transactions (tx_date, bucket, ticker, action, shares, price, total_value, reason) VALUES (?, ?, ?, 'BUY', ?, ?, ?, ?)",
                    (today_str, bucket_lbl, sym, shares, px, alloc_usd, reason_tag),
                )

    if not dry_run:
        if (not stops_only) and (is_rebalance_day or not last_reb_str):
            _set_state(conn, "last_rebalance_date", today_str)
        conn.commit()
    conn.close()

    if (not dry_run) and (not stops_only):
        try:
            import quarterly_audit
            quarterly_audit.record_latest_plan()
            quarterly_audit.audit_ledger()
        except Exception as exc:
            print(f"[Quarterly Audit] Warning: {exc}")

    return {
        "date": today_str,
        "signal_as_of": plan.get("as_of_friday_close", ""),
        "stops_only": stops_only,
        "market_closed": False,
        "is_rebalance_day": is_rebalance_day,
        "bdays_since_rebalance": bdays_since_reb,
        "weekly_budget": round(weekly_budget, 2),
        "reinvested_proceeds": round(reinvest_pool, 2),
        "total_deployed": round(sum(b["cost"] for b in buy_picks), 2),
        "excluded_buyouts": sorted(pinned_buyouts),
        "news_red_flags": news_red_flags,
        "sells": sells_executed,
        "buys": buy_picks,
        "keep_cushion_6_to_11": [
            {"rank": r["rank"], "ticker": r["ticker"], "price": round(live_prices.get(r["ticker"], r["close_price"]), 2)}
            for r in all_ranked[5:KEEP_RANK_MAX]
        ],
    }


def sync_to_google_sheet(sheet_name: str = DEFAULT_SHEET_NAME) -> bool:
    if not CREDS_PATH.exists():
        print(f"[Google Sheets] Skipped: place service account key at {CREDS_PATH.name} to enable sync.")
        return False
    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError:
        print("[Google Sheets] Skipped: install gspread & google-auth (`pip install gspread google-auth`).")
        return False

    scopes = ["https://www.googleapis.com/auth/spreadsheets", "https://www.googleapis.com/auth/drive"]
    creds = Credentials.from_service_account_file(str(CREDS_PATH), scopes=scopes)
    client = gspread.authorize(creds)
    sh = client.open(sheet_name)

    conn = sqlite3.connect(DB_PATH)
    lots_df = pd.read_sql_query("SELECT * FROM lots ORDER BY status ASC, live_rank ASC, appreciation_pct DESC", conn)
    tx_df = pd.read_sql_query("SELECT * FROM transactions ORDER BY id DESC", conn)
    conn.close()

    for tab_name, df in [("Lots", lots_df), ("Transactions", tx_df)]:
        try:
            ws = sh.worksheet(tab_name)
        except gspread.WorksheetNotFound:
            ws = sh.add_worksheet(title=tab_name, rows=max(100, len(df) + 10), cols=max(15, len(df.columns)))
        ws.clear()
        ws.update([df.columns.tolist()] + df.fillna("").astype(str).values.tolist())

    print(f"[Google Sheets] Synced {len(lots_df)} lots and {len(tx_df)} transactions to '{sheet_name}'.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live S&P 500 Walk-Forward Orthogonal Hepta-Consensus Portfolio Tracker [k=5, 42d, Keep 2.2x, TSL 22%]"
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview Buy/Sell/Reinvest actions without writing to DB or Alpaca")
    parser.add_argument("--execute-alpaca", action="store_true", help="Submit live/paper BUY & SELL orders to Alpaca")
    parser.add_argument("--budget", type=float, default=DEFAULT_WEEKLY_BUDGET, help="Weekly new cash contribution in USD (default: $500)")
    parser.add_argument("--alloc", type=float, default=None, help="Legacy alias: per-stock dollar allocation (multiplied by 5 if passed)")
    parser.add_argument("--rebalance", action="store_true", help="Force a 42-day Rank-Decay (> #11) + Reinvestment rebalance today")
    parser.add_argument("--refresh-signals", action="store_true", help="Refresh S&P 500 data + buyout screen and re-score all 7 ML/Neural models first")
    parser.add_argument("--max-per-sector", type=int, default=0, help="Optional sector cap (e.g., 2 = max 2 stocks / 40% per GICS sector; 0 = pure unconstrained)")
    parser.add_argument("--no-trim-winners", action="store_true", default=True, help="Default ON for taxable accounts: skip trimming oversized healthy Top-11 winners")
    parser.add_argument("--tax-smart-366", action="store_true", default=True, help="Default ON: keep -22% crash stop ON 24/7, shield mature profitable stale lots to 366+ days, cut losing stale lots at 42d")
    parser.add_argument("--tax-smart-min-days", type=int, default=240, help="Min days held before shielding a profitable stale lot to Day 366 (default: 240 = #1 Finish-Line 8m+ Shield; 0 = all profitable lots)")
    parser.add_argument("--ira-tax-blind", action="store_true", help="IRA/401k mode: disable 366d tax shield and enable 20%% winner trimming")
    parser.add_argument("--stops-only", action="store_true", help="Daily Tue-Fri Crash-Stop Watchdog: $0 new cash, updates daily peak closes & executes ONLY -22%% stops / buyout exits + reinvests rescued cash")
    args = parser.parse_args()

    eff_budget = 0.0 if args.stops_only else ((args.alloc * TOP_K) if (args.alloc is not None) else args.budget)
    eff_tax_smart = False if args.ira_tax_blind else args.tax_smart_366
    eff_no_trim = False if args.ira_tax_blind else args.no_trim_winners

    report = run_weekly_cycle(
        weekly_budget=eff_budget,
        dry_run=args.dry_run,
        execute_alpaca=args.execute_alpaca,
        force_rebalance=args.rebalance,
        refresh_signals=args.refresh_signals,
        max_per_sector=args.max_per_sector,
        no_trim_winners=eff_no_trim,
        tax_smart_366=eff_tax_smart,
        tax_smart_min_days=args.tax_smart_min_days,
        stops_only=args.stops_only,
    )

    mode_tag = "[DRY RUN PREVIEW]" if args.dry_run else "[LIVE RECORDED]"
    if report.get("stops_only"):
        reb_tag = "DAILY STOP-LOSS & PEAK WATCHDOG ($0 New Cash)"
    elif report["is_rebalance_day"]:
        reb_tag = "42-DAY REBALANCE + WEEKLY DCA"
    else:
        reb_tag = f"WEEKLY DCA ({report['bdays_since_rebalance']}/{REBALANCE_TRADING_DAYS} trading days since rebalance)"
    tax_tag = f"Tax-Smart 366d Shield ON (min_days={args.tax_smart_min_days}, 31d wash guard)" if eff_tax_smart else "IRA Tax-Blind Mode"
    lines_out = [
        f"\n=== WALK-FORWARD ORTHO-HEPTA MONDAY REPORT ({report['date']}) {mode_tag} ===",
        f"Signals Locked: {report['signal_as_of']} | Cycle: {reb_tag} | {tax_tag}",
        f"New Cash: ${report['weekly_budget']:.2f} + Sold Proceeds Reinvested: ${report['reinvested_proceeds']:.2f} = Total Deployed: ${report['total_deployed']:.2f}",
    ]
    if report["excluded_buyouts"]:
        lines_out.append(f"Auto-Excluded Pinned Merger Buyouts: {', '.join(report['excluded_buyouts'])}")
    if report.get("news_red_flags"):
        rf_desc = ", ".join(f"{k} ({v})" for k, v in report["news_red_flags"].items())
        lines_out.append(f"Auto-Skipped Gemma 4B News Red-Flag Buys: {rf_desc}")

    lines_out.append(f"\n1. SELL & REINVEST ACTIONS (TSL -22% / Buyout / Rank > #{KEEP_RANK_MAX}): {len(report['sells'])}")
    if not report["sells"]:
        lines_out.append("   None — all open positions healthy inside stops & Keep-Cushion.")
    for s in report["sells"]:
        lines_out.append(
            f"   SELL {s['ticker']:5s} [{s['reason']:18s}] | Rank #{s['live_rank']} | "
            f"Peak ${s['max_price']:.2f} -> Sell ${s['sell_price']:.2f} | {s['shares']:.4f} sh = ${s['proceeds']:.2f} (100% Reinvested)"
        )

    lines_out.append(f"\n2. BUY & REINVEST ORDERS (Top-{TOP_K} Targets): {len(report['buys'])}")
    for b in report["buys"]:
        lines_out.append(
            f"   BUY  {b['ticker']:5s} (Rank #{b['rank']:2d} | {b['company'][:24]:24s} | {b['sector'][:20]:20s}) "
            f"| Price ${b['price']:7.2f} | Invest ${b['cost']:6.2f} ({b['shares']:.4f} sh) | 22% Stop ${b['stop_22pct_price']:7.2f} [{b['reason']}]"
        )

    keep_str = ", ".join(f"#{k['rank']} {k['ticker']} (${k['price']:.2f})" for k in report["keep_cushion_6_to_11"])
    lines_out.append(f"\n3. KEEP-CUSHION HOLD ZONE (Ranks #6–#{KEEP_RANK_MAX} — Hold if already owned): {keep_str}")

    full_text = "\n".join(lines_out)
    print(full_text)
    if not args.dry_run:
        log_path = BASE_DIR / "monday_agent.log"
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {full_text}\n")
        sync_to_google_sheet()


if __name__ == "__main__":
    main()
