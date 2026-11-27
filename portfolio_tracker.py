"""
Weekly S&P 500 Top 5 + Bottom 5 Portfolio Tracker
- Maintains local SQLite database (portfolio.db)
- Evaluates 60% Trailing Stop-Loss from post-buy max price
- Picks weekly Top 5 Gainers + Bottom 5 Losers across S&P 500
- Syncs Lots & Transactions to Google Sheets (when google_credentials.json is present)
"""
import argparse
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "portfolio.db"
MATRIX_PKL = BASE_DIR / "data" / "sp500_10yr_matrix.pkl"
CREDS_PATH = BASE_DIR / "google_credentials.json"
DEFAULT_SHEET_NAME = os.environ.get("GOOGLE_SHEET_NAME", "SP500_Weekly_Portfolio")
TRAILING_STOP_PCT = 0.60
ALLOC_PER_STOCK = 50.0  # $50 per stock ($250 Top 5 + $250 Bottom 5 = $500/week)


def get_alpaca_client():
    """Return an Alpaca TradingClient using env vars or Windows User registry, or None if not configured."""
    ak = os.environ.get("ALPACA_API_KEY")
    sk = os.environ.get("ALPACA_SECRET_KEY")
    paper_str = os.environ.get("ALPACA_PAPER", "false")
    if (not ak or not sk) and os.name == "nt":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment")
            ak = ak or winreg.QueryValueEx(k, "ALPACA_API_KEY")[0]
            sk = sk or winreg.QueryValueEx(k, "ALPACA_SECRET_KEY")[0]
            try:
                paper_str = winreg.QueryValueEx(k, "ALPACA_PAPER")[0]
            except FileNotFoundError:
                pass
        except Exception:
            return None
    if not ak or not sk:
        return None
    from alpaca.trading.client import TradingClient
    return TradingClient(ak, sk, paper=(paper_str.lower() == "true"))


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
            appreciation_pct REAL NOT NULL DEFAULT 0.0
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
            total_value REAL NOT NULL
        )
    """)
    conn.commit()


EXCLUDED_TICKERS = {"TLRY", "CGC", "ACB", "CRON", "SNDL", "OGI", "MO", "PM", "BTI", "STZ", "BF-B", "TAP", "SAM", "DEO"}
EXCLUDED_KEYWORDS = ("cannabis", "marijuana", "tobacco", "distillers", "brewers", "vintners")


def get_sp500_tickers() -> list[str]:
    """Fetch the current live S&P 500 constituent list from Wikipedia, excluding recreational drug/tobacco/alcohol stocks."""
    import io
    import urllib.request
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        tables = pd.read_html(io.StringIO(resp.read().decode("utf-8")))
    df = tables[0]
    text_cols = (df["Security"].astype(str) + " " + df["GICS Sub-Industry"].astype(str)).str.lower()
    mask = ~text_cols.apply(lambda s: any(kw in s for kw in EXCLUDED_KEYWORDS))
    tickers = df.loc[mask, "Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
    return sorted(t for t in set(tickers) if t not in EXCLUDED_TICKERS)


def fetch_recent_prices(tickers: list[str], period: str = "1mo") -> pd.DataFrame:
    data = yf.download(tickers, period=period, interval="1d", progress=False, auto_adjust=True, threads=True)
    if isinstance(data.columns, pd.MultiIndex):
        closes = data["Close"]
    else:
        closes = data
    closes = closes.dropna(thresh=max(1, int(len(closes.columns) * 0.5)))
    return closes


def run_weekly_cycle(alloc_per_stock: float = ALLOC_PER_STOCK, dry_run: bool = False, execute_alpaca: bool = False) -> dict:
    alpaca = get_alpaca_client() if (execute_alpaca and not dry_run) else None
    if alpaca:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    today_str = datetime.now().strftime("%Y-%m-%d")

    universe = get_sp500_tickers()
    open_rows = conn.execute(
        "SELECT id, buy_date, bucket, ticker, shares, buy_price, max_price FROM lots WHERE status = 'OPEN'"
    ).fetchall()
    open_tickers = sorted({r[3] for r in open_rows})
    all_tickers = sorted(set(universe) | set(open_tickers))

    closes = fetch_recent_prices(all_tickers, period="1mo")
    if len(closes) < 6:
        raise RuntimeError("Not enough recent trading days returned by yfinance.")

    latest_prices = closes.iloc[-1]
    prev_5d_prices = closes.iloc[-6]

    # 1. Check 60% Trailing Stop-Loss on OPEN lots
    sell_alerts = []
    for lot_id, buy_date, bucket, ticker, shares, buy_price, max_price in open_rows:
        curr_p = float(latest_prices.get(ticker, float("nan")))
        if pd.isna(curr_p) or curr_p <= 0:
            continue
        new_max = max(max_price, curr_p)
        appr_pct = (curr_p - buy_price) / buy_price * 100.0
        if curr_p <= new_max * (1.0 - TRAILING_STOP_PCT):
            sell_alerts.append({
                "id": lot_id, "ticker": ticker, "bucket": bucket,
                "buy_date": buy_date, "buy_price": round(buy_price, 2),
                "max_price": round(new_max, 2), "sell_price": round(curr_p, 2),
                "shares": round(shares, 6), "proceeds": round(shares * curr_p, 2),
                "appr_pct": round(appr_pct, 2),
            })
            if not dry_run:
                sell_confirmed = True
                if alpaca:
                    try:
                        order = alpaca.submit_order(MarketOrderRequest(symbol=ticker, qty=round(shares, 6), side=OrderSide.SELL, time_in_force=TimeInForce.DAY))
                        print(f"[Alpaca] SELL {ticker} ({round(shares, 6)} sh) -> {order.status}")
                    except Exception as e:
                        print(f"[Alpaca] SELL FAILED for {ticker}: {e} (keeping OPEN)")
                        sell_confirmed = False
                if sell_confirmed:
                    conn.execute(
                    "UPDATE lots SET current_price=?, max_price=?, status='SOLD', sell_date=?, sell_price=?, appreciation_pct=? WHERE id=?",
                    (curr_p, new_max, today_str, curr_p, appr_pct, lot_id),
                )
                conn.execute(
                    "INSERT INTO transactions (tx_date, bucket, ticker, action, shares, price, total_value) VALUES (?, ?, ?, 'SELL', ?, ?, ?)",
                    (today_str, bucket, ticker, shares, curr_p, shares * curr_p),
                )
        else:
            if not dry_run:
                sell_confirmed = True
                if alpaca:
                    try:
                        order = alpaca.submit_order(MarketOrderRequest(symbol=ticker, qty=round(shares, 6), side=OrderSide.SELL, time_in_force=TimeInForce.DAY))
                        print(f"[Alpaca] SELL {ticker} ({round(shares, 6)} sh) -> {order.status}")
                    except Exception as e:
                        print(f"[Alpaca] SELL FAILED for {ticker}: {e} (keeping OPEN)")
                        sell_confirmed = False
                if sell_confirmed:
                    conn.execute(
                    "UPDATE lots SET current_price=?, max_price=?, appreciation_pct=? WHERE id=?",
                    (curr_p, new_max, appr_pct, lot_id),
                )

    # 2. Pick Top 5 Gainers & Bottom 5 Losers (5-day return)
    rets = {}
    for t in universe:
        p1 = latest_prices.get(t, float("nan"))
        p0 = prev_5d_prices.get(t, float("nan"))
        if pd.notna(p1) and pd.notna(p0) and p0 > 0 and p1 > 0:
            rets[t] = (float(p1) - float(p0)) / float(p0)

    sorted_rets = sorted(rets.items(), key=lambda x: x[1])
    bottom_5 = sorted_rets[:5]
    top_5 = sorted_rets[-5:][::-1]

    buy_picks = []
    for bucket, picks in [("Top 5", top_5), ("Bottom 5", bottom_5)]:
        for ticker, ret in picks:
            price = float(latest_prices[ticker])
            shares = alloc_per_stock / price
            buy_picks.append({
                "bucket": bucket, "ticker": ticker,
                "ret_5d_pct": round(ret * 100.0, 2),
                "price": round(price, 2), "shares": round(shares, 6),
                "cost": round(alloc_per_stock, 2),
            })
            if not dry_run:
                sell_confirmed = True
                if alpaca:
                    try:
                        order = alpaca.submit_order(MarketOrderRequest(symbol=ticker, qty=round(shares, 6), side=OrderSide.SELL, time_in_force=TimeInForce.DAY))
                        print(f"[Alpaca] SELL {ticker} ({round(shares, 6)} sh) -> {order.status}")
                    except Exception as e:
                        print(f"[Alpaca] SELL FAILED for {ticker}: {e} (keeping OPEN)")
                        sell_confirmed = False
                if sell_confirmed:
                    conn.execute(
                    "INSERT INTO lots (buy_date, bucket, ticker, shares, buy_price, max_price, current_price, status, appreciation_pct) VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN', 0.0)",
                    (today_str, bucket, ticker, shares, price, price, price),
                )
                conn.execute(
                    "INSERT INTO transactions (tx_date, bucket, ticker, action, shares, price, total_value) VALUES (?, ?, ?, 'BUY', ?, ?, ?)",
                    (today_str, bucket, ticker, shares, price, alloc_per_stock),
                )

    if not dry_run:
        conn.commit()
    conn.close()

    return {"date": today_str, "sells": sell_alerts, "buys": buy_picks}


def sync_to_google_sheet(sheet_name: str = DEFAULT_SHEET_NAME) -> bool:
    if not CREDS_PATH.exists():
        print(f"[Google Sheets] Skipped: place service account key at {CREDS_PATH} to enable sync.")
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
    lots_df = pd.read_sql_query("SELECT * FROM lots ORDER BY status ASC, appreciation_pct DESC", conn)
    tx_df = pd.read_sql_query("SELECT * FROM transactions ORDER BY id DESC", conn)
    conn.close()

    for tab_name, df in [("Lots", lots_df), ("Transactions", tx_df)]:
        try:
            ws = sh.worksheet(tab_name)
        except gspread.WorksheetNotFound:
            ws = sh.add_worksheet(title=tab_name, rows=max(100, len(df) + 10), cols=max(12, len(df.columns)))
        ws.clear()
        ws.update([df.columns.tolist()] + df.fillna("").astype(str).values.tolist())

    print(f"[Google Sheets] Synced {len(lots_df)} lots and {len(tx_df)} transactions to '{sheet_name}'.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Weekly S&P 500 Top 5 + Bottom 5 Portfolio Tracker")
    parser.add_argument("--dry-run", action="store_true", help="Preview Buy/Sell alerts without writing to DB")
    parser.add_argument("--execute-alpaca", action="store_true", help="Submit live/paper orders to Alpaca")
    parser.add_argument("--alloc", type=float, default=ALLOC_PER_STOCK, help="Dollar allocation per stock")
    args = parser.parse_args()

    report = run_weekly_cycle(alloc_per_stock=args.alloc, dry_run=args.dry_run, execute_alpaca=args.execute_alpaca)
    print(f"\n=== MONDAY ACTION REPORT ({report['date']}) {'[DRY RUN]' if args.dry_run else ''} ===")
    print(f"\nSELL ALERTS (60% Trailing Stop): {len(report['sells'])}")
    for s in report["sells"]:
        print(f"  SELL {s['ticker']} ({s['bucket']}) | Bought {s['buy_date']} @ ${s['buy_price']} | Peak ${s['max_price']} -> Sell ${s['sell_price']} ({s['appr_pct']}%) | Proceeds ${s['proceeds']}")

    print(f"\nBUY PICKS ($ {args.alloc:.0f}/stock): {len(report['buys'])}")
    for b in report["buys"]:
        print(f"  BUY  {b['ticker']} ({b['bucket']}) | 5d Ret: {b['ret_5d_pct']}% | Price ${b['price']} | Shares: {b['shares']}")

    if not args.dry_run:
        sync_to_google_sheet()
        try:
            from deploy_aws_portfolio import export_portfolio_json, ensure_bucket_and_upload, REGION
            import boto3
            ensure_bucket_and_upload(boto3.client("s3", region_name=REGION), export_portfolio_json())
        except Exception as e:
            print(f"[S3] Sync skipped: {e}")


if __name__ == "__main__":
    main()
