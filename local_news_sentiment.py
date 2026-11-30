"""
Fast Local Gemma 4B Yahoo Finance News & Bombshell Sentiment Radar (`local_news_sentiment.py`).

Uses your local Ollama (`gemma4:e4b` at `http://127.0.0.1:11434` with `think=False` + structured JSON)
to read live Yahoo Finance headlines & summaries for your active Monday Top-5 picks, Keep-Cushion
watchlist (#6-#11), and any open holdings in `portfolio.db` in ~2.5-4 seconds per stock!

Separates noisy clickbait opinions from real chart-blind bombshells:
  - Confirmed Cash Buyout / Merger Agreement (`Buyout_Merger`)
  - FDA Clinical Hold / Drug Rejection (`FDA_Regulatory`)
  - SEC / DOJ Fraud or Accounting Restatement (`Accounting_SEC_Fraud`)
  - Major Recall / Catastrophic Guidance Slash (`Severe_Fundamental_Shock`)

Writes `results/news_sentiment_live.json` to power `/portfolio` (`GET /api/news-sentiment`).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import requests
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
PLAN_JSON = BASE_DIR / "results" / "monday_500_live_plan.json"
DB_PATH = BASE_DIR / "portfolio.db"
OUT_JSON = BASE_DIR / "results" / "news_sentiment_live.json"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "gemma4:e4b"


def fetch_yahoo_news_for_ticker(ticker: str, max_items: int = 6) -> list[dict]:
    """Extracts clean headline, summary, date, provider, and URL from Yahoo Finance for `ticker`."""
    try:
        raw_list = yf.Ticker(ticker).news or []
    except Exception:
        return []

    cleaned: list[dict] = []
    seen_titles: set[str] = set()
    for item in raw_list:
        c = item.get("content") if isinstance(item, dict) and isinstance(item.get("content"), dict) else item
        if not isinstance(c, dict):
            continue
        title = (c.get("title") or "").strip()
        if not title or title.lower() in seen_titles:
            continue
        seen_titles.add(title.lower())

        summary = (c.get("summary") or c.get("description") or "").strip()
        if len(summary) > 240:
            summary = summary[:237] + "..."

        pub_date = (c.get("pubDate") or c.get("displayTime") or "")[:16].replace("T", " ")
        provider = ""
        if isinstance(c.get("provider"), dict):
            provider = c["provider"].get("displayName", "")
        elif isinstance(item.get("publisher"), str):
            provider = item["publisher"]

        url = ""
        if isinstance(c.get("canonicalUrl"), dict):
            url = c["canonicalUrl"].get("url", "")
        elif isinstance(c.get("clickThroughUrl"), dict):
            url = c["clickThroughUrl"].get("url", "")
        elif isinstance(item.get("link"), str):
            url = item["link"]

        cleaned.append({
            "title": title,
            "summary": summary,
            "pub_date": pub_date,
            "provider": provider or "Yahoo Finance",
            "url": url,
        })
        if len(cleaned) >= max_items:
            break

    return cleaned


def analyze_ticker_with_gemma(
    ticker: str,
    company: str,
    sector: str,
    role_label: str,
    headlines: list[dict],
    model: str = DEFAULT_MODEL,
) -> dict:
    """Runs fast (`think=False`) local Gemma 4B sentiment & bombshell check on `ticker`'s headlines."""
    t0 = time.time()
    if not headlines:
        return {
            "ticker": ticker,
            "company": company,
            "sector": sector,
            "role": role_label,
            "sentiment": "Neutral",
            "score": 0,
            "red_flag": "None",
            "action_signal": "SAFE_TO_BUY",
            "key_catalyst": "Quiet news cycle",
            "plain_english_take": f"No major recent headlines found on Yahoo Finance for {company}; price action is driven by normal market flow.",
            "inference_sec": 0.0,
            "headlines": [],
        }

    bullet_lines = []
    for i, h in enumerate(headlines, 1):
        line = f"{i}. [{h['pub_date']} | {h['provider']}] {h['title']}"
        if h["summary"]:
            line += f" — {h['summary']}"
        bullet_lines.append(line)
    news_block = "\n".join(bullet_lines)

    prompt = f"""You are a concise, practical stock news watchdog for a long-term S&P 500 investor.
Stock: {ticker} ({company}, Sector: {sector})

Recent Yahoo Finance Headlines:
{news_block}

Analyze ONLY the headlines above and return a valid JSON object with these exact keys:
- "sentiment": one of "Bullish", "Neutral", "Cautious", or "Bearish"
- "score": integer from -100 (terrible disaster) to +100 (strong positive news), where 0 is neutral
- "red_flag": MUST be "None" for normal market chatter/analyst opinions. ONLY set to "Buyout_Merger", "FDA_Regulatory", "Accounting_SEC_Fraud", or "Severe_Fundamental_Shock" if the headlines explicitly report a confirmed buyout deal, FDA clinical hold/rejection, SEC/fraud investigation, or catastrophic guidance collapse.
- "key_catalyst": 3 to 6 plain words naming the main news theme
- "plain_english_take": 1 or 2 clear, plain-English sentences (no Wall Street jargon) explaining what the news says and whether there is any dangerous red flag.
"""

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "think": False,  # Disables slow hidden reasoning tokens -> 5x-10x faster!
                "format": "json",
                "stream": False,
                "options": {
                    "num_predict": 180,
                    "temperature": 0.1,
                },
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=90,
        )
        resp.raise_for_status()
        raw_content = resp.json().get("message", {}).get("content", "{}")
        parsed = json.loads(raw_content)
    except Exception as exc:
        elapsed = round(time.time() - t0, 2)
        return {
            "ticker": ticker,
            "company": company,
            "sector": sector,
            "role": role_label,
            "sentiment": "Neutral",
            "score": 0,
            "red_flag": "None",
            "action_signal": "OLLAMA_OFFLINE",
            "key_catalyst": "Local LLM unavailable",
            "plain_english_take": f"Could not reach local Ollama ({model}): {exc}",
            "inference_sec": elapsed,
            "headlines": headlines[:3],
        }

    elapsed = round(time.time() - t0, 2)
    sentiment = str(parsed.get("sentiment", "Neutral")).strip().title()
    if sentiment not in {"Bullish", "Neutral", "Cautious", "Bearish"}:
        sentiment = "Neutral"

    try:
        score = max(-100, min(100, int(round(float(parsed.get("score", 0))))))
    except Exception:
        score = 0

    red_flag = str(parsed.get("red_flag", "None")).strip()
    valid_flags = {"None", "Buyout_Merger", "FDA_Regulatory", "Accounting_SEC_Fraud", "Severe_Fundamental_Shock"}
    if red_flag not in valid_flags:
        red_flag = "None"

    if red_flag != "None":
        action_signal = "HARD_RED_FLAG_REVIEW"
    elif score <= -45 or sentiment == "Bearish":
        action_signal = "WATCH_CLOSELY"
    else:
        action_signal = "SAFE_TO_BUY"

    return {
        "ticker": ticker,
        "company": company,
        "sector": sector,
        "role": role_label,
        "sentiment": sentiment,
        "score": score,
        "red_flag": red_flag,
        "action_signal": action_signal,
        "key_catalyst": str(parsed.get("key_catalyst", "Recent market coverage")).strip()[:60],
        "plain_english_take": str(parsed.get("plain_english_take", "")).strip(),
        "inference_sec": elapsed,
        "headlines": headlines[:3],
    }


def collect_target_stocks(max_ranked: int = 11) -> list[dict]:
    """Gathers Monday Top-5 (#1-#5), Keep-Cushion (#6-#11), plus any open lots in `portfolio.db`."""
    targets: list[dict] = []
    seen: set[str] = set()

    if PLAN_JSON.exists():
        plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
        ranked = plan.get("top_15_ranked") or plan.get("all_ranked", [])
        for r in ranked[:max_ranked]:
            sym = r["ticker"]
            rk = int(r["rank"])
            role = f"Monday Buy #{rk}" if rk <= 5 else f"Keep Cushion #{rk}"
            targets.append({
                "ticker": sym,
                "company": r.get("company", sym),
                "sector": r.get("sector", ""),
                "rank": rk,
                "role": role,
            })
            seen.add(sym)

    if DB_PATH.exists():
        try:
            conn = sqlite3.connect(DB_PATH)
            rows = conn.execute("SELECT DISTINCT ticker FROM lots WHERE status = 'OPEN'").fetchall()
            conn.close()
            for (sym,) in rows:
                if sym not in seen:
                    targets.append({
                        "ticker": sym,
                        "company": sym,
                        "sector": "Held Position",
                        "rank": 999,
                        "role": "Open Holding",
                    })
                    seen.add(sym)
        except Exception:
            pass

    return targets


def run_news_radar(model: str = DEFAULT_MODEL, max_ranked: int = 11) -> dict:
    t_start = time.time()
    stocks = collect_target_stocks(max_ranked=max_ranked)
    print(f"=== LOCAL GEMMA 4B YAHOO NEWS & BOMBSHELL RADAR ({model}, {len(stocks)} Stocks) ===")

    items: list[dict] = []
    for st in stocks:
        sym = st["ticker"]
        headlines = fetch_yahoo_news_for_ticker(sym, max_items=6)
        res = analyze_ticker_with_gemma(
            ticker=sym,
            company=st["company"],
            sector=st["sector"],
            role_label=st["role"],
            headlines=headlines,
            model=model,
        )
        res["rank"] = st["rank"]
        items.append(res)
        flag_tag = f" [RED FLAG: {res['red_flag']}]" if res["red_flag"] != "None" else ""
        print(
            f"  {res['role']:16s} | {sym:5s} | {res['sentiment']:8s} ({res['score']:+4d}){flag_tag} "
            f"| {res['inference_sec']:4.2f}s | {res['plain_english_take']}"
        )

    total_sec = round(time.time() - t_start, 2)
    red_flags = [x["ticker"] for x in items if x["red_flag"] != "None"]
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "think_mode": False,
        "stocks_scanned": len(items),
        "total_elapsed_sec": total_sec,
        "avg_sec_per_stock": round(total_sec / max(1, len(items)), 2),
        "hard_red_flags": red_flags,
        "items": items,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON.name} ({len(items)} stocks scanned in {total_sec}s = {payload['avg_sec_per_stock']}s/stock)!")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fast local Gemma 4B Yahoo News Sentiment & Red-Flag Radar")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Ollama model name (default: gemma4:e4b)")
    parser.add_argument("--top", type=int, default=11, help="Number of top ranked stocks to scan (default: 11 = Top 5 + Keep Cushion)")
    args = parser.parse_args()
    run_news_radar(model=args.model, max_ranked=args.top)


if __name__ == "__main__":
    main()
