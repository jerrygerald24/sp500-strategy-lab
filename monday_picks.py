"""
Automated Monday Picks Generator (`monday_picks.py`).

Generates `monday_picks.html` from the production Walk-Forward Orthogonal Hepta-Consensus model
(`[k=5, 42d, Keep 2.2x, TSL 22%]`) and syncs `monday_picks.html` (NEVER overwriting `index.html`)
to GitHub using `GITHUB_TOKEN` from `.env`.
"""
from __future__ import annotations

import base64
import datetime
import json
import os
from pathlib import Path

import requests

from portfolio_tracker import load_or_refresh_hepta_plan
from push_to_github import load_env

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "monday_picks.html"
LOG_FILE = BASE_DIR / "monday_agent.log"
WEEKLY_BUDGET = 500.0


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(refresh_signals: bool = True) -> None:
    log("Starting Walk-Forward Ortho-Hepta Monday $500 Agent...")
    load_env(BASE_DIR / ".env")
    plan = load_or_refresh_hepta_plan(force_refresh=refresh_signals)

    as_of = plan.get("as_of_friday_close", "")
    for_mon = plan.get("for_monday_session", "")
    top15 = plan.get("top_15_ranked", [])

    # Step 2: Run Local Gemma 4B Yahoo News & Bombshell Scan across Top-12 candidates FIRST!
    red_flag_map: dict[str, str] = {}
    try:
        from local_news_sentiment import run_news_radar
        nd = run_news_radar(max_ranked=12)
        for it in nd.get("items", []):
            rf = str(it.get("red_flag", "None")).strip()
            if rf and rf != "None":
                red_flag_map[str(it["ticker"])] = rf
        log(f"Local Gemma 4B scanned {nd['stocks_scanned']} stocks in {nd['total_elapsed_sec']}s | Red flags: {red_flag_map}")
    except Exception as exc:
        log(f"Local Gemma 4B news scan skipped: {exc}")

    # Pick Top 5 Clean Stocks (without Hard Red Flags) from Top 12+ candidates!
    clean_candidates = [p for p in top15 if p["ticker"] not in red_flag_map]
    top5 = clean_candidates[:5]
    keep_zone = [p for p in clean_candidates[5:] if int(p["rank"]) <= 11]
    skipped_flags = [p for p in top15[:10] if p["ticker"] in red_flag_map]
    alloc = round(WEEKLY_BUDGET / max(1, len(top5)), 2)

    log(f"Monday Clean Top-5 Picks (As of {as_of} for {for_mon}): {[p['ticker'] for p in top5]} | Skipped Red Flags: {[p['ticker'] for p in skipped_flags]}")

    rows_html = "".join(
        f"""<tr>
            <td><strong>#{p['rank']} {p['ticker']}</strong><div style="font-size:11.5px;color:#64748b;">{p.get('company','')} · {p.get('sector','')}</div></td>
            <td>${p.get('close_price', p.get('close_price_2026_11_27', 0)):,.2f}</td>
            <td style="color:#0284c7;font-weight:700;">{p.get('consensus_score', 0):.3f}</td>
            <td style="color:#dc2626;font-weight:600;">${p.get('stop_loss_22pct_price', 0):,.2f}</td>
            <td style="color:#16a34a;"><strong>${alloc:,.2f}</strong></td>
            <td>{round(alloc / max(0.01, p.get('close_price', p.get('close_price_2026_11_27', 1))), 4)}</td>
        </tr>"""
        for p in top5
    )

    keep_chips = " · ".join(f"<strong>#{k['rank']} {k['ticker']}</strong> (${k.get('close_price', k.get('close_price_2026_11_27', 0)):,.2f})" for k in keep_zone)
    skip_banner = ""
    if skipped_flags:
        skip_txt = ", ".join(f"#{s['rank']} {s['ticker']} ({red_flag_map[s['ticker']]})" for s in skipped_flags)
        skip_banner = f'<div style="margin-bottom:10px; padding:9px 12px; border-radius:8px; background:#450a0a; border:1px solid #991b1b; color:#fecaca; font-size:12.5px;"><strong>🚨 Skipped by Local Gemma 4B News Red-Flag Shield:</strong> {skip_txt} — automatically promoted next highest-ranked clean stock!</div>'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Monday $500 Walk-Forward Hepta-Consensus Picks</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 20px; background: #0b1120; color: #f8fafc; }}
        .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 22px; max-width: 820px; margin: 0 auto; }}
        h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #f8fafc; }}
        .sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 16px; line-height: 1.45; }}
        .badge {{ background: #052e16; color: #4ade80; border: 1px solid #166534; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; display: inline-block; margin-bottom: 12px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-bottom: 14px; }}
        th, td {{ padding: 11px 10px; text-align: left; border-bottom: 1px solid #1f2937; }}
        th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
        .box {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 12px 14px; font-size: 12.5px; color: #cbd5e1; line-height: 1.5; }}
    </style>
</head>
<body>
    <div class="card">
        <div class="badge">Walk-Forward Ortho-Hepta + Gemma 4B News Shield [k=5, 42d, Keep 2.2x, TSL 22%]</div>
        <h1>Monday $500 Ranked Buy &amp; Sell Sheet</h1>
        <div class="sub">Signals Locked: <strong>{as_of}</strong> for Session <strong>{for_mon}</strong> | VIX: {plan.get('vix','—')} | S&amp;P Breadth200: {plan.get('breadth_200_pct','—')}%</div>
        {skip_banner}
        <table>
            <thead>
                <tr><th>Rank &amp; Stock</th><th>Last Close</th><th>7-Model Score</th><th>-22% Stop</th><th>Invest ($)</th><th>Est. Shares</th></tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        <div class="box">
            <div><strong>Keep 2.2x Hold Cushion (Ranks #6–#11 — Hold if already owned):</strong> {keep_chips}</div>
            <div style="margin-top:6px;"><strong>Sell &amp; Reinvest Rules:</strong> Sell only if a holding drops <strong>-22%</strong> from post-purchase peak close, becomes a pinned buyout, or falls to <strong>Rank #12+</strong> at your 42-trading-day (~2-month) checkup; reinvest 100% of proceeds into active Top-5 leaders.</div>
        </div>
    </div>
</body>
</html>"""

    HTML_FILE.write_text(html, encoding="utf-8")
    log(f"Saved {HTML_FILE.name}")

    token = os.environ.get("GITHUB_TOKEN")
    username = os.environ.get("GITHUB_USERNAME", "jerrygerald24")
    repo = "sp500-strategy-lab"
    if not token:
        log("GITHUB_TOKEN not found in .env — skipped GitHub push.")
        return

    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
    url = f"https://api.github.com/repos/{username}/{repo}/contents/monday_picks.html"
    r_get = requests.get(url, headers=headers, timeout=20)
    sha = r_get.json().get("sha") if r_get.status_code == 200 else None
    payload = {
        "message": f"Update Monday $500 Ortho-Hepta picks ({as_of})",
        "content": base64.b64encode(html.encode("utf-8")).decode("utf-8"),
    }
    if sha:
        payload["sha"] = sha
    r_put = requests.put(url, headers=headers, json=payload, timeout=30)
    log(f"Pushed monday_picks.html to GitHub: {r_put.status_code}")


if __name__ == "__main__":
    run(refresh_signals=False)
