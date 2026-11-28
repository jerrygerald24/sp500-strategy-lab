"""
Refreshes the Point-in-Time (PIT) S&P 500 Universe to ALL ~540 Verified Constituents
(503 Current S&P 500 + ~40 Former S&P 500 Decliners) through Friday 2026-11-27,
and automatically detects & flags Delisted / Pinned Cash-Buyout (Merger-Arb) stocks!
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from build_clean_sp500_pit import FORMER_SP500_ADD_DATES

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CONST_CSV = DATA_DIR / "sp500_constituents.csv"
OLD_CLEAN_PKL = DATA_DIR / "sp500_pit_clean_matrix.pkl"
NEW_PIT_PKL = DATA_DIR / "sp500_pit_500_fresh.pkl"
BUYOUT_JSON = DATA_DIR / "buyout_screen_2026.json"
LIVE_VIX_PKL = DATA_DIR / "live_vix_2026.pkl"


def main() -> None:
    cur = pd.read_csv(CONST_CSV)
    cur["Symbol"] = cur["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)

    add_map: dict[str, str] = {}
    meta_map: dict[str, dict[str, str]] = {}
    for _, row in cur.iterrows():
        sym = row["Symbol"]
        dt_str = str(row.get("Date added", "2000-01-03")).strip()
        if not dt_str or dt_str == "nan" or len(dt_str) < 4:
            dt_str = "2000-01-03"
        add_map[sym] = dt_str[:10]
        meta_map[sym] = {
            "name": str(row.get("Security", sym)),
            "sector": str(row.get("GICS Sector", "")),
            "sub_industry": str(row.get("GICS Sub-Industry", "")),
            "date_added": dt_str[:10],
            "current_sp500": True,
        }

    for sym, dt_str in FORMER_SP500_ADD_DATES.items():
        if sym not in add_map:
            add_map[sym] = dt_str
            meta_map[sym] = {
                "name": f"{sym} (Former S&P 500)",
                "sector": "Former Constituent",
                "sub_industry": "",
                "date_added": dt_str,
                "current_sp500": False,
            }

    old_df = pd.read_pickle(OLD_CLEAN_PKL)
    old_df.columns = [str(c).strip().replace(".", "-") for c in old_df.columns]
    print(f"Loaded existing Clean PIT matrix: {old_df.shape} through {old_df.index[-1].date()}")

    existing_syms = set(old_df.columns)
    missing_syms = sorted([s for s in add_map if s not in existing_syms])
    all_syms = sorted(add_map.keys())
    print(f"Total verified PIT S&P 500 symbols: {len(all_syms)} ({len(existing_syms)} existing + {len(missing_syms)} missing current S&P constituents)")

    # 1. Download full history >= 2000-01-01 for the ~235 missing S&P 500 constituents in batches
    missing_frames = []
    batch_size = 80
    for i in range(0, len(missing_syms), batch_size):
        batch = missing_syms[i : i + batch_size]
        print(f"Downloading 2000-2026 history for missing S&P batch {i // batch_size + 1} ({len(batch)} tickers)...")
        dl = yf.download(batch, start="2000-01-01", auto_adjust=False, progress=False, threads=True)
        closes = dl["Close"] if isinstance(dl.columns, pd.MultiIndex) else dl
        if isinstance(closes, pd.Series):
            closes = closes.to_frame(name=batch[0])
        closes.index = pd.to_datetime(closes.index).tz_localize(None)
        missing_frames.append(closes)

    missing_df = pd.concat(missing_frames, axis=1) if missing_frames else pd.DataFrame(index=old_df.index)

    # 2. Download recent Nov 2026 tail (2026-11-01 -> today) for ALL existing tickers so Friday Nov 27 close is fresh AND we don't blindly ffill delisted tickers!
    print(f"Refreshing November 2026 closes through latest Friday for {len(existing_syms)} existing tickers...")
    dl_tail = yf.download(sorted(existing_syms), start="2026-11-01", auto_adjust=False, progress=False, threads=True)
    tail_closes = dl_tail["Close"] if isinstance(dl_tail.columns, pd.MultiIndex) else dl_tail
    tail_closes.index = pd.to_datetime(tail_closes.index).tz_localize(None)

    #Also fetch ^VIX through latest Friday
    vix_dl = yf.download(["^VIX"], start="2000-01-01", auto_adjust=False, progress=False)
    vix_s = vix_dl["Close"]
    if isinstance(vix_s, pd.DataFrame):
        vix_s = vix_s.iloc[:, 0]
    vix_s.index = pd.to_datetime(vix_s.index).tz_localize(None)
    vix_s.to_pickle(LIVE_VIX_PKL)

    # Combine index dates cleanly
    all_dates = old_df.index.union(tail_closes.index).union(missing_df.index).sort_values()
    all_dates = all_dates[(all_dates >= pd.Timestamp("2000-01-03"))]

    # Update existing_syms up to their ACTUAL last traded date (limit ffill to 3 days so delisted/acquired stocks become NaN after delisting!)
    base_pre_nov = old_df.loc[old_df.index < pd.Timestamp("2026-11-02")]
    updated_existing = pd.concat([base_pre_nov, tail_closes]).sort_index()
    updated_existing = updated_existing[~updated_existing.index.duplicated(keep="last")]

    merged_raw = pd.concat([updated_existing, missing_df], axis=1)
    merged_raw = merged_raw.loc[:, ~merged_raw.columns.duplicated()].reindex(all_dates)

    # Forward-fill small 1-3 day holiday/missing gaps ONLY, preserving NaN after true delistings!
    merged_ffill = merged_raw.ffill(limit=3)

    # Apply strict Point-in-Time S&P 500 `Date added` mask to EVERY constituent!
    clean_cols = {}
    for sym in sorted(merged_ffill.columns):
        if sym not in add_map:
            continue
        s = merged_ffill[sym].copy()
        try:
            add_dt = pd.Timestamp(add_map[sym])
        except Exception:
            add_dt = pd.Timestamp("2000-01-03")
        s.loc[s.index < add_dt] = np.nan
        if s.notna().sum() >= 60:
            clean_cols[sym] = s

    pit_df = pd.DataFrame(clean_cols, index=all_dates).dropna(how="all")
    last_mkt_date = pit_df.index[-1]
    print(f"Saved Fresh Full PIT S&P 500 Matrix: {pit_df.shape[0]} days x {pit_df.shape[1]} stocks through {last_mkt_date.date()}")
    pit_df.to_pickle(NEW_PIT_PKL)

    # 3. Screen for Delisted / Acquired / Pinned Cash-Buyout Merger-Arb Traps as of last_mkt_date!
    delisted_or_stale = []
    pinned_buyouts = []
    active_eligible = []

    tail_30 = pit_df.iloc[-30:]
    tail_20 = pit_df.iloc[-20:]
    last_row = pit_df.iloc[-1]

    for sym in pit_df.columns:
        p_last = last_row[sym]
        if not np.isfinite(p_last) or p_last <= 0:
            delisted_or_stale.append(sym)
            continue
        if not meta_map.get(sym, {}).get("current_sp500", True):
            # Former S&P 500 stock (dropped from index!) -> keep in historical backtest during tenure, exclude from live Monday S&P 500 buys
            delisted_or_stale.append(sym)
            continue

        s30 = tail_30[sym].dropna()
        s20 = tail_20[sym].dropna()
        if len(s20) < 15:
            delisted_or_stale.append(sym)
            continue

        rng_30d = float((s30.max() - s30.min()) / s30.mean())
        rets_20d = s20.pct_change().dropna()
        ann_vol_20d = float(rets_20d.std() * np.sqrt(252))

        # Cash buyout / merger-arb signature: 30-day high-low range < 3.2% OR 20d annualized vol < 6.8%
        if rng_30d < 0.032 or ann_vol_20d < 0.068:
            pinned_buyouts.append({
                "ticker": sym,
                "name": meta_map.get(sym, {}).get("name", sym),
                "last_price": round(float(p_last), 2),
                "range_30d_pct": round(rng_30d * 100.0, 2),
                "ann_vol_20d_pct": round(ann_vol_20d * 100.0, 2),
            })
        elif p_last >= 12.0:
            active_eligible.append(sym)

    screen_report = {
        "last_market_date": str(last_mkt_date.date()),
        "total_pit_constituents": int(pit_df.shape[1]),
        "active_eligible_monday_count": len(active_eligible),
        "delisted_or_former_sp500": sorted(delisted_or_stale),
        "pinned_merger_buyout_suspects": pinned_buyouts,
        "meta": meta_map,
    }
    BUYOUT_JSON.write_text(json.dumps(screen_report, indent=2), encoding="utf-8")

    print(f"Active Clean S&P 500 Monday Candidates: {len(active_eligible)}")
    print(f"Former / Delisted / Acquired Excluded from Live Picks ({len(delisted_or_stale)}): {delisted_or_stale[:25]}...")
    print(f"Pinned Cash-Buyout / Merger-Arb Suspects Excluded ({len(pinned_buyouts)}):")
    for b in pinned_buyouts:
        print(f"  - {b['ticker']} ({b['name']}): ${b['last_price']} | 30d Range={b['range_30d_pct']}% | 20d AnnVol={b['ann_vol_20d_pct']}%")


if __name__ == "__main__":
    main()
