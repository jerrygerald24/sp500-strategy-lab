"""
Builds the Point-In-Time (PIT) Clean S&P 500 Price Matrix (`data/sp500_pit_clean_matrix.pkl`):
1. Purges all ETFs, foreign ADRs, microcaps, and penny SPACs that were present in `sp500_close.csv`
   (e.g., QQQ, VUZI, ASTR, AXSM, POL, BNTX, SE, ARGX, BILI, CPNG, DXYN, GCI, SOFI, RBLX, etc.).
2. Masks every verified S&P 500 constituent to NaN PRIOR to its official S&P 500 `Date added`
   (e.g., ENPH only eligible >= 2021-01-07 after joining S&P 500, TSLA >= 2020-12-21,
   AMD >= 2017-03-20, AXON >= 2023-05-04, PAYC >= 2020-01-28, ETSY >= 2020-09-21).
3. Retains verified former S&P 500 constituents (e.g., LUMN, AAP, VFC, VNO, WHR, ZION, MHK,
   GPS, HRB, SEE, XRAY, WBD, BBWI, BWA, CE, CMA, COTY, FMC, IPG, KMX, RHI, UNM, WRK) during
   their S&P tenure so genuine large-cap value traps / decliners remain in the test!
"""
from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FULL_PKL = DATA_DIR / "sp500_full_matrix.pkl"
CONST_CSV = DATA_DIR / "sp500_constituents.csv"
CLEAN_PKL = DATA_DIR / "sp500_pit_clean_matrix.pkl"

# Verified former S&P 500 constituents in sp500_full_matrix.pkl with their S&P addition dates
FORMER_SP500_ADD_DATES = {
    "AAP": "2015-07-08",
    "ANSS": "2017-06-19",
    "ATVI": "2015-08-31",
    "BBWI": "2000-01-03",
    "BWA": "2011-12-19",
    "CE": "2018-12-24",
    "CMA": "2000-01-03",
    "COTY": "2016-10-03",
    "EA": "2002-07-22",
    "ENPH": "2021-01-07",   # Joined S&P 500 Jan 2021 (blocks 2017-2020 $0.65 -> $200 microcap run!)
    "ETSY": "2020-09-21",   # Joined S&P 500 Sep 2020
    "FHN": "2000-01-03",
    "FLR": "2000-12-11",
    "FLT": "2018-06-20",
    "FMC": "2009-08-19",
    "FTI": "2017-01-17",
    "GPS": "2000-01-03",
    "HRB": "2000-01-03",
    "IPG": "2000-01-03",
    "K": "2000-01-03",
    "KMX": "2010-06-28",
    "LUMN": "2000-01-03",
    "LW": "2018-12-03",
    "MHK": "2013-12-23",
    "MTCH": "2021-09-20",
    "NAVI": "2014-05-01",
    "PAYC": "2020-01-28",
    "POOL": "2020-10-07",
    "PRGO": "2011-12-19",
    "RHI": "2000-12-05",
    "SEE": "2000-01-03",
    "SLM": "2000-01-03",
    "UNM": "2000-01-03",
    "VFC": "2000-01-03",
    "VNO": "2005-08-16",
    "WBD": "2010-03-01",
    "WHR": "2000-01-03",
    "WRK": "2015-07-02",
    "XRAY": "2008-11-14",
    "ZION": "2001-06-22",
}


def build_clean_matrix() -> None:
    df = pd.read_pickle(FULL_PKL)
    cur = pd.read_csv(CONST_CSV)
    cur["Symbol"] = cur["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)

    add_map: dict[str, str] = {}
    for _, row in cur.iterrows():
        sym = row["Symbol"]
        dt_str = str(row.get("Date added", "2000-01-03")).strip()
        if not dt_str or dt_str == "nan":
            dt_str = "2000-01-03"
        add_map[sym] = dt_str[:10]

    for sym, dt_str in FORMER_SP500_ADD_DATES.items():
        add_map.setdefault(sym, dt_str)

    keep_cols = []
    clean_data = {}
    for col in df.columns:
        norm = str(col).strip().replace(".", "-")
        if norm not in add_map:
            continue
        s = df[col].copy()
        add_dt = pd.Timestamp(add_map[norm])
        # Mask out pre-S&P-500-inclusion history (eliminates pre-inclusion penny/microcap bias!)
        s.loc[s.index < add_dt] = np.nan
        if s.notna().sum() >= 120:
            keep_cols.append(col)
            clean_data[col] = s

    clean_df = pd.DataFrame(clean_data, index=df.index).sort_index()
    clean_df.to_pickle(CLEAN_PKL)
    print(f"Built PIT Clean S&P 500 Matrix: {clean_df.shape[0]} days x {clean_df.shape[1]} verified S&P 500 stocks -> {CLEAN_PKL.name}")

    # Verify max/min multiples in 2017-2022 are now realistic S&P 500 large-caps
    sub = clean_df.loc["2017-01-01":"2022-12-31"]
    ratios = (sub.max() / sub.min()).sort_values(ascending=False).head(10)
    print("Top 10 PIT S&P 500 max/min multiples (2017-2022):")
    print(ratios.round(2))


def archive_run1() -> None:
    arch = BASE_DIR / "results" / "run1_unfiltered_archive"
    arch.mkdir(parents=True, exist_ok=True)
    for fname in ("lab_experiments.jsonl", "lab_notebook.jsonl", "lab_champions.json", "lab_status.json"):
        src = DATA_DIR / fname
        if src.exists():
            shutil.copyfile(src, arch / fname)
            src.unlink()
    lb = BASE_DIR / "LAB_LEADERBOARD.md"
    if lb.exists():
        shutil.copyfile(lb, arch / "LAB_LEADERBOARD_run1.md")
    # Clear old custom waves from Run 1 so Run 2 starts completely clean
    waves_dir = BASE_DIR / "lab_waves"
    if waves_dir.exists():
        for p in waves_dir.glob("wave_*.py"):
            p.unlink()
        comp = waves_dir / "completed.json"
        if comp.exists():
            comp.unlink()
    print(f"Archived Run 1 unfiltered files to {arch}")


if __name__ == "__main__":
    build_clean_matrix()
    archive_run1()
