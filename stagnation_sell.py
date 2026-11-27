import pickle
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path(r"C:\Users\JPF-Mini\sp500_simulator\data\sp500_10yr_matrix.pkl")


def run_stagnation_backtest(
    df: pd.DataFrame,
    hold_days: int = 504,  # ~24 months (252 trading days/yr * 2)
    min_growth_thresholds=(None, 0.0, 0.05, 0.10, 0.15, 0.20),
    weekly_budget: float = 482.0,
    top_n: int = 5,
    weekday: int = 0,
):
    dates = df.index
    prices = df.values
    ret_vals = df.pct_change().values
    results = {}

    for thresh in min_growth_thresholds:
        label = "Never Sell (Hold)" if thresh is None else f"Sell if < +{int(thresh * 100)}% after 24m"
        # lot: [ticker_idx, shares, entry_price, entry_day_idx]
        lots = []
        reinvest_pool = 0.0
        total_invested = 0.0
        sell_count = 0

        for i in range(1, len(dates)):
            dt = dates[i]
            day_prices = prices[i]

            # 1. Check 24-month stagnation on existing lots
            if thresh is not None and lots:
                remaining = []
                for t_idx, shares, entry_p, entry_i in lots:
                    if i - entry_i >= hold_days:
                        curr_p = day_prices[t_idx]
                        if not np.isnan(curr_p):
                            growth = (curr_p - entry_p) / entry_p
                            if growth < thresh:
                                reinvest_pool += shares * curr_p
                                sell_count += 1
                                continue
                    remaining.append((t_idx, shares, entry_p, entry_i))
                lots = remaining

            # 2. Buy on Monday (weekly_budget + any recycled cash from stagnant sells)
            if dt.weekday() == weekday:
                day_ret = ret_vals[i]
                valid_mask = (~np.isnan(day_ret)) & (~np.isnan(day_prices)) & (day_prices > 0)
                valid_indices = np.where(valid_mask)[0]
                if len(valid_indices) >= top_n:
                    sorted_idx = valid_indices[np.argsort(day_ret[valid_indices])[:top_n]]
                    total_buy = weekly_budget + reinvest_pool
                    alloc = total_buy / top_n
                    for t_idx in sorted_idx:
                        p = day_prices[t_idx]
                        lots.append((t_idx, alloc / p, p, i))
                    total_invested += weekly_budget
                    reinvest_pool = 0.0

        last_prices = prices[-1]
        holdings_val = sum(
            shares * (last_prices[t_idx] if not np.isnan(last_prices[t_idx]) else entry_p)
            for t_idx, shares, entry_p, _ in lots
        )
        final_val = holdings_val + reinvest_pool
        roi = (final_val - total_invested) / total_invested * 100.0
        results[label] = {
            "invested": total_invested,
            "final_value": final_val,
            "roi_pct": roi,
            "sell_count": sell_count,
        }

    return results


if __name__ == "__main__":
    with open(DATA_PATH, "rb") as f:
        df = pickle.load(f)
    res = run_stagnation_backtest(df)
    print(f"{'Rule (24-Month Check & Reinvest)':<34} | {'Invested':>12} | {'Final Value':>14} | {'ROI %':>8} | {'Sells':>6}")
    print("-" * 85)
    for name, d in res.items():
        print(
            f"{name:<34} | ${d['invested']:>11,.2f} | ${d['final_value']:>13,.2f} | "
            f"{d['roi_pct']:>7.2f}% | {d['sell_count']:>6}"
        )
