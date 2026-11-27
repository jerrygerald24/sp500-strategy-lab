import pickle
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path(r"C:\Users\JPF-Mini\sp500_simulator\data\sp500_10yr_matrix.pkl")


def run_stop_loss_backtest(
    df: pd.DataFrame,
    stop_losses=(
        0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55,
        0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, None,
    ),
    weekly_budget: float = 482.0,
    top_n: int = 5,
    weekday: int = 0,  # Monday
):
    """
    Simulate Weekly Monday Bottom 5 DCA with individual-lot stop-loss rules.
    When a lot's price drops >= stop_loss % below its entry price, it is sold
    at that day's close and the proceeds remain in cash.
    """
    dates = df.index
    returns = df.pct_change()
    prices = df.values
    ret_vals = returns.values
    tickers = df.columns.tolist()

    results = {}

    for sl in stop_losses:
        label = "100% (Never Sell)" if sl is None else f"Stop-Loss -{int(sl * 100)}%"
        # Each lot: (ticker_idx, shares, entry_price)
        lots = []
        cash = 0.0
        total_invested = 0.0
        sell_count = 0
        equity_curve = []
        sample_dates = []

        for i in range(1, len(dates)):
            dt = dates[i]
            day_prices = prices[i]

            # 1. Check stop-loss on existing lots
            if sl is not None and lots:
                remaining_lots = []
                for t_idx, shares, entry_p in lots:
                    curr_p = day_prices[t_idx]
                    if not np.isnan(curr_p) and curr_p <= entry_p * (1.0 - sl):
                        cash += shares * curr_p
                        sell_count += 1
                    else:
                        remaining_lots.append((t_idx, shares, entry_p))
                lots = remaining_lots

            # 2. Buy on target weekday (Monday)
            if dt.weekday() == weekday:
                day_ret = ret_vals[i]
                valid_mask = (~np.isnan(day_ret)) & (~np.isnan(day_prices)) & (day_prices > 0)
                valid_indices = np.where(valid_mask)[0]
                if len(valid_indices) >= top_n:
                    # Bottom 5 = smallest 1-day returns
                    sorted_idx = valid_indices[np.argsort(day_ret[valid_indices])[:top_n]]
                    alloc = weekly_budget / top_n
                    for t_idx in sorted_idx:
                        p = day_prices[t_idx]
                        lots.append((t_idx, alloc / p, p))
                    total_invested += weekly_budget

            # 3. Record weekly equity (every Friday or last day, plus Monday)
            if dt.weekday() == 4 or i == len(dates) - 1:
                holdings_val = 0.0
                for t_idx, shares, entry_p in lots:
                    p = day_prices[t_idx]
                    holdings_val += shares * (p if not np.isnan(p) else entry_p)
                total_val = holdings_val + cash
                equity_curve.append(round(float(total_val), 2))
                sample_dates.append(dt.strftime("%Y-%m-%d"))

        final_val = equity_curve[-1] if equity_curve else 0.0
        roi = ((final_val - total_invested) / total_invested * 100.0) if total_invested > 0 else 0.0
        results[label] = {
            "stop_loss": sl,
            "total_invested": round(total_invested, 2),
            "final_value": round(final_val, 2),
            "cash_from_sales": round(cash, 2),
            "sell_count": sell_count,
            "roi_pct": round(roi, 2),
            "dates": sample_dates,
            "equity_curve": equity_curve,
        }

    return results


if __name__ == "__main__":
    with open(DATA_PATH, "rb") as f:
        df = pickle.load(f)
    res = run_stop_loss_backtest(df)
    print(f"{'Strategy':<20} | {'Invested':>12} | {'Final Value':>14} | {'ROI %':>8} | {'Sells':>6} | {'Cash':>12}")
    print("-" * 85)
    for name, d in res.items():
        print(
            f"{name:<20} | ${d['total_invested']:>11,.2f} | ${d['final_value']:>13,.2f} | "
            f"{d['roi_pct']:>7.2f}% | {d['sell_count']:>6} | ${d['cash_from_sales']:>11,.2f}"
        )
