import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FULL_PKL = BASE_DIR / "data" / "sp500_full_matrix.pkl"

df = pd.read_pickle(FULL_PKL)
dates, prices = df.index, df.to_numpy(dtype=np.float64)
n_days, n_stocks = prices.shape

ret_1d = df.pct_change(1).to_numpy()
ret_5d = df.pct_change(5).to_numpy()
ret_20d = df.pct_change(20).to_numpy()
vol_20d = df.pct_change(1).rolling(20).std().to_numpy()
sma50 = df.rolling(50).mean().to_numpy()
sma200 = df.rolling(200).mean().to_numpy()
dist_sma50 = (prices - sma50) / sma50
dist_sma200 = (prices - sma200) / sma200

# Risk-adjusted forward target: 20-day Sharpe-like score (return / volatility)
fwd_20d = (df.shift(-20) / df - 1.0).to_numpy()
fwd_vol_20d = df.pct_change(1).rolling(20).std().shift(-20).to_numpy()
fwd_sharpe = fwd_20d / (fwd_vol_20d + 1e-4)
mkt_sharpe = np.nanmedian(fwd_sharpe, axis=1, keepdims=True)
y_all = (fwd_sharpe > mkt_sharpe).astype(np.float32)

# Train on 2000-2018
X_tr, y_tr = [], []
for t in np.where((dates >= "2000-11-01") & (dates <= "2018-12-31"))[0][::5]:
    v = ~np.isnan(ret_1d[t]) & ~np.isnan(dist_sma200[t]) & ~np.isnan(vol_20d[t]) & ~np.isnan(fwd_sharpe[t])
    if np.sum(v) < 50:
        continue
    X_tr.append(np.column_stack([ret_1d[t, v], ret_5d[t, v], ret_20d[t, v], vol_20d[t, v], dist_sma50[t, v], dist_sma200[t, v]]))
    y_tr.append(y_all[t, v])

model = HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(np.vstack(X_tr), np.concatenate(y_tr))
iso_weeks = dates.isocalendar().week.to_numpy()

def eval_window(label, start_dt, end_dt):
    print(f"\n=== {label} ({start_dt} to {end_dt}) ===")
    indices = np.where((dates >= start_dt) & (dates <= end_dt))[0]
    for mode in ["benchmark", "raw_bottom5", "ml_safe5"]:
        shares = np.zeros(n_stocks)
        contrib = 0.0
        eq_list = []
        for t in indices:
            if iso_weeks[t] != iso_weeks[t - 1]:
                p = prices[t]
                idx = np.where(~np.isnan(p) & (p > 0) & ~np.isnan(ret_1d[t]) & ~np.isnan(dist_sma200[t]))[0]
                if len(idx) >= 20:
                    if mode == "benchmark":
                        shares[idx] += (482.0 / len(idx)) / p[idx]
                    elif mode == "raw_bottom5":
                        c = idx[np.argpartition(ret_1d[t, idx], 5)[:5]]
                        shares[c] += (482.0 / 5) / p[c]
                    else:
                        # Safety filter: avoid stocks >15% below 200-day SMA, then score top 25 losers by ML risk-adjusted prob
                        safe_idx = idx[dist_sma200[t, idx] > -0.15]
                        if len(safe_idx) < 10:
                            safe_idx = idx
                        k25 = min(25, len(safe_idx))
                        l25 = safe_idx[np.argpartition(ret_1d[t, safe_idx], k25)[:k25]]
                        Xc = np.column_stack([ret_1d[t, l25], ret_5d[t, l25], ret_20d[t, l25], vol_20d[t, l25], dist_sma50[t, l25], dist_sma200[t, l25]])
                        c = l25[np.argpartition(model.predict_proba(Xc)[:, 1], -5)[-5:]]
                        shares[c] += (482.0 / 5) / p[c]
                    contrib += 482.0
            eq_list.append(float(np.dot(shares, np.nan_to_num(prices[t], nan=0.0))))
        eq = np.array(eq_list)
        rmax = np.maximum.accumulate(eq)
        max_dd = float(np.min(np.where(rmax > 0, (eq - rmax) / rmax * 100.0, 0.0)))
        fv = eq[-1]
        roi = (fv - contrib) / contrib * 100.0
        print(f"  {mode:12s} | Final: ${fv:,.2f} | ROI: {roi:6.2f}% | Max Drawdown: {max_dd:6.2f}%")

eval_window("Out-of-Sample 1", "2019-01-01", "2023-09-29")
eval_window("Out-of-Sample 2", "2025-01-01", "2026-11-13")
