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
dist_sma50 = (prices - df.rolling(50).mean().to_numpy()) / df.rolling(50).mean().to_numpy()
dist_sma200 = (prices - df.rolling(200).mean().to_numpy()) / df.rolling(200).mean().to_numpy()

# Market-wide regime features
mkt_1d = np.nanmean(ret_1d, axis=1, keepdims=True)
mkt_5d = np.nanmean(ret_5d, axis=1, keepdims=True)
mkt_20d = np.nanmean(ret_20d, axis=1, keepdims=True)

# Risk-adjusted 20d forward target
fwd_20d = (df.shift(-20) / df - 1.0).to_numpy()
fwd_vol = df.pct_change(1).rolling(20).std().shift(-20).to_numpy()
fwd_sharpe = fwd_20d / (fwd_vol + 1e-4)
y_all = (fwd_sharpe > np.nanmedian(fwd_sharpe, axis=1, keepdims=True)).astype(np.float32)

# Train on 2000-2018
X_tr, y_tr = [], []
for t in np.where((dates >= "2000-11-01") & (dates <= "2018-12-31"))[0][::5]:
    v = ~np.isnan(ret_1d[t]) & ~np.isnan(dist_sma200[t]) & ~np.isnan(vol_20d[t]) & ~np.isnan(fwd_sharpe[t])
    if np.sum(v) < 50:
        continue
    n_v = np.sum(v)
    X_tr.append(np.column_stack([
        ret_1d[t, v], ret_5d[t, v], ret_20d[t, v], vol_20d[t, v], dist_sma50[t, v], dist_sma200[t, v],
        np.full(n_v, mkt_1d[t, 0]), np.full(n_v, mkt_5d[t, 0]), np.full(n_v, mkt_20d[t, 0])
    ]))
    y_tr.append(y_all[t, v])

model = HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(np.vstack(X_tr), np.concatenate(y_tr))

iso_weeks, iso_years, weekdays = dates.isocalendar().week.to_numpy(), dates.isocalendar().year.to_numpy(), dates.day_of_week.to_numpy()
seen = set()
mon_mask = np.zeros(n_days, dtype=bool)
for t in range(1, n_days):
    yw = (int(iso_years[t]), int(iso_weeks[t]))
    if yw not in seen and weekdays[t] >= 0:
        mon_mask[t] = True
        seen.add(yw)

def eval_window(label, start_dt, end_dt):
    print(f"\n=== {label} ({start_dt} to {end_dt}) ===")
    indices = np.where((dates >= start_dt) & (dates <= end_dt))[0]
    for mode in ["always_bottom5", "ml_regime5"]:
        shares, contrib, eq_list = np.zeros(n_stocks), 0.0, []
        for t in indices:
            if mon_mask[t]:
                p = prices[t]
                idx = np.where(~np.isnan(p) & (p > 0) & ~np.isnan(ret_1d[t]) & ~np.isnan(dist_sma200[t]))[0]
                if len(idx) >= 30:
                    if mode == "always_bottom5":
                        c = idx[np.argpartition(ret_1d[t, idx], 5)[:5]]
                    else:
                        # Score top 15 gainers + bottom 15 losers (30 candidates) with market regime features
                        top15 = idx[np.argpartition(ret_1d[t, idx], -15)[-15:]]
                        bot15 = idx[np.argpartition(ret_1d[t, idx], 15)[:15]]
                        cand = np.unique(np.concatenate([top15, bot15]))
                        n_c = len(cand)
                        Xc = np.column_stack([
                            ret_1d[t, cand], ret_5d[t, cand], ret_20d[t, cand], vol_20d[t, cand],
                            dist_sma50[t, cand], dist_sma200[t, cand],
                            np.full(n_c, mkt_1d[t, 0]), np.full(n_c, mkt_5d[t, 0]), np.full(n_c, mkt_20d[t, 0])
                        ])
                        c = cand[np.argpartition(model.predict_proba(Xc)[:, 1], -5)[-5:]]
                    shares[c] += (482.0 / 5) / p[c]
                    contrib += 482.0
            eq_list.append(float(np.dot(shares, np.nan_to_num(prices[t], nan=0.0))))
        eq = np.array(eq_list)
        rmax = np.maximum.accumulate(eq)
        dd = float(np.min(np.where(rmax > 0, (eq - rmax) / rmax * 100.0, 0.0)))
        fv = eq[-1]
        print(f"  {mode:15s} | Final: ${fv:,.2f} | ROI: {(fv-contrib)/contrib*100:6.2f}% | MaxDD: {dd:6.2f}%")

eval_window("Out-of-Sample 1", "2019-01-01", "2023-09-29")
eval_window("Out-of-Sample 2", "2025-01-01", "2026-11-13")
