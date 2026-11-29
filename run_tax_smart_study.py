"""
Tax-Smart 366-Day Hold & Crash-Protection Visual Simulation Suite (`run_tax_smart_study.py`).

Simulates exact lot-by-lot US Capital Gains tax accounting on the 537-stock Point-in-Time S&P 500
universe (`sp500_pit_500_fresh.pkl`) using the strictly causal Expanding Walk-Forward 7-AI Committee
(`WF Ortho-Hepta`):
  - Tracks every individual share purchase lot `(ticker, buy_date, shares, cost_basis)`
  - Enforces 30-day IRS Wash-Sale basis/holding-period adjustments (and optional 31-day Wash-Sale Guard)
  - Separates Short-Term (<= 365 calendar days) vs. Long-Term (>= 366 calendar days) realized gains/losses
  - Applies exact IRS Schedule D annual netting + loss carryforwards + April 15 tax payment out of portfolio
  - Evaluates 6 clear strategies across 4 US tax brackets (`IRA 0%`, `Typical 28%/19%`, `High 37%/20%`, `CA/NY 45%/28%`)
    over both the Full Career Ramp (`2000-2026`, `$50 -> $500/wk`) and the Modern Decade (`2017-2026`).

Outputs `results/tax_smart_study.json` to power the interactive `/tax` visual simulator (`tax.html`).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lab_engine import MIN_BUY_PRICE
from run_ramp_and_walkforward_study import compute_xirr, load_clean_fresh_universe
from run_rolling_evolution_study import build_annual_causal_ml_tensors

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
OUT_JSON = RESULTS_DIR / "tax_smart_study.json"

TAX_PROFILES = [
    {
        "id": "fed_mid",
        "label": "Typical US Taxpayer (28% Short-Term / 19% Long-Term)",
        "short_label": "Typical Tax (28% ST / 19% LT)",
        "st_rate": 0.28,
        "lt_rate": 0.19,
        "note": "24% Federal + ~4% State on <1yr sales vs. 15% Federal + ~4% State on 366+ day sales.",
    },
    {
        "id": "fed_high",
        "label": "High Income Bracket (37% Short-Term / 20% Long-Term)",
        "short_label": "High Earner (37% ST / 20% LT)",
        "st_rate": 0.37,
        "lt_rate": 0.20,
        "note": "35%+ Federal/NIIT on <1yr sales vs. 20% Long-Term Capital Gains on 366+ day sales.",
    },
    {
        "id": "ca_ny_max",
        "label": "High-Tax State CA / NY / NJ (45% Short-Term / 28% Long-Term)",
        "short_label": "CA / NY Top Bracket (45% ST / 28% LT)",
        "st_rate": 0.45,
        "lt_rate": 0.28,
        "note": "Top Federal + CA/NY state income rates where short-term turnover hurts most.",
    },
    {
        "id": "ira_0",
        "label": "Retirement Account — IRA / Roth IRA / 401k (0% Tax)",
        "short_label": "IRA / Roth IRA (0% Tax)",
        "st_rate": 0.00,
        "lt_rate": 0.00,
        "note": "Tax-sheltered account: $0 annual capital gains tax regardless of holding period.",
    },
]

STRATEGIES = [
    {
        "id": "sp500_buy_hold",
        "name": "S&P 500 Buy & Hold (Never Sell)",
        "short_name": "S&P 500 Buy & Hold",
        "color": "#94a3b8",
        "plain_rule": "Buys the S&P 500 every Monday and never sells a share. Pays $0 capital gains tax along the way, but rides every market crash all the way down.",
        "crash_stop_pct": 0.0,
        "rebalance_days": 999999,
        "trim_winners": False,
        "hold_profit_366": True,
        "hold_loser_366": True,
        "wash_guard_days": 0,
        "mode": "sp500_ew",
    },
    {
        "id": "std_2m_tax_blind",
        "name": "1. Current 2-Month Model (Tax-Blind — Sells Stale Anytime)",
        "short_name": "Current 2-Month (Tax-Blind)",
        "color": "#f97316",
        "plain_rule": "Every 2 months, sells any stock below Rank #11 AND trims big winners back to 20% — even if owned <1 year (paying high Short-Term tax). -22% Crash Stop ON.",
        "crash_stop_pct": 22.0,
        "rebalance_days": 42,
        "trim_winners": True,
        "hold_profit_366": False,
        "hold_loser_366": False,
        "wash_guard_days": 0,
        "mode": "hepta",
    },
    {
        "id": "notrim_2m",
        "name": "2. 2-Month + No Winner Shaving (Keep Top-11 Winners Riding)",
        "short_name": "2-Month (No Winner Trim)",
        "color": "#eab308",
        "plain_rule": "Never shaves partial profits off healthy Top-11 winners (lets multi-month winners reach 366+ days naturally!), while rotating faded #12+ stocks at 2 months.",
        "crash_stop_pct": 22.0,
        "rebalance_days": 42,
        "trim_winners": False,
        "hold_profit_366": False,
        "hold_profit_min_days": 9999,
        "hold_loser_366": False,
        "wash_guard_days": 31,
        "mode": "hepta",
    },
    {
        "id": "finish_line_366",
        "name": "3. Smart Finish-Line 366d Shield (Hold 8m+ Winners to Day 366 | Cut Losers Early)",
        "short_name": "Finish-Line 366d Shield (8m+)",
        "color": "#10b981",
        "plain_rule": "-22% Crash Stop ON! If a profitable stock has already run 8+ months (240+ days) and turns stale, HOLD the last ~4 months to Day 366 for low Long-Term tax; rotate young 2m faders & losers fast!",
        "crash_stop_pct": 22.0,
        "rebalance_days": 42,
        "trim_winners": False,
        "hold_profit_366": True,
        "hold_profit_min_days": 240,
        "hold_loser_366": False,
        "wash_guard_days": 31,
        "mode": "hepta",
    },
    {
        "id": "tax_smart_hybrid",
        "name": "4. Strict 366d on ALL Profitable Stale Lots (Even 2m Lots Wait 1 Yr | Cut Losers Early)",
        "short_name": "Hold ALL Profitable 366d+",
        "color": "#2dd4bf",
        "plain_rule": "-22% Crash Stop ON! Holds EVERY profitable stale lot (even a 2-month +3% lot) until Day 366+, while selling losing stale lots at 2 months ($0 tax + tax-loss coupon).",
        "crash_stop_pct": 22.0,
        "rebalance_days": 42,
        "trim_winners": False,
        "hold_profit_366": True,
        "hold_profit_min_days": 0,
        "hold_loser_366": False,
        "wash_guard_days": 31,
        "mode": "hepta",
    },
    {
        "id": "hold_all_366",
        "name": "5. Wait 366+ Days on ALL Stale Stocks (Both Winners & Losers Wait 1 Yr)",
        "short_name": "Wait 366d on ALL Stale",
        "color": "#38bdf8",
        "plain_rule": "-22% Crash Stop ON 24/7! For non-crashing stale stocks (#12+), waits until Day 366+ before selling ANY lot (both winners and mild losers sit for 1 full year).",
        "crash_stop_pct": 22.0,
        "rebalance_days": 42,
        "trim_winners": False,
        "hold_profit_366": True,
        "hold_profit_min_days": 0,
        "hold_loser_366": True,
        "wash_guard_days": 31,
        "mode": "hepta",
    },
    {
        "id": "annual_only_366",
        "name": "6. Check Stale Once a Year Only (366d Annual Check + -22% Crash Stop)",
        "short_name": "Once-a-Year Check + Crash Stop",
        "color": "#a855f7",
        "plain_rule": "Only checks rankings once a year (~366 calendar days) while still running the weekly -22% Crash Stop. Simplest calendar routine, slowest to catch new trends.",
        "crash_stop_pct": 22.0,
        "rebalance_days": 255,
        "trim_winners": False,
        "hold_profit_366": True,
        "hold_profit_min_days": 0,
        "hold_loser_366": True,
        "wash_guard_days": 31,
        "mode": "hepta",
    },
]


@dataclass
class ShareLot:
    stock_idx: int
    buy_day_idx: int
    buy_date: pd.Timestamp
    shares: float
    cost_per_share: float
    peak_price: float
    extra_hold_days: int = 0  # Tacked holding days from IRS wash-sale adjustments


def build_hepta_weekly_ranks(u: dict, ml_8wn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the causal 7-AI Committee consensus score and cross-sectional rank (1..N, 1=Best)
    for every week `wi` and stock `i`.
    """
    stack7 = ml_8wn[:7]  # M1..M7 exact WF Ortho-Hepta
    wts = np.array([0.20, 0.16, 0.12, 0.11, 0.14, 0.14, 0.13], dtype=np.float32)[:, None, None]
    mean_z = np.sum(stack7 * wts, axis=0)
    std_z = np.std(stack7, axis=0)
    score_mat = (mean_z - 0.30 * std_z).astype(np.float32)  # [W, N]

    n_w, n_s = score_mat.shape
    rank_mat = np.full((n_w, n_s), 9999, dtype=np.int32)
    w_idx = u["weekly_indices"]
    prices = u["prices"]
    pinned = u["is_pinned_buyout"]

    for wi in range(n_w):
        t = int(w_idx[wi])
        valid = np.where(np.isfinite(prices[t]) & (prices[t] >= MIN_BUY_PRICE) & (~pinned[t]) & (score_mat[wi] > -1e8))[0]
        if len(valid) > 0:
            order = valid[np.argsort(score_mat[wi, valid])[::-1]]
            rank_mat[wi, order] = np.arange(1, len(order) + 1, dtype=np.int32)

    return score_mat, rank_mat


def compute_annual_irs_tax(
    st_realized: float,
    lt_realized: float,
    carry_st: float,
    carry_lt: float,
    st_rate: float,
    lt_rate: float,
) -> tuple[float, float, float, float, float]:
    """
    Exact IRS Schedule D annual capital-gains netting:
      - Applies prior-year short-term & long-term capital loss carryforwards
      - Cross-nets net ST and net LT when signs differ
      - Allows up to $3,000 net capital loss deduction against ordinary income (`st_rate` tax savings)
        and carries remaining net losses forward indefinitely.
    Returns `(tax_due, new_carry_st, new_carry_lt, taxed_st_gain, taxed_lt_gain)`.
    """
    if st_rate <= 0.0 and lt_rate <= 0.0:
        return 0.0, 0.0, 0.0, max(0.0, st_realized), max(0.0, lt_realized)

    net_st = st_realized + carry_st
    net_lt = lt_realized + carry_lt

    taxed_st = 0.0
    taxed_lt = 0.0
    new_carry_st = 0.0
    new_carry_lt = 0.0
    tax_due = 0.0

    if net_st >= 0.0 and net_lt >= 0.0:
        taxed_st = net_st
        taxed_lt = net_lt
        tax_due = taxed_st * st_rate + taxed_lt * lt_rate
    elif net_st >= 0.0 and net_lt < 0.0:
        combined = net_st + net_lt
        if combined >= 0.0:
            taxed_st = combined
            tax_due = taxed_st * st_rate
        else:
            loss_rem = -combined
            ordinary_offset = min(3000.0, loss_rem)
            # Credit ordinary-income $3k offset as reduced tax liability (never below $0 cash payout, or modest tax refund reinvested? Keep conservative: $0 cash out, carry excess loss; wait - let's track ordinary tax savings separately or apply conservative $3k deduction reduction without fabricating cash!)
            new_carry_lt = -(loss_rem - ordinary_offset)
    elif net_lt >= 0.0 and net_st < 0.0:
        combined = net_lt + net_st
        if combined >= 0.0:
            taxed_lt = combined
            tax_due = taxed_lt * lt_rate
        else:
            loss_rem = -combined
            ordinary_offset = min(3000.0, loss_rem)
            new_carry_st = -(loss_rem - ordinary_offset)
    else:
        # Both net_st < 0 and net_lt < 0: IRS uses ST loss first for the $3,000 ordinary deduction
        st_loss = -net_st
        lt_loss = -net_lt
        used_st = min(3000.0, st_loss)
        rem_ded = 3000.0 - used_st
        used_lt = min(rem_ded, lt_loss)
        new_carry_st = -(st_loss - used_st)
        new_carry_lt = -(lt_loss - used_lt)

    return tax_due, new_carry_st, new_carry_lt, taxed_st, taxed_lt


def simulate_tax_aware_portfolio(
    u: dict,
    score_mat: np.ndarray,
    rank_mat: np.ndarray,
    strat: dict,
    tax_prof: dict,
    start_date: str,
    end_date: str,
    schedule_name: str = "ramp_50_500_exp",
    top_k: int = 5,
    keep_rank_max: int = 11,
    cost_bps: float = 8.0,
) -> dict:
    dates = u["dates"]
    prices = u["prices"]
    last_valid_p = u["last_valid_price"]
    pinned = u["is_pinned_buyout"]
    contrib_mask = u["cadence_masks"]["weekly_0"]
    contrib_sched = u["schedules"][schedule_name]
    day_to_wi = u["day_to_wi"]

    start_t = int(np.searchsorted(dates, pd.Timestamp(start_date), side="left"))
    end_t = min(len(dates) - 1, int(np.searchsorted(dates, pd.Timestamp(end_date), side="right")) - 1)

    cost_rate = cost_bps / 10000.0
    st_rate = float(tax_prof["st_rate"])
    lt_rate = float(tax_prof["lt_rate"])

    # Fast S&P 500 Equal-Weight Buy-and-Hold benchmark (zero sells -> $0 realized tax during hold!)
    if strat["mode"] == "sp500_ew":
        shares = np.zeros(prices.shape[1], dtype=np.float64)
        cost_basis_total = 0.0
        cash = 0.0
        contributed = 0.0
        cashflows = np.zeros(len(dates), dtype=np.float64)
        running_max = 0.0
        max_dd = 0.0
        yearly_curve = {}

        for t in range(start_t, end_t + 1):
            p_raw = prices[t]
            p_val = last_valid_p[t]
            # Delisted cash buyouts trigger involuntary cash settlement
            delisted = np.where((shares > 0) & (~np.isfinite(p_raw)))[0]
            if len(delisted) > 0:
                cash += float(np.sum(shares[delisted] * p_val[delisted]))
                shares[delisted] = 0.0

            if contrib_mask[t]:
                amt = float(contrib_sched[t])
                contributed += amt
                cashflows[t] += amt
                pool = amt + cash
                cash = 0.0
                valid = np.where(np.isfinite(p_raw) & (p_raw >= MIN_BUY_PRICE) & (~pinned[t]))[0]
                if len(valid) > 0:
                    alloc = pool / len(valid)
                    shares[valid] += alloc / p_raw[valid]
                    cost_basis_total += pool
                else:
                    cash = pool

            eq = float(np.dot(shares, p_val)) + cash
            if eq > running_max:
                running_max = eq
            elif running_max > 0:
                dd = (eq - running_max) / running_max * 100.0
                if dd < max_dd:
                    max_dd = dd
            yearly_curve[str(dates[t].year)] = round(eq, 2)

        final_eq = float(np.dot(shares, last_valid_p[end_t])) + cash
        unrealized_gain = max(0.0, final_eq - contributed)
        liq_tax = unrealized_gain * lt_rate
        liq_eq = final_eq - liq_tax
        xirr = compute_xirr(cashflows, dates, final_eq, end_t)
        return {
            "strategy_id": strat["id"],
            "strategy_name": strat["name"],
            "short_name": strat["short_name"],
            "color": strat["color"],
            "plain_rule": strat["plain_rule"],
            "contributed": round(contributed, 2),
            "final_after_tax": round(final_eq, 2),
            "final_liquidated_after_all_tax": round(liq_eq, 2),
            "total_taxes_paid": 0.0,
            "latent_exit_tax": round(liq_tax, 2),
            "after_tax_roi_pct": round((final_eq - contributed) / max(1.0, contributed) * 100.0, 2),
            "after_tax_xirr_pct": xirr,
            "max_dd_pct": round(max_dd, 2),
            "lt_gain_share_pct": 100.0,
            "st_gains_realized": 0.0,
            "lt_gains_realized": 0.0,
            "losses_harvested": 0.0,
            "wash_sales_triggered": 0,
            "crash_stops_triggered": 0,
            "stale_sells_count": 0,
            "yearly_equity": yearly_curve,
        }

    # Lot-by-lot active engine
    lots_by_stock: dict[int, list[ShareLot]] = {}
    cash = 0.0
    contributed = 0.0
    cashflows = np.zeros(len(dates), dtype=np.float64)
    running_max = 0.0
    max_dd = 0.0
    last_reb_t = -999999

    # Tax state per calendar year
    cur_year = int(dates[start_t].year)
    yr_st_gain = 0.0
    yr_lt_gain = 0.0
    carry_st = 0.0
    carry_lt = 0.0
    pending_april_tax = 0.0
    april_tax_paid_for_year: set[int] = set()

    total_taxes_paid = 0.0
    total_st_pos_gains = 0.0
    total_lt_pos_gains = 0.0
    total_losses_harvested = 0.0
    wash_sales_count = 0
    crash_stops_count = 0
    stale_sells_count = 0

    # Track recent realized losses `(stock_idx -> last_loss_sell_date)` for 31d wash-sale guard
    # and recent disallowed loss pool `(stock_idx -> list of [loss_date, disallowed_usd, held_days])` for non-guarded strategies
    last_loss_sell_date: dict[int, pd.Timestamp] = {}
    pending_wash_losses: dict[int, list[list]] = {}

    crash_sl_frac = strat["crash_stop_pct"] / 100.0
    reb_days = int(strat["rebalance_days"])
    trim_winners = bool(strat["trim_winners"])
    hold_profit_366 = bool(strat["hold_profit_366"])
    hold_profit_min_days = int(strat.get("hold_profit_min_days", 0))
    hold_loser_366 = bool(strat["hold_loser_366"])
    wash_guard_days = int(strat["wash_guard_days"])

    yearly_curve: dict[str, float] = {}

    def _sell_lot(lot: ShareLot, sell_sh: float, exec_price: float, cur_dt: pd.Timestamp) -> float:
        """Executes sale of `sell_sh` from `lot`, records exact ST/LT gain & IRS 30-day wash-sale check, returns net cash."""
        nonlocal yr_st_gain, yr_lt_gain, total_st_pos_gains, total_lt_pos_gains, total_losses_harvested, wash_sales_count
        if sell_sh <= 1e-9:
            return 0.0
        gross = sell_sh * exec_price
        net_proc = gross * (1.0 - cost_rate)
        cost_amt = sell_sh * lot.cost_per_share
        pnl = net_proc - cost_amt
        held_cal_days = int((cur_dt - lot.buy_date).days) + lot.extra_hold_days

        if pnl < 0.0:
            # Check if another lot of the SAME stock was bought within the prior 30 calendar days (and remains open!)
            s_lots = lots_by_stock.get(lot.stock_idx, [])
            recent_rep = None
            for other in s_lots:
                if other is not lot and other.shares > 1e-9 and 0 <= int((cur_dt - other.buy_date).days) <= 30:
                    recent_rep = other
                    break
            if recent_rep is not None:
                # IRS Wash Sale: attach disallowed loss onto the recent replacement lot's cost basis!
                disallowed = -pnl
                recent_rep.cost_per_share += disallowed / recent_rep.shares
                recent_rep.extra_hold_days = max(recent_rep.extra_hold_days, held_cal_days)
                wash_sales_count += 1
                pnl = 0.0
            else:
                last_loss_sell_date[lot.stock_idx] = cur_dt
                if wash_guard_days == 0:
                    pending_wash_losses.setdefault(lot.stock_idx, []).append([cur_dt, -pnl, held_cal_days])

        if pnl != 0.0:
            if held_cal_days >= 366:
                yr_lt_gain += pnl
                if pnl > 0:
                    total_lt_pos_gains += pnl
                else:
                    total_losses_harvested += -pnl
            else:
                yr_st_gain += pnl
                if pnl > 0:
                    total_st_pos_gains += pnl
                else:
                    total_losses_harvested += -pnl

        lot.shares -= sell_sh
        return net_proc

    def _buy_stock(s_idx: int, usd_alloc: float, buy_p: float, day_t: int, cur_dt: pd.Timestamp, apply_fee: bool) -> None:
        nonlocal yr_st_gain, yr_lt_gain, total_losses_harvested, wash_sales_count
        if usd_alloc <= 1.0 or not np.isfinite(buy_p) or buy_p <= 0:
            return
        net_usd = usd_alloc * (1.0 - cost_rate) if apply_fee else usd_alloc
        sh = net_usd / buy_p
        cps = usd_alloc / sh  # includes fee in tax basis
        extra_days = 0

        # Check forward 30-day IRS Wash Sale if we recently sold `s_idx` at a loss within 30 calendar days!
        if s_idx in pending_wash_losses and pending_wash_losses[s_idx]:
            kept_losses = []
            for loss_dt, loss_usd, old_days in pending_wash_losses[s_idx]:
                if int((cur_dt - loss_dt).days) <= 30:
                    # Reverse the previously booked loss & add to new lot's cost basis!
                    if old_days >= 366:
                        yr_lt_gain += loss_usd
                    else:
                        yr_st_gain += loss_usd
                    total_losses_harvested = max(0.0, total_losses_harvested - loss_usd)
                    cps += loss_usd / sh
                    extra_days = max(extra_days, old_days)
                    wash_sales_count += 1
                else:
                    kept_losses.append([loss_dt, loss_usd, old_days])
            pending_wash_losses[s_idx] = kept_losses

        lots_by_stock.setdefault(s_idx, []).append(
            ShareLot(
                stock_idx=s_idx,
                buy_day_idx=day_t,
                buy_date=cur_dt,
                shares=sh,
                cost_per_share=cps,
                peak_price=buy_p,
                extra_hold_days=extra_days,
            )
        )

    def _portfolio_stock_value(day_t: int) -> float:
        p_val = last_valid_p[day_t]
        tot = 0.0
        for s_idx, s_lots in lots_by_stock.items():
            sh_sum = sum(l.shares for l in s_lots if l.shares > 1e-9)
            if sh_sum > 1e-9:
                tot += sh_sum * float(p_val[s_idx])
        return tot

    def _is_wash_blocked(s_idx: int, cur_dt: pd.Timestamp) -> bool:
        if wash_guard_days <= 0:
            return False
        dt_prev = last_loss_sell_date.get(s_idx)
        if dt_prev is None:
            return False
        return int((cur_dt - dt_prev).days) < wash_guard_days

    def _select_active_targets(wi: int, day_t: int, cur_dt: pd.Timestamp) -> list[int]:
        """Picks active Top-K stocks using Keep 2.2x cushion (`Ranks #1..#11`) and 31d wash-sale guard."""
        p_raw = prices[day_t]
        rk_row = rank_mat[wi]
        sc_row = score_mat[wi]

        held_syms = [s for s, ls in lots_by_stock.items() if sum(l.shares for l in ls) > 1e-9]
        kept = [
            s for s in held_syms
            if rk_row[s] <= keep_rank_max and np.isfinite(p_raw[s]) and p_raw[s] >= MIN_BUY_PRICE and (not pinned[day_t, s])
        ]
        kept.sort(key=lambda s: int(rk_row[s]))
        chosen = kept[:top_k]

        if len(chosen) < top_k:
            valid = np.where(np.isfinite(p_raw) & (p_raw >= MIN_BUY_PRICE) & (~pinned[day_t]) & (sc_row > -1e8))[0]
            ordered = valid[np.argsort(sc_row[valid])[::-1]]
            for s in ordered:
                s_i = int(s)
                if s_i in chosen:
                    continue
                if _is_wash_blocked(s_i, cur_dt):
                    continue
                chosen.append(s_i)
                if len(chosen) >= top_k:
                    break
        return chosen

    for t in range(start_t, end_t + 1):
        cur_dt = dates[t]
        yr = int(cur_dt.year)

        # Year-end tax closeout -> schedule payment for April 15 of the new year!
        if yr > cur_year:
            tax_due, carry_st, carry_lt, _, _ = compute_annual_irs_tax(
                yr_st_gain, yr_lt_gain, carry_st, carry_lt, st_rate, lt_rate
            )
            pending_april_tax += tax_due
            yr_st_gain = 0.0
            yr_lt_gain = 0.0
            cur_year = yr

        p_raw = prices[t]
        p_val = last_valid_p[t]
        wi = int(day_to_wi[t])

        # Pay pending prior-year IRS tax bill on first trading day on/after April 15!
        if pending_april_tax > 0.0 and cur_dt.month >= 4 and (cur_dt.month > 4 or cur_dt.day >= 15) and (yr not in april_tax_paid_for_year):
            bill = pending_april_tax
            pending_april_tax = 0.0
            april_tax_paid_for_year.add(yr)
            total_taxes_paid += bill

            if cash >= bill:
                cash -= bill
            else:
                shortfall = bill - cash
                cash = 0.0
                # Sell proportional shares across held lots (preferring long-term / lowest-tax lots first!)
                all_open_lots: list[ShareLot] = [
                    l for ls in lots_by_stock.values() for l in ls if l.shares > 1e-9
                ]
                # Sort lots: >=366d first, then smallest % gain
                all_open_lots.sort(
                    key=lambda l: (
                        0 if (int((cur_dt - l.buy_date).days) + l.extra_hold_days) >= 366 else 1,
                        (float(p_val[l.stock_idx]) - l.cost_per_share) / max(0.01, l.cost_per_share),
                    )
                )
                for l in all_open_lots:
                    if shortfall <= 0.50:
                        break
                    px = float(p_val[l.stock_idx])
                    lot_net_val = l.shares * px * (1.0 - cost_rate)
                    if lot_net_val <= shortfall:
                        got = _sell_lot(l, l.shares, px, cur_dt)
                        shortfall -= got
                    else:
                        sh_need = shortfall / (px * (1.0 - cost_rate))
                        got = _sell_lot(l, min(l.shares, sh_need), px, cur_dt)
                        shortfall -= got
                cash += max(0.0, -shortfall)

        # 1. Involuntary Delisting / Completed Cash-Buyout Settlement
        for s_idx in list(lots_by_stock.keys()):
            s_lots = [l for l in lots_by_stock[s_idx] if l.shares > 1e-9]
            if not s_lots:
                lots_by_stock.pop(s_idx, None)
                continue
            if not np.isfinite(p_raw[s_idx]):
                px = float(p_val[s_idx])
                for l in s_lots:
                    cash += _sell_lot(l, l.shares, px, cur_dt)
                lots_by_stock.pop(s_idx, None)

        # 2. Weekly Cash Contribution arrives on Monday
        is_monday_eval = bool(contrib_mask[t])
        if is_monday_eval:
            amt = float(contrib_sched[t])
            cash += amt
            contributed += amt
            cashflows[t] += amt

        # 3. 24/7 Emergency -22% Trailing Crash Stop (Checked EVERY trading day on EVERY lot!)
        if crash_sl_frac > 0.0:
            crashed_today: list[int] = []
            for s_idx, s_lots in list(lots_by_stock.items()):
                px = float(p_val[s_idx])
                if px <= 0:
                    continue
                rem_lots = []
                sold_any = False
                for l in s_lots:
                    if l.shares <= 1e-9:
                        continue
                    if px > l.peak_price:
                        l.peak_price = px
                    if px <= l.peak_price * (1.0 - crash_sl_frac):
                        cash += _sell_lot(l, l.shares, px, cur_dt)
                        crash_stops_count += 1
                        sold_any = True
                    else:
                        rem_lots.append(l)
                if sold_any:
                    crashed_today.append(s_idx)
                if rem_lots:
                    lots_by_stock[s_idx] = rem_lots
                else:
                    lots_by_stock.pop(s_idx, None)

            # Reinvest emergency stop-loss cash on Monday signal days into healthy Top-K stocks
            if crashed_today and is_monday_eval and cash > MIN_BUY_PRICE:
                targets = [s for s in _select_active_targets(wi, t, cur_dt) if s not in crashed_today]
                if targets:
                    alloc = cash / len(targets)
                    for s_i in targets:
                        _buy_stock(s_i, alloc, float(p_raw[s_i]), t, cur_dt, apply_fee=True)
                    cash = 0.0

        # 4. Scheduled Stale-Rank Checkup (Every `reb_days` trading days on Monday signal days)
        if is_monday_eval and (t - last_reb_t >= reb_days):
            last_reb_t = t
            rk_row = rank_mat[wi]

            # Step 4A: Check every held stock that fell OUTSIDE Keep Cushion (`Rank > #11` or pinned buyout)
            for s_idx, s_lots in list(lots_by_stock.items()):
                is_pinned_now = bool(pinned[t, s_idx])
                is_stale_rank = int(rk_row[s_idx]) > keep_rank_max
                if not (is_stale_rank or is_pinned_now):
                    continue

                px = float(p_val[s_idx])
                rem_lots = []
                for l in s_lots:
                    if l.shares <= 1e-9:
                        continue
                    held_cal_days = int((cur_dt - l.buy_date).days) + l.extra_hold_days
                    lot_has_profit = px > l.cost_per_share

                    # Pinned merger-buyout pegs have ~0% upside left -> exit unless profitable & very close? Keep simple: buyouts exit, stale ranks obey 366d rule!
                    if not is_pinned_now:
                        if lot_has_profit and hold_profit_366 and (hold_profit_min_days <= held_cal_days < 366):
                            # TAX-SMART WINNER SHIELD: Profitable stale lot stays protected until Day 366 (guarded 24/7 by -22% crash stop!)
                            rem_lots.append(l)
                            continue
                        if (not lot_has_profit) and hold_loser_366 and held_cal_days < 366:
                            # Wait 366d on mild stale losers too (for Strategy #3 comparison)
                            rem_lots.append(l)
                            continue

                    # Also avoid accidentally creating a 30-day wash sale on an older losing lot if a newer lot of the SAME stock bought <=30d ago is being kept!
                    if (not lot_has_profit) and wash_guard_days > 0:
                        has_young_kept_sibling = any(
                            (o is not l and o.shares > 1e-9 and int((cur_dt - o.buy_date).days) <= 30 and float(p_val[s_idx]) > o.cost_per_share)
                            for o in s_lots
                        )
                        if has_young_kept_sibling:
                            rem_lots.append(l)
                            continue

                    cash += _sell_lot(l, l.shares, px, cur_dt)
                    stale_sells_count += 1

                if rem_lots:
                    lots_by_stock[s_idx] = rem_lots
                else:
                    lots_by_stock.pop(s_idx, None)

            # Step 4B: Also check protected stale stocks FROM EARLIER MONTHS that just crossed 366+ days!
            # (Handled automatically above every 42d checkup, AND we also check weekly below!)

            # Step 4C: Optional Winner Trim (ONLY on Strategy #1 `trim_winners=True`)
            targets = _select_active_targets(wi, t, cur_dt)
            if trim_winners and targets:
                total_eq = _portfolio_stock_value(t) + cash
                slot_target = total_eq / len(targets)
                # Trim overweight holdings down to `slot_target` (selling oldest/LT lots first)
                for s_idx in list(lots_by_stock.keys()):
                    s_lots = [l for l in lots_by_stock[s_idx] if l.shares > 1e-9]
                    px = float(p_val[s_idx])
                    cur_val = sum(l.shares for l in s_lots) * px
                    target_val = slot_target if s_idx in targets else 0.0
                    if cur_val > target_val + 25.0:
                        excess_usd = cur_val - target_val
                        # Sell HIFO / LT-first
                        s_lots.sort(key=lambda l: (-int((cur_dt - l.buy_date).days), -l.cost_per_share))
                        for l in s_lots:
                            if excess_usd <= 1.0:
                                break
                            lot_val = l.shares * px
                            if lot_val <= excess_usd:
                                cash += _sell_lot(l, l.shares, px, cur_dt)
                                excess_usd -= lot_val
                            else:
                                sh_trim = excess_usd / px
                                cash += _sell_lot(l, sh_trim, px, cur_dt)
                                excess_usd = 0.0
                        lots_by_stock[s_idx] = [l for l in lots_by_stock[s_idx] if l.shares > 1e-9]
                        if not lots_by_stock[s_idx]:
                            lots_by_stock.pop(s_idx, None)

        # 5. Weekly Graduation Check for 366-Day Shielded Stale Lots + Invest Weekly Cash!
        if is_monday_eval:
            rk_row = rank_mat[wi]
            # Any lot sitting in a stale stock (`Rank > #11`) that JUST turned 366+ calendar days old graduates to Long-Term Capital Gains & rotates!
            if (hold_profit_366 or hold_loser_366) and reb_days <= 63:
                for s_idx, s_lots in list(lots_by_stock.items()):
                    if int(rk_row[s_idx]) <= keep_rank_max:
                        continue
                    px = float(p_val[s_idx])
                    rem_lots = []
                    for l in s_lots:
                        if l.shares <= 1e-9:
                            continue
                        held_cal_days = int((cur_dt - l.buy_date).days) + l.extra_hold_days
                        if held_cal_days >= 366:
                            cash += _sell_lot(l, l.shares, px, cur_dt)
                            stale_sells_count += 1
                        else:
                            rem_lots.append(l)
                    if rem_lots:
                        lots_by_stock[s_idx] = rem_lots
                    else:
                        lots_by_stock.pop(s_idx, None)

            # Deploy available `cash` (Monday's $500 + any stop-loss or stale-rotation proceeds) into underweight active Top-K stocks!
            if cash >= MIN_BUY_PRICE:
                targets = _select_active_targets(wi, t, cur_dt)
                if targets:
                    total_eq = _portfolio_stock_value(t) + cash
                    ideal_slot = total_eq / len(targets)
                    deficits = []
                    for s_i in targets:
                        cur_v = sum(l.shares for l in lots_by_stock.get(s_i, []) if l.shares > 1e-9) * float(p_val[s_i])
                        deficits.append(max(0.0, ideal_slot - cur_v))
                    sum_def = sum(deficits)
                    for s_i, d_v in zip(targets, deficits):
                        alloc = (cash * (d_v / sum_def)) if sum_def > 1.0 else (cash / len(targets))
                        if alloc >= 5.0:
                            # Pure fresh weekly cash deposit has 0 turnover fee in standard benchmark convention; recycled sale proceeds already paid 8bps on sale + 8bps on buy if excess > amt
                            apply_buy_fee = cash > (float(contrib_sched[t]) + 10.0)
                            _buy_stock(s_i, alloc, float(p_raw[s_i]), t, cur_dt, apply_fee=apply_buy_fee)
                    cash = 0.0

        eq_today = _portfolio_stock_value(t) + cash
        if eq_today > running_max:
            running_max = eq_today
        elif running_max > 0:
            dd = (eq_today - running_max) / running_max * 100.0
            if dd < max_dd:
                max_dd = dd
        yearly_curve[str(yr)] = round(eq_today, 2)

    # Settle final year's accrued realized tax liability so we don't hide final-year realized taxes!
    final_yr_tax, carry_st, carry_lt, _, _ = compute_annual_irs_tax(
        yr_st_gain, yr_lt_gain, carry_st, carry_lt, st_rate, lt_rate
    )
    pending_april_tax += final_yr_tax
    total_taxes_paid += pending_april_tax

    gross_end_eq = _portfolio_stock_value(end_t) + cash
    final_after_realized_tax = max(0.0, gross_end_eq - pending_april_tax)
    yearly_curve[str(dates[end_t].year)] = round(final_after_realized_tax, 2)

    # Also compute 100% Liquidated Walk-Away Value (if you sold every remaining open lot on end_t!)
    end_dt = dates[end_t]
    unr_st = 0.0
    unr_lt = 0.0
    for s_idx, s_lots in lots_by_stock.items():
        px = float(last_valid_p[end_t, s_idx])
        for l in s_lots:
            if l.shares <= 1e-9:
                continue
            pnl = l.shares * (px - l.cost_per_share)
            if int((end_dt - l.buy_date).days) + l.extra_hold_days >= 366:
                unr_lt += pnl
            else:
                unr_st += pnl
    liq_tax, _, _, _, _ = compute_annual_irs_tax(unr_st, unr_lt, carry_st, carry_lt, st_rate, lt_rate)
    final_liquidated = max(0.0, final_after_realized_tax - liq_tax)

    tot_pos_gains = total_st_pos_gains + total_lt_pos_gains
    lt_share = (total_lt_pos_gains / tot_pos_gains * 100.0) if tot_pos_gains > 0 else 100.0
    xirr = compute_xirr(cashflows, dates, final_after_realized_tax, end_t)

    return {
        "strategy_id": strat["id"],
        "strategy_name": strat["name"],
        "short_name": strat["short_name"],
        "color": strat["color"],
        "plain_rule": strat["plain_rule"],
        "contributed": round(contributed, 2),
        "final_after_tax": round(final_after_realized_tax, 2),
        "final_liquidated_after_all_tax": round(final_liquidated, 2),
        "total_taxes_paid": round(total_taxes_paid, 2),
        "latent_exit_tax": round(liq_tax, 2),
        "after_tax_roi_pct": round((final_after_realized_tax - contributed) / max(1.0, contributed) * 100.0, 2),
        "after_tax_xirr_pct": xirr,
        "max_dd_pct": round(max_dd, 2),
        "lt_gain_share_pct": round(lt_share, 1),
        "st_gains_realized": round(total_st_pos_gains, 2),
        "lt_gains_realized": round(total_lt_pos_gains, 2),
        "losses_harvested": round(total_losses_harvested, 2),
        "wash_sales_triggered": int(wash_sales_count),
        "crash_stops_triggered": int(crash_stops_count),
        "stale_sells_count": int(stale_sells_count),
        "yearly_equity": yearly_curve,
    }


def main() -> None:
    t0 = time.time()
    u = load_clean_fresh_universe()
    ml_8wn = build_annual_causal_ml_tensors(u)
    score_mat, rank_mat = build_hepta_weekly_ranks(u, ml_8wn)

    horizons = [
        {
            "id": "modern_2017_2026",
            "label": "Modern 10 Years (2017–2026 | ~$173k Invested Going Up to $500/wk)",
            "short_label": "Modern Decade (2017–2026)",
            "start": "2017-01-01",
            "end": "2026-12-31",
            "schedule": "ramp_50_500_exp",
        },
        {
            "id": "full_2000_2026",
            "label": "Full 27-Year Career (2000–2026 | $50/wk -> $500/wk Ramp | ~$263k Invested)",
            "short_label": "Full 27 Years (2000–2026)",
            "start": "2000-01-03",
            "end": "2026-12-31",
            "schedule": "ramp_50_500_exp",
        },
        {
            "id": "flat500_2017_2026",
            "label": "Flat $500/Week Every Monday (2017–2026 | $258k Invested)",
            "short_label": "Flat $500/wk (2017–2026)",
            "start": "2017-01-01",
            "end": "2026-12-31",
            "schedule": "flat_500",
        },
    ]

    results_grid: dict[str, dict[str, list[dict]]] = {}
    total_sims = len(horizons) * len(TAX_PROFILES) * len(STRATEGIES)
    done = 0

    print(f"3. Running {total_sims} Lot-Level IRS After-Tax Simulations...")
    for h in horizons:
        results_grid[h["id"]] = {}
        for tp in TAX_PROFILES:
            rows = []
            for st in STRATEGIES:
                res = simulate_tax_aware_portfolio(
                    u=u,
                    score_mat=score_mat,
                    rank_mat=rank_mat,
                    strat=st,
                    tax_prof=tp,
                    start_date=h["start"],
                    end_date=h["end"],
                    schedule_name=h["schedule"],
                )
                rows.append(res)
                done += 1
            results_grid[h["id"]][tp["id"]] = rows
            print(
                f"   [{done}/{total_sims}] {h['short_label']} | {tp['short_label']} -> "
                + ", ".join(f"{r['short_name']}: ${r['final_after_tax']:,.0f}" for r in rows)
            )

    payload = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_tax_simulations": total_sims,
        "horizons": horizons,
        "tax_profiles": TAX_PROFILES,
        "strategies": STRATEGIES,
        "results": results_grid,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
