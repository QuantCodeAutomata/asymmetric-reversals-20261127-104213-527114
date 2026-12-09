"""Replay paired PIT portfolio returns from an unpacked private OOS release.

Usage: python -m exp.exp7_oos_replay /path/to/release [--output aggregate.csv]
ASRES is high minus low and tradable RES is low minus high, each $1 long and
$1 short. Means and confidence intervals are percentage points per holding
period. An MTD row gives the cumulative return to its mark, unannualized.
The primary series uses archived price marks plus verified dividends. The
execution comparison reprices identical holdings at grouped daily closes.
Cost matching requires both traded notionals. Common comparisons additionally
require both execution modes. Missing calendar months retain their HAC spacing.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


SIGNALS = ["ASRES", "RES"]
BPS = [0, 5, 10, 25]


def primary(release):
    prices = pd.read_csv(release / "results/pit/combined_months.csv", parse_dates=["formation", "mark"])
    distributions = pd.read_csv(release / "extension/distribution_history/pit_monthly.csv",
                                parse_dates=["formation", "holding"]).rename(columns={"holding": "mark"})
    keys = ["panel", "formation", "mark"]
    verified = distributions["portfolio_dividend_yield"].where(distributions["fully_verified"])
    cash = distributions.assign(cash=verified).pivot(index=keys, columns="signal", values="cash")
    out = prices.set_index(keys)
    if not cash.index.sort_values().equals(out.index.sort_values()):
        raise ValueError("Price and cash calendars differ")
    out[SIGNALS] = out[SIGNALS] + cash[SIGNALS]
    return out.reset_index()


def calendar_fit(values):
    """Bartlett HAC for a mean on the original monthly grid, with zero missing-period scores."""
    x = values.to_numpy(dtype=float)
    known = np.isfinite(x)
    n = int(known.sum())
    mu = x[known].mean() if n else np.nan
    se = np.nan
    if n >= 8:
        lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
        u = np.where(known, x - mu, 0)
        variance = np.dot(u, u)
        for k in range(1, min(lag + 1, len(u))):
            variance += 2 * (1 - k / (lag + 1)) * np.dot(u[k:], u[:-k])
        se = np.sqrt(max(0., variance)) / n
    return dict(n=n, mean_pct=100 * mu, ci_lo=100 * (mu - 1.96 * se),
                ci_hi=100 * (mu + 1.96 * se), t=mu / se if se > 0 else np.nan,
                positive_months=int((x[known] > 0).sum()))


def summaries(frame, label):
    rows = []
    for panel, group in frame.sort_values("mark").groupby("panel"):
        calendar = pd.PeriodIndex(group.mark, freq="M")
        if not calendar.equals(pd.period_range(calendar[0], calendar[-1], freq="M")):
            raise ValueError(f"{panel} has an irregular monthly result grid")
        full = group[group.full_month]
        windows = [("all", full), ("official_through_sep26", full[full.mark <= "2026-09-30"])]
        windows.extend((str(year), days) for year, days in full.groupby(full.mark.dt.year))
        windows.extend(("mtd_" + mark.date().isoformat(), days)
                       for mark, days in group[~group.full_month].groupby("mark"))
        for period, data in windows:
            both = data[SIGNALS].notna().all(axis=1)
            trades = data[["ASRES_traded", "RES_traded"]].copy()
            trades.columns = SIGNALS
            cost_pair = both & trades.notna().all(axis=1)
            for method, points, mask in [("gross", 0, both)] + [("cost_matched", b, cost_pair) for b in BPS]:
                ret = data[SIGNALS].copy()
                if points:
                    ret -= trades * (points / 10000)
                ret["lift"] = ret.ASRES - ret.RES
                for signal in [*SIGNALS, "lift"]:
                    rows.append(dict(result_set=label, panel=panel, period=period, signal=signal,
                                     method=method, cost_bps=points, **calendar_fit(ret[signal].where(mask))))
    return rows


def position_returns(path, calendar):
    columns = ["panel", "signal", "side", "sid", "weight", "formation", "holding_month", "entry", "exit", "mode",
               "symbol_entry", "symbol_exit", "px", "cash_yield", "status", "ending_stock_per_initial"]
    book = pd.read_parquet(path, columns=columns, filters=[("sample", "==", "paired")])
    ids = ["panel", "formation", "holding_month", "signal", "side", "sid"]
    weights = book.pivot(index=ids, columns="mode", values="weight")
    if weights[["same", "lag"]].isna().any().any() or not np.allclose(weights.same, weights.lag, rtol=0, atol=1e-12):
        raise ValueError("Execution methods use different formation holdings or weights")
    if not book.side.isin(["long", "short"]).all() or not book.weight.gt(0).all():
        raise ValueError("Invalid portfolio side or formation weight")
    book["signed"] = book.weight.where(book.side == "long", -book.weight)
    book["pnl"] = book.signed * (book.px + book.cash_yield)
    rows = []
    for (panel, mode, signal), strategy in book.groupby(["panel", "mode", "signal"]):
        previous = None
        previous_exit = None
        for holding, legs in strategy.groupby("holding_month", sort=True):
            if legs.entry.nunique() != 1 or legs["exit"].nunique() != 1:
                raise ValueError(f"{panel} {mode} contains inconsistent holding dates")
            if previous_exit is not None and legs.entry.iloc[0] != previous_exit:
                raise ValueError(f"{panel} {mode} has disjoint rebalance dates")
            previous_exit = legs["exit"].iloc[0]
            sides = legs.groupby("side").weight.sum().reindex(["long", "short"])
            if not np.allclose(sides, 1, atol=1e-10):
                raise ValueError(f"Unbalanced {panel} {mode} {signal} book in {holding}")
            gross = legs.pnl.sum(min_count=len(legs))
            traded = np.nan
            if previous is not None and legs.symbol_entry.notna().all():
                target = legs.groupby("symbol_entry").signed.sum()
                traded = target.subtract(previous, fill_value=0).abs().sum()
            # Cash redemptions leave no shares to sell. Stock consideration is
            # marked in the successor and netted against the new target.
            ordinary = legs.status.isin(["ok", "all_stock_successor_entry", "unknown_dividend"])
            stock = legs.ending_stock_per_initial.fillna((1 + legs.px).where(ordinary))
            has_stock = stock.ne(0)
            previous = None
            if stock.notna().all() and legs.loc[has_stock, "symbol_exit"].notna().all():
                marked = (legs.signed * stock)[has_stock]
                previous = marked.groupby(legs.loc[has_stock, "symbol_exit"]).sum()
            rows.append(dict(panel=panel, holding=holding, mode=mode, signal=signal, ret=gross, traded=traded))
    records = pd.DataFrame(rows)
    grid = calendar[["panel", "mark", "full_month"]].copy()
    grid["holding"] = grid.mark.dt.strftime("%Y-%m")
    # Earlier holdings initialize the first OOS rebalance and never enter performance.
    first_holding = grid.groupby("panel").holding.min()
    records = records[records.holding >= records.panel.map(first_holding)]
    modes = {}
    for mode in ["same", "lag"]:
        wide = records[records["mode"] == mode].pivot(index=["panel", "holding"], columns="signal", values=["ret", "traded"])
        wide.columns = [signal if metric == "ret" else signal + "_traded" for metric, signal in wide.columns]
        table = grid.merge(wide, on=["panel", "holding"], how="outer", validate="one_to_one", indicator=True)
        if not table["_merge"].eq("both").all():
            raise ValueError("Formation and execution calendars differ")
        modes[mode] = table.drop(columns="_merge").set_index(["panel", "holding"]).sort_index()
    return modes


def replay(release):
    base = primary(release)
    rows = summaries(base, "primary_same_close")
    path = release / "execution_lag/full_pit_positions.parquet"
    if not path.is_file():
        print(f"Execution comparison unavailable: {path}", file=sys.stderr)
        return pd.DataFrame(rows)
    modes = position_returns(path, base)
    for mode, data in modes.items():
        rows.extend(summaries(data.reset_index(), "positions_" + mode))
    fields = [*SIGNALS, "ASRES_traded", "RES_traded"]
    common_gross = modes["same"][SIGNALS].notna().all(axis=1) & modes["lag"][SIGNALS].notna().all(axis=1)
    common_cost = modes["same"][fields].notna().all(axis=1) & modes["lag"][fields].notna().all(axis=1)
    matched = {}
    for mode, data in modes.items():
        matched[mode] = data.copy()
        matched[mode].loc[~common_gross, SIGNALS] = np.nan
        matched[mode].loc[~common_cost, fields[2:]] = np.nan
        rows.extend(summaries(matched[mode].reset_index(), "common_" + mode))
    change = matched["lag"].copy()
    change[fields] = matched["lag"][fields] - matched["same"][fields]
    rows.extend(summaries(change.reset_index(), "common_lag_minus_same"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="directory containing results/, extension/ and optional execution_lag/")
    parser.add_argument("--output", type=Path, help="aggregate CSV, defaults to stdout")
    args = parser.parse_args()
    replay(args.release).to_csv(args.output or sys.stdout, index=False)
