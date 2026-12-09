"""Final Trades data layer (MIS3060 Week 14).

2025 CNBC Halftime Report "Final Trades" picks + daily prices -> long-term returns on $1,000 per
mention vs SPY, a holding-period curve, and a "follow the picks" portfolio over time.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("FT_DATA_DIR", Path(__file__).parent / "data"))
TRADES_FILE = "final_trades_2025.csv"     # instructor-provided: episode_date, guest, ticker, company
SNAPSHOT_FILE = "prices_snapshot.csv"     # built by build_market_snapshot.py: date, ticker, close
BENCH = "SPY"
STAKE = 1_000.0
PRICE_START = "2024-12-31"                # prices are needed from just before the first 2025 episode

# Holding periods in trading days (about 21 trading days per month)
HORIZONS = {
    "3 months (63 trading days)": 63,
    "6 months (126 trading days)": 126,
    "12 months (252 trading days)": 252,
    "To latest close": None,
}
CURVE_DAYS = (63, 126, 189, 252)          # 3, 6, 9 and 12 months
MIN_BETA_DAYS = 60                        # daily returns needed to estimate a beta
CI_LEVEL = 0.95                           # confidence level for the intervals


def load_trades(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    t = pd.read_csv(Path(data_dir) / TRADES_FILE, parse_dates=["episode_date"])
    t["ticker"] = t["ticker"].str.strip().str.upper()
    t["mention_id"] = range(1, len(t) + 1)
    return t


def load_snapshot(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    p = pd.read_csv(Path(data_dir) / SNAPSHOT_FILE, parse_dates=["date"])
    return p[["date", "ticker", "close"]]


def download_prices(tickers, start, end) -> pd.DataFrame:
    """Live adjusted closes from Yahoo Finance via yfinance, in long format. Raises on failure."""
    import logging
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)      # silence per-ticker error spam
    tickers = sorted(set(tickers))
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    long = close.reset_index().melt(id_vars="Date", var_name="ticker", value_name="close").dropna()
    long = long.rename(columns={"Date": "date"})
    if long.empty:
        raise RuntimeError("yfinance returned no data")
    return long


def get_prices(tickers, start, end, live: bool = False, data_dir: Path = DATA_DIR):
    """Try live data if asked; fall back to the committed snapshot. Returns (prices, source).
    Live is used only if every ticker that is in the snapshot also came back live."""
    snap = load_snapshot(data_dir)
    snap = snap[snap["ticker"].isin(set(tickers))]
    if live:
        try:
            live_prices = download_prices(tickers, start, end)
            if set(snap["ticker"]) <= set(live_prices["ticker"]):
                return live_prices, "live (Yahoo Finance)"
        except Exception:
            pass
    return snap, "snapshot CSV"


def price_table(prices: pd.DataFrame) -> pd.DataFrame:
    """Prices pivoted wide: one row per trading day, one column per ticker."""
    return prices.pivot_table(index="date", columns="ticker", values="close").sort_index()


def betas(prices: pd.DataFrame) -> pd.Series:
    """Beta of every ticker vs SPY: slope of the ticker's daily returns on SPY's daily returns
    (same as Excel =SLOPE(ticker returns, SPY returns)), using every day both have a price.
    Tickers with fewer than MIN_BETA_DAYS daily returns get NaN. SPY's own beta is 1."""
    rets = price_table(prices).pct_change(fill_method=None)       # daily returns; NaN where a price is missing
    spy = rets[BENCH]
    out = {}
    for t in rets.columns:
        both = pd.concat([rets[t], spy], axis=1, keys=["x", "m"]).dropna()
        out[t] = both["x"].cov(both["m"]) / both["m"].var() if len(both) >= MIN_BETA_DAYS else np.nan
    return pd.Series(out, name="beta")


def mean_ci(x, groups=None, level: float = CI_LEVEL) -> dict:
    """Mean of x with a confidence interval and a two-sided p-value (is the mean different from 0?).
    groups=None: classic t-interval that treats every value as independent.
    groups given (e.g. the episode month): cluster-robust interval. Values in the same group share
    the same market moves, so each group counts as one piece of evidence (t with groups - 1 df)."""
    from scipy import stats
    x = pd.Series(x, dtype=float).reset_index(drop=True)
    keep = x.notna()
    x = x[keep]
    n = len(x)
    nan = float("nan")
    res = {"mean": float(x.mean()) if n else nan, "low": nan, "high": nan, "p_value": nan, "n": n, "groups": nan}
    if groups is None:
        if n < 2:
            return res
        se, df = x.std(ddof=1) / np.sqrt(n), n - 1
    else:
        g = pd.Series(groups).reset_index(drop=True)[keep]
        G = g.nunique()
        res["groups"] = G
        if G < 2:
            return res
        resid_sums = (x - x.mean()).groupby(g.values).sum()
        se, df = np.sqrt(G / (G - 1) * (resid_sums ** 2).sum()) / n, G - 1
    if not se > 0:
        return res
    tcrit = stats.t.ppf(0.5 + level / 2, df)
    res.update(low=float(x.mean() - tcrit * se), high=float(x.mean() + tcrit * se),
               p_value=float(2 * stats.t.sf(abs(x.mean() / se), df)))
    return res


def mention_returns(trades: pd.DataFrame, prices: pd.DataFrame, horizon_days) -> pd.DataFrame:
    """TODO (ICE 14 Task 3, with Claude): one row per mention with mention_id, episode_date, guest, ticker,
    company, entry_date, exit_date, trading_days, return, spy_return, excess, pnl ($1,000 stake) and beat_spy.
    Entry = close on the episode date or the next trading day; exit = horizon_days trading days later,
    or the latest close when horizon_days is None. SPY over the same two dates is the benchmark.
    Skip mentions whose holding period has not been reached yet or whose prices are missing.
    Risk adjustment (added): beta (from betas()), risk_adj_excess = return - beta x spy_return
    (what the pick earned beyond what its market risk predicts) and beat_spy_risk_adj.
    r.attrs["skipped"] counts the skipped mentions: too_recent and missing_price."""
    table = price_table(prices)                     # rows = trading days, columns = tickers
    days = table.index                              # the trading calendar (every row is one trading day)
    last_row = len(days) - 1
    beta = betas(prices)                            # one beta per ticker (risk vs SPY)
    rows = []
    too_recent = 0                                  # holding period not reached yet
    missing_price = 0                               # no price on the entry or exit day (acquired, delisted, not in data)

    for m in trades.itertuples(index=False):
        # Entry: the first trading day ON or AFTER the episode date
        entry_row = days.searchsorted(m.episode_date, side="left")
        if entry_row > last_row:                    # episode is after the last price date
            too_recent += 1
            continue

        # Exit: horizon_days trading days (rows) later, or the latest close
        exit_row = last_row if horizon_days is None else entry_row + horizon_days
        if exit_row > last_row:                     # we can't sell yet: not enough trading days in the data
            too_recent += 1
            continue

        entry_date, exit_date = days[entry_row], days[exit_row]
        prices_needed = [(m.ticker, entry_date), (m.ticker, exit_date), (BENCH, entry_date), (BENCH, exit_date)]
        if any(t not in table.columns or pd.isna(table.at[d, t]) for t, d in prices_needed):
            missing_price += 1
            continue

        ret = table.at[exit_date, m.ticker] / table.at[entry_date, m.ticker] - 1
        spy_ret = table.at[exit_date, BENCH] / table.at[entry_date, BENCH] - 1
        b = beta.get(m.ticker, np.nan)
        risk_adj = ret - b * spy_ret                # return beyond what the pick's beta x SPY would predict
        rows.append({
            "mention_id": m.mention_id,
            "episode_date": m.episode_date,
            "guest": m.guest,
            "ticker": m.ticker,
            "company": m.company,
            "entry_date": entry_date,
            "exit_date": exit_date,
            "trading_days": exit_row - entry_row,
            "return": ret,
            "spy_return": spy_ret,
            "excess": ret - spy_ret,
            "pnl": STAKE * ret,
            "beat_spy": bool(ret > spy_ret),
            "beta": b,
            "risk_adj_excess": risk_adj,
            "beat_spy_risk_adj": bool(risk_adj > 0) if pd.notna(risk_adj) else np.nan,
        })

    columns = ["mention_id", "episode_date", "guest", "ticker", "company", "entry_date", "exit_date",
               "trading_days", "return", "spy_return", "excess", "pnl", "beat_spy",
               "beta", "risk_adj_excess", "beat_spy_risk_adj"]
    r = pd.DataFrame(rows, columns=columns)
    r.attrs["skipped"] = {"too_recent": too_recent, "missing_price": missing_price}   # why mentions were left out
    return r


def summary(r: pd.DataFrame) -> dict:
    """TODO (Task 3): dictionary with mentions, avg_return, avg_spy_return, avg_excess,
    hit_rate (share that beat SPY) and pnl (sum). Handle an empty table.
    Added: avg_beta, avg_risk_adj_excess, risk_adj_hit_rate, and 95% confidence intervals and p-values
    for avg_excess and avg_risk_adj_excess, clustered by episode month (ci_groups = number of months)."""
    if r is None or len(r) == 0:
        nan = float("nan")
        return {"mentions": 0, "avg_return": nan, "avg_spy_return": nan, "avg_excess": nan,
                "hit_rate": nan, "pnl": 0.0,
                "avg_beta": nan, "avg_risk_adj_excess": nan, "risk_adj_hit_rate": nan,
                "excess_ci_low": nan, "excess_ci_high": nan, "excess_p_value": nan,
                "risk_adj_ci_low": nan, "risk_adj_ci_high": nan, "risk_adj_p_value": nan, "ci_groups": nan}
    month = r["episode_date"].dt.to_period("M")          # picks from the same month share market moves
    ex = mean_ci(r["excess"], groups=month)
    ra = mean_ci(r["risk_adj_excess"], groups=month)
    return {
        "mentions": int(len(r)),
        "avg_return": float(r["return"].mean()),
        "avg_spy_return": float(r["spy_return"].mean()),
        "avg_excess": float(r["excess"].mean()),
        "hit_rate": float(r["beat_spy"].mean()),
        "pnl": float(r["pnl"].sum()),
        "avg_beta": float(r["beta"].mean()),
        "avg_risk_adj_excess": float(r["risk_adj_excess"].mean()),
        "risk_adj_hit_rate": float(r["beat_spy_risk_adj"].dropna().astype(float).mean()),
        "excess_ci_low": ex["low"], "excess_ci_high": ex["high"], "excess_p_value": ex["p_value"],
        "risk_adj_ci_low": ra["low"], "risk_adj_ci_high": ra["high"], "risk_adj_p_value": ra["p_value"],
        "ci_groups": ex["groups"],
    }


def holding_curve(trades: pd.DataFrame, prices: pd.DataFrame, days=CURVE_DAYS) -> pd.DataFrame:
    """TODO (Task 4): average return, SPY return, excess and hit rate after each holding period in
    `days` (3, 6, 9, 12 months), using the SAME mentions at every point: only those that have reached the
    longest period. One row per period with months, trading_days and the summary() values."""
    days = sorted(days)
    # Keep only the mentions that are included at EVERY holding period (i.e. reached the longest one)
    keep = None
    for d in days:
        ids = set(mention_returns(trades, prices, d)["mention_id"])
        keep = ids if keep is None else keep & ids
    same = trades[trades["mention_id"].isin(keep)]

    rows = []
    for d in days:
        r = mention_returns(same, prices, d)
        rows.append({"months": round(d / 21), "trading_days": d, **summary(r)})
    return pd.DataFrame(rows)


def portfolio_curve(trades: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """TODO (Task 4): 'follow the picks'. $1,000 invested in every mention at its entry close and never
    sold, vs the same dollars put into SPY on the same dates. One row per trading day from the first
    entry: date, invested, picks_value, spy_value. An entry needs a real price that day; a ticker that
    stops trading later is carried at its last price.
    Added: spy_beta_value, each $1,000 growing by beta x SPY's return since entry (a risk-matched benchmark)."""
    table = price_table(prices)
    days = table.index

    # 1) Entry date and entry price for every mention (needs a real price on the entry day)
    beta = betas(prices).fillna(1.0)                                # no beta (too little history): treat as 1
    buys = []
    for m in trades.itertuples(index=False):
        row = days.searchsorted(m.episode_date, side="left")
        if row >= len(days):
            continue
        d = days[row]
        if m.ticker not in table.columns or pd.isna(table.at[d, m.ticker]) or pd.isna(table.at[d, BENCH]):
            continue
        buys.append({"date": d, "ticker": m.ticker,
                     "shares": STAKE / table.at[d, m.ticker],        # shares of the pick bought with $1,000
                     "spy_shares": STAKE / table.at[d, BENCH],       # shares of SPY bought with the same $1,000
                     "beta": beta.get(m.ticker, 1.0)})
    buys = pd.DataFrame(buys, columns=["date", "ticker", "shares", "spy_shares", "beta"])
    if buys.empty:
        return pd.DataFrame(columns=["date", "invested", "picks_value", "spy_value", "spy_beta_value"])

    calendar = days[days >= buys["date"].min()]                      # one row per trading day from the first entry

    # 2) Shares held of each ticker on each day = running total of shares bought (never sold)
    held = (buys.pivot_table(index="date", columns="ticker", values="shares", aggfunc="sum")
                .reindex(calendar).fillna(0).cumsum())
    # Prices carried forward, so a ticker that stops trading keeps its last price
    px = table.loc[calendar, held.columns].ffill().fillna(0)
    picks_value = (held * px).sum(axis=1)

    # 3) Same dollars into SPY on the same dates
    # 4) Beta-matched SPY: each $1,000 earns beta x SPY's return since its entry day
    #    value = 1,000 x (1 + beta x (SPY_today / SPY_entry - 1)) = 1,000 x (1 - beta) + (1,000 x beta / SPY_entry) x SPY_today
    buys["beta_const"] = STAKE * (1 - buys["beta"])
    buys["beta_spy_shares"] = buys["spy_shares"] * buys["beta"]
    by_day = (buys.groupby("date")
                  .agg(spy_shares=("spy_shares", "sum"), beta_const=("beta_const", "sum"),
                       beta_spy_shares=("beta_spy_shares", "sum"), n=("ticker", "size"))
                  .reindex(calendar).fillna(0))
    spy_px = table.loc[calendar, BENCH].ffill()
    spy_value = by_day["spy_shares"].cumsum() * spy_px
    spy_beta_value = by_day["beta_const"].cumsum() + by_day["beta_spy_shares"].cumsum() * spy_px
    invested = by_day["n"].cumsum() * STAKE

    return pd.DataFrame({"date": calendar, "invested": invested.values,
                         "picks_value": picks_value.values, "spy_value": spy_value.values,
                         "spy_beta_value": spy_beta_value.values})
