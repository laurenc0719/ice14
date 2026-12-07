"""Final Trades data layer (MIS3060 Week 14).

2025 CNBC Halftime Report "Final Trades" picks + daily prices -> long-term returns on $1,000 per
mention vs SPY, a holding-period curve, and a "follow the picks" portfolio over time.
"""
from pathlib import Path
import os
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


def mention_returns(trades: pd.DataFrame, prices: pd.DataFrame, horizon_days) -> pd.DataFrame:
    """TODO (ICE 14 Task 3, with Claude): one row per mention with mention_id, episode_date, guest, ticker,
    company, entry_date, exit_date, trading_days, return, spy_return, excess, pnl ($1,000 stake) and beat_spy.
    Entry = close on the episode date or the next trading day; exit = horizon_days trading days later,
    or the latest close when horizon_days is None. SPY over the same two dates is the benchmark.
    Skip mentions whose holding period has not been reached yet or whose prices are missing."""
    table = price_table(prices)                     # rows = trading days, columns = tickers
    days = table.index                              # the trading calendar (every row is one trading day)
    last_row = len(days) - 1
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
        })

    columns = ["mention_id", "episode_date", "guest", "ticker", "company", "entry_date", "exit_date",
               "trading_days", "return", "spy_return", "excess", "pnl", "beat_spy"]
    r = pd.DataFrame(rows, columns=columns)
    r.attrs["skipped"] = {"too_recent": too_recent, "missing_price": missing_price}   # why mentions were left out
    return r


def summary(r: pd.DataFrame) -> dict:
    """TODO (Task 3): dictionary with mentions, avg_return, avg_spy_return, avg_excess,
    hit_rate (share that beat SPY) and pnl (sum). Handle an empty table."""
    if r is None or len(r) == 0:
        nan = float("nan")
        return {"mentions": 0, "avg_return": nan, "avg_spy_return": nan, "avg_excess": nan,
                "hit_rate": nan, "pnl": 0.0}
    return {
        "mentions": int(len(r)),
        "avg_return": float(r["return"].mean()),
        "avg_spy_return": float(r["spy_return"].mean()),
        "avg_excess": float(r["excess"].mean()),
        "hit_rate": float(r["beat_spy"].mean()),
        "pnl": float(r["pnl"].sum()),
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
    stops trading later is carried at its last price."""
    table = price_table(prices)
    days = table.index

    # 1) Entry date and entry price for every mention (needs a real price on the entry day)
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
                     "spy_shares": STAKE / table.at[d, BENCH]})      # shares of SPY bought with the same $1,000
    buys = pd.DataFrame(buys, columns=["date", "ticker", "shares", "spy_shares"])
    if buys.empty:
        return pd.DataFrame(columns=["date", "invested", "picks_value", "spy_value"])

    calendar = days[days >= buys["date"].min()]                      # one row per trading day from the first entry

    # 2) Shares held of each ticker on each day = running total of shares bought (never sold)
    held = (buys.pivot_table(index="date", columns="ticker", values="shares", aggfunc="sum")
                .reindex(calendar).fillna(0).cumsum())
    # Prices carried forward, so a ticker that stops trading keeps its last price
    px = table.loc[calendar, held.columns].ffill().fillna(0)
    picks_value = (held * px).sum(axis=1)

    # 3) Same dollars into SPY on the same dates
    by_day = buys.groupby("date").agg(spy_shares=("spy_shares", "sum"), n=("ticker", "size")).reindex(calendar).fillna(0)
    spy_value = by_day["spy_shares"].cumsum() * table.loc[calendar, BENCH].ffill()
    invested = by_day["n"].cumsum() * STAKE

    return pd.DataFrame({"date": calendar, "invested": invested.values,
                         "picks_value": picks_value.values, "spy_value": spy_value.values})
