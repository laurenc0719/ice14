"""ICE 14: CNBC Halftime Report "Final Trades" (2025) scored over the long run.

Run with:  streamlit run app.py
All returns come from market.py; this file only filters, formats and draws.
"""
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import market as m

st.set_page_config(page_title="Final Trades Scorecard", layout="wide")

BLUE, ORANGE, GRAY = "#1f77b4", "#ff7f0e", "#7f7f7f"


# ---------- small formatting helpers ----------
def money(x: float) -> str:
    """$1,234 or -$1,041 (minus sign BEFORE the dollar sign)."""
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def pct(x: float, signed: bool = True) -> str:
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def pts(x: float) -> str:
    """Excess return in percentage points, e.g. -4.1 pts."""
    return f"{x * 100:+.1f} pts"


# ---------- data (prices remembered for 6 hours) ----------
@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading prices...")
def load_prices(tickers: tuple, live: bool):
    return m.get_prices(list(tickers), m.PRICE_START, date.today().isoformat(), live=live)


all_trades = m.load_trades()

# ---------- sidebar ----------
st.sidebar.header("Settings")
live = st.sidebar.toggle("Try live prices (Yahoo Finance)", value=False,
                         help="About 300 tickers: the download is slow. Falls back to the snapshot if it fails.")
horizon_labels = list(m.HORIZONS.keys())
horizon_label = st.sidebar.selectbox("Holding period", horizon_labels,
                                     index=horizon_labels.index("12 months (252 trading days)"))
horizon_days = m.HORIZONS[horizon_label]
analysts_all = sorted(all_trades["guest"].unique())
analysts = st.sidebar.multiselect("Analysts to include", analysts_all, default=analysts_all)

tickers = tuple(sorted(set(all_trades["ticker"]) | {m.BENCH}))
prices, source = load_prices(tickers, live)
last_price_date = pd.to_datetime(prices["date"]).max().date()

# ---------- title and captions ----------
st.title("CNBC Halftime Report Final Trades: do the picks beat the market?")
st.caption(f"Every 2025 Final Trade, \\$1,000 per mention, bought at the episode-day close and compared with SPY "
           f"over the same dates. Prices: **{source}**, last price date **{last_price_date}**.")

trades = all_trades[all_trades["guest"].isin(analysts)]
if trades.empty:
    st.warning("No analysts selected. Pick at least one analyst in the sidebar.")
    st.stop()

r = m.mention_returns(trades, prices, horizon_days)
s = m.summary(r)
skipped = r.attrs["skipped"]
st.caption(f"**{s['mentions']} of {len(trades)} mentions included** for {horizon_label.lower()}. "
           f"Skipped: {skipped['too_recent']} not held long enough yet (picked too recently), "
           f"{skipped['missing_price']} with no price on the buy or sell date (acquired, delisted or not in the data).")

if s["mentions"] == 0:
    st.warning("No mentions have results for these filters. Try a shorter holding period or more analysts.")
    st.stop()

# ---------- KPI cards ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mentions included", f"{s['mentions']:,}")
c2.metric("Average return", pct(s["avg_return"]), f"{pts(s['avg_excess'])} vs SPY")
c3.metric("Share that beat SPY", pct(s["hit_rate"], signed=False))
c4.metric("Total P&L ($1,000 each)", money(s["pnl"]))

# ---------- tabs ----------
tab_hold, tab_follow, tab_analysts, tab_mentions = st.tabs(
    ["Holding period", "Follow the picks", "Analysts", "Mentions"])

# 1) Holding period
with tab_hold:
    hc = m.holding_curve(trades, prices)
    if hc.empty or hc["mentions"].iloc[0] == 0:
        st.warning("No mentions with these analysts have been held for 12 months yet.")
    else:
        last = hc.iloc[-1]
        trend = "trail" if (hc["avg_excess"] < 0).all() else ("beat" if (hc["avg_excess"] > 0).all() else "mixed vs")
        title = (f"Picks {trend} SPY at every holding period" if trend != "mixed vs"
                 else "Picks vs SPY change sign across holding periods")
        title += f": {pts(last['avg_excess'])} after {int(last['months'])} months"
        long = hc.melt(id_vars="months", value_vars=["avg_return", "avg_spy_return"],
                       var_name="series", value_name="avg")
        long["series"] = long["series"].map({"avg_return": "Picks", "avg_spy_return": "SPY"})
        fig = px.line(long, x="months", y="avg", color="series", markers=True, title=title,
                      color_discrete_map={"Picks": BLUE, "SPY": GRAY},
                      labels={"months": "Months held", "avg": "Average return", "series": ""})
        fig.update_layout(yaxis_tickformat=".0%", xaxis=dict(tickvals=hc["months"].tolist()))
        st.plotly_chart(fig)
        st.caption(f"Uses the same **{int(hc['mentions'].iloc[0])} mentions** at every point: "
                   "only picks already held for 12 months, so the curve shows the effect of holding longer, "
                   "not a changing set of picks.")
        show = hc.copy()
        for col in ["avg_return", "avg_spy_return", "avg_excess", "hit_rate"]:
            show[col] = show[col] * 100
        st.dataframe(show, hide_index=True, column_config={
            "months": "Months", "trading_days": "Trading days", "mentions": "Mentions",
            "avg_return": st.column_config.NumberColumn("Avg return", format="%.2f%%"),
            "avg_spy_return": st.column_config.NumberColumn("Avg SPY return", format="%.2f%%"),
            "avg_excess": st.column_config.NumberColumn("Avg excess", format="%.2f%%"),
            "hit_rate": st.column_config.NumberColumn("Beat SPY", format="%.1f%%"),
            "pnl": st.column_config.NumberColumn("Total P&L", format="dollar"),
        })

# 2) Follow the picks
with tab_follow:
    pc = m.portfolio_curve(trades, prices)
    if pc.empty:
        st.warning("None of these mentions has a price on its entry day.")
    else:
        end = pc.iloc[-1]
        f1, f2, f3 = st.columns(3)
        f1.metric("Invested", money(end["invested"]), f"{int(end['invested'] / m.STAKE)} picks x $1,000",
                  delta_color="off")
        f2.metric("Picks portfolio", money(end["picks_value"]), pct(end["picks_value"] / end["invested"] - 1))
        f3.metric("Same dollars in SPY", money(end["spy_value"]), pct(end["spy_value"] / end["invested"] - 1))
        gap = end["picks_value"] - end["spy_value"]
        title = (f"Following every pick: {money(end['picks_value'])} vs {money(end['spy_value'])} in SPY "
                 f"({'ahead by' if gap >= 0 else 'behind by'} {money(abs(gap))}) on {end['date'].date()}")
        long = pc.melt(id_vars="date", value_vars=["picks_value", "spy_value", "invested"],
                       var_name="series", value_name="value")
        long["series"] = long["series"].map({"picks_value": "Picks portfolio", "spy_value": "SPY",
                                             "invested": "Dollars invested"})
        fig = px.line(long, x="date", y="value", color="series", title=title,
                      color_discrete_map={"Picks portfolio": BLUE, "SPY": GRAY, "Dollars invested": ORANGE},
                      labels={"date": "", "value": "Value ($)", "series": ""})
        fig.update_layout(yaxis_tickprefix="$", yaxis_tickformat=",.0f")
        st.plotly_chart(fig)
        st.caption("Each pick is bought at its entry close and never sold; a ticker that stops trading keeps its "
                   "last price. Mentions with no price on their entry day are left out.")

# 3) Analysts
with tab_analysts:
    min_n = st.slider("Minimum number of mentions", 1, 30, 5)
    by = pd.DataFrame([{"analyst": name, **m.summary(g)} for name, g in r.groupby("guest")])
    by = by[by["mentions"] >= min_n].sort_values("avg_excess")
    if by.empty:
        st.info(f"No analyst has at least {min_n} mentions with results. Lower the slider.")
    else:
        n_beat = int((by["avg_excess"] > 0).sum())
        title = f"{n_beat} of {len(by)} analysts beat SPY on average ({horizon_label.split(' (')[0]}, at least {min_n} mentions)"
        colors = [BLUE if v > 0 else ORANGE for v in by["avg_excess"]]
        fig = go.Figure(go.Bar(x=by["avg_excess"], y=by["analyst"], orientation="h", marker_color=colors,
                               customdata=by["mentions"],
                               hovertemplate="%{y}<br>Avg excess %{x:+.1%}<br>%{customdata} mentions<extra></extra>"))
        fig.update_layout(title=title, xaxis_tickformat="+.0%", xaxis_title="Average excess return vs SPY",
                          height=max(350, 28 * len(by) + 120))
        st.plotly_chart(fig)
        show = by.sort_values("avg_excess", ascending=False).copy()
        for col in ["avg_return", "avg_spy_return", "avg_excess", "hit_rate"]:
            show[col] = show[col] * 100
        st.dataframe(show, hide_index=True, column_config={
            "analyst": "Analyst", "mentions": st.column_config.NumberColumn("Mentions", format="%d"),
            "avg_return": st.column_config.NumberColumn("Avg return", format="%.2f%%"),
            "avg_spy_return": st.column_config.NumberColumn("Avg SPY return", format="%.2f%%"),
            "avg_excess": st.column_config.NumberColumn("Avg excess", format="%.2f%%"),
            "hit_rate": st.column_config.NumberColumn("Beat SPY", format="%.1f%%"),
            "pnl": st.column_config.NumberColumn("Total P&L", format="dollar"),
        })

# 4) Mentions
with tab_mentions:
    title = (f"{pct(s['hit_rate'], signed=False)} of picks beat SPY; "
             f"median excess {pts(r['excess'].median())} ({horizon_label.split(' (')[0]})")
    fig = px.histogram(r, x="excess", nbins=50, title=title, color_discrete_sequence=[BLUE],
                       labels={"excess": "Excess return vs SPY"})
    fig.add_vline(x=0, line_dash="dash", line_color="black")
    fig.update_layout(xaxis_tickformat="+.0%", yaxis_title="Mentions")
    st.plotly_chart(fig)

    cols = ["episode_date", "guest", "ticker", "company", "entry_date", "exit_date",
            "return", "spy_return", "excess", "pnl", "beat_spy"]
    fmt = {
        "episode_date": st.column_config.DateColumn("Episode", format="YYYY-MM-DD"),
        "entry_date": st.column_config.DateColumn("Bought", format="YYYY-MM-DD"),
        "exit_date": st.column_config.DateColumn("Sold", format="YYYY-MM-DD"),
        "guest": "Analyst", "ticker": "Ticker", "company": "Company",
        "return": st.column_config.NumberColumn("Return", format="%.1f%%"),
        "spy_return": st.column_config.NumberColumn("SPY return", format="%.1f%%"),
        "excess": st.column_config.NumberColumn("Excess", format="%.1f%%"),
        "pnl": st.column_config.NumberColumn("P&L", format="dollar"),
        "beat_spy": "Beat SPY",
    }

    def as_pct(df):
        out = df[cols].copy()
        for col in ["return", "spy_return", "excess"]:
            out[col] = out[col] * 100
        return out

    b, w = st.columns(2)
    b.subheader("Best 10 (excess vs SPY)")
    b.dataframe(as_pct(r.nlargest(10, "excess")), hide_index=True, column_config=fmt)
    w.subheader("Worst 10 (excess vs SPY)")
    w.dataframe(as_pct(r.nsmallest(10, "excess")), hide_index=True, column_config=fmt)

    with st.expander(f"All mentions ({len(r)})"):
        st.dataframe(as_pct(r.sort_values("episode_date")), hide_index=True, column_config=fmt)
        st.download_button("Download CSV", r.to_csv(index=False).encode("utf-8"),
                           file_name=f"final_trades_{horizon_days or 'latest'}d.csv", mime="text/csv")

st.info("Educational analysis, not investment advice.")
