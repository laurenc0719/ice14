"""ICE 14: CNBC Halftime Report "Final Trades" (2025) scored over the long run, Villanova edition.

Run with:  streamlit run app.py
All returns, betas and confidence intervals come from market.py; this file only filters, formats and draws.
"""
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import market as m

st.set_page_config(page_title="Final Trades Scorecard", page_icon="📈", layout="wide")

# ---------- Villanova palette ----------
NAVY = "#00205B"        # Villanova navy (Pantone 281)
LIGHT_BLUE = "#13B5EA"  # Villanova light blue
GOLD = "#B9975B"        # gold accent
GRAY = "#8A94A6"
PALE = "#EEF3FA"

st.markdown(f"""
<style>
h1, h2, h3, .nova-banner h1 {{ font-family: Garamond, "EB Garamond", Georgia, serif !important; color: {NAVY}; }}
.nova-banner {{ background: linear-gradient(90deg, {NAVY} 0%, #0B3A82 70%, {LIGHT_BLUE} 140%);
               color: white; padding: 1.3rem 1.6rem; border-radius: 12px; margin-bottom: 0.8rem; }}
.nova-banner h1 {{ color: white !important; margin: 0; padding: 0; font-size: 2.2rem; }}
.nova-sub {{ color: #5B6680; font-size: .85rem; margin-top: -.4rem; }}
.nova-banner p {{ color: #DCE8F7; margin: 0.3rem 0 0 0; font-size: 1.0rem; }}
.nova-section {{ color: {NAVY}; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
                font-size: .8rem; border-bottom: 2px solid {LIGHT_BLUE}; padding-bottom: .2rem; margin: 1rem 0 .5rem 0; }}
div[data-testid="stMetric"] {{ background: white; border: 1px solid #DDE5F0; border-left: 6px solid {NAVY};
                              border-radius: 10px; padding: .7rem 1rem; box-shadow: 0 1px 4px rgba(0,32,91,.08); }}
div[data-testid="stMetricLabel"] p {{ color: #44506A; font-weight: 600; }}
div[data-testid="stMetricValue"] {{ color: {NAVY}; }}
section[data-testid="stSidebar"] {{ border-right: 3px solid {NAVY}; }}
button[data-baseweb="tab"] p {{ font-weight: 600; font-size: 1rem; }}
</style>
""", unsafe_allow_html=True)


def nova_chart(fig, height=420):
    """Same look for every chart: Villanova navy titles, light grid, legend on top."""
    fig.update_layout(template="plotly_white", height=height, font=dict(color="#14213D"),
                      title_font=dict(family="Garamond, Georgia, serif", size=20, color=NAVY),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
                      margin=dict(t=90, l=10, r=10, b=10))
    fig.update_xaxes(gridcolor="#E6ECF5")
    fig.update_yaxes(gridcolor="#E6ECF5")
    return fig


# ---------- small formatting helpers ----------
def money(x: float) -> str:
    """$1,234 or -$1,041 (minus sign BEFORE the dollar sign)."""
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def pct(x: float, signed: bool = True) -> str:
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def pts(x: float) -> str:
    """A difference in returns, in percentage points, e.g. -4.1 pts."""
    return f"{x * 100:+.1f} pts"


def ci_text(lo: float, hi: float) -> str:
    return "n/a" if pd.isna(lo) else f"{lo * 100:+.1f} / {hi * 100:+.1f}"


def verdict(lo: float, hi: float) -> str:
    if pd.isna(lo):
        return "not enough data"
    if hi < 0:
        return "significantly below zero"
    if lo > 0:
        return "significantly above zero"
    return "not significantly different from zero"


# ---------- data (prices remembered for 6 hours) ----------
@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading prices...")
def load_prices(tickers: tuple, live: bool):
    return m.get_prices(list(tickers), m.PRICE_START, date.today().isoformat(), live=live)


all_trades = m.load_trades()
tickers = tuple(sorted(set(all_trades["ticker"]) | {m.BENCH}))


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Scoring the picks...")
def scored(live: bool, horizon_days, analysts: tuple):
    """Results for one set of filters, remembered so switching tabs and sliders is instant."""
    prices, _ = load_prices(tickers, live)
    trades = all_trades[all_trades["guest"].isin(analysts)]
    r = m.mention_returns(trades, prices, horizon_days)
    return r, dict(r.attrs["skipped"])


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Building the long-term views...")
def long_term(live: bool, analysts: tuple):
    prices, _ = load_prices(tickers, live)
    trades = all_trades[all_trades["guest"].isin(analysts)]
    return m.holding_curve(trades, prices), m.portfolio_curve(trades, prices)


# ---------- sidebar ----------
st.sidebar.markdown(f"<h2 style='margin-top:0'>Settings</h2>", unsafe_allow_html=True)
live = st.sidebar.toggle("Try live prices (Yahoo Finance)", value=False,
                         help="About 300 tickers: the download is slow. Falls back to the snapshot if it fails.")
horizon_labels = list(m.HORIZONS.keys())
horizon_label = st.sidebar.selectbox("Holding period", horizon_labels,
                                     index=horizon_labels.index("12 months (252 trading days)"))
horizon_days = m.HORIZONS[horizon_label]
horizon_short = horizon_label.split(" (")[0]
analysts_all = sorted(all_trades["guest"].unique())
analysts = st.sidebar.multiselect("Analysts to include", analysts_all, default=analysts_all)
st.sidebar.caption("Beta = how much a stock moves when the market moves 1%. "
                   "Risk-adjusted excess compares each pick with beta x SPY instead of plain SPY.")

prices, source = load_prices(tickers, live)
last_price_date = pd.to_datetime(prices["date"]).max().date()

# ---------- title and captions ----------
st.markdown("""<div class="nova-banner"><h1>Do CNBC's Final Trades beat the market?</h1>
<p>Every 2025 Halftime Report pick, scored over the long run against SPY, with and without adjusting for risk.</p></div>""",
            unsafe_allow_html=True)
st.caption(f"\\$1,000 per mention, bought at the episode-day close and compared with SPY over the same dates. "
           f"Prices: **{source}**, last price date **{last_price_date}**.")

trades = all_trades[all_trades["guest"].isin(analysts)]
if trades.empty:
    st.warning("No analysts selected. Pick at least one analyst in the sidebar.")
    st.stop()

r, skipped = scored(live, horizon_days, tuple(analysts))
s = m.summary(r)
st.caption(f"**{s['mentions']} of {len(trades)} mentions included** for {horizon_label.lower()}. "
           f"Skipped: {skipped['too_recent']} not held long enough yet (picked too recently), "
           f"{skipped['missing_price']} with no price on the buy or sell date (acquired, delisted or not in the data).")

if s["mentions"] == 0:
    st.warning("No mentions have results for these filters. Try a shorter holding period or more analysts.")
    st.stop()

# ---------- KPI cards ----------
st.markdown(f'<div class="nova-section">Scorecard · {horizon_short}</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mentions included", f"{s['mentions']:,}")
c2.metric("Average return", pct(s["avg_return"]), f"{pts(s['avg_excess'])} vs SPY")
c3.metric("Share that beat SPY", pct(s["hit_rate"], signed=False))
c4.metric("Total P&L ($1,000 each)", money(s["pnl"]))

st.markdown('<div class="nova-section">Risk and confidence</div>', unsafe_allow_html=True)
def sub(col, text):
    col.markdown(f'<div class="nova-sub">{text}</div>', unsafe_allow_html=True)


k1, k2, k3, k4 = st.columns(4)
k1.metric("Average beta", f"{s['avg_beta']:.2f}",
          help="1.00 = moves with the market. Above 1 = riskier than SPY, below 1 = calmer.")
sub(k1, "1.00 = same risk as SPY")
k2.metric("Risk-adjusted excess", pts(s["avg_risk_adj_excess"]),
          help="Return minus beta x SPY's return: what the pick earned beyond its market risk.")
sub(k2, f"{pct(s['risk_adj_hit_rate'], signed=False)} beat beta-matched SPY")
k3.metric("95% CI of excess (pts)", ci_text(s["excess_ci_low"], s["excess_ci_high"]),
          help="Range that likely holds the true average excess vs SPY. Clustered by episode month.")
sub(k3, f"low / high · p = {s['excess_p_value']:.3f}")
v = verdict(s["excess_ci_low"], s["excess_ci_high"])
k4.metric("Is the gap real?", "Yes" if v.startswith("significantly") else "Not proven")
sub(k4, v + ("" if v.startswith("significantly") else " (could be luck)"))

# ---------- tabs ----------
tab_hold, tab_follow, tab_analysts, tab_mentions, tab_method = st.tabs(
    ["Holding period", "Follow the picks", "Analysts", "Mentions", "Method"])
hc, pc = long_term(live, tuple(analysts))

# 1) Holding period
with tab_hold:
    if hc.empty or hc["mentions"].iloc[0] == 0:
        st.warning("No mentions with these analysts have been held for 12 months yet.")
    else:
        last = hc.iloc[-1]
        trend = "trail" if (hc["avg_excess"] < 0).all() else ("beat" if (hc["avg_excess"] > 0).all() else "mixed")
        title = (f"Picks {trend} SPY at every holding period" if trend != "mixed"
                 else "Picks vs SPY change sign across holding periods")
        title += f": {pts(last['avg_excess'])} after {int(last['months'])} months"
        long = hc.melt(id_vars="months", value_vars=["avg_return", "avg_spy_return"],
                       var_name="series", value_name="avg")
        long["series"] = long["series"].map({"avg_return": "Picks", "avg_spy_return": "SPY"})
        fig = px.line(long, x="months", y="avg", color="series", markers=True, title=title,
                      color_discrete_map={"Picks": NAVY, "SPY": LIGHT_BLUE},
                      labels={"months": "Months held", "avg": "Average return"})
        fig.update_traces(line_width=3, marker_size=9)
        fig.update_layout(yaxis_tickformat=".0%", xaxis=dict(tickvals=hc["months"].tolist()))
        st.plotly_chart(nova_chart(fig))

        # Excess and risk-adjusted excess with 95% confidence intervals
        n_sig = int((hc["excess_ci_high"] < 0).sum() + (hc["excess_ci_low"] > 0).sum())
        title2 = (f"Gap vs SPY with 95% confidence intervals: significant at {n_sig} of {len(hc)} holding periods")
        fig2 = go.Figure()
        for col, lo, hi, name, color, shift in [
                ("avg_excess", "excess_ci_low", "excess_ci_high", "Excess vs SPY", NAVY, -0.15),
                ("avg_risk_adj_excess", "risk_adj_ci_low", "risk_adj_ci_high", "Risk-adjusted (vs beta x SPY)", GOLD, 0.15)]:
            fig2.add_trace(go.Scatter(
                x=hc["months"] + shift, y=hc[col], mode="markers+lines", name=name,
                line=dict(color=color, width=2), marker=dict(size=10, color=color),
                error_y=dict(type="data", symmetric=False, array=hc[hi] - hc[col], arrayminus=hc[col] - hc[lo],
                             color=color, thickness=2, width=6),
                hovertemplate="%{y:+.1%}<extra>" + name + "</extra>"))
        fig2.add_hline(y=0, line_dash="dash", line_color=GRAY)
        fig2.update_layout(title=title2, yaxis_tickformat="+.0%", xaxis=dict(tickvals=hc["months"].tolist(),
                           title="Months held"), yaxis_title="Average gap")
        st.plotly_chart(nova_chart(fig2))
        st.caption(f"Uses the same **{int(hc['mentions'].iloc[0])} mentions** at every point: only picks already held for "
                   "12 months, so the curve shows the effect of holding longer, not a changing set of picks. "
                   "A bar that crosses the dashed zero line means the gap could be luck.")
        show = hc[["months", "trading_days", "mentions", "avg_return", "avg_spy_return", "avg_excess",
                   "excess_ci_low", "excess_ci_high", "avg_beta", "avg_risk_adj_excess", "hit_rate", "pnl"]].copy()
        for col in ["avg_return", "avg_spy_return", "avg_excess", "excess_ci_low", "excess_ci_high",
                    "avg_risk_adj_excess", "hit_rate"]:
            show[col] = show[col] * 100
        st.dataframe(show, hide_index=True, column_config={
            "months": "Months", "trading_days": "Trading days", "mentions": "Mentions",
            "avg_return": st.column_config.NumberColumn("Avg return", format="%.2f%%"),
            "avg_spy_return": st.column_config.NumberColumn("Avg SPY return", format="%.2f%%"),
            "avg_excess": st.column_config.NumberColumn("Avg excess", format="%.2f%%"),
            "excess_ci_low": st.column_config.NumberColumn("CI low", format="%.2f%%"),
            "excess_ci_high": st.column_config.NumberColumn("CI high", format="%.2f%%"),
            "avg_beta": st.column_config.NumberColumn("Avg beta", format="%.2f"),
            "avg_risk_adj_excess": st.column_config.NumberColumn("Risk-adj excess", format="%.2f%%"),
            "hit_rate": st.column_config.NumberColumn("Beat SPY", format="%.1f%%"),
            "pnl": st.column_config.NumberColumn("Total P&L", format="dollar"),
        })

# 2) Follow the picks
with tab_follow:
    if pc.empty:
        st.warning("None of these mentions has a price on its entry day.")
    else:
        end = pc.iloc[-1]
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Invested", money(end["invested"]))
        sub(f1, f"{int(end['invested'] / m.STAKE)} picks x \\$1,000")
        f2.metric("Picks portfolio", money(end["picks_value"]), pct(end["picks_value"] / end["invested"] - 1))
        f3.metric("Same dollars in SPY", money(end["spy_value"]), pct(end["spy_value"] / end["invested"] - 1))
        f4.metric("Beta-matched SPY", money(end["spy_beta_value"]), pct(end["spy_beta_value"] / end["invested"] - 1),
                  help="Each $1,000 grows by the pick's beta x SPY's return: the same market risk as the picks.")
        gap = end["picks_value"] - end["spy_value"]
        title = (f"Following every pick: {money(end['picks_value'])} vs {money(end['spy_value'])} in SPY "
                 f"({'ahead by' if gap >= 0 else 'behind by'} {money(abs(gap))}) on {end['date'].date()}")
        long = pc.melt(id_vars="date", value_vars=["picks_value", "spy_value", "spy_beta_value", "invested"],
                       var_name="series", value_name="value")
        names = {"picks_value": "Picks portfolio", "spy_value": "SPY", "spy_beta_value": "Beta-matched SPY",
                 "invested": "Dollars invested"}
        long["series"] = long["series"].map(names)
        fig = px.line(long, x="date", y="value", color="series", title=title,
                      color_discrete_map={"Picks portfolio": NAVY, "SPY": LIGHT_BLUE,
                                          "Beta-matched SPY": GOLD, "Dollars invested": GRAY},
                      labels={"date": "", "value": "Value ($)"})
        fig.update_traces(line_width=2.5)
        fig.for_each_trace(lambda tr: tr.update(line_dash="dot") if tr.name == "Dollars invested" else None)
        fig.update_layout(yaxis_tickprefix="$", yaxis_tickformat=",.0f")
        st.plotly_chart(nova_chart(fig, height=460))
        st.caption("Each pick is bought at its entry close and never sold; a ticker that stops trading keeps its "
                   "last price. Mentions with no price on their entry day are left out.")

# 3) Analysts
with tab_analysts:
    a1, a2 = st.columns([1, 1])
    min_n = a1.slider("Minimum number of mentions", 1, 30, 5)
    measure = a2.radio("Measure", ["Excess vs SPY", "Risk-adjusted excess"], horizontal=True)
    col, lo_c, hi_c = (("avg_excess", "excess_ci_low", "excess_ci_high") if measure == "Excess vs SPY"
                       else ("avg_risk_adj_excess", "risk_adj_ci_low", "risk_adj_ci_high"))
    by = pd.DataFrame([{"analyst": name, **m.summary(g)} for name, g in r.groupby("guest")])
    by = by[by["mentions"] >= min_n].sort_values(col)
    if by.empty:
        st.info(f"No analyst has at least {min_n} mentions with results. Lower the slider.")
    else:
        n_beat = int((by[col] > 0).sum())
        n_sig_up = int((by[lo_c] > 0).sum())
        title = (f"{n_beat} of {len(by)} analysts beat {'SPY' if col == 'avg_excess' else 'beta-matched SPY'} on average; "
                 f"{n_sig_up} with a 95% CI above zero ({horizon_short}, {min_n}+ mentions)")
        colors = [NAVY if v > 0 else GOLD for v in by[col]]
        err_hi = (by[hi_c] - by[col]).fillna(0)
        err_lo = (by[col] - by[lo_c]).fillna(0)
        fig = go.Figure(go.Bar(
            x=by[col], y=by["analyst"], orientation="h", marker_color=colors,
            error_x=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color="#5B6680", thickness=1.5),
            customdata=by[["mentions", lo_c, hi_c]],
            hovertemplate="%{y}<br>Average %{x:+.1%}<br>95% CI %{customdata[1]:+.1%} to %{customdata[2]:+.1%}"
                          "<br>%{customdata[0]} mentions<extra></extra>"))
        fig.add_vline(x=0, line_color=GRAY)
        fig.update_layout(title=title, xaxis_tickformat="+.0%", xaxis_title=f"Average {measure[0].lower() + measure[1:]}")
        st.plotly_chart(nova_chart(fig, height=max(380, 30 * len(by) + 140)))
        st.caption("Whiskers are 95% confidence intervals clustered by episode month. Analysts with few mentions "
                   "(or all picks in one month) have huge or missing intervals: little evidence either way.")
        show = by.sort_values(col, ascending=False)[["analyst", "mentions", "avg_return", "avg_excess", "excess_ci_low",
                                                     "excess_ci_high", "avg_beta", "avg_risk_adj_excess", "hit_rate", "pnl"]].copy()
        for c in ["avg_return", "avg_excess", "excess_ci_low", "excess_ci_high", "avg_risk_adj_excess", "hit_rate"]:
            show[c] = show[c] * 100
        st.dataframe(show, hide_index=True, column_config={
            "analyst": "Analyst", "mentions": st.column_config.NumberColumn("Mentions", format="%d"),
            "avg_return": st.column_config.NumberColumn("Avg return", format="%.2f%%"),
            "avg_excess": st.column_config.NumberColumn("Avg excess", format="%.2f%%"),
            "excess_ci_low": st.column_config.NumberColumn("CI low", format="%.2f%%"),
            "excess_ci_high": st.column_config.NumberColumn("CI high", format="%.2f%%"),
            "avg_beta": st.column_config.NumberColumn("Avg beta", format="%.2f"),
            "avg_risk_adj_excess": st.column_config.NumberColumn("Risk-adj excess", format="%.2f%%"),
            "hit_rate": st.column_config.NumberColumn("Beat SPY", format="%.1f%%"),
            "pnl": st.column_config.NumberColumn("Total P&L", format="dollar"),
        })

# 4) Mentions
with tab_mentions:
    title = (f"{pct(s['hit_rate'], signed=False)} of picks beat SPY; "
             f"median excess {pts(r['excess'].median())}, median risk-adjusted {pts(r['risk_adj_excess'].median())} "
             f"({horizon_short})")
    hist = r.melt(value_vars=["excess", "risk_adj_excess"], var_name="measure", value_name="value")
    hist["measure"] = hist["measure"].map({"excess": "Excess vs SPY", "risk_adj_excess": "Risk-adjusted excess"})
    fig = px.histogram(hist, x="value", color="measure", nbins=60, barmode="overlay", opacity=0.6, title=title,
                       color_discrete_map={"Excess vs SPY": NAVY, "Risk-adjusted excess": LIGHT_BLUE},
                       labels={"value": "Return gap per mention"})
    fig.add_vline(x=0, line_dash="dash", line_color="black")
    fig.update_layout(xaxis_tickformat="+.0%", yaxis_title="Mentions")
    st.plotly_chart(nova_chart(fig))

    cols = ["episode_date", "guest", "ticker", "company", "entry_date", "exit_date",
            "return", "spy_return", "excess", "beta", "risk_adj_excess", "pnl", "beat_spy"]
    fmt = {
        "episode_date": st.column_config.DateColumn("Episode", format="YYYY-MM-DD"),
        "entry_date": st.column_config.DateColumn("Bought", format="YYYY-MM-DD"),
        "exit_date": st.column_config.DateColumn("Sold", format="YYYY-MM-DD"),
        "guest": "Analyst", "ticker": "Ticker", "company": "Company",
        "return": st.column_config.NumberColumn("Return", format="%.1f%%"),
        "spy_return": st.column_config.NumberColumn("SPY return", format="%.1f%%"),
        "excess": st.column_config.NumberColumn("Excess", format="%.1f%%"),
        "beta": st.column_config.NumberColumn("Beta", format="%.2f"),
        "risk_adj_excess": st.column_config.NumberColumn("Risk-adj excess", format="%.1f%%"),
        "pnl": st.column_config.NumberColumn("P&L", format="dollar"),
        "beat_spy": "Beat SPY",
    }

    def as_pct(df):
        out = df[cols].copy()
        for c in ["return", "spy_return", "excess", "risk_adj_excess"]:
            out[c] = out[c] * 100
        return out

    st.markdown('<div class="nova-section">Best 10 (excess vs SPY)</div>', unsafe_allow_html=True)
    st.dataframe(as_pct(r.nlargest(10, "excess")), hide_index=True, column_config=fmt)
    st.markdown('<div class="nova-section">Worst 10 (excess vs SPY)</div>', unsafe_allow_html=True)
    st.dataframe(as_pct(r.nsmallest(10, "excess")), hide_index=True, column_config=fmt)

    with st.expander(f"All mentions ({len(r)})"):
        st.dataframe(as_pct(r.sort_values("episode_date")), hide_index=True, column_config=fmt)
        st.download_button("Download CSV", r.to_csv(index=False).encode("utf-8"),
                           file_name=f"final_trades_{horizon_days or 'latest'}d.csv", mime="text/csv")

# 5) Method
with tab_method:
    st.markdown(f"""
### How the numbers are built
- **Return:** \\$1,000 bought at the close on the episode date (or the next trading day), sold after the holding
  period in *trading days* (rows of price data) or at the latest close.
- **Excess vs SPY:** pick return minus SPY's return over the same two dates.
- **Beta:** slope of the stock's daily returns on SPY's daily returns over every day in the price data
  (Excel: `=SLOPE(stock returns, SPY returns)`). Beta 1.5 means the stock tends to move 1.5% when SPY moves 1%.
- **Risk-adjusted excess:** pick return minus beta x SPY's return (Jensen's alpha style, risk-free rate ignored).
  A beta-2 stock *should* rise about twice as much as SPY in a rising market, so beating plain SPY isn't automatically skill.
- **95% confidence interval:** a range that likely contains the true average gap. Picks from the same month ride the
  same market moves, so they are not independent; the interval is **clustered by episode month** (a t-interval
  with months - 1 degrees of freedom). If the interval includes zero, the gap could be luck.

### Limits
- Betas are measured over the whole period, including after each pick (fine for scoring the past, not for prediction).
- Holding periods overlap across months, so even the clustered interval may be a bit too narrow.
- No trading costs or taxes; prices are adjusted for dividends and splits.
""")

st.info("Educational analysis, not investment advice.")
