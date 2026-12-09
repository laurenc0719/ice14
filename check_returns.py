"""ICE 14 Tasks 3 and 4 (+ risk adjustment and confidence intervals): check the numbers from market.py."""
import pandas as pd
import market as m

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

trades = m.load_trades()
prices, source = m.get_prices(list(trades["ticker"]) + [m.BENCH], m.PRICE_START, None, live=False)
print(f"Prices from: {source}, last price date {prices['date'].max().date()}")
print(f"Total mentions: {len(trades)}\n")

# Task 3: summary at each holding period
for label, days in m.HORIZONS.items():
    r = m.mention_returns(trades, prices, days)
    s = m.summary(r)
    skipped = r.attrs["skipped"]
    print(f"== {label} (horizon_days={days}) ==")
    print(f"  included {s['mentions']} of {len(trades)}, skipped {len(trades) - s['mentions']} "
          f"(too recent: {skipped['too_recent']}, missing price: {skipped['missing_price']})")
    print(f"  avg return {s['avg_return']:+.2%} | avg SPY {s['avg_spy_return']:+.2%} | "
          f"avg excess {s['avg_excess']:+.2%} | beat SPY {s['hit_rate']:.1%} | total P&L ${s['pnl']:,.0f}")
    print(f"  avg beta {s['avg_beta']:.2f} | risk-adj excess {s['avg_risk_adj_excess']:+.2%} | "
          f"beat beta-matched SPY {s['risk_adj_hit_rate']:.1%}")
    print(f"  95% CI excess [{s['excess_ci_low']:+.2%}, {s['excess_ci_high']:+.2%}] p={s['excess_p_value']:.3f} | "
          f"risk-adj [{s['risk_adj_ci_low']:+.2%}, {s['risk_adj_ci_high']:+.2%}] p={s['risk_adj_p_value']:.3f} "
          f"({int(s['ci_groups'])} episode months)")
    naive = m.mean_ci(r["excess"])
    print(f"  (naive CI treating every pick as independent: [{naive['low']:+.2%}, {naive['high']:+.2%}])")
    print()

# Task 3: the two mentions to verify by hand in Excel (126 trading days)
r126 = m.mention_returns(trades, prices, 126)
picks = [("SBUX", "2025-01-02"), ("NVDA", "2025-03-12")]
print("== 126-day rows for the hand check ==")
for ticker, date in picks:
    row = r126[(r126["ticker"] == ticker) & (r126["episode_date"] == pd.Timestamp(date))]
    print(row[["mention_id", "ticker", "episode_date", "entry_date", "exit_date", "trading_days",
               "return", "spy_return", "excess", "pnl", "beat_spy", "beta", "risk_adj_excess"]].to_string(index=False))
    print()

# Task 4: holding-period curve (same mentions at every point)
print("== Holding-period curve ==")
cols = ["months", "trading_days", "mentions", "avg_return", "avg_spy_return", "avg_excess", "hit_rate", "pnl",
        "avg_beta", "avg_risk_adj_excess", "excess_ci_low", "excess_ci_high"]
print(m.holding_curve(trades, prices)[cols].to_string(index=False))
print()

# Task 4: follow the picks
pc = m.portfolio_curve(trades, prices)
print("== Follow the picks: first and last rows ==")
print(pc.head(1).to_string(index=False))
print(pc.tail(1).to_string(index=False, header=False))
