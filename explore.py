"""ICE 14 Task 2: a first look at the Final Trades data."""
from market import load_trades, load_snapshot

trades = load_trades()
prices = load_snapshot()

print("Mentions:          ", len(trades))
print("Different tickers: ", trades["ticker"].nunique())
print("Different analysts:", trades["guest"].nunique())
print("Episode dates:     ", trades["episode_date"].min().date(), "to", trades["episode_date"].max().date())
print("Price dates:       ", prices["date"].min().date(), "to", prices["date"].max().date())

print("\nTop 5 most-mentioned tickers:")
print(trades["ticker"].value_counts().head(5).to_string())

print("\nTop 5 analysts by mentions:")
print(trades["guest"].value_counts().head(5).to_string())
