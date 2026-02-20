#!/usr/bin/env python
"""Test data fetcher"""
from app.data_fetcher import DataFetcher

print("Testing fresh data fetch from yfinance...")
df = DataFetcher().fetch_historical_data('RELIANCE.NS', use_cache=False)
print(f"Fetched rows: {len(df)}")
if len(df) > 0:
    print(f"Columns: {df.columns.tolist()}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
else:
    print("ERROR: No data fetched")
