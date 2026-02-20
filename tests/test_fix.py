#!/usr/bin/env python
"""Quick test to verify data fetcher fix"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from app.data_fetcher import DataFetcher

print("Testing DataFetcher fix...")
try:
    fetcher = DataFetcher()
    df = fetcher.fetch_historical_data('RELIANCE.NS', lookback_days=30)
    
    if df.empty:
        print("ERROR: DataFrame is empty")
    else:
        print(f"SUCCESS: Fetched {len(df)} rows")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Data types:\n{df.dtypes}")
        
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
