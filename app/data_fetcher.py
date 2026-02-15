"""
Data Fetcher Module
Handles fetching live and historical stock data from yfinance
Features: Caching, batch processing, error handling, performance optimization
"""

import logging
import pandas as pd
import yfinance as yf
from typing import Optional, List, Dict
from datetime import datetime, timedelta
from pathlib import Path
import json

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


class DataFetcher:
    """Fetch stock data from Yahoo Finance (yfinance)"""

    def __init__(self, lookback_days: int = 500, cache_dir: str = "cache"):
        """
        Initialize DataFetcher
        
        Args:
            lookback_days: Number of days of historical data to fetch
            cache_dir: Directory to store cached data
        """
        self.lookback_days = lookback_days
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Cache expiration time in hours
        self.cache_expiry_hours = 4
        
        logger.info(f"DataFetcher initialized: lookback_days={lookback_days}, cache_dir={cache_dir}")

    def _get_cache_path(self, symbol: str) -> Path:
        """Get cache file path for a symbol"""
        return self.cache_dir / f"{symbol.replace('.', '_')}.json"

    def _is_cache_valid(self, cache_path: Path) -> bool:
        """Check if cache file is still valid"""
        if not cache_path.exists():
            return False
        
        file_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        return file_age < timedelta(hours=self.cache_expiry_hours)

    def _save_to_cache(self, symbol: str, df: pd.DataFrame) -> None:
        """Save dataframe to cache"""
        try:
            cache_path = self._get_cache_path(symbol)
            df.to_json(cache_path)
            logger.debug(f"Data cached for {symbol}")
        except Exception as e:
            logger.warning(f"Failed to cache data for {symbol}: {str(e)}")

    def _load_from_cache(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load dataframe from cache if valid"""
        cache_path = self._get_cache_path(symbol)
        
        if self._is_cache_valid(cache_path):
            try:
                df = pd.read_json(cache_path)
                logger.debug(f"Loaded {symbol} from cache")
                return df
            except Exception as e:
                logger.warning(f"Failed to load cache for {symbol}: {str(e)}")
        
        return None

    @PerformanceLogger.log_performance
    def fetch_historical_data(
        self,
        symbol: str,
        timeframe: str = "1d",
        lookback_days: Optional[int] = None,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch historical stock data with caching
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE.NS')
            timeframe: Timeframe for candles (e.g., '1d', '1h')
            lookback_days: Override default lookback period
            use_cache: Use cached data if available
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Try to load from cache first
            if use_cache:
                cached_df = self._load_from_cache(symbol)
                if cached_df is not None:
                    metrics.record_metric(f"cache_hits", 1)
                    return cached_df
                else:
                    metrics.record_metric(f"cache_misses", 1)

            lookback = lookback_days or self.lookback_days
            end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback)

            logger.info(f"Fetching {symbol} data from {start_date.date()} to {end_date.date()}")
            
            # Fetch data with error handling
            df = yf.download(
                symbol,
                start=start_date,
                end=end_date,
                interval=timeframe,
                progress=False
            )

            if df.empty:
                logger.error(f"No data fetched for {symbol}")
                metrics.record_metric(f"fetch_failures", 1)
                return pd.DataFrame()

            # FIX: Handle MultiIndex columns from yfinance
            # If columns is a MultiIndex, flatten it
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            # Rename columns to lowercase for consistency
            df.columns = [str(col).lower() for col in df.columns]

            # Ensure proper data types
            df.index = pd.to_datetime(df.index)
            df = df.astype({
                'open': 'float64',
                'high': 'float64',
                'low': 'float64',
                'close': 'float64',
                'volume': 'int64'
            })

            # Cache the data
            if use_cache:
                self._save_to_cache(symbol, df)

            logger.info(f"Successfully fetched {len(df)} candles for {symbol}")
            metrics.record_metric(f"fetch_success", len(df))
            return df

        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            metrics.record_metric(f"fetch_errors", 1)
            return pd.DataFrame()

    def fetch_latest_price(self, symbol: str) -> Optional[float]:
        """
        Fetch the latest closing price
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Latest closing price or None
        """
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="1d")
            
            if hist.empty:
                logger.warning(f"No data available for {symbol}")
                return None

            latest_price = hist['Close'].iloc[-1]
            logger.debug(f"Latest price for {symbol}: {latest_price}")
            return float(latest_price)

        except Exception as e:
            logger.error(f"Error fetching latest price for {symbol}: {str(e)}")
            return None

    def fetch_multiple_symbols(
        self,
        symbols: List[str],
        timeframe: str = "1d"
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch historical data for multiple symbols with batch processing
        
        Args:
            symbols: List of stock symbols
            timeframe: Timeframe for candles
            
        Returns:
            Dictionary with symbol as key and DataFrame as value
        """
        data = {}
        successful = 0
        failed = 0

        logger.info(f"Starting batch fetch for {len(symbols)} symbols")
        
        for i, symbol in enumerate(symbols, 1):
            try:
                logger.debug(f"Fetching {symbol} ({i}/{len(symbols)})")
                df = self.fetch_historical_data(symbol, timeframe)
                
                if not df.empty:
                    data[symbol] = df
                    successful += 1
                else:
                    failed += 1
                    logger.warning(f"Empty data for {symbol}")
            
            except Exception as e:
                failed += 1
                logger.error(f"Failed to fetch {symbol}: {str(e)}")

        logger.info(f"Batch fetch complete: {successful} succeeded, {failed} failed")
        metrics.record_metric(f"batch_fetch_success", successful)
        metrics.record_metric(f"batch_fetch_failures", failed)
        
        return data

    def get_real_time_data(self, symbol: str) -> Optional[dict]:
        """
        Get real-time data for a symbol (latest OHLCV)
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with latest OHLCV data or None
        """
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="5d")  # Fetch last 5 days for latest data

            if hist.empty:
                logger.warning(f"No real-time data for {symbol}")
                return None

            latest = hist.iloc[-1]
            
            data = {
                "symbol": symbol,
                "timestamp": hist.index[-1],
                "open": float(latest['Open']),
                "high": float(latest['High']),
                "low": float(latest['Low']),
                "close": float(latest['Close']),
                "volume": int(latest['Volume']),
            }

            logger.debug(f"Real-time data for {symbol}: Close={data['close']}, Volume={data['volume']}")
            return data

        except Exception as e:
            logger.error(f"Error fetching real-time data for {symbol}: {str(e)}")
            return None

    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate fetched data quality
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if data is valid, False otherwise
        """
        try:
            if df.empty:
                logger.warning("DataFrame is empty")
                return False

            required_columns = ['open', 'high', 'low', 'close', 'volume']
            missing_columns = [col for col in required_columns if col not in df.columns]

            if missing_columns:
                logger.error(f"Missing columns: {missing_columns}")
                return False

            # Check for NaN values
            if df[required_columns].isnull().any().any():
                logger.warning("DataFrame contains NaN values - dropping affected rows")
                df.dropna(subset=required_columns, inplace=True)
                if df.empty:
                    logger.error("All rows dropped after removing NaN values")
                    return False

            # Check if prices are positive
            if (df[['open', 'high', 'low', 'close']] <= 0).any().any():
                logger.error("DataFrame contains non-positive price values")
                return False

            logger.info("Data validation successful")
            return True

        except Exception as e:
            logger.error(f"Error validating data: {str(e)}")
            return False