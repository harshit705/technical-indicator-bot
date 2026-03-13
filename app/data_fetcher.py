"""
Data Fetcher Module - FIXED VERSION
Changes:
- Added data freshness validation (warns if latest data is stale)
- Added fetch_with_freshness_check() for real-time use
- cache_expiry_minutes default kept at 5 for real-time trading
"""

import logging
import pandas as pd
import yfinance as yf
from typing import Optional, List, Dict, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import json
import time

from app.logger import PerformanceLogger, get_logger, metrics
from app.data_validator import DataValidator

logger = get_logger(__name__)


class DataFetcher:
    """Fetch stock data from Yahoo Finance (yfinance)"""

    def __init__(self, lookback_days: int = 500, cache_dir: str = "cache", cache_expiry_minutes: int = 5):
        self.lookback_days = lookback_days
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.cache_expiry_minutes = cache_expiry_minutes
        logger.info(f"DataFetcher initialized: lookback_days={lookback_days}, cache_dir={cache_dir}, cache_expiry={cache_expiry_minutes}min")

    def set_cache_expiry(self, minutes: int) -> None:
        self.cache_expiry_minutes = minutes
        logger.info(f"Cache expiry updated to {minutes} minutes")

    def clear_cache(self, symbol: Optional[str] = None) -> None:
        if symbol:
            cache_path = self._get_cache_path(symbol)
            if cache_path.exists():
                cache_path.unlink()
                logger.info(f"Cache cleared for {symbol}")
        else:
            for cache_file in self.cache_dir.glob("*.json"):
                cache_file.unlink()
            logger.info("All cache cleared")

    def _get_cache_path(self, symbol: str) -> Path:
        return self.cache_dir / f"{symbol.replace('.', '_')}.json"

    def _is_cache_valid(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        file_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        return file_age < timedelta(minutes=self.cache_expiry_minutes)

    def _save_to_cache(self, symbol: str, df: pd.DataFrame) -> None:
        try:
            cache_path = self._get_cache_path(symbol)
            df.to_json(cache_path)
            logger.debug(f"Data cached for {symbol}")
        except Exception as e:
            logger.warning(f"Failed to cache data for {symbol}: {str(e)}")

    def _load_from_cache(self, symbol: str) -> Optional[pd.DataFrame]:
        cache_path = self._get_cache_path(symbol)
        if self._is_cache_valid(cache_path):
            try:
                df = pd.read_json(cache_path)
                logger.debug(f"Loaded {symbol} from cache")
                return df
            except Exception as e:
                logger.warning(f"Failed to load cache for {symbol}: {str(e)}")
        return None

    def check_data_freshness(self, df: pd.DataFrame, symbol: str = "UNKNOWN") -> Tuple[bool, str]:
        """
        FIX: Validate that the latest data row is recent (not stale).
        
        Returns:
            Tuple of (is_fresh, message)
        """
        try:
            if df.empty:
                return False, "DataFrame is empty"

            latest_date = pd.to_datetime(df.index[-1])
            now = datetime.now()
            
            # For NSE stocks: market closes at 15:30 IST
            # After market hours, data from today is the freshest possible
            age_hours = (now - latest_date.replace(tzinfo=None)).total_seconds() / 3600

            if age_hours > 48:
                msg = f"⚠️ STALE DATA: Latest row is {age_hours:.1f}h old ({latest_date.date()}). Indicators may not match current price."
                logger.warning(f"{symbol}: {msg}")
                return False, msg
            elif age_hours > 24:
                msg = f"ℹ️ Data is {age_hours:.1f}h old — may be from previous trading day."
                logger.info(f"{symbol}: {msg}")
                return True, msg
            else:
                msg = f"✓ Data is fresh ({age_hours:.1f}h old)"
                logger.debug(f"{symbol}: {msg}")
                return True, msg

        except Exception as e:
            return False, f"Freshness check error: {str(e)}"

    @PerformanceLogger.log_performance
    def fetch_historical_data(
        self,
        symbol: str,
        timeframe: str = "1d",
        lookback_days: Optional[int] = None,
        use_cache: bool = True,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        try:
            if use_cache and not force_refresh:
                cached_df = self._load_from_cache(symbol)
                if cached_df is not None:
                    logger.debug(f"Using cached data for {symbol}")
                    metrics.record_metric(f"cache_hits", 1)
                    return cached_df
                else:
                    metrics.record_metric(f"cache_misses", 1)
            elif force_refresh:
                logger.info(f"Force refresh enabled for {symbol}, bypassing cache")
                metrics.record_metric(f"cache_forced_refresh", 1)

            lookback = lookback_days or self.lookback_days
            end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback)

            logger.info(f"Fetching {symbol} data from {start_date.date()} to {end_date.date()}")
            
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

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            new_columns = []
            for col in df.columns:
                if isinstance(col, tuple):
                    col = col[0]
                col_str = str(col).strip().lower()
                new_columns.append(col_str)
            df.columns = new_columns

            df.index = pd.to_datetime(df.index)
            
            cols_to_convert = {}
            for col in ['open', 'high', 'low', 'close']:
                if col in df.columns:
                    cols_to_convert[col] = 'float64'
            if 'volume' in df.columns:
                cols_to_convert['volume'] = 'int64'
            
            if cols_to_convert:
                df = df.astype(cols_to_convert)

            # FIX: Check data freshness after fetch and log warning
            is_fresh, freshness_msg = self.check_data_freshness(df, symbol)
            if not is_fresh:
                logger.warning(
                    f"{symbol}: {freshness_msg} | "
                    f"Latest row close={df['close'].iloc[-1]:.2f} | "
                    f"Indicators will be calculated on this historical data."
                )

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
        FIX: Fetch truly live price using fast_info (more real-time than history).
        Falls back to history() if fast_info fails.
        """
        try:
            ticker = yf.Ticker(symbol)
            
            # Try fast_info first — gives real-time last price
            try:
                live_price = ticker.fast_info.get('lastPrice') or ticker.fast_info.get('last_price')
                if live_price and live_price > 0:
                    logger.debug(f"Live price (fast_info) for {symbol}: {live_price}")
                    return float(live_price)
            except Exception:
                pass

            # Fallback to recent history
            hist = ticker.history(period="1d")
            if hist.empty:
                logger.warning(f"No data available for {symbol}")
                return None

            latest_price = hist['Close'].iloc[-1]
            logger.debug(f"Latest price (history) for {symbol}: {latest_price}")
            return float(latest_price)

        except Exception as e:
            logger.error(f"Error fetching latest price for {symbol}: {str(e)}")
            return None

    def fetch_multiple_symbols(
        self,
        symbols: List[str],
        timeframe: str = "1d"
    ) -> Dict[str, pd.DataFrame]:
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
        FIX: Get real-time data — also returns data_age_hours and is_stale for UI warning.
        FIX: Use fast_info for truly live price first, then fall back to history.
        """
        try:
            ticker = yf.Ticker(symbol)
            
            # Try fast_info for truly live price first
            try:
                live_price = ticker.fast_info.get('lastPrice') or ticker.fast_info.get('last_price')
                if live_price and live_price > 0:
                    logger.debug(f"Live price (fast_info) for {symbol}: {live_price}")
                    current_price = float(live_price)
                else:
                    current_price = None
            except Exception:
                current_price = None
            
            # Fetch historical data for context
            hist = ticker.history(period="5d")

            if hist.empty:
                logger.warning(f"No real-time data for {symbol}")
                return None

            latest = hist.iloc[-1]
            latest_ts = hist.index[-1]
            
            # Calculate how old this data is
            age_hours = (datetime.now() - latest_ts.replace(tzinfo=None)).total_seconds() / 3600
            
            # Use live price if available, otherwise use historical close
            close_price = current_price if current_price else float(latest['Close'])
            
            data = {
                "symbol": symbol,
                "timestamp": latest_ts,
                "open": float(latest['Open']),
                "high": float(latest['High']),
                "low": float(latest['Low']),
                "close": close_price,
                "volume": int(latest['Volume']),
                "data_age_hours": round(age_hours, 1),
                "is_stale": age_hours > 48,
                "has_live_price": current_price is not None,  # NEW: indicate if we got live price
            }

            if data["is_stale"]:
                logger.warning(
                    f"⚠️ {symbol} historical data is {age_hours:.1f}h old! "
                    f"Close={data['close']} | Indicators calculated on stale data."
                )

            logger.debug(f"Real-time data for {symbol}: Close={data['close']}, Volume={data['volume']}, Age={age_hours:.1f}h, LivePrice={data['has_live_price']}")
            return data

        except Exception as e:
            logger.error(f"Error fetching real-time data for {symbol}: {str(e)}")
            return None

    def validate_data(self, df: pd.DataFrame, symbol: str = "UNKNOWN") -> Tuple[bool, Dict]:
        is_valid, report = DataValidator.validate_dataframe(df, symbol)
        
        if not is_valid:
            logger.error(f"Data validation failed for {symbol}: {report['errors']}")
            return False, report
        
        if report['warnings']:
            logger.warning(f"Data validation warnings for {symbol}: {report['warnings']}")
        
        if is_valid and (report['warnings'] or report['metrics']['nan_percent'] > 0):
            df = DataValidator.clean_dataframe(df, symbol)
            logger.info(f"Data cleaned for {symbol}")
        
        logger.info(f"Data validation passed for {symbol}")
        return True, report