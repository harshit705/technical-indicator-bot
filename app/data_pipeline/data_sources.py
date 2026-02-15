"""
Data Sources Manager - Real-time Capable with Fallback Strategy
Implements intelligent data sourcing: realtime → cached → historical
"""

import logging
from typing import Optional, Dict, List, Tuple, Any
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
import pandas as pd

from app.logger import get_logger
from app.utils.retry_logic import retry_with_backoff

logger = get_logger(__name__)


class DataSource(ABC):
    """Abstract base class for data sources"""
    
    @abstractmethod
    def fetch_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime
    ) -> Optional[pd.DataFrame]:
        """Fetch data from source"""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Get source name"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if source is available"""
        pass


class YFinanceSource(DataSource):
    """Yahoo Finance data source"""
    
    def __init__(self):
        """Initialize YFinance source"""
        self.name = "YFinance"
        try:
            import yfinance as yf
            self.yf = yf
            self.available = True
        except ImportError:
            logger.warning("yfinance not installed")
            self.available = False
    
    def get_name(self) -> str:
        return self.name
    
    def is_available(self) -> bool:
        return self.available
    
    @retry_with_backoff(max_retries=3, initial_delay=1.0)
    def fetch_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime
    ) -> Optional[pd.DataFrame]:
        """Fetch data from Yahoo Finance"""
        try:
            if not self.available:
                return None
            
            ticker = self.yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                logger.warning(f"No data from YFinance for {symbol}")
                return None
            
            # Standardize column names
            df.columns = [c.lower() for c in df.columns]
            
            logger.debug(f"Fetched {len(df)} rows from YFinance for {symbol}")
            return df
        
        except Exception as e:
            logger.warning(f"YFinance fetch failed for {symbol}: {str(e)}")
            return None


class CachedSource(DataSource):
    """Cached data source"""
    
    def __init__(self, cache_dir: str = "cache"):
        """Initialize cache source"""
        self.name = "Cache"
        self.cache_dir = cache_dir
        from pathlib import Path
        Path(cache_dir).mkdir(exist_ok=True)
    
    def get_name(self) -> str:
        return self.name
    
    def is_available(self) -> bool:
        return True  # Cache is always available if it has data
    
    def fetch_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime
    ) -> Optional[pd.DataFrame]:
        """Load data from cache"""
        try:
            from pathlib import Path
            import json
            
            cache_file = Path(self.cache_dir) / f"{symbol.replace('.', '_')}.json"
            
            if not cache_file.exists():
                return None
            
            df = pd.read_json(cache_file)
            
            # Filter by date range
            if 'Date' not in df.columns and df.index.name != 'Date':
                df.index = pd.to_datetime(df.index)
            
            df = df[(df.index >= start_date) & (df.index <= end_date)]
            
            if df.empty:
                return None
            
            logger.debug(f"Loaded {len(df)} rows from cache for {symbol}")
            return df
        
        except Exception as e:
            logger.debug(f"Cache load failed for {symbol}: {str(e)}")
            return None
    
    def save_data(self, symbol: str, df: pd.DataFrame) -> bool:
        """Save data to cache"""
        try:
            from pathlib import Path
            cache_file = Path(self.cache_dir) / f"{symbol.replace('.', '_')}.json"
            df.to_json(cache_file)
            logger.debug(f"Saved {len(df)} rows to cache for {symbol}")
            return True
        except Exception as e:
            logger.warning(f"Cache save failed for {symbol}: {str(e)}")
            return False


class DataSourceManager:
    """Manages multiple data sources with intelligent fallback"""
    
    def __init__(self, cache_dir: str = "cache"):
        """
        Initialize DataSourceManager
        
        Args:
            cache_dir: Cache directory path
        """
        self.sources: List[DataSource] = []
        self.cache_source = CachedSource(cache_dir)
        
        # Register available sources in priority order
        self.add_source(YFinanceSource())
        
        logger.info("DataSourceManager initialized")
    
    def add_source(self, source: DataSource) -> None:
        """Add data source"""
        if source.is_available():
            self.sources.append(source)
            logger.info(f"Registered data source: {source.get_name()}")
        else:
            logger.warning(f"Data source not available: {source.get_name()}")
    
    def fetch_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        use_cache: bool = True
    ) -> Optional[pd.DataFrame]:
        """
        Fetch data with intelligent fallback
        
        Priority:
        1. Primary sources (live/real-time)
        2. Cache
        3. Return None if all fail
        
        Args:
            symbol: Stock symbol
            start_date: Start date
            end_date: End date
            use_cache: Whether to use cache
            
        Returns:
            DataFrame or None
        """
        logger.debug(f"Fetching data for {symbol} from {start_date} to {end_date}")
        
        # Try primary sources first
        for source in self.sources:
            try:
                df = source.fetch_data(symbol, start_date, end_date)
                if df is not None and not df.empty:
                    logger.info(f"✓ Data fetched from {source.get_name()}")
                    
                    # Cache the result
                    if use_cache:
                        self.cache_source.save_data(symbol, df)
                    
                    return df
            except Exception as e:
                logger.warning(f"Error fetching from {source.get_name()}: {str(e)}")
                continue
        
        # Fallback to cache
        if use_cache:
            logger.debug(f"Primary sources failed, trying cache...")
            df = self.cache_source.fetch_data(symbol, start_date, end_date)
            if df is not None and not df.empty:
                logger.info(f"✓ Data loaded from cache (fallback)")
                return df
        
        # All sources exhausted
        logger.warning(f"Failed to fetch data for {symbol} from all sources")
        return None
    
    def get_source_status(self) -> Dict[str, Any]:
        """Get status of all data sources"""
        status = {}
        for source in self.sources:
            status[source.get_name()] = {
                'available': source.is_available(),
                'type': source.__class__.__name__,
            }
        
        status['Cache'] = {
            'available': True,
            'type': 'CachedSource',
        }
        
        return status
