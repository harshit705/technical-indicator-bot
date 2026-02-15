"""
Data Validation Module
Validates DataFrames, symbols, and configuration
"""

import logging
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field, ValidationError, validator

logger = logging.getLogger(__name__)


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: Optional[List[str]] = None,
    min_rows: int = 2
) -> bool:
    """
    Validate DataFrame structure and content
    
    Args:
        df: DataFrame to validate
        required_columns: List of required columns
        min_rows: Minimum number of rows
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    if df is None or df.empty:
        raise ValueError("DataFrame is empty or None")
    
    if len(df) < min_rows:
        raise ValueError(f"DataFrame has {len(df)} rows, minimum {min_rows} required")
    
    if required_columns:
        missing = set(required_columns) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
    
    # Check for NaN values in critical columns
    if df.isnull().all().any():
        raise ValueError("Found columns with all NaN values")
    
    logger.debug(f"DataFrame validation successful: shape={df.shape}")
    return True


def validate_symbol(symbol: str) -> bool:
    """
    Validate stock symbol format
    
    Args:
        symbol: Stock symbol (e.g., 'RELIANCE.NS')
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    if not isinstance(symbol, str):
        raise ValueError(f"Symbol must be string, got {type(symbol)}")
    
    if not symbol.strip():
        raise ValueError("Symbol cannot be empty")
    
    # Basic validation: should contain alphanumeric and dot
    if not all(c.isalnum() or c == '.' for c in symbol):
        raise ValueError(f"Invalid symbol format: {symbol}")
    
    return True


class ConfigValidator(BaseModel):
    """Validate configuration settings"""
    
    class Config:
        arbitrary_types_allowed = True
    
    # Data fetch config
    lookback_days: int = Field(default=500, ge=10, le=5000)
    timeframe: str = Field(default="1d", pattern=r"^\d+[dh]$")
    cache_expiry_hours: int = Field(default=4, ge=1, le=168)
    
    # Risk management config
    max_position_percent: float = Field(default=5.0, ge=0.1, le=100)
    max_daily_loss_percent: float = Field(default=2.0, ge=0.1, le=50)
    max_open_positions: int = Field(default=5, ge=1, le=20)
    
    # Signal engine config
    rsi_period: int = Field(default=14, ge=5, le=50)
    rsi_overbought: int = Field(default=70, ge=50, le=100)
    rsi_oversold: int = Field(default=30, ge=0, le=50)
    
    # Model config
    model_type: str = Field(default="random_forest", pattern=r"^(random_forest|xgboost|logistic)$")
    train_test_split: float = Field(default=0.8, ge=0.5, le=0.95)
    
    @validator("rsi_oversold", "rsi_overbought")
    def validate_rsi_thresholds(cls, v: int, values: Dict) -> int:
        """Ensure RSI oversold < overbought"""
        if "rsi_oversold" in values and v <= values["rsi_oversold"]:
            raise ValueError("RSI overbought must be > oversold")
        return v


def validate_config(config: Dict[str, Any]) -> ConfigValidator:
    """
    Validate entire configuration dictionary
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Validated ConfigValidator instance
        
    Raises:
        ValidationError if config is invalid
    """
    try:
        validated = ConfigValidator(**config)
        logger.info("Configuration validation successful")
        return validated
    except ValidationError as e:
        logger.error(f"Configuration validation failed: {e}")
        raise


def validate_price_data(
    df: pd.DataFrame,
    symbol: str = "UNKNOWN"
) -> bool:
    """
    Validate price data quality
    
    Args:
        df: DataFrame with OHLCV data
        symbol: Symbol for logging
        
    Returns:
        True if data is valid
    """
    required_cols = ["open", "high", "low", "close", "volume"]
    validate_dataframe(df, required_columns=required_cols)
    
    # Check OHLC relationship: high >= low and high >= close/open
    invalid_ohlc = (
        (df["high"] < df["low"]) |
        (df["high"] < df["close"]) |
        (df["high"] < df["open"])
    ).any()
    
    if invalid_ohlc:
        logger.warning(f"Invalid OHLC data detected in {symbol}")
        raise ValueError(f"Invalid OHLC relationship in {symbol}")
    
    # Check for unrealistic prices
    if (df["close"] <= 0).any():
        raise ValueError(f"Invalid prices (<=0) in {symbol}")
    
    # Check for extreme price movements (>50% in single day)
    price_change = (df["close"].pct_change().abs() > 0.5).sum()
    if price_change > 0:
        logger.warning(
            f"{symbol}: Found {price_change} extreme price movements (>50%)"
        )
    
    logger.debug(f"Price data validation successful for {symbol}")
    return True
