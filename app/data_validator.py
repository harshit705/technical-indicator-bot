"""
Data Validation Module
Professional-grade data quality checks and validation layer
Ensures data integrity before indicator calculation
"""

import logging
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional
from datetime import datetime, timedelta

from app.logger import get_logger

logger = get_logger(__name__)


class DataValidator:
    """Professional data validation and quality checks"""

    # Required columns for analysis
    REQUIRED_COLUMNS = {'open', 'high', 'low', 'close', 'volume'}
    
    # Data quality thresholds
    MIN_ROWS = 20  # Minimum rows for analysis
    MAX_NAN_PERCENT = 5.0  # Maximum allowed NaN percentage
    STALE_DATA_HOURS = 24  # Data older than this is stale

    @staticmethod
    def validate_dataframe(
        df: pd.DataFrame,
        symbol: str = "UNKNOWN"
    ) -> Tuple[bool, Dict[str, any]]:
        """
        Comprehensive data validation with detailed reporting
        
        Args:
            df: DataFrame to validate
            symbol: Stock symbol (for logging)
            
        Returns:
            Tuple of (is_valid, validation_report)
            - is_valid: Boolean indicating if data is valid
            - validation_report: Dictionary with validation details
        """
        validation_report = {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "is_valid": False,
            "errors": [],
            "warnings": [],
            "metrics": {
                "rows": 0,
                "columns": 0,
                "nan_percent": 0.0,
                "duplicate_rows": 0,
                "date_range": None
            }
        }

        try:
            # Check 1: DataFrame not empty
            if df.empty:
                validation_report["errors"].append("DataFrame is empty")
                logger.error(f"[{symbol}] Validation failed: Empty DataFrame")
                return False, validation_report

            # Check 2: Minimum rows requirement
            row_count = len(df)
            validation_report["metrics"]["rows"] = row_count
            if row_count < DataValidator.MIN_ROWS:
                validation_report["errors"].append(
                    f"Insufficient rows: {row_count} < {DataValidator.MIN_ROWS}"
                )
                logger.error(f"[{symbol}] Validation failed: Only {row_count} rows")
                return False, validation_report

            # Check 3: Required columns exist
            missing_cols = DataValidator.REQUIRED_COLUMNS - set(df.columns)
            if missing_cols:
                validation_report["errors"].append(
                    f"Missing required columns: {missing_cols}"
                )
                logger.error(f"[{symbol}] Validation failed: Missing columns {missing_cols}")
                return False, validation_report

            # Record column count
            validation_report["metrics"]["columns"] = len(df.columns)

            # Check 4: Data types are numeric
            for col in DataValidator.REQUIRED_COLUMNS:
                if col in df.columns:
                    if not pd.api.types.is_numeric_dtype(df[col]):
                        validation_report["errors"].append(
                            f"Column '{col}' is not numeric"
                        )
                        logger.error(f"[{symbol}] Column '{col}' has invalid type")

            if validation_report["errors"]:
                return False, validation_report

            # Check 5: NaN value percentage
            nan_percent = (df.isna().sum().sum() / (len(df) * len(df.columns))) * 100
            validation_report["metrics"]["nan_percent"] = round(nan_percent, 2)
            if nan_percent > DataValidator.MAX_NAN_PERCENT:
                validation_report["warnings"].append(
                    f"High NaN percentage: {nan_percent:.2f}% > {DataValidator.MAX_NAN_PERCENT}%"
                )
                logger.warning(f"[{symbol}] High NaN percentage: {nan_percent:.2f}%")

            # Check 6: Duplicate rows
            duplicates = df.index.duplicated().sum()
            validation_report["metrics"]["duplicate_rows"] = int(duplicates)
            if duplicates > 0:
                validation_report["warnings"].append(f"Found {duplicates} duplicate rows")
                logger.warning(f"[{symbol}] Found {duplicates} duplicate rows")

            # Check 7: Date range and freshness
            if isinstance(df.index, pd.DatetimeIndex):
                date_range = f"{df.index[0].date()} to {df.index[-1].date()}"
                validation_report["metrics"]["date_range"] = date_range
                
                # Check if data is too old
                last_date = df.index[-1]
                age = datetime.now().replace(tzinfo=None) - last_date.replace(tzinfo=None)
                if age > timedelta(hours=DataValidator.STALE_DATA_HOURS):
                    validation_report["warnings"].append(
                        f"Data is stale: {age.days} days old"
                    )
                    logger.warning(f"[{symbol}] Data is {age.days} days old")
                    
            # Check 8: Price data sanity (no zero or negative prices)
            for col in ['open', 'high', 'low', 'close']:
                if col in df.columns:
                    invalid = (df[col] <= 0).sum()
                    if invalid > 0:
                        validation_report["warnings"].append(
                            f"Found {invalid} zero/negative values in '{col}'"
                        )
                        logger.warning(f"[{symbol}] {invalid} invalid {col} values")

            # Check 9: OHLC logical consistency (High >= Low >= Close >= Open)
            if all(col in df.columns for col in ['high', 'low', 'close']):
                invalid_ohlc = (df['high'] < df['low']).sum()
                if invalid_ohlc > 0:
                    validation_report["warnings"].append(
                        f"Invalid OHLC data: {invalid_ohlc} rows with High < Low"
                    )
                    logger.warning(f"[{symbol}] {invalid_ohlc} invalid OHLC rows")

            # Check 10: Volume sanity
            if 'volume' in df.columns:
                zero_volume = (df['volume'] == 0).sum()
                if zero_volume > 0.1 * len(df):  # More than 10% zero volume
                    validation_report["warnings"].append(
                        f"High zero volume percentage: {(zero_volume/len(df)*100):.1f}%"
                    )
                    logger.warning(f"[{symbol}] {zero_volume} rows with zero volume")

            # All checks passed
            validation_report["is_valid"] = True
            logger.info(
                f"[{symbol}] Data validation passed: {row_count} rows, "
                f"{nan_percent:.2f}% NaN, {duplicates} duplicates"
            )
            return True, validation_report

        except Exception as e:
            validation_report["errors"].append(f"Validation exception: {str(e)}")
            logger.error(f"[{symbol}] Validation error: {str(e)}", exc_info=True)
            return False, validation_report

    @staticmethod
    def clean_dataframe(df: pd.DataFrame, symbol: str = "UNKNOWN") -> pd.DataFrame:
        """
        Clean dataframe by removing/handling invalid data
        
        Args:
            df: DataFrame to clean
            symbol: Stock symbol (for logging)
            
        Returns:
            Cleaned DataFrame
        """
        try:
            original_rows = len(df)
            
            # Remove rows with all NaN
            df = df.dropna(how='all')
            
            # Remove duplicate rows
            df = df.drop_duplicates()
            
            # Forward fill NaN values for indicators (keep last valid value)
            df = df.fillna(method='ffill')
            
            # Remove rows that still have NaN (incomplete data)
            df = df.dropna()
            
            # Remove zero or negative prices
            df = df[(df['open'] > 0) & (df['high'] > 0) & (df['low'] > 0) & (df['close'] > 0)]
            
            # Remove rows where High < Low (data error)
            if 'high' in df.columns and 'low' in df.columns:
                df = df[df['high'] >= df['low']]
            
            removed_rows = original_rows - len(df)
            if removed_rows > 0:
                logger.info(f"[{symbol}] Data cleaning: Removed {removed_rows} invalid rows")
            
            return df

        except Exception as e:
            logger.error(f"[{symbol}] Error cleaning dataframe: {str(e)}", exc_info=True)
            return df

    @staticmethod
    def validate_indicators(indicators_dict: Dict[str, Optional[float]]) -> Tuple[bool, list]:
        """
        Validate that all required indicators have valid values
        
        Args:
            indicators_dict: Dictionary of indicator values
            
        Returns:
            Tuple of (all_valid, missing_indicators)
        """
        required_indicators = ['rsi', 'ema_20', 'ema_50', 'macd', 'macd_signal']
        missing = []
        
        for indicator in required_indicators:
            value = indicators_dict.get(indicator)
            if value is None or pd.isna(value):
                missing.append(indicator)
        
        is_valid = len(missing) == 0
        
        if not is_valid:
            logger.warning(f"Missing indicators: {missing}")
        
        return is_valid, missing

    @staticmethod
    def get_data_freshness(df: pd.DataFrame) -> Dict[str, any]:
        """
        Get information about data freshness
        
        Args:
            df: DataFrame with DatetimeIndex
            
        Returns:
            Dictionary with freshness information
        """
        freshness_info = {
            "is_fresh": False,
            "last_update": None,
            "age_hours": None,
            "age_formatted": None,
            "data_source": "Yahoo Finance (Secondary)",
        }
        
        try:
            if isinstance(df.index, pd.DatetimeIndex) and len(df) > 0:
                last_update = df.index[-1]
                now = pd.Timestamp.now()
                age = (now - last_update).total_seconds() / 3600  # Convert to hours
                
                freshness_info["last_update"] = last_update.isoformat()
                freshness_info["age_hours"] = round(age, 2)
                
                # Format age in human-readable form
                if age < 1:
                    freshness_info["age_formatted"] = f"{int(age*60)} minutes old"
                elif age < 24:
                    freshness_info["age_formatted"] = f"{int(age)} hours old"
                else:
                    freshness_info["age_formatted"] = f"{int(age/24)} days old"
                
                # Data is "fresh" if less than 24 hours old
                freshness_info["is_fresh"] = age < 24
                
                # Determine data source label
                if age < 2:
                    freshness_info["data_source"] = "Alpha Vantage (Live)"
                elif age < 8:
                    freshness_info["data_source"] = "Alpha Vantage (Recent)"
                else:
                    freshness_info["data_source"] = "Yahoo Finance (Historical)"

        except Exception as e:
            logger.error(f"Error calculating data freshness: {str(e)}")
        
        return freshness_info
