"""
Data Freshness Validator - Ensures data quality and timeliness
"""

import logging
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
import pandas as pd

from app.logger import get_logger

logger = get_logger(__name__)


class DataFreshnessValidator:
    """Validates data freshness and quality"""
    
    def __init__(
        self,
        max_age_hours: int = 4,
        min_rows_required: int = 2,
        gap_tolerance_hours: int = 24
    ):
        """
        Initialize validator
        
        Args:
            max_age_hours: Maximum data age in hours
            min_rows_required: Minimum rows needed
            gap_tolerance_hours: Max gap between data points
        """
        self.max_age_hours = max_age_hours
        self.min_rows_required = min_rows_required
        self.gap_tolerance_hours = gap_tolerance_hours
    
    def validate(self, df: pd.DataFrame, symbol: str = "UNKNOWN") -> Dict[str, Any]:
        """
        Validate data freshness and quality
        
        Args:
            df: Data to validate
            symbol: Symbol for logging
            
        Returns:
            Validation result dict
        """
        result = {
            'valid': True,
            'checks': {},
            'warnings': [],
            'errors': [],
        }
        
        try:
            # Check 1: DataFrame not empty
            if df is None or df.empty:
                result['valid'] = False
                result['errors'].append("DataFrame is empty")
                return result
            
            # Check 2: Minimum rows
            result['checks']['min_rows'] = {
                'required': self.min_rows_required,
                'actual': len(df),
                'passed': len(df) >= self.min_rows_required,
            }
            
            if not result['checks']['min_rows']['passed']:
                result['valid'] = False
                result['errors'].append(f"Insufficient rows: {len(df)} < {self.min_rows_required}")
            
            # Check 3: Data freshness
            latest_idx = df.index[-1]
            if isinstance(latest_idx, pd.Timestamp):
                latest_time = latest_idx
            else:
                try:
                    latest_time = pd.to_datetime(latest_idx)
                except:
                    latest_time = datetime.now()
            
            age = datetime.now() - latest_time.to_pydatetime() if isinstance(latest_time, pd.Timestamp) else datetime.now() - latest_time
            age_hours = age.total_seconds() / 3600
            
            result['checks']['data_freshness'] = {
                'max_age_hours': self.max_age_hours,
                'actual_age_hours': round(age_hours, 2),
                'latest_timestamp': str(latest_time),
                'passed': age_hours <= self.max_age_hours,
            }
            
            if age_hours > self.max_age_hours:
                result['warnings'].append(
                    f"Data age: {age_hours:.1f}h (max: {self.max_age_hours}h)"
                )
            
            # Check 4: Data gaps
            if len(df) > 1:
                time_diffs = df.index.to_series().diff()
                max_gap = time_diffs.max()
                
                if isinstance(max_gap, pd.Timedelta):
                    gap_hours = max_gap.total_seconds() / 3600
                    result['checks']['data_gaps'] = {
                        'max_gap_hours': round(gap_hours, 2),
                        'tolerance_hours': self.gap_tolerance_hours,
                        'passed': gap_hours <= self.gap_tolerance_hours,
                    }
                    
                    if gap_hours > self.gap_tolerance_hours:
                        result['warnings'].append(
                            f"Large data gap: {gap_hours:.1f}h"
                        )
            
            # Check 5: Required columns
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            available_cols = [c for c in required_cols if c in df.columns or c.capitalize() in df.columns]
            
            result['checks']['required_columns'] = {
                'required': required_cols,
                'available': available_cols,
                'passed': len(available_cols) >= 4,
            }
            
            if not result['checks']['required_columns']['passed']:
                result['valid'] = False
                missing = set(required_cols) - set(available_cols)
                result['errors'].append(f"Missing columns: {missing}")
            
            # Check 6: NaN values
            nan_count = df.isnull().sum().sum()
            result['checks']['nan_values'] = {
                'count': int(nan_count),
                'percentage': round((nan_count / (len(df) * len(df.columns))) * 100, 2),
                'passed': nan_count < len(df) * 0.05,  # Allow < 5% NaN
            }
            
            if nan_count > 0:
                result['warnings'].append(
                    f"Found {nan_count} NaN values ({result['checks']['nan_values']['percentage']}%)"
                )
            
            logger.debug(f"Data validation for {symbol}: {result}")
            
        except Exception as e:
            logger.error(f"Error validating data: {str(e)}")
            result['valid'] = False
            result['errors'].append(str(e))
        
        return result
    
    def is_valid(self, df: pd.DataFrame, symbol: str = "UNKNOWN") -> bool:
        """Quick validity check"""
        result = self.validate(df, symbol)
        return result['valid'] and len(result['errors']) == 0
