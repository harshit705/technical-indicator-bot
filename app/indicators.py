"""
Technical Indicators Module
Calculates technical analysis indicators: RSI, EMA, MACD, Bollinger Bands, ATR
Optimized with performance monitoring and comprehensive logging
"""

import logging
import pandas as pd
import numpy as np
from typing import Tuple

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


class TechnicalIndicators:
    """Calculate technical indicators for stock analysis"""

    @staticmethod
    @PerformanceLogger.log_performance
    def calculate_rsi(
        prices: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI)
        RSI measures momentum on a scale of 0-100
        
        Formula: RSI = 100 - (100 / (1 + RS))
                 where RS = Average Gain / Average Loss
        
        Args:
            prices: Series of closing prices
            period: RSI period (default: 14)
            
        Returns:
            Series with RSI values (0-100)
        """
        try:
            # Calculate price differences
            delta = prices.diff()
            
            # Separate gains and losses
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

            # Calculate RS and RSI
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))

            logger.debug(f"RSI calculated: period={period}, valid_values={rsi.notna().sum()}")
            metrics.record_metric(f"indicator_calculation_time", period, "periods")
            return rsi

        except Exception as e:
            logger.error(f"Error calculating RSI: {str(e)}")
            metrics.record_metric(f"indicator_error", 1)
            return pd.Series(dtype=float)

    @staticmethod
    @PerformanceLogger.log_performance
    def calculate_ema(
        prices: pd.Series,
        period: int = 20
    ) -> pd.Series:
        """
        Calculate Exponential Moving Average (EMA)
        EMA gives more weight to recent prices than older prices
        
        Args:
            prices: Series of closing prices
            period: EMA period (default: 20)
            
        Returns:
            Series with EMA values
        """
        try:
            # Using pandas ewm (exponential weighted mean)
            # adjust=False uses the recursive formula for efficiency
            ema = prices.ewm(span=period, adjust=False).mean()
            logger.debug(f"EMA calculated: period={period}")
            return ema

        except Exception as e:
            logger.error(f"Error calculating EMA: {str(e)}")
            return pd.Series(dtype=float)

    @staticmethod
    def calculate_macd(
        prices: pd.Series,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Calculate MACD (Moving Average Convergence Divergence)
        
        Args:
            prices: Series of closing prices
            fast_period: Fast EMA period (default: 12)
            slow_period: Slow EMA period (default: 26)
            signal_period: Signal line period (default: 9)
            
        Returns:
            Tuple of (MACD, Signal Line, Histogram)
        """
        try:
            ema_fast = prices.ewm(span=fast_period, adjust=False).mean()
            ema_slow = prices.ewm(span=slow_period, adjust=False).mean()

            macd = ema_fast - ema_slow
            signal = macd.ewm(span=signal_period, adjust=False).mean()
            histogram = macd - signal

            logger.debug(f"MACD calculated with fast={fast_period}, slow={slow_period}, signal={signal_period}")
            return macd, signal, histogram

        except Exception as e:
            logger.error(f"Error calculating MACD: {str(e)}")
            return pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)

    @staticmethod
    def calculate_bollinger_bands(
        prices: pd.Series,
        period: int = 20,
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Calculate Bollinger Bands
        
        Args:
            prices: Series of closing prices
            period: Moving average period
            std_dev: Number of standard deviations
            
        Returns:
            Tuple of (Upper Band, Middle Band, Lower Band)
        """
        try:
            middle_band = prices.rolling(window=period).mean()
            std = prices.rolling(window=period).std()

            upper_band = middle_band + (std_dev * std)
            lower_band = middle_band - (std_dev * std)

            logger.debug(f"Bollinger Bands calculated with period={period}, std_dev={std_dev}")
            return upper_band, middle_band, lower_band

        except Exception as e:
            logger.error(f"Error calculating Bollinger Bands: {str(e)}")
            return pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)

    @staticmethod
    def calculate_atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Calculate Average True Range (ATR)
        
        Args:
            high: Series of high prices
            low: Series of low prices
            close: Series of closing prices
            period: ATR period
            
        Returns:
            Series with ATR values
        """
        try:
            tr1 = high - low
            tr2 = abs(high - close.shift(1))
            tr3 = abs(low - close.shift(1))

            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(window=period).mean()

            logger.debug(f"ATR calculated with period={period}")
            return atr

        except Exception as e:
            logger.error(f"Error calculating ATR: {str(e)}")
            return pd.Series(dtype=float)

    @staticmethod
    @PerformanceLogger.log_performance
    def calculate_all_indicators(
        df: pd.DataFrame,
        rsi_period: int = 14,
        ema_short: int = 20,
        ema_long: int = 50,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9
    ) -> pd.DataFrame:
        """
        Calculate all indicators at once
        Optimized to minimize redundant calculations
        
        Args:
            df: OHLCV DataFrame
            rsi_period: RSI period
            ema_short: Short EMA period
            ema_long: Long EMA period
            macd_fast: MACD fast period
            macd_slow: MACD slow period
            macd_signal: MACD signal period
            
        Returns:
            DataFrame with all indicators added
        """
        try:
            df_copy = df.copy()
            start_rows = len(df_copy)

            # ========== RSI ==========
            df_copy['rsi'] = TechnicalIndicators.calculate_rsi(df_copy['close'], rsi_period)
            logger.debug(f"RSI added to dataframe")

            # ========== EMAs ==========
            # Cache EMA calculations to avoid redundant computation
            df_copy['ema_20'] = TechnicalIndicators.calculate_ema(df_copy['close'], ema_short)
            df_copy['ema_50'] = TechnicalIndicators.calculate_ema(df_copy['close'], ema_long)
            logger.debug(f"EMA 20/50 added to dataframe")

            # ========== MACD ==========
            df_copy['macd'], df_copy['macd_signal'], df_copy['macd_hist'] = \
                TechnicalIndicators.calculate_macd(
                    df_copy['close'],
                    macd_fast,
                    macd_slow,
                    macd_signal
                )
            logger.debug(f"MACD added to dataframe")

            # ========== Bollinger Bands ==========
            df_copy['bb_upper'], df_copy['bb_middle'], df_copy['bb_lower'] = \
                TechnicalIndicators.calculate_bollinger_bands(df_copy['close'], 20, 2.0)
            logger.debug(f"Bollinger Bands added to dataframe")

            # ========== ATR ==========
            df_copy['atr'] = TechnicalIndicators.calculate_atr(
                df_copy['high'],
                df_copy['low'],
                df_copy['close'],
                14
            )
            logger.debug(f"ATR added to dataframe")

            # Remove rows with NaN values
            df_copy = df_copy.dropna()
            end_rows = len(df_copy)

            logger.info(
                f"All indicators calculated: {start_rows} rows → {end_rows} rows "
                f"({end_rows - start_rows} rows removed due to NaN)"
            )
            metrics.record_metric(f"rows_processed", end_rows)
            
            return df_copy

        except Exception as e:
            logger.error(f"Error calculating all indicators: {str(e)}")
            metrics.record_metric(f"indicator_calculation_error", 1)
            return pd.DataFrame()

    @staticmethod
    def get_latest_indicators(df: pd.DataFrame) -> dict:
        """
        Get the latest indicator values
        
        Args:
            df: DataFrame with indicators
            
        Returns:
            Dictionary with latest values
        """
        try:
            if df.empty:
                logger.warning("DataFrame is empty")
                return {}

            latest = df.iloc[-1]

            indicators = {
                'close': float(latest['close']),
                'rsi': float(latest['rsi']) if 'rsi' in latest else None,
                'ema_20': float(latest['ema_20']) if 'ema_20' in latest else None,
                'ema_50': float(latest['ema_50']) if 'ema_50' in latest else None,
                'macd': float(latest['macd']) if 'macd' in latest else None,
                'macd_signal': float(latest['macd_signal']) if 'macd_signal' in latest else None,
                'macd_hist': float(latest['macd_hist']) if 'macd_hist' in latest else None,
                'volume': int(latest['volume']) if 'volume' in latest else None,
            }

            logger.debug(f"Latest indicators retrieved: {indicators}")
            return indicators

        except Exception as e:
            logger.error(f"Error getting latest indicators: {str(e)}")
            return {}
