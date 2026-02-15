"""
Risk Management Module - ATR-Based Position Management
Professional-grade risk calculation and trade level management
"""

import logging
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional
from dataclasses import dataclass

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


@dataclass
class TradeLevels:
    """Container for trade levels and risk metrics"""
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_amount: float
    reward_amount: float
    risk_reward_ratio: float
    signal: str


class RiskManager:
    """Professional ATR-based risk management"""

    def __init__(
        self,
        atr_period: int = 14,
        stop_loss_multiplier: float = 1.5,
        take_profit_multiplier: float = 3.0,
        min_risk_reward_ratio: float = 1.5
    ):
        """
        Initialize Risk Manager
        
        Args:
            atr_period: ATR calculation period (default: 14)
            stop_loss_multiplier: ATR multiplier for stop loss (default: 1.5x)
            take_profit_multiplier: ATR multiplier for take profit (default: 3.0x)
            min_risk_reward_ratio: Minimum acceptable R:R ratio (default: 1.5)
        """
        self.atr_period = atr_period
        self.stop_loss_multiplier = stop_loss_multiplier
        self.take_profit_multiplier = take_profit_multiplier
        self.min_risk_reward_ratio = min_risk_reward_ratio

        logger.info(
            f"RiskManager initialized: ATR({atr_period}), "
            f"SL({stop_loss_multiplier}x), TP({take_profit_multiplier}x)"
        )

    @staticmethod
    def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Calculate Average True Range (ATR)
        
        Args:
            df: DataFrame with high, low, close columns
            period: ATR period
            
        Returns:
            Series with ATR values
        """
        try:
            if len(df) < period:
                logger.warning(f"Insufficient data for ATR: {len(df)} < {period}")
                return pd.Series(np.nan, index=df.index)

            high = df['high']
            low = df['low']
            close = df['close']

            # Calculate True Range
            tr1 = high - low
            tr2 = abs(high - close.shift())
            tr3 = abs(low - close.shift())
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

            # Calculate ATR (SMA of True Range)
            atr = tr.rolling(window=period).mean()

            logger.debug(f"ATR calculated: {atr.iloc[-1]:.4f}")
            return atr

        except Exception as e:
            logger.error(f"ATR calculation error: {str(e)}")
            return pd.Series(np.nan, index=df.index)

    @PerformanceLogger.log_performance
    def calculate_trade_levels(
        self,
        df: pd.DataFrame,
        signal: str,
        atr: Optional[pd.Series] = None
    ) -> Optional[TradeLevels]:
        """
        Calculate professional trade levels based on ATR
        
        Args:
            df: DataFrame with OHLCV data
            signal: 'BUY', 'SELL', or 'HOLD'
            atr: Pre-calculated ATR series (optional, will calculate if not provided)
            
        Returns:
            TradeLevels object with entry, stop loss, take profit, and risk metrics
            Returns None if signal is 'HOLD'
        """
        try:
            if signal == "HOLD" or df.empty:
                return None

            # Get ATR
            if atr is None:
                atr = self.calculate_atr(df, self.atr_period)

            atr_value = atr.iloc[-1]
            if pd.isna(atr_value) or atr_value <= 0:
                logger.warning("ATR value invalid for trade level calculation")
                metrics.record_metric("trade_levels_atr_invalid", 1)
                return None

            price = float(df['close'].iloc[-1])

            if signal == "BUY":
                entry_price = price
                stop_loss = price - (self.stop_loss_multiplier * atr_value)
                take_profit = price + (self.take_profit_multiplier * atr_value)

                risk_amount = entry_price - stop_loss
                reward_amount = take_profit - entry_price

            elif signal == "SELL":
                entry_price = price
                stop_loss = price + (self.stop_loss_multiplier * atr_value)
                take_profit = price - (self.take_profit_multiplier * atr_value)

                risk_amount = stop_loss - entry_price
                reward_amount = entry_price - take_profit

            else:
                return None

            # Calculate risk:reward ratio
            if risk_amount > 0:
                risk_reward_ratio = reward_amount / risk_amount
            else:
                risk_reward_ratio = 0.0

            trade_levels = TradeLevels(
                entry_price=round(entry_price, 2),
                stop_loss=round(stop_loss, 2),
                take_profit=round(take_profit, 2),
                risk_amount=round(risk_amount, 2),
                reward_amount=round(reward_amount, 2),
                risk_reward_ratio=round(risk_reward_ratio, 2),
                signal=signal
            )

            logger.info(
                f"{signal} Trade Levels - Entry: {entry_price:.2f}, "
                f"SL: {stop_loss:.2f}, TP: {take_profit:.2f}, R:R: {risk_reward_ratio:.2f}"
            )
            metrics.record_metric(f"trade_levels_{signal}", 1)

            return trade_levels

        except Exception as e:
            logger.error(f"Trade level calculation error: {str(e)}")
            metrics.record_metric("trade_levels_error", 1)
            return None

    def validate_trade(self, trade_levels: Optional[TradeLevels]) -> bool:
        """
        Validate if trade meets minimum risk:reward criteria
        
        Args:
            trade_levels: TradeLevels object to validate
            
        Returns:
            True if trade is valid, False otherwise
        """
        if trade_levels is None:
            return False

        if trade_levels.risk_reward_ratio < self.min_risk_reward_ratio:
            logger.warning(
                f"Trade rejected: R:R ratio {trade_levels.risk_reward_ratio:.2f} "
                f"< minimum {self.min_risk_reward_ratio}"
            )
            metrics.record_metric("trade_rejected_low_rr", 1)
            return False

        logger.debug(f"Trade validated: {trade_levels.signal} with R:R {trade_levels.risk_reward_ratio:.2f}")
        metrics.record_metric("trade_validated", 1)
        return True

    def calculate_max_position_loss(
        self,
        quantity: int,
        stop_loss: float,
        entry_price: float
    ) -> float:
        """
        Calculate maximum loss for a position
        
        Args:
            quantity: Number of shares
            stop_loss: Stop loss price
            entry_price: Entry price
            
        Returns:
            Maximum loss amount
        """
        try:
            if quantity <= 0 or entry_price <= 0:
                return 0.0

            max_loss = quantity * abs(entry_price - stop_loss)
            return round(max_loss, 2)

        except Exception as e:
            logger.error(f"Max loss calculation error: {str(e)}")
            return 0.0

    def to_dict(self, trade_levels: TradeLevels) -> Dict:
        """Convert TradeLevels to dictionary"""
        return {
            "entry_price": trade_levels.entry_price,
            "stop_loss": trade_levels.stop_loss,
            "take_profit": trade_levels.take_profit,
            "risk_amount": trade_levels.risk_amount,
            "reward_amount": trade_levels.reward_amount,
            "risk_reward_ratio": trade_levels.risk_reward_ratio,
            "signal": trade_levels.signal,
        }
