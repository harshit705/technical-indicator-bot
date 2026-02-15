"""
Position Sizing Module - Professional Trade Sizing
Implements Kelly Criterion and fixed risk-based position sizing
"""

import logging
import pandas as pd
from typing import Tuple, Dict, Optional
from dataclasses import dataclass
from enum import Enum

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


class PositionSizingMethod(Enum):
    """Position sizing methods"""
    FIXED_RISK = "fixed_risk"      # Fixed risk per trade
    KELLY_CRITERION = "kelly"      # Kelly criterion
    PERCENTAGE_CAPITAL = "percentage"  # Fixed % of capital


@dataclass
class PositionSize:
    """Container for position sizing calculation"""
    quantity: int
    position_value: float
    risk_amount: float
    position_percent: float
    method: str


class PositionSizer:
    """Professional position sizing calculator"""

    def __init__(
        self,
        default_method: str = PositionSizingMethod.FIXED_RISK.value,
        default_risk_percent: float = 2.0,
        max_position_percent: float = 5.0,
        kelly_fraction: float = 0.25
    ):
        """
        Initialize Position Sizer
        
        Args:
            default_method: Default sizing method ('fixed_risk', 'kelly', 'percentage')
            default_risk_percent: Default risk per trade as % of capital (default: 2%)
            max_position_percent: Maximum position size as % of capital (default: 5%)
            kelly_fraction: Kelly fraction for safety (default: 0.25 = 1/4 Kelly)
        """
        self.default_method = default_method
        self.default_risk_percent = default_risk_percent
        self.max_position_percent = max_position_percent
        self.kelly_fraction = kelly_fraction

        logger.info(
            f"PositionSizer initialized: method={default_method}, "
            f"risk={default_risk_percent}%, max_position={max_position_percent}%"
        )

    @PerformanceLogger.log_performance
    def calculate_position_size_fixed_risk(
        self,
        capital: float,
        risk_percent: float,
        entry_price: float,
        stop_loss: float
    ) -> Optional[PositionSize]:
        """
        Calculate position size using fixed risk method
        
        Risk per trade = Capital × Risk% / Price difference
        
        Args:
            capital: Trading capital available
            risk_percent: Risk per trade as percentage (e.g., 2.0 for 2%)
            entry_price: Entry price
            stop_loss: Stop loss price
            
        Returns:
            PositionSize object with quantity and metrics, or None if invalid
        """
        try:
            # Validate inputs
            if capital <= 0 or entry_price <= 0:
                logger.warning("Invalid capital or entry price for position sizing")
                return None

            if entry_price == stop_loss:
                logger.warning("Entry price equals stop loss - cannot size position")
                return None

            # Calculate risk amount
            risk_amount = capital * (risk_percent / 100.0)

            # Calculate price difference per share
            price_diff = abs(entry_price - stop_loss)

            # Calculate quantity
            quantity = int(risk_amount / price_diff)

            if quantity <= 0:
                logger.warning(f"Calculated quantity is 0 or negative: {quantity}")
                return None

            # Calculate position value
            position_value = quantity * entry_price

            # Check max position size
            position_percent = (position_value / capital) * 100.0

            if position_percent > self.max_position_percent:
                logger.warning(
                    f"Position size {position_percent:.2f}% exceeds max {self.max_position_percent}%"
                )
                # Cap to maximum
                quantity = int((capital * self.max_position_percent / 100.0) / entry_price)
                position_value = quantity * entry_price
                position_percent = (position_value / capital) * 100.0
                actual_risk_amount = quantity * price_diff

            else:
                actual_risk_amount = risk_amount

            position = PositionSize(
                quantity=quantity,
                position_value=round(position_value, 2),
                risk_amount=round(actual_risk_amount, 2),
                position_percent=round(position_percent, 2),
                method=PositionSizingMethod.FIXED_RISK.value
            )

            logger.info(
                f"Fixed Risk sizing: Qty={quantity}, Value={position_value:.2f}, "
                f"Risk={actual_risk_amount:.2f}, Position={position_percent:.2f}%"
            )
            metrics.record_metric("position_size_fixed_risk", 1)

            return position

        except Exception as e:
            logger.error(f"Fixed risk position sizing error: {str(e)}")
            metrics.record_metric("position_sizing_error", 1)
            return None

    @PerformanceLogger.log_performance
    def calculate_position_size_kelly(
        self,
        capital: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        entry_price: float
    ) -> Optional[PositionSize]:
        """
        Calculate position size using Kelly Criterion (1/4 Kelly for safety)
        
        Kelly% = (Win% × Avg Win - Loss% × Avg Loss) / Avg Win
        Actual% = Kelly% × kelly_fraction for safety
        
        Args:
            capital: Trading capital available
            win_rate: Historical win rate as decimal (0.5 = 50%)
            avg_win: Average winning trade %
            avg_loss: Average losing trade %
            entry_price: Entry price
            
        Returns:
            PositionSize object with quantity and metrics, or None if invalid
        """
        try:
            # Validate inputs
            if capital <= 0 or entry_price <= 0:
                logger.warning("Invalid capital or entry price for Kelly sizing")
                return None

            loss_rate = 1.0 - win_rate

            # Kelly formula
            kelly_percent = (
                (win_rate * avg_win) - (loss_rate * avg_loss)
            ) / avg_win if avg_win > 0 else 0

            # Cap kelly at 0-1 range
            kelly_percent = max(0, min(kelly_percent, 1.0))

            # Apply kelly fraction for safety
            position_percent = kelly_percent * self.kelly_fraction * 100

            # Cap at maximum position size
            position_percent = min(position_percent, self.max_position_percent)

            # Calculate quantity
            position_value = capital * (position_percent / 100.0)
            quantity = int(position_value / entry_price)

            if quantity <= 0:
                logger.warning(f"Kelly sizing resulted in 0 quantity")
                return None

            position = PositionSize(
                quantity=quantity,
                position_value=round(position_value, 2),
                risk_amount=round(position_value * loss_rate, 2),
                position_percent=round(position_percent, 2),
                method=PositionSizingMethod.KELLY_CRITERION.value
            )

            logger.info(
                f"Kelly sizing: Kelly%={kelly_percent*100:.2f}%, Actual%={position_percent:.2f}%, "
                f"Qty={quantity}, Value={position_value:.2f}"
            )
            metrics.record_metric("position_size_kelly", 1)

            return position

        except Exception as e:
            logger.error(f"Kelly position sizing error: {str(e)}")
            metrics.record_metric("position_sizing_error", 1)
            return None

    @PerformanceLogger.log_performance
    def calculate_position_size_percentage(
        self,
        capital: float,
        position_percent: float,
        entry_price: float
    ) -> Optional[PositionSize]:
        """
        Calculate position size as fixed percentage of capital
        
        Args:
            capital: Trading capital available
            position_percent: Position size as % of capital (e.g., 3.0 for 3%)
            entry_price: Entry price
            
        Returns:
            PositionSize object with quantity and metrics, or None if invalid
        """
        try:
            # Validate inputs
            if capital <= 0 or entry_price <= 0:
                logger.warning("Invalid capital or entry price for percentage sizing")
                return None

            if position_percent > self.max_position_percent:
                logger.warning(
                    f"Requested position {position_percent:.2f}% exceeds max {self.max_position_percent}%"
                )
                position_percent = self.max_position_percent

            # Calculate position value
            position_value = capital * (position_percent / 100.0)
            quantity = int(position_value / entry_price)

            if quantity <= 0:
                logger.warning(f"Percentage sizing resulted in 0 quantity")
                return None

            position = PositionSize(
                quantity=quantity,
                position_value=round(position_value, 2),
                risk_amount=round(position_value * 0.02, 2),  # Default 2% risk
                position_percent=round(position_percent, 2),
                method=PositionSizingMethod.PERCENTAGE_CAPITAL.value
            )

            logger.info(
                f"Percentage sizing: {position_percent:.2f}%, Qty={quantity}, Value={position_value:.2f}"
            )
            metrics.record_metric("position_size_percentage", 1)

            return position

        except Exception as e:
            logger.error(f"Percentage position sizing error: {str(e)}")
            metrics.record_metric("position_sizing_error", 1)
            return None

    def auto_size(
        self,
        capital: float,
        entry_price: float,
        stop_loss: float,
        win_rate: Optional[float] = None,
        avg_win: Optional[float] = None,
        avg_loss: Optional[float] = None
    ) -> Optional[PositionSize]:
        """
        Automatically select and calculate position size based on available data
        
        Args:
            capital: Trading capital
            entry_price: Entry price
            stop_loss: Stop loss price
            win_rate: Optional win rate for Kelly sizing
            avg_win: Optional average win for Kelly
            avg_loss: Optional average loss for Kelly
            
        Returns:
            PositionSize object
        """
        # Try Kelly if data available
        if all(x is not None for x in [win_rate, avg_win, avg_loss]):
            result = self.calculate_position_size_kelly(
                capital, win_rate, avg_win, avg_loss, entry_price
            )
            if result:
                return result

        # Fall back to fixed risk
        return self.calculate_position_size_fixed_risk(
            capital, self.default_risk_percent, entry_price, stop_loss
        )

    def to_dict(self, position: PositionSize) -> Dict:
        """Convert PositionSize to dictionary"""
        return {
            "quantity": position.quantity,
            "position_value": position.position_value,
            "risk_amount": position.risk_amount,
            "position_percent": position.position_percent,
            "method": position.method,
        }
