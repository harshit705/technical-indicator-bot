"""
Backtesting Engine - Professional Walk-Forward Testing
Implements institutional-grade backtesting with proper train/test splits
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pathlib import Path

from app.logger import get_logger
from app.indicators import TechnicalIndicators
from app.utils.validators import validate_dataframe, validate_price_data
from .metrics import BacktestMetrics
from .reports import BacktestReport

logger = get_logger(__name__)


@dataclass
class Trade:
    """Represents a single trade"""
    entry_date: datetime
    entry_price: float
    entry_signal: str  # 'BUY' or 'SELL'
    position_size: float
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    profit_loss: Optional[float] = None
    profit_loss_pct: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    
    def close(
        self,
        exit_date: datetime,
        exit_price: float,
        stop_hit: bool = False,
        tp_hit: bool = False
    ) -> None:
        """Close trade and calculate P&L"""
        self.exit_date = exit_date
        self.exit_price = exit_price
        
        if self.entry_signal == 'BUY':
            self.profit_loss = (exit_price - self.entry_price) * self.position_size
            self.profit_loss_pct = ((exit_price - self.entry_price) / self.entry_price) * 100
        else:  # SELL
            self.profit_loss = (self.entry_price - exit_price) * self.position_size
            self.profit_loss_pct = ((self.entry_price - exit_price) / self.entry_price) * 100
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert trade to dictionary"""
        return {
            'entry_date': self.entry_date.isoformat() if self.entry_date else None,
            'entry_price': self.entry_price,
            'entry_signal': self.entry_signal,
            'position_size': self.position_size,
            'exit_date': self.exit_date.isoformat() if self.exit_date else None,
            'exit_price': self.exit_price,
            'profit_loss': self.profit_loss,
            'profit_loss_pct': self.profit_loss_pct,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'holding_days': (
                (self.exit_date - self.entry_date).days
                if self.exit_date else None
            )
        }


class BacktestEngine:
    """Professional backtesting engine with walk-forward validation"""
    
    def __init__(
        self,
        initial_capital: float = 100000.0,
        risk_per_trade: float = 2.0,
        max_position_percent: float = 5.0,
        max_open_positions: int = 5,
        commission: float = 0.001,  # 0.1%
    ):
        """
        Initialize BacktestEngine
        
        Args:
            initial_capital: Starting capital in USD
            risk_per_trade: Risk per trade in percentage
            max_position_percent: Max position size as % of capital
            max_open_positions: Maximum open positions
            commission: Trading commission as decimal (0.001 = 0.1%)
        """
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.max_position_percent = max_position_percent
        self.max_open_positions = max_open_positions
        self.commission = commission
        
        self.trades: List[Trade] = []
        self.equity_curve: List[float] = []
        self.metrics: Optional[BacktestMetrics] = None
        
        logger.info(
            f"BacktestEngine initialized: capital={initial_capital}, "
            f"risk_per_trade={risk_per_trade}%"
        )
    
    def backtest(
        self,
        df: pd.DataFrame,
        signal_func: Callable,
        train_ratio: float = 0.7,
        walk_forward_period: int = 63,  # ~3 months
    ) -> BacktestMetrics:
        """
        Run walk-forward backtesting on historical data
        
        Args:
            df: DataFrame with OHLCV + indicators
            signal_func: Function that generates signals
            train_ratio: Ratio of data for training (0-1)
            walk_forward_period: Period for walk-forward windows in days
            
        Returns:
            BacktestMetrics object with results
        """
        try:
            validate_dataframe(df, required_columns=['open', 'high', 'low', 'close', 'volume'])
            validate_price_data(df)
            
            # Reset state
            self.trades = []
            self.equity_curve = [self.initial_capital]
            
            df = df.copy()
            df = df.dropna()
            
            # Calculate total trading days
            n_days = len(df)
            train_size = int(n_days * train_ratio)
            
            logger.info(
                f"Starting walk-forward backtest: total_days={n_days}, "
                f"train_days={train_size}"
            )
            
            # Walk-forward windows
            test_start = train_size
            balance = self.initial_capital
            
            while test_start < n_days - 1:
                # Calculate window
                test_end = min(test_start + walk_forward_period, n_days)
                
                # Get training data
                train_df = df.iloc[:test_start].copy()
                test_df = df.iloc[test_start:test_end].copy()
                
                # Run test window
                window_balance = self._run_test_window(
                    train_df, test_df, signal_func, balance
                )
                
                if window_balance is not None:
                    balance = window_balance
                    self.equity_curve.append(balance)
                
                test_start += walk_forward_period
            
            # Calculate metrics
            self.metrics = BacktestMetrics(
                initial_capital=self.initial_capital,
                final_capital=balance,
                trades=self.trades,
                equity_curve=self.equity_curve,
                trading_days=n_days,
            )
            
            logger.info(f"Backtest complete. Final balance: ${balance:.2f}")
            return self.metrics
        
        except Exception as e:
            logger.error(f"Backtest failed: {str(e)}")
            raise
    
    def _run_test_window(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        signal_func: Callable,
        starting_balance: float,
    ) -> Optional[float]:
        """
        Run a single test window within walk-forward test
        
        Args:
            train_df: Training data
            test_df: Test data
            signal_func: Signal generation function
            starting_balance: Starting balance for this window
            
        Returns:
            Ending balance
        """
        try:
            balance = starting_balance
            open_position: Optional[Trade] = None
            
            for idx in range(len(test_df)):
                current_row = test_df.iloc[idx]
                current_date = test_df.index[idx]
                current_price = current_row['close']
                
                # Generate signal
                signal, details = signal_func(test_df.iloc[:idx+1])
                
                # Entry logic
                if signal == 'BUY' and open_position is None:
                    if balance > 0:
                        size = min(
                            balance * self.max_position_percent / 100,
                            balance
                        ) / current_price
                        
                        open_position = Trade(
                            entry_date=current_date,
                            entry_price=current_price,
                            entry_signal='BUY',
                            position_size=size,
                        )
                        balance -= (size * current_price * (1 + self.commission))
                        logger.debug(f"BUY signal: {current_date}, price={current_price}")
                
                # Exit logic
                elif signal == 'SELL' and open_position is not None:
                    open_position.close(current_date, current_price)
                    balance += (open_position.position_size * current_price * (1 - self.commission))
                    self.trades.append(open_position)
                    logger.debug(f"SELL exit: {current_date}, P&L={open_position.profit_loss}")
                    open_position = None
            
            # Close any remaining position at end of window
            if open_position is not None:
                open_position.close(test_df.index[-1], test_df.iloc[-1]['close'])
                balance += (open_position.position_size * test_df.iloc[-1]['close'] * (1 - self.commission))
                self.trades.append(open_position)
            
            return balance
        
        except Exception as e:
            logger.error(f"Error in test window: {str(e)}")
            return None
    
    def export_trades(self, filepath: str) -> None:
        """
        Export trade log to CSV
        
        Args:
            filepath: Path to export CSV file
        """
        try:
            trade_data = [trade.to_dict() for trade in self.trades]
            df = pd.DataFrame(trade_data)
            df.to_csv(filepath, index=False)
            logger.info(f"Exported {len(self.trades)} trades to {filepath}")
        except Exception as e:
            logger.error(f"Failed to export trades: {str(e)}")
