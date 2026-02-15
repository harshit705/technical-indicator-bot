"""
Backtesting Module - Professional Strategy Validation
Simulates trading strategy on historical data to evaluate performance
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


@dataclass
class Trade:
    """Single trade record"""
    entry_date: str
    entry_price: float
    exit_date: str
    exit_price: float
    quantity: int
    signal: str
    pnl: float
    pnl_percent: float
    trade_duration_days: int
    status: str  # 'closed', 'stopped_out', 'profit_taken'


@dataclass
class BacktestResult:
    """Complete backtest performance summary"""
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    total_pnl: float
    total_pnl_percent: float
    avg_win: float
    avg_loss: float
    largest_win: float
    largest_loss: float
    sharpe_ratio: float
    max_drawdown: float
    profit_factor: float
    starting_capital: float
    ending_capital: float
    trades: List[Trade]


class Backtester:
    """Professional backtesting engine"""

    def __init__(
        self,
        starting_capital: float = 100000.0,
        risk_percent: float = 2.0,
        position_sizing_method: str = "fixed_risk"
    ):
        """
        Initialize Backtester
        
        Args:
            starting_capital: Starting trading capital
            risk_percent: Risk per trade as % of capital
            position_sizing_method: How to size positions
        """
        self.starting_capital = starting_capital
        self.risk_percent = risk_percent
        self.position_sizing_method = position_sizing_method

        logger.info(
            f"Backtester initialized: capital={starting_capital}, "
            f"risk={risk_percent}%, method={position_sizing_method}"
        )

    @staticmethod
    def _calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
        """
        Calculate Sharpe Ratio
        
        Args:
            returns: Array of daily returns
            risk_free_rate: Annual risk-free rate (default: 0%)
            
        Returns:
            Sharpe ratio
        """
        try:
            if len(returns) < 2:
                return 0.0

            excess_returns = returns - (risk_free_rate / 252)  # Daily risk-free rate
            if np.std(excess_returns) == 0:
                return 0.0

            sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
            return float(sharpe)

        except Exception as e:
            logger.warning(f"Sharpe ratio calculation error: {str(e)}")
            return 0.0

    @staticmethod
    def _calculate_max_drawdown(cumulative_returns: np.ndarray) -> float:
        """
        Calculate maximum drawdown
        
        Args:
            cumulative_returns: Array of cumulative returns
            
        Returns:
            Maximum drawdown as percentage
        """
        try:
            if len(cumulative_returns) < 2:
                return 0.0

            peak = np.maximum.accumulate(cumulative_returns)
            drawdown = (cumulative_returns - peak) / peak
            max_dd = np.min(drawdown)

            return float(abs(max_dd) * 100)

        except Exception as e:
            logger.warning(f"Max drawdown calculation error: {str(e)}")
            return 0.0

    @PerformanceLogger.log_performance
    def backtest_strategy(
        self,
        df: pd.DataFrame,
        signal_column: str = "professional_signal",
        entry_price_column: str = "close",
        exit_price_column: str = "close"
    ) -> Optional[BacktestResult]:
        """
        Backtest trading strategy on historical data
        
        Args:
            df: DataFrame with OHLCV data and signals
            signal_column: Column name containing signals ('BUY', 'SELL', 'HOLD')
            entry_price_column: Column to use for entry price
            exit_price_column: Column to use for exit price
            
        Returns:
            BacktestResult with performance metrics
        """
        try:
            if df.empty or signal_column not in df.columns:
                logger.warning("Invalid dataframe for backtesting")
                return None

            trades = []
            current_position = None
            current_capital = self.starting_capital
            capital_history = [self.starting_capital]

            # Iterate through dataframe
            for i in range(len(df)):
                current_row = df.iloc[i]
                current_date = str(current_row.name) if current_row.name else f"Bar {i}"
                current_price = float(current_row[entry_price_column])
                signal = current_row[signal_column]

                # Check for exit conditions
                if current_position:
                    is_stopped_out = (
                        signal == "SELL" and current_position["signal"] == "BUY"
                    ) or (
                        signal == "BUY" and current_position["signal"] == "SELL"
                    )

                    if is_stopped_out or signal == "HOLD":
                        exit_price = float(current_row[exit_price_column])

                        # Calculate PnL
                        quantity = current_position["quantity"]
                        entry_price = current_position["entry_price"]

                        if current_position["signal"] == "BUY":
                            pnl = quantity * (exit_price - entry_price)
                        else:  # SELL
                            pnl = quantity * (entry_price - exit_price)

                        pnl_percent = (pnl / (quantity * entry_price)) * 100 if quantity > 0 else 0

                        # Update capital
                        current_capital += pnl

                        # Record trade
                        trade_days = i - current_position["entry_bar"]
                        trade = Trade(
                            entry_date=current_position["entry_date"],
                            entry_price=entry_price,
                            exit_date=current_date,
                            exit_price=exit_price,
                            quantity=quantity,
                            signal=current_position["signal"],
                            pnl=round(pnl, 2),
                            pnl_percent=round(pnl_percent, 2),
                            trade_duration_days=trade_days,
                            status="closed" if is_stopped_out else "hold_exit"
                        )
                        trades.append(trade)
                        current_position = None

                # Check for entry conditions
                if not current_position and signal in ("BUY", "SELL"):
                    quantity = max(1, int((current_capital * self.risk_percent / 100) / current_price))

                    current_position = {
                        "signal": signal,
                        "entry_price": current_price,
                        "entry_date": current_date,
                        "entry_bar": i,
                        "quantity": quantity
                    }

                capital_history.append(current_capital)

            # Close any open position at end
            if current_position:
                final_price = float(df[exit_price_column].iloc[-1])
                quantity = current_position["quantity"]
                entry_price = current_position["entry_price"]

                if current_position["signal"] == "BUY":
                    pnl = quantity * (final_price - entry_price)
                else:
                    pnl = quantity * (entry_price - final_price)

                pnl_percent = (pnl / (quantity * entry_price)) * 100

                current_capital += pnl
                trade = Trade(
                    entry_date=current_position["entry_date"],
                    entry_price=entry_price,
                    exit_date=str(df.index[-1]) if len(df.index) > 0 else "Final",
                    exit_price=final_price,
                    quantity=quantity,
                    signal=current_position["signal"],
                    pnl=round(pnl, 2),
                    pnl_percent=round(pnl_percent, 2),
                    trade_duration_days=len(df) - current_position["entry_bar"],
                    status="open"
                )
                trades.append(trade)

            # Calculate performance metrics
            if trades:
                winning_trades = [t for t in trades if t.pnl > 0]
                losing_trades = [t for t in trades if t.pnl < 0]

                total_pnl = sum(t.pnl for t in trades)
                total_pnl_percent = ((current_capital - self.starting_capital) / self.starting_capital) * 100

                win_rate = (len(winning_trades) / len(trades) * 100) if trades else 0
                avg_win = np.mean([t.pnl for t in winning_trades]) if winning_trades else 0
                avg_loss = np.mean([t.pnl for t in losing_trades]) if losing_trades else 0
                largest_win = max([t.pnl for t in winning_trades], default=0)
                largest_loss = min([t.pnl for t in losing_trades], default=0)

                # Profit factor
                gross_profit = sum(t.pnl for t in winning_trades)
                gross_loss = abs(sum(t.pnl for t in losing_trades))
                profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0

                # Sharpe ratio
                capital_history_array = np.array(capital_history)
                returns = np.diff(capital_history_array) / capital_history_array[:-1]
                sharpe = self._calculate_sharpe_ratio(returns)

                # Max drawdown
                max_dd = self._calculate_max_drawdown(capital_history_array)

            else:
                win_rate = avg_win = avg_loss = largest_win = largest_loss = 0.0
                profit_factor = sharpe = max_dd = 0.0
                total_pnl = total_pnl_percent = 0.0

            result = BacktestResult(
                total_trades=len(trades),
                winning_trades=len(winning_trades) if trades else 0,
                losing_trades=len(losing_trades) if trades else 0,
                win_rate=round(win_rate, 2),
                total_pnl=round(total_pnl, 2),
                total_pnl_percent=round(total_pnl_percent, 2),
                avg_win=round(avg_win, 2),
                avg_loss=round(avg_loss, 2),
                largest_win=round(largest_win, 2),
                largest_loss=round(largest_loss, 2),
                sharpe_ratio=round(sharpe, 2),
                max_drawdown=round(max_dd, 2),
                profit_factor=round(profit_factor, 2),
                starting_capital=self.starting_capital,
                ending_capital=round(current_capital, 2),
                trades=trades
            )

            logger.info(
                f"Backtest complete: {len(trades)} trades, "
                f"Win rate: {win_rate:.1f}%, PnL: {total_pnl_percent:.2f}%, "
                f"Sharpe: {sharpe:.2f}"
            )
            metrics.record_metric("backtest_complete", 1)

            return result

        except Exception as e:
            logger.error(f"Backtesting error: {str(e)}")
            metrics.record_metric("backtest_error", 1)
            return None

    def generate_backtest_report(self, result: BacktestResult) -> Dict:
        """
        Generate human-readable backtest report
        
        Args:
            result: BacktestResult object
            
        Returns:
            Dictionary with formatted report
        """
        return {
            "summary": {
                "total_trades": result.total_trades,
                "winning_trades": result.winning_trades,
                "losing_trades": result.losing_trades,
                "win_rate": f"{result.win_rate}%"
            },
            "performance": {
                "starting_capital": f"${result.starting_capital:,.2f}",
                "ending_capital": f"${result.ending_capital:,.2f}",
                "total_pnl": f"${result.total_pnl:,.2f}",
                "return_percent": f"{result.total_pnl_percent:.2f}%"
            },
            "trade_stats": {
                "avg_win": f"${result.avg_win:,.2f}",
                "avg_loss": f"${result.avg_loss:,.2f}",
                "largest_win": f"${result.largest_win:,.2f}",
                "largest_loss": f"${result.largest_loss:,.2f}",
                "profit_factor": f"{result.profit_factor:.2f}"
            },
            "risk_metrics": {
                "sharpe_ratio": result.sharpe_ratio,
                "max_drawdown": f"{result.max_drawdown:.2f}%"
            }
        }
