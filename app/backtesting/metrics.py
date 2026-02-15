"""
Backtesting Metrics - Performance Analysis
Calculates professional trading performance metrics
"""

import logging
from typing import List, Dict, Any
import numpy as np
from dataclasses import dataclass, asdict

from app.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestMetrics:
    """Professional backtesting metrics"""
    
    initial_capital: float
    final_capital: float
    trades: List[Any]
    equity_curve: List[float]
    trading_days: int
    risk_free_rate: float = 0.02  # 2% annual
    
    def __post_init__(self):
        """Calculate all metrics on initialization"""
        self._calculate_metrics()
    
    def _calculate_metrics(self) -> None:
        """Calculate all performance metrics"""
        # Basic metrics
        self.total_return = (self.final_capital - self.initial_capital) / self.initial_capital
        self.total_return_pct = self.total_return * 100
        
        # Trade metrics
        self.closed_trades = [t for t in self.trades if t.profit_loss is not None]
        self.total_trades = len(self.closed_trades)
        
        if self.total_trades > 0:
            pnl_list = [t.profit_loss for t in self.closed_trades]
            self.total_pnl = sum(pnl_list)
            
            winning_trades = [p for p in pnl_list if p > 0]
            losing_trades = [p for p in pnl_list if p < 0]
            
            self.winning_trades = len(winning_trades)
            self.losing_trades = len(losing_trades)
            self.win_rate = (self.winning_trades / self.total_trades) * 100
            
            # Profit factor: gross profit / gross loss
            gross_profit = sum(winning_trades) if winning_trades else 0
            gross_loss = abs(sum(losing_trades)) if losing_trades else 1
            self.profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
            
            # Average win/loss
            self.avg_win = np.mean(winning_trades) if winning_trades else 0
            self.avg_loss = np.mean(losing_trades) if losing_trades else 0
            
            # Consecutive wins/losses
            self.consecutive_wins = self._max_consecutive(pnl_list, positive=True)
            self.consecutive_losses = self._max_consecutive(pnl_list, positive=False)
        else:
            self.total_pnl = 0
            self.winning_trades = 0
            self.losing_trades = 0
            self.win_rate = 0
            self.profit_factor = 0
            self.avg_win = 0
            self.avg_loss = 0
            self.consecutive_wins = 0
            self.consecutive_losses = 0
        
        # Risk metrics
        self._calculate_drawdown()
        self._calculate_sharpe_sortino()
        self._calculate_cagr()
    
    def _max_consecutive(self, pnl_list: List[float], positive: bool = True) -> int:
        """Calculate max consecutive wins/losses"""
        max_count = 0
        current_count = 0
        
        for pnl in pnl_list:
            if (pnl > 0 and positive) or (pnl < 0 and not positive):
                current_count += 1
                max_count = max(max_count, current_count)
            else:
                current_count = 0
        
        return max_count
    
    def _calculate_drawdown(self) -> None:
        """Calculate maximum and current drawdown"""
        equity = np.array(self.equity_curve)
        
        # Running maximum
        running_max = np.maximum.accumulate(equity)
        
        # Drawdown
        drawdown = (equity - running_max) / running_max
        
        self.max_drawdown = float(np.min(drawdown)) * 100
        self.current_drawdown = float(drawdown[-1]) * 100
    
    def _calculate_sharpe_sortino(self) -> None:
        """Calculate Sharpe and Sortino ratios"""
        if len(self.equity_curve) < 2:
            self.sharpe_ratio = 0
            self.sortino_ratio = 0
            return
        
        # Calculate returns
        equity = np.array(self.equity_curve)
        returns = np.diff(equity) / equity[:-1]
        
        # Annual metrics (252 trading days)
        annual_return = (self.total_return * 252 / self.trading_days)
        annual_std = np.std(returns) * np.sqrt(252)
        
        # Sharpe Ratio = (Return - Risk-Free Rate) / StdDev
        if annual_std > 0:
            self.sharpe_ratio = (annual_return - self.risk_free_rate) / annual_std
        else:
            self.sharpe_ratio = 0
        
        # Sortino Ratio = (Return - Risk-Free Rate) / DownsideDeviation
        downside_returns = returns[returns < 0]
        downside_std = np.std(downside_returns) * np.sqrt(252) if len(downside_returns) > 0 else 0
        
        if downside_std > 0:
            self.sortino_ratio = (annual_return - self.risk_free_rate) / downside_std
        else:
            self.sortino_ratio = 0 if downside_std == 0 else self.sharpe_ratio
    
    def _calculate_cagr(self) -> None:
        """Calculate Compound Annual Growth Rate"""
        years = self.trading_days / 252  # Trading days per year
        if years > 0 and self.initial_capital > 0:
            self.cagr = (
                pow(self.final_capital / self.initial_capital, 1 / years) - 1
            ) * 100
        else:
            self.cagr = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary"""
        return {
            'initial_capital': self.initial_capital,
            'final_capital': self.final_capital,
            'total_return_pct': self.total_return_pct,
            'total_pnl': self.total_pnl,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': self.win_rate,
            'profit_factor': self.profit_factor,
            'avg_win': self.avg_win,
            'avg_loss': self.avg_loss,
            'consecutive_wins': self.consecutive_wins,
            'consecutive_losses': self.consecutive_losses,
            'max_drawdown_pct': self.max_drawdown,
            'current_drawdown_pct': self.current_drawdown,
            'sharpe_ratio': self.sharpe_ratio,
            'sortino_ratio': self.sortino_ratio,
            'cagr_pct': self.cagr,
        }
    
    def print_summary(self) -> None:
        """Print human-readable summary"""
        print("\n" + "="*60)
        print("BACKTESTING RESULTS SUMMARY")
        print("="*60)
        print(f"Initial Capital:      ${self.initial_capital:,.2f}")
        print(f"Final Capital:        ${self.final_capital:,.2f}")
        print(f"Total Return:         {self.total_return_pct:,.2f}%")
        print(f"Profit/Loss:          ${self.total_pnl:,.2f}")
        print("\n--- TRADE STATISTICS ---")
        print(f"Total Trades:         {self.total_trades}")
        print(f"Winning Trades:       {self.winning_trades}")
        print(f"Losing Trades:        {self.losing_trades}")
        print(f"Win Rate:             {self.win_rate:,.2f}%")
        print(f"Profit Factor:        {self.profit_factor:.2f}")
        print(f"Avg Win:              ${self.avg_win:,.2f}")
        print(f"Avg Loss:             ${self.avg_loss:,.2f}")
        print("\n--- RISK METRICS ---")
        print(f"Max Drawdown:         {self.max_drawdown:,.2f}%")
        print(f"Sharpe Ratio:         {self.sharpe_ratio:.2f}")
        print(f"Sortino Ratio:        {self.sortino_ratio:.2f}")
        print(f"CAGR:                 {self.cagr:,.2f}%")
        print("="*60 + "\n")
