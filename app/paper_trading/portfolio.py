"""
Paper Trading System - Virtual Portfolio and Order Management
Simulates real trading without placing actual orders
"""

import logging
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import pandas as pd

from app.logger import get_logger

logger = get_logger(__name__)


class OrderType(Enum):
    """Order types"""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


class OrderStatus(Enum):
    """Order status"""
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    PARTIAL = "PARTIAL"


class OrderDirection(Enum):
    """Order direction"""
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    """Represents a single order"""
    order_id: str
    symbol: str
    direction: OrderDirection
    quantity: float
    order_type: OrderType
    price: float
    timestamp: datetime
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    filled_price: Optional[float] = None
    notes: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert order to dictionary"""
        return {
            'order_id': self.order_id,
            'symbol': self.symbol,
            'direction': self.direction.value,
            'quantity': self.quantity,
            'order_type': self.order_type.value,
            'price': self.price,
            'timestamp': self.timestamp.isoformat(),
            'status': self.status.value,
            'filled_quantity': self.filled_quantity,
            'filled_price': self.filled_price,
            'notes': self.notes,
        }


@dataclass
class Position:
    """Represents a position in a symbol"""
    symbol: str
    quantity: float
    entry_price: float
    entry_date: datetime
    current_price: float = 0.0
    current_value: float = 0.0
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    
    def update_price(self, current_price: float) -> None:
        """Update position with current market price"""
        self.current_price = current_price
        self.current_value = self.quantity * current_price
        self.unrealized_pnl = (current_price - self.entry_price) * self.quantity
        
        if self.entry_price > 0:
            self.unrealized_pnl_pct = (self.unrealized_pnl / (self.entry_price * abs(self.quantity))) * 100
        else:
            self.unrealized_pnl_pct = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert position to dictionary"""
        return {
            'symbol': self.symbol,
            'quantity': self.quantity,
            'entry_price': self.entry_price,
            'entry_date': self.entry_date.isoformat(),
            'current_price': self.current_price,
            'current_value': self.current_value,
            'unrealized_pnl': self.unrealized_pnl,
            'unrealized_pnl_pct': self.unrealized_pnl_pct,
        }


class Portfolio:
    """Virtual portfolio for paper trading"""
    
    def __init__(
        self,
        initial_capital: float = 100000.0,
        cash_percent: float = 100.0  # Start with 100% cash
    ):
        """
        Initialize portfolio
        
        Args:
            initial_capital: Starting capital
            cash_percent: Initial cash as percentage
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital * (cash_percent / 100)
        self.positions: Dict[str, Position] = {}
        self.trade_history: List[Dict[str, Any]] = []
        
        logger.info(f"Portfolio initialized: capital=${initial_capital:,.2f}")
    
    def get_portfolio_value(self) -> float:
        """Get total portfolio value (cash + positions)"""
        position_value = sum(p.current_value for p in self.positions.values())
        return self.cash + position_value
    
    def get_buying_power(self) -> float:
        """Get available cash for trading"""
        return self.cash
    
    def add_position(
        self,
        symbol: str,
        quantity: float,
        entry_price: float
    ) -> bool:
        """
        Add or update position
        
        Args:
            symbol: Stock symbol
            quantity: Quantity to add
            entry_price: Entry price per unit
            
        Returns:
            True if successful
        """
        try:
            cost = quantity * entry_price
            
            if cost > self.cash:
                logger.warning(f"Insufficient cash for {symbol}: need ${cost:,.2f}, have ${self.cash:,.2f}")
                return False
            
            self.cash -= cost
            
            if symbol in self.positions:
                # Average up/down
                pos = self.positions[symbol]
                total_quantity = pos.quantity + quantity
                total_cost = pos.quantity * pos.entry_price + quantity * entry_price
                
                pos.quantity = total_quantity
                pos.entry_price = total_cost / total_quantity if total_quantity != 0 else entry_price
                pos.update_price(entry_price)
            else:
                # New position
                self.positions[symbol] = Position(
                    symbol=symbol,
                    quantity=quantity,
                    entry_price=entry_price,
                    entry_date=datetime.now(),
                    current_price=entry_price,
                )
                self.positions[symbol].update_price(entry_price)
            
            logger.info(f"Position added: {symbol} x{quantity} @ ${entry_price}")
            return True
        
        except Exception as e:
            logger.error(f"Error adding position: {str(e)}")
            return False
    
    def close_position(
        self,
        symbol: str,
        quantity: Optional[float] = None,
        exit_price: float = 0.0
    ) -> bool:
        """
        Close position fully or partially
        
        Args:
            symbol: Stock symbol
            quantity: Quantity to close (None = all)
            exit_price: Price at which to close
            
        Returns:
            True if successful
        """
        try:
            if symbol not in self.positions:
                logger.warning(f"Position not found: {symbol}")
                return False
            
            pos = self.positions[symbol]
            close_qty = quantity if quantity is not None else pos.quantity
            
            if close_qty > pos.quantity:
                logger.warning(f"Cannot close {close_qty} units of {symbol}, only {pos.quantity} available")
                return False
            
            # Calculate P&L
            pnl = (exit_price - pos.entry_price) * close_qty
            self.cash += close_qty * exit_price
            
            # Update position
            if close_qty == pos.quantity:
                del self.positions[symbol]
                logger.info(f"Position closed: {symbol}, P&L: ${pnl:,.2f}")
            else:
                pos.quantity -= close_qty
                pos.update_price(pos.current_price)
                logger.info(f"Position partially closed: {symbol} x{close_qty}, P&L: ${pnl:,.2f}")
            
            # Record trade
            self.trade_history.append({
                'symbol': symbol,
                'quantity': close_qty,
                'entry_price': pos.entry_price,
                'exit_price': exit_price,
                'pnl': pnl,
                'timestamp': datetime.now(),
            })
            
            return True
        
        except Exception as e:
            logger.error(f"Error closing position: {str(e)}")
            return False
    
    def update_prices(self, price_data: Dict[str, float]) -> None:
        """
        Update positions with current prices
        
        Args:
            price_data: Dict of {symbol: price}
        """
        for symbol, price in price_data.items():
            if symbol in self.positions:
                self.positions[symbol].update_price(price)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get portfolio summary"""
        portfolio_value = self.get_portfolio_value()
        total_unrealized_pnl = sum(p.unrealized_pnl for p in self.positions.values())
        
        return {
            'initial_capital': self.initial_capital,
            'current_value': portfolio_value,
            'cash': self.cash,
            'total_return_pct': ((portfolio_value - self.initial_capital) / self.initial_capital) * 100,
            'unrealized_pnl': total_unrealized_pnl,
            'positions': len(self.positions),
            'trades_executed': len(self.trade_history),
        }
