"""
Broker Simulator - Virtual trading execution
Simulates real trading without placing actual orders (DEMO ONLY)
"""

import logging
from typing import Dict, Optional, List, Tuple, Any
from datetime import datetime

from app.logger import get_logger
from .portfolio import Portfolio, Order, OrderDirection, OrderStatus
from .order_manager import OrderManager

logger = get_logger(__name__)


class BrokerSimulator:
    """
    Virtual broker for paper trading
    Simulates trade execution and portfolio management
    
    ⚠️ WARNING: This is a SIMULATOR ONLY. No real trades are executed.
    """
    
    def __init__(self, initial_capital: float = 100000.0):
        """
        Initialize broker simulator
        
        Args:
            initial_capital: Starting capital for virtual trading
        """
        self.portfolio = Portfolio(initial_capital=initial_capital)
        self.order_manager = OrderManager()
        self.trade_journal: List[Dict[str, Any]] = []
        self.current_prices: Dict[str, float] = {}
        
        logger.warning("⚠️ PAPER TRADING MODE - NO REAL TRADES WILL BE PLACED")
        logger.info(f"Broker Simulator initialized with ${initial_capital:,.2f}")
    
    def place_order(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        price: float,
        order_type: str = "MARKET",
        notes: str = ""
    ) -> Tuple[bool, str]:
        """
        Place virtual order
        
        Args:
            symbol: Stock symbol
            direction: 'BUY' or 'SELL'
            quantity: Order quantity
            price: Order price
            order_type: 'MARKET' or 'LIMIT'
            notes: Order notes
            
        Returns:
            Tuple of (success, message)
        """
        try:
            # Create order
            order_id = self.order_manager.create_order(
                symbol=symbol,
                direction=direction,
                quantity=quantity,
                price=price,
                order_type=order_type,
                notes=notes
            )
            
            # Auto-execute in MARKET mode
            if order_type.upper() == "MARKET":
                self._execute_market_order(order_id, price)
                return True, f"Order {order_id} executed"
            else:
                return True, f"Order {order_id} placed (pending)"
        
        except Exception as e:
            logger.error(f"Error placing order: {str(e)}")
            return False, str(e)
    
    def _execute_market_order(self, order_id: str, execution_price: float) -> None:
        """Execute market order and update portfolio"""
        try:
            order = self.order_manager.get_order(order_id)
            if not order:
                return
            
            # Execute order
            self.order_manager.execute_order(order_id, execution_price)
            
            # Update portfolio
            if order.direction == OrderDirection.BUY:
                self.portfolio.add_position(
                    symbol=order.symbol,
                    quantity=order.quantity,
                    entry_price=execution_price
                )
            else:  # SELL
                self.portfolio.close_position(
                    symbol=order.symbol,
                    quantity=order.quantity,
                    exit_price=execution_price
                )
            
            # Record in journal
            self.trade_journal.append({
                'order_id': order_id,
                'symbol': order.symbol,
                'direction': order.direction.value,
                'quantity': order.quantity,
                'price': execution_price,
                'timestamp': datetime.now(),
                'portfolio_value': self.portfolio.get_portfolio_value(),
            })
            
            logger.info(f"Trade executed: {order.direction.value} {order.quantity} {order.symbol}")
        
        except Exception as e:
            logger.error(f"Error executing market order {order_id}: {str(e)}")
    
    def buy(
        self,
        symbol: str,
        quantity: float,
        price: float,
        notes: str = ""
    ) -> Tuple[bool, str]:
        """
        Place virtual BUY order
        
        Args:
            symbol: Stock symbol
            quantity: Quantity to buy
            price: Buy price
            notes: Order notes
            
        Returns:
            Tuple of (success, message)
        """
        return self.place_order(
            symbol=symbol,
            direction="BUY",
            quantity=quantity,
            price=price,
            notes=notes
        )
    
    def sell(
        self,
        symbol: str,
        quantity: float,
        price: float,
        notes: str = ""
    ) -> Tuple[bool, str]:
        """
        Place virtual SELL order
        
        Args:
            symbol: Stock symbol
            quantity: Quantity to sell
            price: Sell price
            notes: Order notes
            
        Returns:
            Tuple of (success, message)
        """
        return self.place_order(
            symbol=symbol,
            direction="SELL",
            quantity=quantity,
            price=price,
            notes=notes
        )
    
    def update_prices(self, price_data: Dict[str, float]) -> None:
        """
        Update current market prices for all positions
        
        Args:
            price_data: Dict of {symbol: current_price}
        """
        self.current_prices = price_data
        self.portfolio.update_prices(price_data)
        logger.debug(f"Updated prices for {len(price_data)} symbols")
    
    def get_positions(self) -> List[Dict[str, Any]]:
        """Get all open positions"""
        return [p.to_dict() for p in self.portfolio.positions.values()]
    
    def get_position(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get position for specific symbol"""
        if symbol in self.portfolio.positions:
            return self.portfolio.positions[symbol].to_dict()
        return None
    
    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Get portfolio summary"""
        summary = self.portfolio.get_summary()
        summary['positions'] = self.get_positions()
        return summary
    
    def get_performance(self) -> Dict[str, Any]:
        """Get performance metrics"""
        portfolio_value = self.portfolio.get_portfolio_value()
        initial_capital = self.portfolio.initial_capital
        
        # Calculate P&L
        total_realized_pnl = sum(t.get('pnl', 0) for t in self.portfolio.trade_history)
        total_unrealized_pnl = sum(
            p.unrealized_pnl for p in self.portfolio.positions.values()
        )
        
        return {
            'portfolio_value': portfolio_value,
            'initial_capital': initial_capital,
            'total_return_pct': (
                (portfolio_value - initial_capital) / initial_capital * 100
            ),
            'realized_pnl': total_realized_pnl,
            'unrealized_pnl': total_unrealized_pnl,
            'total_pnl': total_realized_pnl + total_unrealized_pnl,
            'num_trades': len(self.portfolio.trade_history),
            'open_positions': len(self.portfolio.positions),
        }
    
    def get_trade_journal(self) -> List[Dict[str, Any]]:
        """Get complete trade journal"""
        return self.trade_journal
    
    def export_journal_csv(self, filepath: str) -> bool:
        """
        Export trade journal to CSV
        
        Args:
            filepath: Path to save CSV
            
        Returns:
            True if successful
        """
        try:
            import pandas as pd
            df = pd.DataFrame(self.trade_journal)
            df.to_csv(filepath, index=False)
            logger.info(f"Journal exported to {filepath}")
            return True
        except Exception as e:
            logger.error(f"Error exporting journal: {str(e)}")
            return False
