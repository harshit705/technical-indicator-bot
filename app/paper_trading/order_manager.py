"""
Order Manager - Manages order lifecycle and execution
"""

import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import uuid

from app.logger import get_logger
from .portfolio import Order, OrderType, OrderStatus, OrderDirection, Position

logger = get_logger(__name__)


class OrderManager:
    """Manages order lifecycle and execution simulation"""
    
    def __init__(self):
        """Initialize OrderManager"""
        self.orders: Dict[str, Order] = {}
        self.executed_orders: List[Order] = []
        
        logger.info("OrderManager initialized")
    
    def create_order(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        price: float,
        order_type: str = "MARKET",
        notes: str = ""
    ) -> str:
        """
        Create new order
        
        Args:
            symbol: Stock symbol
            direction: 'BUY' or 'SELL'
            quantity: Order quantity
            price: Order price
            order_type: 'MARKET' or 'LIMIT'
            notes: Order notes
            
        Returns:
            Order ID
        """
        try:
            # Validate inputs
            if quantity <= 0:
                raise ValueError("Order quantity must be positive")
            
            if price <= 0:
                raise ValueError("Order price must be positive")
            
            direction_enum = OrderDirection[direction.upper()]
            order_type_enum = OrderType[order_type.upper()]
            
            # Create order
            order_id = str(uuid.uuid4())[:8]
            order = Order(
                order_id=order_id,
                symbol=symbol,
                direction=direction_enum,
                quantity=quantity,
                order_type=order_type_enum,
                price=price,
                timestamp=datetime.now(),
                notes=notes,
            )
            
            self.orders[order_id] = order
            logger.info(f"Order created: {order_id} - {direction} {quantity} x {symbol} @ ${price}")
            
            return order_id
        
        except Exception as e:
            logger.error(f"Error creating order: {str(e)}")
            raise
    
    def execute_order(
        self,
        order_id: str,
        execution_price: Optional[float] = None
    ) -> bool:
        """
        Execute order at given price
        
        Args:
            order_id: Order ID to execute
            execution_price: Price at which to execute (None = market)
            
        Returns:
            True if successful
        """
        try:
            if order_id not in self.orders:
                logger.warning(f"Order not found: {order_id}")
                return False
            
            order = self.orders[order_id]
            
            if order.status != OrderStatus.PENDING:
                logger.warning(f"Order {order_id} is already {order.status.value}")
                return False
            
            # Execute order
            final_price = execution_price if execution_price is not None else order.price
            
            order.filled_quantity = order.quantity
            order.filled_price = final_price
            order.status = OrderStatus.FILLED
            
            self.executed_orders.append(order)
            logger.info(
                f"Order executed: {order_id} - {order.quantity} {order.symbol} @ ${final_price}"
            )
            
            return True
        
        except Exception as e:
            logger.error(f"Error executing order: {str(e)}")
            return False
    
    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel pending order
        
        Args:
            order_id: Order ID to cancel
            
        Returns:
            True if successful
        """
        try:
            if order_id not in self.orders:
                logger.warning(f"Order not found: {order_id}")
                return False
            
            order = self.orders[order_id]
            
            if order.status != OrderStatus.PENDING:
                logger.warning(f"Cannot cancel {order.status.value} order")
                return False
            
            order.status = OrderStatus.CANCELLED
            logger.info(f"Order cancelled: {order_id}")
            
            return True
        
        except Exception as e:
            logger.error(f"Error cancelling order: {str(e)}")
            return False
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order details"""
        return self.orders.get(order_id)
    
    def get_pending_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all pending orders, optionally filtered by symbol"""
        pending = [
            o for o in self.orders.values()
            if o.status == OrderStatus.PENDING
        ]
        
        if symbol:
            pending = [o for o in pending if o.symbol == symbol]
        
        return pending
    
    def get_executed_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all executed orders"""
        executed = self.executed_orders
        
        if symbol:
            executed = [o for o in executed if o.symbol == symbol]
        
        return executed
