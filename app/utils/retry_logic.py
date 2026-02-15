"""
Retry Logic with Exponential Backoff
Provides robust retry mechanisms for API calls and network operations
"""

import logging
from typing import Callable, Any, Optional, Type, TypeVar
from functools import wraps
import asyncio
import time

logger = logging.getLogger(__name__)

T = TypeVar("T")


def retry_with_backoff(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 32.0,
    backoff_factor: float = 2.0,
    exceptions: tuple = (Exception,),
) -> Callable:
    """
    Decorator for retry logic with exponential backoff
    
    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds
        max_delay: Maximum delay between retries
        backoff_factor: Multiplier for exponential backoff
        exceptions: Tuple of exceptions to catch and retry on
        
    Returns:
        Decorated function with retry logic
        
    Example:
        @retry_with_backoff(max_retries=3)
        def api_call():
            return requests.get("https://api.example.com")
    """
    
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_retries:
                        logger.error(
                            f"All {max_retries + 1} attempts failed for {func.__name__}: {str(e)}"
                        )
                        raise
                    
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_retries + 1} failed for {func.__name__}. "
                        f"Retrying in {delay:.1f}s. Error: {str(e)}"
                    )
                    time.sleep(delay)
                    delay = min(delay * backoff_factor, max_delay)
        
        return wrapper
    
    return decorator


class AsyncRetry:
    """Async retry helper with exponential backoff"""
    
    def __init__(
        self,
        max_retries: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 32.0,
        backoff_factor: float = 2.0,
    ):
        """Initialize AsyncRetry"""
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
    
    async def execute(
        self,
        coro: Callable,
        *args: Any,
        **kwargs: Any
    ) -> Any:
        """
        Execute async coroutine with retries
        
        Args:
            coro: Async function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            Result of coroutine
        """
        delay = self.initial_delay
        last_exception = None
        
        for attempt in range(self.max_retries + 1):
            try:
                return await coro(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt == self.max_retries:
                    logger.error(
                        f"All {self.max_retries + 1} async attempts failed: {str(e)}"
                    )
                    raise
                
                logger.warning(
                    f"Async attempt {attempt + 1}/{self.max_retries + 1} failed. "
                    f"Retrying in {delay:.1f}s"
                )
                await asyncio.sleep(delay)
                delay = min(delay * self.backoff_factor, self.max_delay)
        
        if last_exception:
            raise last_exception
