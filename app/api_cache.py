"""
API Caching and Rate Limiting Module
Prevents duplicate API calls and handles Alpha Vantage rate limiting
Production-grade caching with time-based expiration
"""

import logging
import time
from typing import Optional, Dict, Any, Callable
from datetime import datetime, timedelta
from functools import wraps
from threading import Lock

from app.logger import get_logger

logger = get_logger(__name__)


class APICache:
    """Simple in-memory cache for API responses with TTL"""

    def __init__(self, default_ttl_seconds: int = 60):
        """
        Initialize API cache
        
        Args:
            default_ttl_seconds: Default time-to-live for cached items (default: 60s)
        """
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.default_ttl = default_ttl_seconds
        self.lock = Lock()
        logger.info(f"APICache initialized with {default_ttl_seconds}s TTL")

    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache if valid
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if expired/not found
        """
        with self.lock:
            if key not in self.cache:
                logger.debug(f"Cache miss: {key}")
                return None

            entry = self.cache[key]
            
            # Check if expired
            if datetime.now() > entry['expires_at']:
                del self.cache[key]
                logger.debug(f"Cache expired: {key}")
                return None

            logger.debug(f"Cache hit: {key}")
            return entry['value']

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        """
        Store value in cache with TTL
        
        Args:
            key: Cache key
            value: Value to cache
            ttl_seconds: Custom TTL (uses default if None)
        """
        ttl = ttl_seconds or self.default_ttl
        with self.lock:
            self.cache[key] = {
                'value': value,
                'expires_at': datetime.now() + timedelta(seconds=ttl),
                'created_at': datetime.now()
            }
            logger.debug(f"Cached {key} (TTL: {ttl}s)")

    def clear(self) -> None:
        """Clear all cached items"""
        with self.lock:
            self.cache.clear()
            logger.info("Cache cleared")

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.lock:
            valid_entries = 0
            expired_entries = 0
            for entry in self.cache.values():
                if datetime.now() > entry['expires_at']:
                    expired_entries += 1
                else:
                    valid_entries += 1
            
            return {
                'valid_entries': valid_entries,
                'expired_entries': expired_entries,
                'total_size': len(self.cache)
            }


class RateLimiter:
    """Rate limiter for API calls"""

    def __init__(self, max_calls: int = 500, time_window_seconds: int = 3600):
        """
        Initialize rate limiter
        
        Args:
            max_calls: Maximum calls allowed in time window
            time_window_seconds: Time window in seconds (default: 3600 = 1 hour)
        """
        self.max_calls = max_calls
        self.time_window = time_window_seconds
        self.calls: Dict[str, list] = {}
        self.lock = Lock()
        logger.info(
            f"RateLimiter initialized: {max_calls} calls per {time_window_seconds}s"
        )

    def is_rate_limited(self, identifier: str = "default") -> bool:
        """
        Check if request is rate limited
        
        Args:
            identifier: Unique identifier (e.g., API key, IP, symbol)
            
        Returns:
            True if rate limited, False if request is allowed
        """
        with self.lock:
            now = time.time()
            cutoff = now - self.time_window

            # Initialize if not exists
            if identifier not in self.calls:
                self.calls[identifier] = []

            # Remove old calls outside the window
            self.calls[identifier] = [
                call_time for call_time in self.calls[identifier]
                if call_time > cutoff
            ]

            # Check if rate limited
            if len(self.calls[identifier]) >= self.max_calls:
                logger.warning(
                    f"Rate limit exceeded for {identifier}: "
                    f"{len(self.calls[identifier])} calls in last {self.time_window}s"
                )
                return True

            # Log call
            self.calls[identifier].append(now)
            remaining = self.max_calls - len(self.calls[identifier])
            logger.debug(
                f"API call allowed for {identifier}: {remaining} remaining"
            )
            return False

    def get_retry_after(self, identifier: str = "default") -> Optional[int]:
        """
        Get seconds to wait before next request
        
        Args:
            identifier: Unique identifier
            
        Returns:
            Seconds to wait or None if not rate limited
        """
        with self.lock:
            if identifier not in self.calls or len(self.calls[identifier]) == 0:
                return None

            oldest_call = min(self.calls[identifier])
            retry_time = oldest_call + self.time_window
            wait_seconds = int(retry_time - time.time())
            
            return max(0, wait_seconds)


# Global instances
api_cache = APICache(default_ttl_seconds=60)  # 60-second cache for API responses
rate_limiter = RateLimiter(max_calls=500, time_window_seconds=3600)  # 500/hour


def cache_api_response(ttl_seconds: int = 60) -> Callable:
    """
    Decorator to cache API responses
    
    Args:
        ttl_seconds: Cache time-to-live in seconds
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Create cache key from function name and arguments
            # Extract symbol if available (common first argument)
            symbol = args[0] if (len(args) > 0 and isinstance(args[0], str)) else "unknown"
            cache_key = f"{func.__name__}_{symbol}"

            # Try to get from cache
            cached_value = api_cache.get(cache_key)
            if cached_value is not None:
                logger.info(f"Returning cached response for {cache_key}")
                return cached_value

            # Call actual function
            result = func(*args, **kwargs)

            # Cache result if valid
            if result is not None:
                api_cache.set(cache_key, result, ttl_seconds=ttl_seconds)

            return result

        return wrapper
    return decorator


def check_rate_limit(identifier: str = "alpha_vantage") -> Callable:
    """
    Decorator to enforce rate limiting on API calls
    
    Args:
        identifier: Rate limit identifier
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Check rate limit
            if rate_limiter.is_rate_limited(identifier):
                retry_after = rate_limiter.get_retry_after(identifier)
                error_msg = (
                    f"Rate limit exceeded. Try again in {retry_after} seconds. "
                    f"Free tier allows 500 calls/day. "
                    f"Upgrade at https://www.alphavantage.co/"
                )
                logger.error(error_msg)
                return {
                    "error": error_msg,
                    "retry_after": retry_after
                }

            # Call actual function
            return func(*args, **kwargs)

        return wrapper
    return decorator
