"""
Async Helpers for Concurrent Operations
Handles async data fetching and session management
"""

import logging
import asyncio
from typing import Any, List, Callable, Optional
from contextlib import asynccontextmanager
import aiohttp

logger = logging.getLogger(__name__)


def run_async(coro: Any) -> Any:
    """
    Run async coroutine in sync context
    
    Args:
        coro: Coroutine to execute
        
    Returns:
        Result of coroutine execution
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # If event loop is already running, create new one
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return loop.run_in_executor(pool, asyncio.run, coro)
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        # No event loop, create new one
        return asyncio.run(coro)


@asynccontextmanager
async def create_async_session(
    timeout: float = 30.0,
    connector_limit: int = 100,
    connector_limit_per_host: int = 30
) -> Any:
    """
    Create aiohttp ClientSession with optimal settings
    
    Args:
        timeout: Request timeout in seconds
        connector_limit: Max total connections
        connector_limit_per_host: Max connections per host
        
    Yields:
        aiohttp.ClientSession instance
        
    Example:
        async with create_async_session() as session:
            async with session.get(url) as resp:
                data = await resp.json()
    """
    timeout_obj = aiohttp.ClientTimeout(total=timeout)
    connector = aiohttp.TCPConnector(
        limit=connector_limit,
        limit_per_host=connector_limit_per_host,
        ssl=False
    )
    
    session = aiohttp.ClientSession(
        timeout=timeout_obj,
        connector=connector
    )
    
    try:
        yield session
    finally:
        await session.close()


async def fetch_multiple(
    urls: List[str],
    timeout: float = 30.0,
    max_concurrent: int = 5,
) -> List[Optional[Any]]:
    """
    Fetch multiple URLs concurrently with rate limiting
    
    Args:
        urls: List of URLs to fetch
        timeout: Request timeout
        max_concurrent: Max concurrent requests
        
    Returns:
        List of responses (None for failed requests)
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def bounded_fetch(session: aiohttp.ClientSession, url: str) -> Optional[Any]:
        async with semaphore:
            try:
                async with session.get(url, timeout=timeout) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    else:
                        logger.warning(f"Failed to fetch {url}: HTTP {resp.status}")
                        return None
            except asyncio.TimeoutError:
                logger.error(f"Timeout fetching {url}")
                return None
            except Exception as e:
                logger.error(f"Error fetching {url}: {str(e)}")
                return None
    
    async with create_async_session(timeout=timeout) as session:
        tasks = [bounded_fetch(session, url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=False)
    
    return results


async def async_batch_operation(
    items: List[Any],
    operation: Callable,
    batch_size: int = 10,
    delay_between_batches: float = 0.0
) -> List[Any]:
    """
    Execute async operation on items in batches
    
    Args:
        items: Items to process
        operation: Async function to apply to each item
        batch_size: Size of each batch
        delay_between_batches: Delay between batches in seconds
        
    Returns:
        List of results
    """
    results = []
    
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        batch_results = await asyncio.gather(
            *[operation(item) for item in batch],
            return_exceptions=False
        )
        results.extend(batch_results)
        
        if delay_between_batches > 0 and i + batch_size < len(items):
            await asyncio.sleep(delay_between_batches)
    
    return results
