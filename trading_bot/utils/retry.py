import time
import random
import asyncio
import logging
from functools import wraps
from typing import Type, Tuple, Union, Callable, Any

logger = logging.getLogger("RetryUtil")

def retry(
    exceptions: Union[Type[Exception], Tuple[Type[Exception], ...]] = Exception,
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    jitter: bool = True,
):
    """
    Decorator that retries a synchronous or asynchronous function on specified exceptions.
    Uses exponential backoff with optional random jitter.
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        if asyncio.iscoroutinefunction(func):
            @wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                delay = initial_delay
                for attempt in range(1, max_attempts + 1):
                    try:
                        return await func(*args, **kwargs)
                    except exceptions as e:
                        if attempt == max_attempts:
                            logger.error(
                                "Async function %s failed after %d attempts. Exception: %s",
                                func.__name__, max_attempts, e
                            )
                            raise e
                        
                        actual_delay = delay
                        if jitter:
                            actual_delay *= random.uniform(0.8, 1.2)
                        
                        logger.warning(
                            "Async function %s raised %s. Retrying in %.2fs (attempt %d/%d)...",
                            func.__name__, type(e).__name__, actual_delay, attempt, max_attempts
                        )
                        await asyncio.sleep(actual_delay)
                        delay *= backoff_factor
            return async_wrapper
        else:
            @wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                delay = initial_delay
                for attempt in range(1, max_attempts + 1):
                    try:
                        return func(*args, **kwargs)
                    except exceptions as e:
                        if attempt == max_attempts:
                            logger.error(
                                "Sync function %s failed after %d attempts. Exception: %s",
                                func.__name__, max_attempts, e
                            )
                            raise e
                        
                        actual_delay = delay
                        if jitter:
                            actual_delay *= random.uniform(0.8, 1.2)
                        
                        logger.warning(
                            "Sync function %s raised %s. Retrying in %.2fs (attempt %d/%d)...",
                            func.__name__, type(e).__name__, actual_delay, attempt, max_attempts
                        )
                        time.sleep(actual_delay)
                        delay *= backoff_factor
            return sync_wrapper
    return decorator
