"""
Logging and Monitoring Utilities
Centralized logging configuration with performance monitoring
"""

import logging
import logging.handlers
import os
from pathlib import Path
from datetime import datetime
import functools
import time
from typing import Callable, Any

# Create logs directory if it doesn't exist
LOGS_DIR = Path(__file__).parent.parent / "logs"
LOGS_DIR.mkdir(exist_ok=True)


class PerformanceLogger:
    """Monitor and log function performance metrics"""

    @staticmethod
    def log_performance(func: Callable) -> Callable:
        """
        Decorator to measure and log function execution time
        
        Args:
            func: Function to wrap
            
        Returns:
            Wrapped function with performance logging
        """
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            logger = logging.getLogger(func.__module__)
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                elapsed_time = time.time() - start_time
                
                # Log if execution is slow (>1 second)
                if elapsed_time > 1.0:
                    logger.warning(
                        f"Slow execution: {func.__name__} took {elapsed_time:.2f}s"
                    )
                else:
                    logger.debug(
                        f"{func.__name__} executed in {elapsed_time:.3f}s"
                    )
                
                return result
            
            except Exception as e:
                elapsed_time = time.time() - start_time
                logger.error(
                    f"Error in {func.__name__} after {elapsed_time:.2f}s: {str(e)}"
                )
                raise
        
        return wrapper


def setup_logging(
    log_level: str = "INFO",
    log_file: str = "bot.log",
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> None:
    """
    Configure logging for the entire application
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Log file name
        max_bytes: Maximum log file size before rotation
        backup_count: Number of backup files to keep
    """
    log_file_path = LOGS_DIR / log_file

    # Create root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        log_file_path,
        maxBytes=max_bytes,
        backupCount=backup_count
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    root_logger.info(f"Logging configured: level={log_level}, file={log_file_path}")


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the given name
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class MetricsCollector:
    """Collect and report performance metrics"""

    def __init__(self):
        """Initialize metrics collector"""
        self.metrics = {}
        self.logger = get_logger(__name__)

    def record_metric(self, metric_name: str, value: float, unit: str = "") -> None:
        """
        Record a performance metric
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            unit: Unit of measurement
        """
        if metric_name not in self.metrics:
            self.metrics[metric_name] = []
        
        self.metrics[metric_name].append(value)
        self.logger.debug(f"Metric: {metric_name}={value}{unit}")

    def get_summary(self) -> dict:
        """
        Get summary statistics for all metrics
        
        Returns:
            Dictionary with min, max, avg for each metric
        """
        import statistics
        
        summary = {}
        for metric_name, values in self.metrics.items():
            if values:
                summary[metric_name] = {
                    'count': len(values),
                    'min': min(values),
                    'max': max(values),
                    'avg': statistics.mean(values),
                    'total': sum(values)
                }
        
        return summary

    def log_summary(self) -> None:
        """Log metrics summary"""
        summary = self.get_summary()
        self.logger.info("=== Performance Metrics Summary ===")
        
        for metric_name, stats in summary.items():
            self.logger.info(
                f"{metric_name}: avg={stats['avg']:.3f}, "
                f"min={stats['min']:.3f}, max={stats['max']:.3f}, "
                f"count={stats['count']}"
            )
        
        self.logger.info("=" * 40)


# Global metrics collector
metrics = MetricsCollector()
