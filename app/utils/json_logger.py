"""
Structured JSON Logging Module
Provides production-grade JSON logging for monitoring and analysis
"""

import logging
import json
from typing import Dict, Any
from datetime import datetime
from pythonjsonlogger import jsonlogger


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """Custom JSON formatter with additional context"""
    
    def add_fields(
        self,
        log_record: Dict[str, Any],
        record: logging.LogRecord,
        message_dict: Dict[str, Any]
    ) -> None:
        """
        Add custom fields to JSON log record
        
        Args:
            log_record: Log record dict to populate
            record: LogRecord instance
            message_dict: Message dict
        """
        super().add_fields(log_record, record, message_dict)
        
        # Add timestamp in ISO format
        log_record["timestamp"] = datetime.utcnow().isoformat()
        
        # Add log level as string
        log_record["level"] = record.levelname
        
        # Add logger name
        log_record["logger"] = record.name
        
        # Add process and thread info
        log_record["process_id"] = record.process
        log_record["thread_id"] = record.thread
        
        # Add module and function info
        log_record["module"] = record.module
        log_record["function"] = record.funcName
        log_record["line_number"] = record.lineno
        
        # Add exception info if present
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)


def setup_json_logging(
    log_file: str = "app.log",
    level: str = "INFO"
) -> None:
    """
    Configure JSON logging for the application
    
    Args:
        log_file: Path to log file
        level: Logging level
        
    Example:
        setup_json_logging("bot.log", "DEBUG")
        logger = logging.getLogger(__name__)
        logger.info("Application started")
    """
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(level)
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # JSON file handler
    try:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        json_formatter = CustomJsonFormatter()
        file_handler.setFormatter(json_formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"Failed to set up file logging: {e}")
    
    # Console handler (human-readable)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)


def log_event(
    event_type: str,
    message: str,
    **kwargs: Any
) -> None:
    """
    Log a structured event with custom fields
    
    Args:
        event_type: Type of event (e.g., 'SIGNAL', 'TRADE', 'ERROR')
        message: Event message
        **kwargs: Additional fields to log
        
    Example:
        log_event("TRADE", "BUY signal generated",
                 symbol="RELIANCE.NS", confidence=85.5, price=2500.50)
    """
    logger = logging.getLogger(__name__)
    
    log_data = {
        "event_type": event_type,
        "message": message,
        **kwargs
    }
    
    logger.info(json.dumps(log_data))
