"""Data pipeline module - Real-time capable, fallback, and data quality management."""

from .data_sources import DataSourceManager
from .freshness_validator import DataFreshnessValidator

__all__ = ["DataSourceManager", "DataFreshnessValidator"]
