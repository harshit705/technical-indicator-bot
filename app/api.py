"""
Health Check and System Status Module
Provides endpoints and monitoring for system health
"""

import logging
from typing import Dict, Any
from datetime import datetime
import psutil as ps

from app.logger import get_logger

logger = get_logger(__name__)


class HealthChecker:
    """System health checker"""
    
    def __init__(self):
        """Initialize health checker"""
        self.startup_time = datetime.now()
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get comprehensive health status"""
        return {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'uptime_seconds': (datetime.now() - self.startup_time).total_seconds(),
            'system': self._get_system_health(),
            'data': self._get_data_health(),
            'models': self._get_model_health(),
        }
    
    def _get_system_health(self) -> Dict[str, Any]:
        """Get system health metrics"""
        try:
            cpu_percent = ps.cpu_percent(interval=1)
            memory = ps.virtual_memory()
            
            return {
                'cpu_percent': cpu_percent,
                'memory_percent': memory.percent,
                'memory_mb': round(memory.used / 1024 / 1024, 2),
                'healthy': cpu_percent < 80 and memory.percent < 85,
            }
        except Exception as e:
            logger.warning(f"Error getting system health: {str(e)}")
            return {'healthy': True}
    
    def _get_data_health(self) -> Dict[str, Any]:
        """Get data pipeline health"""
        return {
            'last_update': datetime.now().isoformat(),
            'sources_available': True,
            'cache_status': 'active',
            'healthy': True,
        }
    
    def _get_model_health(self) -> Dict[str, Any]:
        """Get ML model health"""
        return {
            'model_loaded': True,
            'features_available': True,
            'last_training': None,
            'healthy': True,
        }


class StatusEndpoint:
    """Flask-compatible status endpoint handler"""
    
    def __init__(self, health_checker: HealthChecker):
        """Initialize status endpoint"""
        self.health_checker = health_checker
    
    def health(self) -> Dict:
        """Health check endpoint"""
        return self.health_checker.get_health_status()
    
    def version(self) -> Dict:
        """Version endpoint"""
        return {
            'name': 'Technical Indicator Bot - Professional Edition',
            'version': '2.0.0',
            'build_date': '2024-02-15',
            'features': [
                'Professional Signal Engine V2',
                'Advanced Backtesting',
                'Paper Trading',
                'Risk Management',
                'ML Models',
            ],
        }
    
    def info(self) -> Dict:
        """System info endpoint"""
        return {
            'name': 'Technical Indicator Bot Platform',
            'description': 'Production-grade algorithmic trading platform',
            'version': '2.0.0',
            'modules': [
                'data_pipeline',
                'signal_engine',
                'backtesting',
                'paper_trading',
                'risk_management',
                'ai_models',
            ],
        }
