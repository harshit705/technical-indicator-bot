"""
Production-Grade Configuration Module
Manages all system settings for professional trading platform
"""

import os
from pathlib import Path
from typing import Dict, List, Any

# Load environment variables
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass

# ============================================
# STOCK SYMBOLS & TRADING PARAMETERS
# ============================================

STOCK_SYMBOLS = [
    "RELIANCE.NS",      # Reliance Industries
    "TCS.NS",           # Tata Consultancy Services
    "INFY.NS",          # Infosys
    "WIPRO.NS",         # Wipro
    "HDFC.NS",          # HDFC Bank
    "MARUTI.NS",        # Maruti Suzuki
    "HCLTECH.NS",       # HCL Technologies
]

DEFAULT_STOCK = "RELIANCE.NS"

TIMEFRAME = "1d"  # Daily candles
LOOKBACK_DAYS = 500

# ============================================
# TECHNICAL INDICATORS
# ============================================

INDICATORS = {
    "RSI": {
        "period": 14,
        "overbought": 70,
        "oversold": 30,
    },
    "EMA": {
        "short_period": 20,
        "long_period": 50,
    },
    "MACD": {
        "fast_period": 12,
        "slow_period": 26,
        "signal_period": 9,
    },
    "ATR": {
        "period": 14,
    },
    "BOLLINGER": {
        "period": 20,
        "std_dev": 2,
    },
}

# ============================================
# SIGNAL ENGINE V2 - PROFESSIONAL
# ============================================

SIGNAL_ENGINE_V2 = {
    "rsi_overbought": 70,
    "rsi_oversold": 30,
    "rsi_neutral_low": 40,
    "rsi_neutral_high": 60,
    "volume_spike_threshold": 1.5,
    "adx_threshold": 25.0,
    "use_multi_timeframe": True,
    "min_confidence_for_signal": 45.0,
    
    # Component weights (sum = 100%)
    "weights": {
        "ema_trend": 25,
        "macd_momentum": 20,
        "rsi_reversal": 20,
        "volume_confirmation": 15,
        "price_action": 20,
    }
}

# ============================================
# AI/ML MODEL CONFIGURATION
# ============================================

AI_MODEL = {
    "model_type": "random_forest",  # Options: 'random_forest', 'xgboost', 'logistic_regression'
    "use_calibration": True,
    "random_state": 42,
    
    # Random Forest hyperparameters
    "n_estimators": 100,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    
    # Training configuration
    "cv_folds": 5,  # Time-series cross-validation folds
    "feature_engineering": True,
    "probability_calibration": True,
}

# ============================================
# RISK MANAGEMENT - INSTITUTIONAL GRADE
# ============================================

RISK_MANAGEMENT = {
    # ATR-based stop loss and take profit
    "atr_period": 14,
    "stop_loss_multiplier": 1.5,      # SL = Price - 1.5 × ATR
    "take_profit_multiplier": 3.0,    # TP = Price + 3.0 × ATR
    "min_risk_reward_ratio": 1.5,
    
    # Position-level controls
    "max_position_size_percent": 5.0,  # Max 5% per symbol
    "max_risk_per_trade_percent": 2.0, # Risk max 2% per trade
    
    # Portfolio-level controls
    "max_daily_loss_percent": 3.0,     # Stop trading if -3% daily loss
    "max_open_positions": 5,           # Never more than 5 open trades
    "max_correlation": 0.7,            # Max correlation with other positions
    
    # Volume filter
    "volume_spike_threshold": 1.5,
    
    # Signal quality
    "min_signal_confidence": 50.0,
    "max_confidence_cap": 95.0,
}

# ============================================
# POSITION SIZING ALGORITHMS
# ============================================

POSITION_SIZING = {
    "method": "fixed_risk",  # Options: 'fixed_risk', 'kelly', 'percentage'
    
    # Fixed Risk method
    "fixed_risk_percent": 2.0,          # Risk 2% per trade
    
    # Kelly Criterion
    "kelly_fraction": 0.25,             # Use 25% of Kelly for safety
    
    # Percentage method
    "position_percent": 5.0,
    
    # Constraints
    "max_position_percent": 5.0,
}

# ============================================
# DATA PIPELINE
# ============================================

DATA_PIPELINE = {
    "cache_dir": "cache",
    "cache_expiry_hours": 4,
    
    # Data freshness validation
    "max_data_age_hours": 4,
    "min_rows_required": 2,
    "gap_tolerance_hours": 24,
    
    # Fallback strategy: realtime → cached → historical
    "use_cache_fallback": True,
    "retry_attempts": 3,
    "retry_delay_seconds": 2,
}

# ============================================
# BACKTESTING
# ============================================

BACKTESTING = {
    "initial_capital": 100000.0,
    "risk_per_trade": 2.0,
    "max_position_size_percent": 5.0,
    "max_open_positions": 5,
    "commission": 0.001,  # 0.1%
    
    # Walk-forward testing
    "train_ratio": 0.7,
    "walk_forward_period_days": 63,  # ~3 months
}

# ============================================
# PAPER TRADING
# ============================================

PAPER_TRADING = {
    "initial_capital": 100000.0,
    "commission": 0.001,  # 0.1%
    "slippage": 0.0005,   # 0.05% slippage estimation
    "enable_trading": False,  # Safety: requires explicit enable
}

# ============================================
# LOGGING & MONITORING
# ============================================

LOGGING = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": "logs/bot.log",
    "json_logging": True,
    "json_log_file": "logs/bot.json",
    "max_log_size_mb": 100,
    "backup_count": 5,
}

# ============================================
# WEB SERVER
# ============================================

FLASK_CONFIG = {
    "host": "0.0.0.0",
    "port": int(os.getenv("PORT", 5000)),
    "debug": os.getenv("DEBUG", "False").lower() == "true",
    "secret_key": os.getenv("SECRET_KEY", "dev-key-change-in-production"),
}

# ============================================
# MONITORING & HEALTH CHECK
# ============================================

HEALTH_CHECK = {
    "enabled": True,
    "check_interval_seconds": 60,
    "cpu_threshold_percent": 80,
    "memory_threshold_percent": 85,
}

# ============================================
# API CONFIGURATION
# ============================================

API_CONFIG = {
    "alpha_vantage_key": os.getenv("ALPHA_VANTAGE_API_KEY", ""),
    "zerodha_api_key": os.getenv("ZERODHA_API_KEY", ""),
    "zerodha_api_secret": os.getenv("ZERODHA_API_SECRET", ""),
    "broker_connect_timeout": 10,
    "api_rate_limit": 60,  # Requests per minute
}

# ============================================
# FEATURE FLAGS
# ============================================

FEATURES = {
    "enable_backtesting": True,
    "enable_paper_trading": False,  # Must be explicitly enabled
    "enable_real_trading": False,   # Must be explicitly enabled
    "enable_websocket": False,
    "enable_multi_asset": True,
    "enable_crypto": False,
    "enable_futures": False,
    "enable_options": False,
}
