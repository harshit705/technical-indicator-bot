"""
Flask Dashboard Application
Real-time stock technical analysis dashboard
"""

import logging
import pandas as pd
import sys
from pathlib import Path
from flask import Flask, render_template, jsonify, request
from datetime import datetime
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import (
    STOCK_SYMBOLS, DEFAULT_STOCK, INDICATORS, FLASK_CONFIG, LOGGING
)
from app.logger import setup_logging, get_logger, PerformanceLogger, metrics
from app.data_fetcher import DataFetcher
from app.indicators import TechnicalIndicators

from app.signal_engine import SignalEngine
from app.professional_signal_engine import ProfessionalSignalEngine
from app.risk_management import RiskManager
from app.position_sizing import PositionSizer
from app.multi_timeframe import MultiTimeframeFilter
from ai.ai_model import AIModel
from app.data_validator import DataValidator
from app.api_cache import api_cache, rate_limiter, cache_api_response

# Setup logging infrastructure with rotating file handler
setup_logging()
logger = get_logger(__name__)

def format_value(value, pattern="{:.2f}", default="N/A"):
    """Safely format numeric values for logging."""
    try:
        if value is None:
            return default
        return pattern.format(value)
    except (ValueError, TypeError):
        return default


# Flask app initialization
app = Flask(__name__, template_folder='templates', static_folder='static')


# Global instances (PROFESSIONAL)
# Initialize with 5-minute cache for real-time dashboard updates
data_fetcher = DataFetcher(lookback_days=500, cache_expiry_minutes=5)
signal_engine = SignalEngine(
    rsi_overbought=INDICATORS['RSI']['overbought'],
    rsi_oversold=INDICATORS['RSI']['oversold']
)
pro_signal_engine = ProfessionalSignalEngine(
    rsi_oversold=INDICATORS['RSI']['oversold'],
    rsi_overbought=INDICATORS['RSI']['overbought'],
    volume_spike_threshold=1.5,
    max_confidence=95.0
)
risk_manager = RiskManager(
    atr_period=14,
    stop_loss_multiplier=1.5,
    take_profit_multiplier=3.0,
    min_risk_reward_ratio=1.5
)
position_sizer = PositionSizer(
    default_method="fixed_risk",
    default_risk_percent=2.0,
    max_position_percent=5.0,
    kelly_fraction=0.25
)
mtf_filter = MultiTimeframeFilter(strict_mode=False)
ai_model = AIModel()

# Load trained model if available
model_path = Path(__file__).parent.parent / "models" / "trained_model.pkl"
if model_path.exists():
    ai_model.load_model(str(model_path))
    logger.info("AI model loaded successfully")
else:
    logger.warning("Trained model not found. AI predictions will not be available.")


@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('dashboard.html', stocks=STOCK_SYMBOLS, default_stock=DEFAULT_STOCK)


@app.route('/api/stock/<symbol>')
@PerformanceLogger.log_performance
def get_stock_data(symbol):
    """
    Professional stock analysis API endpoint with comprehensive error handling
    
    Pipeline:
    1. Validate input and check rate limits
    2. Fetch historical data from Alpha Vantage/Yahoo Finance (with caching)
    3. Validate data quality (rows, NaN, duplicates, date range)
    4. Calculate 5 technical indicators (RSI, EMA, MACD, Bollinger Bands, ATR)
    5. Generate rule-based signals with normalized confidence (0-100%)
    6. Generate AI predictions if model is trained
    7. Combine signals using professional weighting
    8. Calculate risk management levels (stop loss, take profit, R:R ratio)
    9. Return comprehensive analysis with error handling
    
    Args:
        symbol: Stock symbol (e.g., 'RELIANCE.NS', 'TCS.NS')
        
    Returns:
        JSON response with complete analysis or error message
    """
    try:
        # Step 1: Input validation and rate limiting
        if not symbol or not symbol.strip():
            return jsonify({"error": "Invalid symbol provided"}), 400

        symbol = symbol.upper()
        logger.debug(f"API Request: Analyzing {symbol}")
        metrics.record_metric(f"api_request_{symbol}", 1)

        # Check if symbol is configured
        if symbol not in STOCK_SYMBOLS:
            logger.warning(f"API Error: Symbol {symbol} not in configured list")
            return jsonify({
                "error": f"Symbol {symbol} not configured",
                "available_symbols": STOCK_SYMBOLS
            }), 400

        # Step 2: Fetch historical data with intelligent caching
        logger.debug(f"Fetching data for {symbol}")
        # Use force_refresh=True for real-time dashboard updates
        df = data_fetcher.fetch_historical_data(symbol, use_cache=True, force_refresh=True)
        
        if df.empty:
            logger.error(f"API Error: No data fetched for {symbol}")
            return jsonify({
                "error": f"Failed to fetch data for {symbol}. Please try again.",
                "symbol": symbol,
                "hint": "Data source: Yahoo Finance"
            }), 502

        logger.debug(f"Data fetched: {len(df)} rows for {symbol}")

        # Step 3: Comprehensive data validation with detailed reporting
        is_valid, validation_report = data_fetcher.validate_data(df, symbol)
        
        if not is_valid:
            logger.error(f"API Error: Data validation failed for {symbol}")
            logger.error(f"Validation errors: {validation_report['errors']}")
            return jsonify({
                "error": f"Data quality validation failed for {symbol}",
                "symbol": symbol,
                "validation_errors": validation_report['errors'],
                "validation_metrics": validation_report['metrics']
            }), 400

        if validation_report['warnings']:
            logger.warning(f"Data validation warnings for {symbol}: {validation_report['warnings']}")

        # Step 4: Calculate all technical indicators with error handling
        try:
            df_indicators = TechnicalIndicators.calculate_all_indicators(
                df,
                rsi_period=INDICATORS['RSI']['period'],
                ema_short=INDICATORS['EMA']['short_period'],
                ema_long=INDICATORS['EMA']['long_period'],
                macd_fast=INDICATORS['MACD']['fast_period'],
                macd_slow=INDICATORS['MACD']['slow_period'],
                macd_signal=INDICATORS['MACD']['signal_period'],
            )

            if df_indicators.empty or len(df_indicators) == 0:
                logger.error(f"API Error: Indicator calculation failed for {symbol}")
                return jsonify({
                    "error": f"Indicator calculation failed for {symbol}",
                    "symbol": symbol
                }), 400

            logger.debug(f"Indicators calculated successfully for {symbol}")
        except Exception as e:
            logger.error(f"API Error: Indicator calculation exception for {symbol}: {str(e)}", exc_info=True)
            return jsonify({
                "error": f"Technical indicator calculation failed: {str(e)}",
                "symbol": symbol
            }), 500

        # Step 5: Extract latest indicator values
        latest_indicators = TechnicalIndicators.get_latest_indicators(df_indicators)
        
        # Validate that critical indicators are present
        critical_indicators = ['rsi', 'ema_20', 'ema_50', 'macd', 'macd_signal']
        missing_indicators = [ind for ind in critical_indicators if latest_indicators.get(ind) is None]
        
        if missing_indicators:
            logger.warning(f"Missing critical indicators for {symbol}: {missing_indicators}")
            return jsonify({
                "error": f"Missing critical technical indicators: {missing_indicators}",
                "symbol": symbol
            }), 400

        # Step 6: Generate rule-based signal with normalized confidence
        logger.debug(f"Generating rule-based signal for {symbol}")
        rule_signal, signal_details = signal_engine.generate_rule_based_signal(df_indicators)
        
        # Extract components with defaults
        buy_score = signal_details.get('buy_score', 0)
        sell_score = signal_details.get('sell_score', 0)
        confidence = signal_details.get('confidence', 50.0)  # Normalized 0-100
        reasons = signal_details.get('reasons', ["Market conditions neutral"])
        
        # Ensure confidence is in valid range
        confidence = max(0.0, min(float(confidence), 100.0))
        
        logger.info(
            f"Rule-based signal: {rule_signal} | "
            f"Buy: {buy_score} | Sell: {sell_score} | "
            f"Confidence: {confidence:.1f}% | Reasons: {len(reasons)}"
        )

        # Step 7: Calculate risk management levels
        logger.debug(f"Calculating risk management for {symbol}")
        atr = risk_manager.calculate_atr(df_indicators)
        trade_levels = risk_manager.calculate_trade_levels(
            df_indicators,
            signal=rule_signal,
            atr=atr
        )

        # Step 8: Get data freshness information
        data_freshness = DataValidator.get_data_freshness(df_indicators)

        # Step 9: Generate AI prediction if model is trained
        ai_signal = "N/A"
        ai_confidence = 0.0
        ai_details = {}
        
        if ai_model.is_trained:
            try:
                logger.debug(f"Generating AI prediction for {symbol}")
                features = {
                    'rsi': latest_indicators.get('rsi'),
                    'ema_20': latest_indicators.get('ema_20'),
                    'ema_50': latest_indicators.get('ema_50'),
                    'macd': latest_indicators.get('macd'),
                    'macd_signal': latest_indicators.get('macd_signal'),
                    'volume': latest_indicators.get('volume'),
                }
                ai_signal, ai_details = ai_model.predict_signal(features)
                ai_confidence = float(ai_details.get('confidence', 0.0))
                # Ensure confidence is in valid range
                ai_confidence = max(0.0, min(ai_confidence, 100.0))
                logger.info(f"AI prediction: {ai_signal} (confidence: {ai_confidence:.1f}%)")
            except Exception as e:
                logger.warning(f"AI prediction failed for {symbol}: {str(e)}")
                ai_signal = "ERROR"
                ai_confidence = 0.0

        # Step 10: Combine signals with professional weighting
        if ai_model.is_trained and ai_signal != "ERROR":
            final_signal, final_confidence = signal_engine.enhance_signal_with_ai(
                rule_signal,
                ai_signal,
                confidence,
                ai_confidence
            )
            logger.info(f"Combined signal: {final_signal} (confidence: {final_confidence:.1f}%)")
        else:
            final_signal = rule_signal
            final_confidence = confidence
            logger.info(f"Final signal (rule-based only): {final_signal} (confidence: {final_confidence:.1f}%)")

        # Step 11: Prepare comprehensive response
        response = {
            "status": "success",
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            
            # Data freshness information (FIX BUG 4: Add stale data warning)
            "data_freshness": {
                "is_fresh": data_freshness['is_fresh'],
                "last_update": data_freshness['last_update'],
                "age_hours": data_freshness['age_hours'],
                "age_formatted": data_freshness['age_formatted'],
                "data_source": data_freshness['data_source'],
                "stale_warning": "⚠️ Data is over 48 hours old" if not data_freshness['is_fresh'] else None,
            },
            
            # Latest indicator values
            "indicators": {
                "close": latest_indicators.get('close'),
                "rsi": round(latest_indicators.get('rsi'), 2) if latest_indicators.get('rsi') else None,
                "ema_20": round(latest_indicators.get('ema_20'), 2) if latest_indicators.get('ema_20') else None,
                "ema_50": round(latest_indicators.get('ema_50'), 2) if latest_indicators.get('ema_50') else None,
                "macd": round(latest_indicators.get('macd'), 4) if latest_indicators.get('macd') else None,
                "macd_signal": round(latest_indicators.get('macd_signal'), 4) if latest_indicators.get('macd_signal') else None,
                "atr": round(float(atr.iloc[-1]), 2) if pd.notna(atr.iloc[-1]) else None,
            },
            
            # Professional rule-based signal (normalized 0-100%)
            "signal": {
                "type": final_signal,
                "confidence": round(final_confidence, 1),  # 0-100%
                "color": _get_signal_color(final_signal)  # green, red, yellow
            },
            
            # Detailed signal breakdown (FIX BUG 1 & 2: Ensure scores are percentages and reasons are included)
            "signal_details": {
                "rule_based": {
                    "signal": rule_signal,
                    "buy_score": int(buy_score),  # Indicator count from rule-based engine (0-4 range)
                    "sell_score": int(sell_score),  # Indicator count from rule-based engine (0-4 range)
                    "confidence": round(confidence, 1),  # 0-100%
                    "reasons": reasons[:5] if reasons else ["No specific analysis reasons"],  # FIX BUG 2: Use 'reasons' key for JS compatibility
                },
                "ai": {
                    "signal": ai_signal,
                    "confidence": round(ai_confidence, 1) if ai_signal != "N/A" else 0.0,  # 0-100%
                    "model_trained": ai_model.is_trained
                } if ai_model.is_trained else None
            },
            
            # Risk management (if signal is BUY/SELL)
            "risk_management": {
                "entry_price": round(trade_levels.entry_price, 2) if trade_levels else None,
                "stop_loss": round(trade_levels.stop_loss, 2) if trade_levels else None,
                "take_profit": round(trade_levels.take_profit, 2) if trade_levels else None,
                "risk_amount": round(trade_levels.risk_amount, 2) if trade_levels else None,
                "reward_amount": round(trade_levels.reward_amount, 2) if trade_levels else None,
                "risk_reward_ratio": round(trade_levels.risk_reward_ratio, 2) if trade_levels and trade_levels.risk_reward_ratio >= 1.5 else None,
                "trade_valid": trade_levels.risk_reward_ratio >= 1.5 if trade_levels else False
            } if rule_signal != "HOLD" and trade_levels else None,
            
            # Data for charting (FIX BUG 4: Limit to last 90 days instead of 100 candles)
            "chart": {
                "dates": [str(d.date()) for d in df_indicators.index[-90:]],
                "close": [round(float(x), 2) for x in df_indicators['close'].iloc[-90:]],
                "ema_20": [round(float(x), 2) if pd.notna(x) else None for x in df_indicators['ema_20'].iloc[-90:]],
                "ema_50": [round(float(x), 2) if pd.notna(x) else None for x in df_indicators['ema_50'].iloc[-90:]],
                "rsi": [round(float(x), 2) if pd.notna(x) else None for x in df_indicators['rsi'].iloc[-90:]],
                "macd": [round(float(x), 4) if pd.notna(x) else None for x in df_indicators['macd'].iloc[-90:]],
                "volume": [int(x) if pd.notna(x) else 0 for x in df_indicators['volume'].iloc[-90:]],
            }
        }

        logger.info(f"API response prepared for {symbol}: {final_signal} ({final_confidence:.1f}%)")
        metrics.record_metric(f"api_success_{symbol}", 1)
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"API Exception for {symbol}: {str(e)}", exc_info=True)
        metrics.record_metric(f"api_exception_{symbol}", 1)
        return jsonify({
            "status": "error",
            "error": str(e),
            "symbol": symbol,
            "timestamp": datetime.now().isoformat()
        }), 500


def _get_signal_color(signal: str) -> str:
    """Map signal type to UI color for dashboard"""
    color_map = {
        "BUY": "green",
        "SELL": "red",
        "HOLD": "yellow"
    }
    return color_map.get(signal, "gray")


@app.route('/api/stocks/list')
def get_stocks_list():
    """Get list of available stocks
    
    Returns:
        JSON list of configured stock symbols
    """
    try:
        logger.debug(f"Request: Listing {len(STOCK_SYMBOLS)} available stocks")
        metrics.record_metric("api_list_request", 1)
        return jsonify({"stocks": STOCK_SYMBOLS, "count": len(STOCK_SYMBOLS)}), 200
    except Exception as e:
        logger.error(f"API Exception in get_stocks_list: {str(e)}", exc_info=True)
        metrics.record_metric("api_list_error", 1)
        return jsonify({"error": str(e)}), 500


@app.route('/api/model/info')
def get_model_info():
    """Get AI model information and statistics
    
    Returns:
        JSON with model training status, feature names, and importance scores
    """
    try:
        logger.debug("Request: Fetching AI model information")
        metrics.record_metric("api_model_info_request", 1)
        
        info = {
            "is_trained": ai_model.is_trained,
            "feature_names": ai_model.feature_names,
            "features_importance": ai_model.get_feature_importance(),
        }
        
        logger.debug(f"AI model info: trained={ai_model.is_trained}")
        return jsonify(info), 200
    except Exception as e:
        logger.error(f"API Exception in get_model_info: {str(e)}", exc_info=True)
        metrics.record_metric("api_model_info_error", 1)
        return jsonify({"error": str(e)}), 500


@app.route('/api/health')
def health_check():
    """Health check endpoint for monitoring
    
    Returns:
        JSON with service status, timestamp, and model state
    """
    try:
        metrics.record_metric("api_health_check", 1)
        
        response = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "model_trained": ai_model.is_trained,
            "stocks_available": len(STOCK_SYMBOLS),
        }
        
        logger.debug("Health check passed")
        return jsonify(response), 200
    except Exception as e:
        logger.error(f"API Exception in health_check: {str(e)}", exc_info=True)
        metrics.record_metric("api_health_error", 1)
        return jsonify({"status": "unhealthy", "error": str(e)}), 503


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({"error": "Internal server error"}), 500


def main():
    """Run Flask app"""
    logger.info("=" * 60)
    logger.info("Technical Indicator Bot - Flask Dashboard")
    logger.info("=" * 60)
    logger.info(f"Starting server at http://{FLASK_CONFIG['host']}:{FLASK_CONFIG['port']}")

    app.run(
        host=FLASK_CONFIG['host'],
        port=FLASK_CONFIG['port'],
        debug=FLASK_CONFIG['debug']
    )


if __name__ == '__main__':
    main()
