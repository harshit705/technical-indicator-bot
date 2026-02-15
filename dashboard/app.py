"""
Flask Dashboard Application
Real-time stock technical analysis dashboard
"""

import logging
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
from app.data_fetcher import DataFetcher
from app.indicators import TechnicalIndicators

from app.signal_engine import SignalEngine
from app.professional_signal_engine import ProfessionalSignalEngine
from app.risk_management import RiskManager
from app.position_sizing import PositionSizer
from app.multi_timeframe import MultiTimeframeFilter
from ai.ai_model import AIModel
from app.logger import setup_logging, get_logger, PerformanceLogger, metrics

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
data_fetcher = DataFetcher(lookback_days=500)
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
    Fetch stock data with indicators and signals (API endpoint)
    
    This endpoint orchestrates the complete analysis pipeline:
    1. Fetch historical OHLCV data from Yahoo Finance (with caching)
    2. Validate data quality (non-empty, no NaN values)
    3. Calculate all technical indicators (RSI, EMA, MACD, Bollinger Bands, ATR)
    4. Extract latest indicator values
    5. Generate rule-based signals (Golden Cross, Death Cross, RSI oversold/overbought)
    6. Generate AI prediction if model is trained (Random Forest with 100 estimators)
    7. Combine signals with confidence scores
    
    Args:
        symbol: Stock symbol (e.g., 'RELIANCE.NS', 'TCS.NS')
        
    Returns:
        JSON response with:
        - latest_indicators: Current RSI, EMA, MACD, Bollinger Bands, ATR values
        - rule_based_signal: Signal (BUY/SELL/HOLD) with confidence score and reasons
        - ai_signal: AI model prediction (if model is trained) with confidence
        - final_signal: Combined signal considering both rule-based and AI predictions
        - timestamp: ISO format timestamp of analysis
    """
    try:
        # Step 1: Fetch historical data with caching (TTL: 4 hours)
        logger.debug(f"API Request: Fetching data for {symbol}")
        metrics.record_metric(f"api_request_{symbol}", 1)
        
        df = data_fetcher.fetch_historical_data(symbol, use_cache=True)
        if df.empty:
            logger.warning(f"API Error: No data fetched for {symbol}")
            metrics.record_metric(f"api_error_no_data_{symbol}", 1)
            return jsonify({"error": f"Failed to fetch data for {symbol}"}), 400

        logger.debug(f"Data fetched successfully: {len(df)} rows for {symbol}")
        metrics.record_metric(f"api_data_rows_{symbol}", len(df))

        # Step 2: Validate data quality before processing
        if not data_fetcher.validate_data(df):
            logger.error(f"API Error: Data validation failed for {symbol}")
            metrics.record_metric(f"api_error_validation_{symbol}", 1)
            return jsonify({"error": "Data validation failed"}), 400

        logger.debug(f"Data validation passed for {symbol}")

        # Step 3: Calculate all technical indicators (RSI, EMA, MACD, BB, ATR)
        df_indicators = TechnicalIndicators.calculate_all_indicators(
            df,
            rsi_period=INDICATORS['RSI']['period'],
            ema_short=INDICATORS['EMA']['short_period'],
            ema_long=INDICATORS['EMA']['long_period'],
            macd_fast=INDICATORS['MACD']['fast_period'],
            macd_slow=INDICATORS['MACD']['slow_period'],
            macd_signal=INDICATORS['MACD']['signal_period'],
        )

        if df_indicators.empty:
            logger.error(f"API Error: Indicator calculation failed for {symbol}")
            metrics.record_metric(f"api_error_indicators_{symbol}", 1)
            return jsonify({"error": "Indicator calculation failed"}), 400

        logger.debug(f"Indicators calculated: {df_indicators.columns.tolist()}")

        # Step 4: Extract latest indicator values for response
        latest_indicators = TechnicalIndicators.get_latest_indicators(df_indicators)
        logger.debug(
            f"Latest indicators extracted for {symbol}: "
            f"RSI={format_value(latest_indicators.get('rsi'))}"
        )


        # Step 5: Generate professional signal
        pro_signal, buy_score, sell_score, confidence, pro_details = pro_signal_engine.calculate_professional_signal(df_indicators)

        # Step 6: Calculate risk management
        atr = risk_manager.calculate_atr(df_indicators)
        trade_levels = risk_manager.calculate_trade_levels(df_indicators, signal=pro_signal, atr=atr)

        # Step 7: Position sizing
        position_size = None
        trading_capital = 100000
        if trade_levels and pro_signal != "HOLD":
            position_size = position_sizer.calculate_position_size_fixed_risk(
                capital=trading_capital,
                risk_percent=2.0,
                entry_price=trade_levels.entry_price,
                stop_loss=trade_levels.stop_loss
            )

        # Step 8: AI prediction (unchanged)
        ai_signal = "N/A"
        ai_confidence = 0.0
        ai_details = {}
        if ai_model.is_trained:
            logger.debug(f"AI model is trained, generating prediction for {symbol}")
            features = {
                'rsi': latest_indicators.get('rsi'),
                'ema_20': latest_indicators.get('ema_20'),
                'ema_50': latest_indicators.get('ema_50'),
                'macd': latest_indicators.get('macd'),
                'macd_signal': latest_indicators.get('macd_signal'),
                'volume': latest_indicators.get('volume'),
            }
            ai_signal, ai_details = ai_model.predict_signal(features)
            ai_confidence = ai_details.get('confidence', 0.0)
            logger.info(
                f"AI prediction for {symbol}: {ai_signal} "
                f"(confidence={format_value(ai_confidence, '{:.2%}')})"
            )
            metrics.record_metric(f"api_signal_ai_{symbol}", 1)
        else:
            logger.debug(f"AI model not trained, skipping AI prediction for {symbol}")

        # Step 9: Combine professional and AI signals
        if ai_model.is_trained:
            final_signal, final_confidence = signal_engine.enhance_signal_with_ai(
                pro_signal,
                ai_signal,
                0.7,
                ai_confidence
            )
            logger.info(
                f"Combined signal for {symbol}: {final_signal} "
                f"(confidence={format_value(final_confidence, '{:.2%}')})"
            )
        else:
            final_signal = pro_signal
            final_confidence = confidence
            logger.info(f"Final signal for {symbol}: {final_signal} (pro only)")

        # Step 10: Buy/Sell markers for chart
        markers = []
        for i in range(len(df_indicators)):
            # Use professional signal logic for markers
            row = df_indicators.iloc[i]
            # You can enhance this logic as needed
            if row.get('ema_20') and row.get('ema_50'):
                if row['ema_20'] > row['ema_50'] and row.get('rsi', 50) < 70:
                    markers.append({'type': 'BUY', 'index': i, 'price': row['close']})
                elif row['ema_20'] < row['ema_50'] and row.get('rsi', 50) > 30:
                    markers.append({'type': 'SELL', 'index': i, 'price': row['close']})

        # Prepare comprehensive response with all analysis data
        response = {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "latest_indicators": latest_indicators,
            "professional_signal": {
                "signal": pro_signal,
                "buy_score": buy_score,
                "sell_score": sell_score,
                "confidence": confidence,
                "details": pro_details,
            },
            "risk_management": {
                "entry_price": trade_levels.entry_price if trade_levels else None,
                "stop_loss": trade_levels.stop_loss if trade_levels else None,
                "take_profit": trade_levels.take_profit if trade_levels else None,
                "risk_amount": trade_levels.risk_amount if trade_levels else None,
                "reward_amount": trade_levels.reward_amount if trade_levels else None,
                "risk_reward_ratio": trade_levels.risk_reward_ratio if trade_levels else None,
            } if trade_levels else None,
            "position_sizing": {
                "quantity": position_size.quantity if position_size else None,
                "position_value": position_size.position_value if position_size else None,
                "risk_amount": position_size.risk_amount if position_size else None,
                "position_percent": position_size.position_percent if position_size else None,
            } if position_size else None,
            "ai_signal": {
                "signal": ai_signal,
                "confidence": float(ai_confidence),
                "probabilities": ai_details.get('probabilities', {}),
            },
            "final_signal": {
                "signal": final_signal,
                "confidence": float(final_confidence),
            },
            "chart_data": {
                "dates": df_indicators.index.strftime('%Y-%m-%d').tolist()[-100:],
                "close": df_indicators['close'].tolist()[-100:],
                "ema_20": df_indicators['ema_20'].tolist()[-100:],
                "ema_50": df_indicators['ema_50'].tolist()[-100:],
                "rsi": df_indicators['rsi'].tolist()[-100:],
                "macd": df_indicators['macd'].tolist()[-100:],
                "macd_signal": df_indicators['macd_signal'].tolist()[-100:],
                "volume": df_indicators['volume'].tolist()[-100:],
                "markers": markers[-100:],
            },
        }

        logger.info(
            f"Response prepared for {symbol}: Signal={final_signal}, "
            f"Confidence={format_value(final_confidence, '{:.2%}')}"
        )
        metrics.record_metric(f"api_success_{symbol}", 1)
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"API Exception for {symbol}: {str(e)}", exc_info=True)
        metrics.record_metric(f"api_exception_{symbol}", 1)
        return jsonify({"error": str(e), "symbol": symbol}), 500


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
