"""
Main Orchestrator
Central entry point for running the Technical Indicator Bot
Handles: Analysis, Training, Dashboard, Logging, Metrics
"""

import logging
import sys
from pathlib import Path
import argparse
from datetime import datetime
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from app.config import STOCK_SYMBOLS, INDICATORS, LOGGING
from app.logger import setup_logging, get_logger, metrics, PerformanceLogger
from app.data_fetcher import DataFetcher
from app.indicators import TechnicalIndicators
from app.signal_engine import SignalEngine
from app.professional_signal_engine import ProfessionalSignalEngine
from app.risk_management import RiskManager
from app.position_sizing import PositionSizer
from app.multi_timeframe import MultiTimeframeFilter
from ai.ai_model import AIModel

# Initialize logging
setup_logging(log_level=LOGGING['level'], log_file=LOGGING['file'])
logger = get_logger(__name__)


def format_value(value, pattern="{:.2f}", default="N/A"):
    """Safely format numeric values for logging."""
    try:
        if value is None:
            return default
        return pattern.format(value)
    except (ValueError, TypeError):
        return default


class TechnicalIndicatorBot:
    """
    Main Bot Orchestrator
    Handles: Data fetching, indicator calculation, signal generation, AI prediction
    """

    def __init__(self):
        """Initialize bot components with logging"""
        logger.info("Initializing Technical Indicator Bot...")
        
        # Initialize data fetcher with real-time caching (5-minute cache for live signals)
        # For real-time signal generation, we fetch fresh data every 5 minutes
        self.data_fetcher = DataFetcher(lookback_days=500, cache_dir="cache", cache_expiry_minutes=5)
        
        # Initialize signal engines
        self.signal_engine = SignalEngine(
            rsi_overbought=INDICATORS['RSI']['overbought'],
            rsi_oversold=INDICATORS['RSI']['oversold']
        )
        
        # Initialize professional modules
        self.pro_signal_engine = ProfessionalSignalEngine(
            rsi_oversold=INDICATORS['RSI']['oversold'],
            rsi_overbought=INDICATORS['RSI']['overbought'],
            volume_spike_threshold=1.5,
            max_confidence=95.0
        )
        
        self.risk_manager = RiskManager(
            atr_period=14,
            stop_loss_multiplier=1.5,
            take_profit_multiplier=3.0,
            min_risk_reward_ratio=1.5
        )
        
        self.position_sizer = PositionSizer(
            default_method="fixed_risk",
            default_risk_percent=2.0,
            max_position_percent=5.0,
            kelly_fraction=0.25
        )
        
        self.mtf_filter = MultiTimeframeFilter(strict_mode=False)
        
        # Initialize AI model
        self.ai_model = AIModel()
        self.model_path = Path(__file__).parent / "models" / "trained_model.pkl"

        # Load trained model if available
        if self.model_path.exists():
            logger.info("Loading trained AI model...")
            if self.ai_model.load_model(str(self.model_path)):
                logger.info("✓ AI model loaded successfully")
                metrics.record_metric(f"model_loaded", 1)
            else:
                logger.warning("✗ Failed to load AI model")
                metrics.record_metric(f"model_load_failed", 1)
        else:
            logger.warning("⚠ Trained model not found. Training required before using AI predictions.")
            metrics.record_metric(f"model_not_found", 1)

    def analyze_stock(self, symbol: str, force_refresh: bool = True) -> dict:
        """
        Analyze a single stock and generate signals
        Process: Fetch Data → Calculate Indicators → Generate Signals → AI Prediction
        
        Args:
            symbol: Stock symbol
            force_refresh: Force fetch fresh data for real-time signals (default: True)
            
        Returns:
            Analysis result dictionary
        """
        try:
            logger.info(f"\n{'='*60}")
            logger.info(f"Analyzing {symbol} (Fresh Data: {force_refresh})")
            logger.info(f"{'='*60}")

            # ========== Fetch Data ==========
            logger.debug(f"Step 1: Fetching historical data for {symbol}...")
            # Use force_refresh=True to ensure fresh real-time data for signal generation
            df = self.data_fetcher.fetch_historical_data(symbol, force_refresh=force_refresh)
            
            if df.empty:
                logger.error(f"Failed to fetch data for {symbol}")
                metrics.record_metric(f"analysis_failed", 1)
                return {"error": f"No data for {symbol}"}

            # ========== Validate Data ==========
            logger.debug(f"Step 2: Validating data quality...")
            if not self.data_fetcher.validate_data(df):
                logger.error(f"Data validation failed for {symbol}")
                metrics.record_metric(f"validation_failed", 1)
                return {"error": f"Invalid data for {symbol}"}

            # ========== Calculate Indicators ==========
            logger.debug(f"Step 3: Calculating technical indicators...")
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
                logger.error(f"Indicator calculation failed for {symbol}")
                metrics.record_metric(f"indicator_calc_failed", 1)
                return {"error": "Indicator calculation failed"}

            # ========== Get Latest Indicators ==========
            logger.debug(f"Step 4: Extracting latest indicator values...")
            latest_indicators = TechnicalIndicators.get_latest_indicators(df_indicators)

            # ========== Generate Professional Signal ==========
            logger.debug(f"Step 5: Generating professional weighted signal...")
            pro_signal, buy_score, sell_score, confidence, pro_details = self.pro_signal_engine.calculate_professional_signal(df_indicators)

            # ========== Calculate Risk Management Levels ==========
            logger.debug(f"Step 6: Calculating ATR-based risk management...")
            atr = self.risk_manager.calculate_atr(df_indicators)
            trade_levels = self.risk_manager.calculate_trade_levels(df_indicators, signal=pro_signal, atr=atr)

            # ========== Calculate Position Size ==========
            logger.debug(f"Step 7: Calculating position size...")
            position_size = None
            trading_capital = 100000  # Default: 100K
            
            if trade_levels and pro_signal != "HOLD":
                position_size = self.position_sizer.calculate_position_size_fixed_risk(
                    capital=trading_capital,
                    risk_percent=2.0,
                    entry_price=trade_levels.entry_price,
                    stop_loss=trade_levels.stop_loss
                )

            # ========== Generate AI Prediction ==========
            logger.debug(f"Step 8: Getting AI prediction...")
            ai_signal = "N/A"
            ai_confidence = 0.0
            ai_details = {}

            if self.ai_model.is_trained:
                features = {
                    'rsi': latest_indicators.get('rsi'),
                    'ema_20': latest_indicators.get('ema_20'),
                    'ema_50': latest_indicators.get('ema_50'),
                    'macd': latest_indicators.get('macd'),
                    'macd_signal': latest_indicators.get('macd_signal'),
                    'volume': latest_indicators.get('volume'),
                }

                ai_signal, ai_details = self.ai_model.predict_signal(features)
                ai_confidence = ai_details.get('confidence', 0.0)

            # ========== Combine Signals ==========
            logger.debug(f"Step 9: Combining professional and AI signals...")
            if self.ai_model.is_trained:
                final_signal, final_confidence = self.signal_engine.enhance_signal_with_ai(
                    pro_signal,
                    ai_signal,
                    0.7,
                    ai_confidence
                )
            else:
                final_signal = pro_signal
                final_confidence = confidence

            # ========== Prepare Result ==========
            result = {
                "symbol": symbol,
                "timestamp": datetime.now().isoformat(),
                "latest_price": latest_indicators.get('close'),
                "latest_volume": latest_indicators.get('volume'),
                "indicators": {
                    "rsi": latest_indicators.get('rsi'),
                    "ema_20": latest_indicators.get('ema_20'),
                    "ema_50": latest_indicators.get('ema_50'),
                    "macd": latest_indicators.get('macd'),
                    "macd_signal": latest_indicators.get('macd_signal'),
                },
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
                    "confidence": ai_confidence,
                },
                "final_signal": {
                    "signal": final_signal,
                    "confidence": final_confidence,
                },
            }

            # ========== Log Result ==========
            logger.info(f"✓ Analysis complete for {symbol}")
            indicators = result.get('indicators', {})
            logger.info(f"  Price: ₹{format_value(result.get('latest_price'))}")
            logger.info(f"  RSI: {format_value(indicators.get('rsi'))}")
            
            pro_sig = result.get('professional_signal', {})
            logger.info(f"  Professional Signal: {pro_sig.get('signal')} (Confidence: {format_value(pro_sig.get('confidence'), '{:.2%}')})")
            logger.info(f"    Buy Score: {format_value(pro_sig.get('buy_score'))}% | Sell Score: {format_value(pro_sig.get('sell_score'))}%")
            
            risk_mgmt = result.get('risk_management')
            if risk_mgmt:
                logger.info(f"  Risk Management:")
                logger.info(f"    Entry: ₹{format_value(risk_mgmt.get('entry_price'))}")
                logger.info(f"    Stop Loss: ₹{format_value(risk_mgmt.get('stop_loss'))}")
                logger.info(f"    Take Profit: ₹{format_value(risk_mgmt.get('take_profit'))}")
                logger.info(f"    R:R Ratio: {format_value(risk_mgmt.get('risk_reward_ratio'))}")
            
            pos_size = result.get('position_sizing')
            if pos_size:
                logger.info(f"  Position Sizing:")
                logger.info(f"    Quantity: {pos_size.get('quantity')} | Position: ₹{format_value(pos_size.get('position_value'))}")
                logger.info(f"    Position %: {format_value(pos_size.get('position_percent'))}%")
            
            if self.ai_model.is_trained:
                logger.info(
                    f"  AI Signal: {ai_signal} "
                    f"(Confidence: {format_value(ai_confidence, '{:.2%}')})"
                )
            logger.info(
                f"  Final Signal: {final_signal} "
                f"(Confidence: {format_value(final_confidence, '{:.2%}')})"
            )

            metrics.record_metric(f"analysis_success", 1)
            return result

        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {str(e)}", exc_info=True)
            metrics.record_metric(f"analysis_error", 1)
            return {"error": str(e)}

    def monitor_realtime(self, symbols: list = None, update_interval_seconds: int = 300):
        """
        Real-time monitoring mode: continuously fetch fresh data and update signals
        Automatically refreshes every 5 minutes (300 seconds) for live signal updates
        
        Args:
            symbols: List of symbols to monitor (default: all)
            update_interval_seconds: Seconds between updates (default: 300 = 5 minutes)
        """
        import time
        import signal
        
        if symbols is None:
            symbols = STOCK_SYMBOLS

        logger.info("\n" + "="*80)
        logger.info("🔴 REAL-TIME MONITORING MODE STARTED")
        logger.info(f"Update interval: {update_interval_seconds} seconds")
        logger.info(f"Monitoring {len(symbols)} stocks")
        logger.info("="*80)

        # Flag for graceful shutdown
        monitoring = True
        
        def signal_handler(sig, frame):
            nonlocal monitoring
            logger.info("\n⏹ Stopping real-time monitoring...")
            monitoring = False

        signal.signal(signal.SIGINT, signal_handler)

        iteration = 0
        try:
            while monitoring:
                iteration += 1
                logger.info(f"\n{'='*80}")
                logger.info(f"Update #{iteration} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                logger.info(f"{'='*80}")
                
                results = []
                for symbol in symbols:
                    # Always use force_refresh=True in real-time mode for fresh data
                    result = self.analyze_stock(symbol, force_refresh=True)
                    results.append(result)

                # Print quick summary after each update
                self._print_realtime_summary(results, iteration)

                # Wait for next update
                if monitoring:
                    logger.info(f"\n⏳ Next update in {update_interval_seconds} seconds...")
                    time.sleep(update_interval_seconds)

        except KeyboardInterrupt:
            logger.info("\n⏹ Real-time monitoring stopped by user")
        except Exception as e:
            logger.error(f"Error in real-time monitoring: {str(e)}", exc_info=True)
        finally:
            logger.info("\n" + "="*80)
            logger.info("🔴 REAL-TIME MONITORING MODE ENDED")
            logger.info("="*80 + "\n")

    def _print_realtime_summary(self, results: list, iteration: int):
        """Print quick summary of real-time signals"""
        buy_signals = []
        sell_signals = []
        hold_signals = []

        for result in results:
            if "error" not in result:
                signal = result.get('final_signal', {}).get('signal', 'HOLD')
                symbol = result.get('symbol', 'Unknown')
                confidence = result.get('final_signal', {}).get('confidence', 0)
                
                if signal == "BUY":
                    buy_signals.append(f"{symbol} ({confidence:.2%})")
                elif signal == "SELL":
                    sell_signals.append(f"{symbol} ({confidence:.2%})")
                else:
                    hold_signals.append(f"{symbol} ({confidence:.2%})")

        logger.info("\n📊 REAL-TIME SIGNAL SUMMARY:")
        logger.info(f"  📈 BUY:  {', '.join(buy_signals) if buy_signals else 'None'}")
        logger.info(f"  📉 SELL: {', '.join(sell_signals) if sell_signals else 'None'}")
        logger.info(f"  ⏸ HOLD: {', '.join(hold_signals) if hold_signals else 'None'}")

    def analyze_multiple_stocks(self, symbols: list = None) -> list:
        """
        Analyze multiple stocks
        
        Args:
            symbols: List of stock symbols (default: all from config)
            
        Returns:
            List of analysis results
        """
        if symbols is None:
            symbols = STOCK_SYMBOLS

        results = []
        for symbol in symbols:
            result = self.analyze_stock(symbol)
            results.append(result)

        return results

    def print_report(self, results: list):
        """
        Print analysis report with summary statistics
        
        Args:
            results: List of analysis results
        """
        logger.info("\n" + "="*80)
        logger.info("TECHNICAL INDICATOR BOT - ANALYSIS REPORT")
        logger.info("="*80)

        buy_signals = []
        sell_signals = []
        hold_signals = []

        for result in results:
            if "error" in result:
                logger.warning(f"✗ {result.get('symbol', 'Unknown')}: {result['error']}")
                metrics.record_metric(f"report_error", 1)
                continue

            signal = result.get('final_signal', {}).get('signal', 'HOLD')

            if signal == "BUY":
                buy_signals.append(result['symbol'])
                metrics.record_metric(f"report_buy", 1)
            elif signal == "SELL":
                sell_signals.append(result['symbol'])
                metrics.record_metric(f"report_sell", 1)
            else:
                hold_signals.append(result['symbol'])
                metrics.record_metric(f"report_hold", 1)

        logger.info("\n📈 BUY Signals: " + (", ".join(buy_signals) if buy_signals else "None"))
        logger.info("📉 SELL Signals: " + (", ".join(sell_signals) if sell_signals else "None"))
        logger.info("⏸ HOLD Signals: " + (", ".join(hold_signals) if hold_signals else "None"))
        logger.info("="*80)
        
        # Log metrics summary
        logger.info("\nPerformance Metrics:")
        metrics.log_summary()
        logger.info("="*80 + "\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Technical Indicator Bot')
    parser.add_argument(
        '--mode',
        choices=['analyze', 'train', 'dashboard', 'realtime'],
        default='analyze',
        help='Operation mode: analyze (one-time), realtime (continuous), train, or dashboard'
    )
    parser.add_argument(
        '--symbol',
        type=str,
        help='Single stock symbol to analyze'
    )
    parser.add_argument(
        '--symbols',
        type=str,
        nargs='+',
        help='Multiple stock symbols to analyze'
    )

    args = parser.parse_args()

    logger.info("\n" + "="*80)
    logger.info("🤖 TECHNICAL INDICATOR BOT")
    logger.info("="*80)

    if args.mode == 'analyze':
        bot = TechnicalIndicatorBot()

        if args.symbol:
            results = [bot.analyze_stock(args.symbol)]
        elif args.symbols:
            results = [bot.analyze_stock(symbol) for symbol in args.symbols]
        else:
            results = bot.analyze_multiple_stocks()

        bot.print_report(results)

    elif args.mode == 'realtime':
        # Real-time monitoring mode - continuously fetch fresh data and update signals
        bot = TechnicalIndicatorBot()
        
        if args.symbol:
            symbols = [args.symbol]
        elif args.symbols:
            symbols = args.symbols
        else:
            symbols = None
        
        bot.monitor_realtime(symbols=symbols, update_interval_seconds=300)

    elif args.mode == 'train':
        logger.info("\nStarting model training...")
        from ai.train import train_ensemble_model

        success = train_ensemble_model()
        if success:
            logger.info("✓ Model training completed successfully!")
        else:
            logger.error("✗ Model training failed!")
            sys.exit(1)

    elif args.mode == 'dashboard':
        logger.info("\nStarting Flask dashboard...")
        from dashboard.app import main as run_dashboard

        run_dashboard()


if __name__ == '__main__':
    main()
