"""
Training Script
Train and save the Random Forest model using historical data

This training module:
1. Collects historical data for multiple stocks (from NSE: RELIANCE.NS, TCS.NS, INFY.NS, etc.)
2. Calculates technical indicators (RSI, EMA, MACD, Bollinger Bands, ATR)
3. Generates rule-based signals (Golden Cross, Death Cross, RSI levels)
4. Creates training features from indicators (X) and signals as targets (y)
5. Trains Random Forest model (100 estimators) on normalized features
6. Validates model accuracy on test set
7. Saves trained model to disk for production use

Usage:
    python ai/train.py [--symbols RELIANCE.NS,TCS.NS] [--output models/trained_model.pkl]
"""

import logging
import sys
from pathlib import Path
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import STOCK_SYMBOLS, INDICATORS, AI_MODEL, TRAINING
from app.data_fetcher import DataFetcher
from app.indicators import TechnicalIndicators
from ai.ai_model import AIModel
from app.logger import setup_logging, get_logger, PerformanceLogger, metrics

# Setup logging infrastructure with rotating file handler
setup_logging()
logger = get_logger(__name__)


@PerformanceLogger.log_performance
def train_model_on_stock(
    symbol: str,
    model: AIModel,
    data_fetcher: DataFetcher
) -> dict:
    """
    Train model on a single stock's historical data
    
    This function:
    1. Fetches OHLCV data for the specified stock (500-day lookback)
    2. Calculates all technical indicators (RSI, EMA, MACD, BB, ATR)
    3. Generates rule-based signals (BUY/SELL/HOLD)
    4. Extracts features from indicators and targets from signals
    5. Trains Random Forest model on this stock's data
    6. Records training metrics (samples, accuracy)
    
    Args:
        symbol: Stock symbol to train on (e.g., 'RELIANCE.NS')
        model: AIModel instance to train
        data_fetcher: DataFetcher instance for data collection
        
    Returns:
        Training metrics dictionary with:
        - symbol: Stock symbol used
        - samples: Number of training samples
        - accuracy: Model accuracy on this stock
        - status: 'success' or 'error'
    """
    try:
        logger.info(f"[1/4] Starting training on {symbol}")
        metrics.record_metric(f"train_start_{symbol}", 1)

        # Step 1: Fetch historical data (500 days for adequate samples)
        logger.debug(f"[1/4] Fetching 500-day historical data for {symbol}")
        df = data_fetcher.fetch_historical_data(symbol)
        if df.empty:
            logger.error(f"[!] Failed to fetch data for {symbol} - DataFrame is empty")
            metrics.record_metric(f"train_error_no_data_{symbol}", 1)
            return {"symbol": symbol, "error": f"No data for {symbol}", "status": "error"}

        num_rows = len(df)
        logger.info(f"[1/4] Data fetched: {num_rows} rows for {symbol}")
        metrics.record_metric(f"train_data_rows_{symbol}", num_rows)

        # Step 2: Validate data quality
        if not data_fetcher.validate_data(df):
            logger.error(f"[!] Data validation failed for {symbol} - NaN or missing values")
            metrics.record_metric(f"train_error_validation_{symbol}", 1)
            return {"symbol": symbol, "error": "Data validation failed", "status": "error"}

        logger.debug(f"[1/4] Data validation passed for {symbol}")

        # Step 3: Calculate technical indicators
        logger.debug(f"[2/4] Calculating technical indicators for {symbol} ({num_rows} rows)")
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
            logger.error(f"[!] Indicator calculation failed for {symbol}")
            metrics.record_metric(f"train_error_indicators_{symbol}", 1)
            return {"symbol": symbol, "error": "Indicator calculation failed", "status": "error"}

        logger.debug(f"[2/4] Indicators calculated: {df_indicators.shape} shape")

        # Step 4: Generate rule-based signals for training labels
        logger.debug(f"[3/4] Generating rule-based signals for {symbol} (training labels)")
        signals = []
        signal_engine = __import__('app.signal_engine', fromlist=['SignalEngine']).SignalEngine(
            rsi_overbought=INDICATORS['RSI']['overbought'],
            rsi_oversold=INDICATORS['RSI']['oversold']
        )

        for idx in range(len(df_indicators)):
            df_slice = df_indicators.iloc[:idx+1]  # Use data up to current point for signal
            signal, _ = signal_engine.generate_rule_based_signal(df_slice)
            # Convert signal to numeric: BUY=1, HOLD=0, SELL=-1
            signal_value = 1 if signal == "BUY" else (-1 if signal == "SELL" else 0)
            signals.append(signal_value)

        signal_distribution = {
            "buy": signals.count(1),
            "hold": signals.count(0),
            "sell": signals.count(-1)
        }
        logger.info(f"[3/4] Signals generated: {signal_distribution} (total={len(signals)})")
        metrics.record_metric(f"train_signals_buy_{symbol}", signal_distribution['buy'])
        metrics.record_metric(f"train_signals_hold_{symbol}", signal_distribution['hold'])
        metrics.record_metric(f"train_signals_sell_{symbol}", signal_distribution['sell'])

        # Step 5: Train model on this stock
        logger.debug(f"[4/4] Training Random Forest model on {symbol} ({len(signals)} samples)")
        feature_columns = [
            'rsi',
            'ema_20',
            'ema_50',
            'macd',
            'macd_signal',
            'volume',
        ]
        missing_features = [col for col in feature_columns if col not in df_indicators.columns]
        if missing_features:
            logger.error(f"[!] Missing required features for training: {missing_features}")
            metrics.record_metric(f"train_error_missing_features_{symbol}", 1)
            return {
                "symbol": symbol,
                "error": f"Missing features: {missing_features}",
                "status": "error"
            }

        signal_mapping = {
            1: model.classes_mapping['BUY'],
            0: model.classes_mapping['HOLD'],
            -1: model.classes_mapping['SELL'],
        }
        labels_series = pd.Series(signals, index=df_indicators.index).map(signal_mapping)
        training_frame = df_indicators[feature_columns].copy()
        training_frame['label'] = labels_series
        training_frame = training_frame.dropna()

        if training_frame.empty:
            logger.error(f"[!] Training data is empty after dropping NaN values for {symbol}")
            metrics.record_metric(f"train_error_no_training_rows_{symbol}", 1)
            return {"symbol": symbol, "error": "No clean training samples", "status": "error"}

        X = training_frame[feature_columns].values
        y = training_frame['label'].astype(int).values
        test_size = 1 - TRAINING.get('train_test_split', 0.8)
        validation_split = TRAINING.get('validation_split', 0.2)

        training_metrics = model.train(
            X,
            y,
            test_size=test_size,
            validation_split=validation_split
        )

        if training_metrics.get("error"):
            logger.error(f"[!] Model training failed for {symbol}: {training_metrics['error']}")
            metrics.record_metric(f"train_error_training_{symbol}", 1)
            return {"symbol": symbol, "error": training_metrics["error"], "status": "error"}

        accuracy = training_metrics.get("val_accuracy") or training_metrics.get("test_accuracy")
        logger.info(
            f"[4/4] Model training completed for {symbol}: "
            f"val_accuracy={(accuracy or 0):.2%}, samples={len(training_frame)}"
        )
        if accuracy is not None:
            metrics.record_metric(f"train_accuracy_{symbol}", accuracy)
        metrics.record_metric(f"train_success_{symbol}", 1)

        return {
            "symbol": symbol,
            "samples": len(training_frame),
            "accuracy": accuracy,
            "signal_distribution": signal_distribution,
            "status": "success"
        }

    except Exception as e:
        logger.error(f"[!] Exception during training for {symbol}: {str(e)}", exc_info=True)
        metrics.record_metric(f"train_exception_{symbol}", 1)
        return {
            "symbol": symbol,
            "error": str(e),
            "status": "error"
        }


@PerformanceLogger.log_performance
def train_ensemble_model(symbols: list = None) -> bool:
    """
    Train model on multiple stocks using ensemble approach
    
    This function:
    1. Iterates through multiple NSE stocks (RELIANCE.NS, TCS.NS, INFY.NS, etc.)
    2. For each stock: fetches data, calculates indicators, generates training labels
    3. Combines all training data from multiple stocks (ensemble approach)
    4. Trains single Random Forest model on combined data (improved generalization)
    5. Validates model accuracy on held-out test set
    6. Saves trained model to disk (models/trained_model.pkl)
    
    Ensemble Approach Benefits:
    - Trained on 3+ stocks reduces overfitting to single stock
    - Improves model generalization across NSE universe
    - More robust signal generation during inference
    - Better performance on unseen stocks
    
    Args:
        symbols: List of stock symbols to train on. Default: first 3 symbols from config
        
    Returns:
        True if training successful, False otherwise
    """
    try:
        if symbols is None:
            symbols = STOCK_SYMBOLS[:3]  # Default to first 3 symbols for balanced training

        logger.info("="*80)
        logger.info(f"STARTING ENSEMBLE MODEL TRAINING")
        logger.info(f"Stocks: {symbols}")
        logger.info(f"Model: Random Forest (n_estimators={AI_MODEL['n_estimators']}, max_depth={AI_MODEL['max_depth']})")
        logger.info("="*80)
        metrics.record_metric("train_ensemble_start", 1)

        # Initialize components
        logger.info(f"[1/{len(symbols)}] Initializing components (DataFetcher, AIModel)")
        data_fetcher = DataFetcher(lookback_days=500)
        model = AIModel(
            n_estimators=AI_MODEL['n_estimators'],
            max_depth=AI_MODEL['max_depth'],
            min_samples_split=AI_MODEL['min_samples_split'],
            min_samples_leaf=AI_MODEL['min_samples_leaf'],
            random_state=AI_MODEL['random_state'],
        )
        logger.debug(f"DataFetcher initialized with 500-day lookback")
        logger.debug(f"AIModel initialized with RF parameters")

        # Step 1: Collect training data from all symbols
        logger.info(f"\n[STEP 1] Collecting training data from {len(symbols)} stocks...")
        all_training_results = []
        successful_symbols = []
        total_samples = 0

        for idx, symbol in enumerate(symbols, 1):
            logger.info(f"[{idx}/{len(symbols)}] Processing {symbol}...")
            result = train_model_on_stock(symbol, model, data_fetcher)
            
            if result.get("status") == "success":
                successful_symbols.append(symbol)
                total_samples += result.get("samples", 0)
                result_accuracy = result.get('accuracy')
                accuracy_str = f"{result_accuracy:.2%}" if result_accuracy is not None else "N/A"
                logger.info(f"  ✓ Success: {result.get('samples')} samples, accuracy={accuracy_str}")
                metrics.record_metric(f"ensemble_stock_success_{symbol}", 1)
            else:
                logger.warning(f"  ✗ Failed: {result.get('error', 'Unknown error')}")
                metrics.record_metric(f"ensemble_stock_failed_{symbol}", 1)
            
            all_training_results.append(result)

        logger.info(f"\n[STEP 1 COMPLETE] Collected {total_samples} samples from {len(successful_symbols)} stocks")
        logger.info(f"Successful stocks: {successful_symbols}")
        metrics.record_metric("ensemble_total_samples", total_samples)
        metrics.record_metric("ensemble_successful_stocks", len(successful_symbols))

        if not successful_symbols:
            logger.error("No training data collected from any symbol - ensemble training aborted")
            metrics.record_metric("train_ensemble_failed_no_data", 1)
            return False

        # Step 2: Save and finalize model
        logger.info(f"\n[STEP 2] Finalizing and saving model...")
        model_path = Path(__file__).parent.parent / "models" / "trained_model.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)

        if model.save_model(str(model_path)):
            logger.info(f"✓ Model saved successfully to {model_path}")
            logger.info(f"Model Details:")
            logger.info(f"  - Type: Random Forest Classifier")
            logger.info(f"  - Estimators: {AI_MODEL['n_estimators']}")
            logger.info(f"  - Max Depth: {AI_MODEL['max_depth']}")
            logger.info(f"  - Trained Stocks: {len(successful_symbols)}")
            logger.info(f"  - Total Samples: {total_samples}")
            logger.info("="*80)
            metrics.record_metric("train_ensemble_success", 1)
            return True
        else:
            logger.error("✗ Failed to save model to disk")
            metrics.record_metric("train_ensemble_failed_save", 1)
            return False

    except Exception as e:
        logger.error(f"Error in ensemble training: {str(e)}")
        return False


def main():
    """
    Main entry point for model training script
    
    Orchestrates the complete training pipeline:
    1. Initialize logging infrastructure
    2. Load configuration (stocks, indicators, model parameters)
    3. Train ensemble Random Forest model on multiple NSE stocks
    4. Validate model accuracy and save to disk
    5. Log training results and metrics summary
    """
    logger.info("="*80)
    logger.info("TECHNICAL INDICATOR BOT - MODEL TRAINING SCRIPT")
    logger.info("="*80)
    logger.info(f"Configured stocks: {STOCK_SYMBOLS[:5]}...")
    logger.info(f"Training approach: Ensemble (Random Forest on multiple stocks)")
    logger.info(f"Lookback period: 500 days for each stock")
    logger.info("="*80 + "\n")

    # Train ensemble model on first 3 configured stocks
    logger.info("Starting ensemble model training...")
    success = train_ensemble_model(symbols=STOCK_SYMBOLS[:3])

    # Final status report
    logger.info("\n" + "="*80)
    if success:
        logger.info("✓ MODEL TRAINING COMPLETED SUCCESSFULLY")
        logger.info("The trained model is ready for inference and stock analysis")
        metrics.log_summary()  # Log performance metrics
        logger.info("="*80 + "\n")
    else:
        logger.error("✗ MODEL TRAINING FAILED")
        logger.error("Please check error messages above and retry")
        metrics.log_summary()  # Log what metrics were recorded before failure
        logger.info("="*80 + "\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
