"""
Signal Engine Module
Generates BUY/SELL/HOLD signals based on technical indicators
Combines rule-based signals with AI predictions
Includes performance monitoring and comprehensive logging
"""

import logging
import pandas as pd
from typing import Tuple
from datetime import datetime

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


class SignalEngine:
    """Generate trading signals based on technical indicators"""

    def __init__(self, rsi_overbought: int = 70, rsi_oversold: int = 30):
        """
        Initialize SignalEngine
        
        Args:
            rsi_overbought: RSI threshold for overbought condition
            rsi_oversold: RSI threshold for oversold condition
        """
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        logger.info(f"SignalEngine initialized: overbought={rsi_overbought}, oversold={rsi_oversold}")

    @PerformanceLogger.log_performance
    def generate_rule_based_signal(self, df: pd.DataFrame) -> Tuple[str, dict]:
        """
        Generate rule-based signal using technical indicators
        Algorithm:
        1. Score buy and sell signals separately
        2. Compare scores to determine final signal
        3. Provide reasoning for each signal component
        
        Args:
            df: DataFrame with indicators
            
        Returns:
            Tuple of (signal, signal_details)
            signal: 'BUY', 'SELL', or 'HOLD'
            signal_details: Dictionary with reasoning and scores
        """
        try:
            if df.empty or len(df) < 2:
                logger.warning("Insufficient data for signal generation")
                metrics.record_metric(f"signal_generation_skipped", 1)
                return "HOLD", {"reason": "Insufficient data"}

            latest = df.iloc[-1]
            previous = df.iloc[-2]

            # Initialize signal details
            signal_details = {
                "timestamp": datetime.now().isoformat(),
                "close": float(latest['close']),
                "rsi": float(latest['rsi']) if 'rsi' in latest else None,
                "ema_20": float(latest['ema_20']) if 'ema_20' in latest else None,
                "ema_50": float(latest['ema_50']) if 'ema_50' in latest else None,
                "macd": float(latest['macd']) if 'macd' in latest else None,
                "macd_signal": float(latest['macd_signal']) if 'macd_signal' in latest else None,
                "reasons": [],
            }

            def is_valid(value):
                return value is not None and not pd.isna(value)

            buy_signals = 0
            sell_signals = 0

            # ========== RSI Analysis ==========
            # RSI < 30: Oversold (potential buy)
            # RSI > 70: Overbought (potential sell)
            rsi_value = signal_details['rsi']
            if is_valid(rsi_value):
                if rsi_value < self.rsi_oversold:
                    buy_signals += 1
                    signal_details['reasons'].append(
                        f"RSI oversold: {rsi_value:.2f} < {self.rsi_oversold}"
                    )
                    logger.debug(f"RSI oversold signal detected: {rsi_value:.2f}")
                    
                elif rsi_value > self.rsi_overbought:
                    sell_signals += 1
                    signal_details['reasons'].append(
                        f"RSI overbought: {rsi_value:.2f} > {self.rsi_overbought}"
                    )
                    logger.debug(f"RSI overbought signal detected: {rsi_value:.2f}")

            # ========== EMA Analysis ==========
            # Golden Cross: EMA20 > EMA50 (bullish)
            # Death Cross: EMA20 < EMA50 (bearish)
            ema_20_value = signal_details['ema_20']
            ema_50_value = signal_details['ema_50']
            if is_valid(ema_20_value) and is_valid(ema_50_value):
                ema_20_prev = previous.get('ema_20')
                ema_50_prev = previous.get('ema_50')
                prev_values_valid = is_valid(ema_20_prev) and is_valid(ema_50_prev)

                # Golden Cross: EMA20 crosses above EMA50
                if prev_values_valid and ema_20_prev <= ema_50_prev and ema_20_value > ema_50_value:
                    buy_signals += 2
                    signal_details['reasons'].append("Golden Cross: EMA20 crossed above EMA50")
                    logger.info(f"Golden Cross detected - Strong BUY signal")

                # Death Cross: EMA20 crosses below EMA50
                elif prev_values_valid and ema_20_prev >= ema_50_prev and ema_20_value < ema_50_value:
                    sell_signals += 2
                    signal_details['reasons'].append("Death Cross: EMA20 crossed below EMA50")
                    logger.info(f"Death Cross detected - Strong SELL signal")

                # EMA20 above EMA50 (bullish trend)
                elif ema_20_value > ema_50_value:
                    buy_signals += 1
                    signal_details['reasons'].append("Bullish Trend: EMA20 > EMA50")
                    logger.debug(f"Bullish EMA trend detected")

                # EMA20 below EMA50 (bearish trend)
                elif ema_20_value < ema_50_value:
                    sell_signals += 1
                    signal_details['reasons'].append("Bearish Trend: EMA20 < EMA50")
                    logger.debug(f"Bearish EMA trend detected")

            # ========== MACD Analysis ==========
            # MACD > Signal Line: Bullish momentum
            # MACD < Signal Line: Bearish momentum
            macd_value = signal_details['macd']
            macd_signal_value = signal_details['macd_signal']
            if is_valid(macd_value) and is_valid(macd_signal_value):
                macd_prev = previous.get('macd')
                macd_signal_prev = previous.get('macd_signal')
                prev_macd_valid = is_valid(macd_prev) and is_valid(macd_signal_prev)

                # MACD crosses above signal line (bullish)
                if prev_macd_valid and macd_prev <= macd_signal_prev and macd_value > macd_signal_value:
                    buy_signals += 1
                    signal_details['reasons'].append("MACD Bullish Crossover")
                    logger.debug(f"MACD bullish crossover detected")

                # MACD crosses below signal line (bearish)
                elif prev_macd_valid and macd_prev >= macd_signal_prev and macd_value < macd_signal_value:
                    sell_signals += 1
                    signal_details['reasons'].append("MACD Bearish Crossover")
                    logger.debug(f"MACD bearish crossover detected")

                # MACD above signal line (bullish)
                elif macd_value > macd_signal_value:
                    buy_signals += 1
                    signal_details['reasons'].append("MACD > Signal Line")

                # MACD below signal line (bearish)
                elif macd_value < macd_signal_value:
                    sell_signals += 1
                    signal_details['reasons'].append("MACD < Signal Line")

            # ========== Generate Signal ==========
            if buy_signals > sell_signals:
                signal = "BUY"
            elif sell_signals > buy_signals:
                signal = "SELL"
            else:
                signal = "HOLD"

            signal_details['buy_score'] = buy_signals
            signal_details['sell_score'] = sell_signals
            signal_details['signal'] = signal

            logger.info(
                f"Rule-based signal generated: {signal} "
                f"(Buy: {buy_signals}, Sell: {sell_signals}) - "
                f"Reasons: {len(signal_details['reasons'])}"
            )
            metrics.record_metric(f"signal_{signal.lower()}", 1)
            
            return signal, signal_details

        except Exception as e:
            logger.error(f"Error generating rule-based signal: {str(e)}")
            metrics.record_metric(f"signal_generation_error", 1)
            return "HOLD", {"reason": f"Error: {str(e)}"}

    def enhance_signal_with_ai(
        self,
        rule_signal: str,
        ai_prediction: str,
        rule_confidence: float,
        ai_confidence: float
    ) -> Tuple[str, float]:
        """
        Enhance rule-based signal with AI prediction
        
        Args:
            rule_signal: Rule-based signal ('BUY', 'SELL', 'HOLD')
            ai_prediction: AI prediction ('BUY', 'SELL', 'HOLD')
            rule_confidence: Confidence score for rule-based signal (0-1)
            ai_confidence: Confidence score for AI prediction (0-1)
            
        Returns:
            Tuple of (final_signal, confidence)
        """
        try:
            # If both signals agree, high confidence
            if rule_signal == ai_prediction:
                confidence = (rule_confidence + ai_confidence) / 2
                logger.info(f"Signals aligned: {rule_signal}, confidence: {confidence:.2f}")
                return rule_signal, confidence

            # Weight-based decision
            combined_score = (rule_confidence if rule_signal == "BUY" else -rule_confidence if rule_signal == "SELL" else 0) + \
                           (ai_confidence if ai_prediction == "BUY" else -ai_confidence if ai_prediction == "SELL" else 0)

            if combined_score > 0.5:
                final_signal = "BUY"
            elif combined_score < -0.5:
                final_signal = "SELL"
            else:
                final_signal = "HOLD"

            confidence = abs(combined_score) / 2

            logger.info(f"Enhanced signal: {final_signal}, confidence: {confidence:.2f}")
            return final_signal, confidence

        except Exception as e:
            logger.error(f"Error enhancing signal with AI: {str(e)}")
            return rule_signal, rule_confidence

    def get_signal_strength(self, df: pd.DataFrame) -> float:
        """
        Calculate signal strength (0-1) based on indicators
        
        Args:
            df: DataFrame with indicators
            
        Returns:
            Signal strength score (0-1)
        """
        try:
            if df.empty:
                return 0.0

            latest = df.iloc[-1]
            strength = 0.0

            # RSI strength
            if 'rsi' in latest:
                rsi = latest['rsi']
                if rsi < 30 or rsi > 70:
                    strength += 0.2  # Strong oversold/overbought

            # EMA strength
            if 'ema_20' in latest and 'ema_50' in latest:
                diff = abs(latest['ema_20'] - latest['ema_50'])
                if diff > latest['close'] * 0.02:  # If difference > 2% of price
                    strength += 0.2

            # MACD strength
            if 'macd_hist' in latest:
                if abs(latest['macd_hist']) > latest['close'] * 0.001:
                    strength += 0.2

            # Normalize to 0-1
            strength = min(strength, 1.0)

            logger.debug(f"Signal strength calculated: {strength:.2f}")
            return strength

        except Exception as e:
            logger.error(f"Error calculating signal strength: {str(e)}")
            return 0.0

    def is_valid_signal(self, signal: str, indicators: dict) -> bool:
        """
        Validate if a signal is reliable
        
        Args:
            signal: Signal to validate ('BUY', 'SELL', 'HOLD')
            indicators: Dictionary with indicator values
            
        Returns:
            True if signal is valid, False otherwise
        """
        try:
            # Check if critical indicators are available
            required_indicators = ['rsi', 'ema_20', 'ema_50', 'macd']
            for indicator in required_indicators:
                if indicator not in indicators or indicators[indicator] is None:
                    logger.warning(f"Missing indicator: {indicator}")
                    return False

            # BUY signal validation
            if signal == "BUY":
                if indicators['rsi'] > 50 or indicators['rsi'] is None:
                    return True
                return False

            # SELL signal validation
            elif signal == "SELL":
                if indicators['rsi'] < 50 or indicators['rsi'] is None:
                    return True
                return False

            # HOLD signal is always valid
            return True

        except Exception as e:
            logger.error(f"Error validating signal: {str(e)}")
            return False
