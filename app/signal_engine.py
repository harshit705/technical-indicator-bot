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

    @staticmethod
    def _normalize_confidence(buy_score: int, sell_score: int, max_confidence: float = 100.0) -> float:
        """
        Normalize confidence to 0-100 range using professional weighting
        
        Formula: confidence = (buy_score / (buy_score + sell_score)) * 100
        
        Args:
            buy_score: Number of buy signals
            sell_score: Number of sell signals
            max_confidence: Maximum confidence cap
            
        Returns:
            Normalized confidence (0-100)
        """
        # Edge case: both scores are 0 → low confidence (neutral / HOLD)
        if buy_score == 0 and sell_score == 0:
            return 20.0

        # Calculate a more realistic confidence reflecting both lead and magnitude
        total = buy_score + sell_score
        if total <= 0:
            return 20.0

        lead = abs(buy_score - sell_score)
        lead_pct = lead / total if total > 0 else 0.0
        dominance = max(buy_score, sell_score) / 100.0

        # Blend the metrics: lead has greater importance for directional certainty
        confidence_raw = (0.7 * lead_pct) + (0.3 * dominance)
        confidence = confidence_raw * 100.0

        # Clamp between 0 and max_confidence
        confidence = max(0.0, min(confidence, max_confidence))
        return confidence

    @PerformanceLogger.log_performance
    def generate_rule_based_signal(self, df: pd.DataFrame) -> Tuple[str, dict]:
        """
        Generate rule-based signal using technical indicators
        Algorithm:
        1. Validate data quality before processing
        2. Score buy and sell signals separately
        3. Calculate normalized confidence (0-100%)
        4. Compare scores to determine final signal
        5. Provide detailed reasoning for each signal component
        
        Args:
            df: DataFrame with indicators
            
        Returns:
            Tuple of (signal, signal_details)
            signal: 'BUY', 'SELL', or 'HOLD'
            signal_details: Dictionary with reasoning, scores, and confidence
        """
        try:
            # Data validation
            if df.empty or len(df) < 2:
                logger.warning("Insufficient data for signal generation")
                metrics.record_metric(f"signal_generation_skipped", 1)
                return "HOLD", {
                    "signal": "HOLD",
                    "confidence": 0.0,
                    "buy_score": 0,
                    "sell_score": 0,
                    "reasons": ["Insufficient data"],
                    "timestamp": datetime.now().isoformat()
                }

            latest = df.iloc[-1]
            previous = df.iloc[-2]

            # Initialize signal details
            signal_details = {
                "timestamp": datetime.now().isoformat(),
                "close": float(latest['close']) if 'close' in latest else None,
                "rsi": float(latest['rsi']) if 'rsi' in latest and pd.notna(latest['rsi']) else None,
                "ema_20": float(latest['ema_20']) if 'ema_20' in latest and pd.notna(latest['ema_20']) else None,
                "ema_50": float(latest['ema_50']) if 'ema_50' in latest and pd.notna(latest['ema_50']) else None,
                "macd": float(latest['macd']) if 'macd' in latest and pd.notna(latest['macd']) else None,
                "macd_signal": float(latest['macd_signal']) if 'macd_signal' in latest and pd.notna(latest['macd_signal']) else None,
                "reasons": [],
            }

            def is_valid(value):
                """Check if value is numeric and not NaN"""
                return value is not None and pd.notna(value)

            buy_signals = 0
            sell_signals = 0

            # ========== RSI Analysis (Range: 0-100) ==========
            # RSI < 30: Oversold (potential buy) → +1 buy score
            # RSI > 70: Overbought (potential sell) → +1 sell score
            rsi_value = signal_details['rsi']
            if is_valid(rsi_value):
                if rsi_value < self.rsi_oversold:
                    buy_signals += 1.0
                    signal_details['reasons'].append(
                        f"RSI oversold ({rsi_value:.2f} < {self.rsi_oversold})"
                    )
                    logger.debug(f"RSI oversold signal: {rsi_value:.2f}")
                    
                elif rsi_value > self.rsi_overbought:
                    sell_signals += 1.0
                    signal_details['reasons'].append(
                        f"RSI overbought ({rsi_value:.2f} > {self.rsi_overbought})"
                    )
                    logger.debug(f"RSI overbought signal: {rsi_value:.2f}")

            # ========== EMA Analysis (Trend Confirmation) ==========
            # Golden Cross: EMA20 > EMA50 (bullish) → +1.5 buy score
            # Death Cross: EMA20 < EMA50 (bearish) → +1.5 sell score
            ema_20_value = signal_details['ema_20']
            ema_50_value = signal_details['ema_50']
            if is_valid(ema_20_value) and is_valid(ema_50_value):
                ema_20_prev = previous.get('ema_20')
                ema_50_prev = previous.get('ema_50')
                prev_values_valid = is_valid(ema_20_prev) and is_valid(ema_50_prev)

                # Golden Cross: EMA20 crosses above EMA50 (strong bullish)
                if prev_values_valid and ema_20_prev <= ema_50_prev and ema_20_value > ema_50_value:
                    buy_signals += 1.5
                    signal_details['reasons'].append("Golden Cross: EMA20 > EMA50 (Strong Bullish)")
                    logger.info(f"Golden Cross detected")

                # Death Cross: EMA20 crosses below EMA50 (strong bearish)
                elif prev_values_valid and ema_20_prev >= ema_50_prev and ema_20_value < ema_50_value:
                    sell_signals += 1.5
                    signal_details['reasons'].append("Death Cross: EMA20 < EMA50 (Strong Bearish)")
                    logger.info(f"Death Cross detected")

                # EMA20 above EMA50 (bullish trend confirmation)
                elif ema_20_value > ema_50_value:
                    buy_signals += 1.0
                    signal_details['reasons'].append("Bullish Trend: EMA20 > EMA50")
                    logger.debug(f"Bullish EMA trend")

                # EMA20 below EMA50 (bearish trend confirmation)
                elif ema_20_value < ema_50_value:
                    sell_signals += 1.0
                    signal_details['reasons'].append("Bearish Trend: EMA20 < EMA50")
                    logger.debug(f"Bearish EMA trend")

            # ========== MACD Analysis (Momentum) ==========
            # MACD > Signal: Bullish momentum → +1.0 buy score
            # MACD < Signal: Bearish momentum → +1.0 sell score
            macd_value = signal_details['macd']
            macd_signal_value = signal_details['macd_signal']
            if is_valid(macd_value) and is_valid(macd_signal_value):
                macd_prev = previous.get('macd')
                macd_signal_prev = previous.get('macd_signal')
                prev_macd_valid = is_valid(macd_prev) and is_valid(macd_signal_prev)

                # MACD crosses above signal line (bullish momentum)
                if prev_macd_valid and macd_prev <= macd_signal_prev and macd_value > macd_signal_value:
                    buy_signals += 1.0
                    signal_details['reasons'].append("MACD Bullish Crossover")
                    logger.debug(f"MACD bullish crossover")

                # MACD crosses below signal line (bearish momentum)
                elif prev_macd_valid and macd_prev >= macd_signal_prev and macd_value < macd_signal_value:
                    sell_signals += 1.0
                    signal_details['reasons'].append("MACD Bearish Crossover")
                    logger.debug(f"MACD bearish crossover")

                # MACD above signal line (bullish)
                elif macd_value > macd_signal_value:
                    buy_signals += 0.5
                    signal_details['reasons'].append("MACD > Signal Line (Bullish)")

                # MACD below signal line (bearish)
                elif macd_value < macd_signal_value:
                    sell_signals += 0.5
                    signal_details['reasons'].append("MACD < Signal Line (Bearish)")

            # ========== Generate Final Signal & Confidence ==========
            # Professional signal determination with normalized confidence
            if buy_signals > sell_signals:
                signal = "BUY"
            elif sell_signals > buy_signals:
                signal = "SELL"
            else:
                signal = "HOLD"

            # Convert scores to integers for consistency
            buy_score = int(buy_signals)
            sell_score = int(sell_signals)

            # Calculate normalized confidence (0-100%)
            confidence = self._normalize_confidence(buy_score, sell_score)

            # Add default reason if no specific reasons detected
            if not signal_details['reasons']:
                signal_details['reasons'].append("Market conditions neutral - no clear directional bias")

            signal_details['buy_score'] = buy_score
            signal_details['sell_score'] = sell_score
            signal_details['confidence'] = confidence
            signal_details['signal'] = signal

            logger.info(
                f"Signal generated: {signal} | "
                f"Buy Score: {buy_score} | Sell Score: {sell_score} | "
                f"Confidence: {confidence:.2f}% | Reasons: {len(signal_details['reasons'])}"
            )
            metrics.record_metric(f"signal_{signal.lower()}", 1)
            
            return signal, signal_details

        except Exception as e:
            logger.error(f"Error generating rule-based signal: {str(e)}", exc_info=True)
            metrics.record_metric(f"signal_generation_error", 1)
            return "HOLD", {
                "signal": "HOLD",
                "confidence": 0.0,
                "buy_score": 0,
                "sell_score": 0,
                "reasons": [f"Analysis error: {str(e)}"],
                "timestamp": datetime.now().isoformat(),
                "error": True
            }

    def enhance_signal_with_ai(
        self,
        rule_signal: str,
        ai_prediction: str,
        rule_confidence: float,
        ai_confidence: float
    ) -> Tuple[str, float]:
        """
        Enhance rule-based signal with AI prediction using professional weighting
        
        Args:
            rule_signal: Rule-based signal ('BUY', 'SELL', 'HOLD')
            ai_prediction: AI prediction ('BUY', 'SELL', 'HOLD')
            rule_confidence: Confidence score for rule-based signal (0-100)
            ai_confidence: Confidence score for AI prediction (0-100)
            
        Returns:
            Tuple of (final_signal, normalized_confidence) where confidence is 0-100
        """
        try:
            # Ensure confidence values are in 0-100 range
            rule_confidence = max(0.0, min(float(rule_confidence), 100.0))
            ai_confidence = max(0.0, min(float(ai_confidence), 100.0))

            # If both signals agree (same direction), high confidence
            if rule_signal == ai_prediction:
                # Average confidence of both methods
                combined_confidence = (rule_confidence + ai_confidence) / 2.0
                logger.info(
                    f"Signals aligned ({rule_signal}): "
                    f"Rule({rule_confidence:.1f}%) + AI({ai_confidence:.1f}%) = "
                    f"Combined({combined_confidence:.1f}%)"
                )
                return rule_signal, combined_confidence

            # Signals disagree - use weighted decision with professional logic
            # Assign numerical values: BUY=+1, SELL=-1, HOLD=0
            def signal_to_score(signal: str, confidence: float) -> float:
                if signal == "BUY":
                    return confidence
                elif signal == "SELL":
                    return -confidence
                else:  # HOLD
                    return 0.0

            rule_score = signal_to_score(rule_signal, rule_confidence)
            ai_score = signal_to_score(ai_prediction, ai_confidence)

            # Weighted combination (Rule: 60%, AI: 40%)
            combined_score = (rule_score * 0.6) + (ai_score * 0.4)

            # Determine final signal based on combined score
            if combined_score > 10:  # Stronger BUY
                final_signal = "BUY"
            elif combined_score < -10:  # Stronger SELL
                final_signal = "SELL"
            else:  # HOLD
                final_signal = "HOLD"

            # Calculate final confidence as absolute value of combined score clamped to 100
            final_confidence = min(abs(combined_score), 100.0)

            logger.info(
                f"Signals diverged: Rule({rule_signal},{rule_confidence:.1f}%) vs "
                f"AI({ai_prediction},{ai_confidence:.1f}%) → "
                f"Final({final_signal},{final_confidence:.1f}%)"
            )
            return final_signal, final_confidence

        except Exception as e:
            logger.error(f"Error enhancing signal with AI: {str(e)}", exc_info=True)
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
