"""
Professional Signal Engine - Weighted Trading Signal Generation
Implements institutional-grade signal calculation with confidence scoring
"""

import logging
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional
from datetime import datetime

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


class ProfessionalSignalEngine:
    """Professional-grade weighted signal generation"""

    # Signal weights (%) - must sum to 100
    WEIGHTS = {
        "ema_trend": 0.30,      # 30%
        "macd_momentum": 0.25,  # 25%
        "rsi_reversal": 0.20,   # 20%
        "volume_confirmation": 0.15,  # 15%
        "price_action": 0.10    # 10%
    }

    def __init__(
        self,
        rsi_oversold: int = 30,
        rsi_overbought: int = 70,
        rsi_neutral_low: int = 40,
        rsi_neutral_high: int = 60,
        volume_spike_threshold: float = 1.5,
        max_confidence: float = 95.0
    ):
        """
        Initialize Professional Signal Engine
        
        Args:
            rsi_oversold: RSI oversold threshold (default: 30)
            rsi_overbought: RSI overbought threshold (default: 70)
            rsi_neutral_low: RSI neutral zone low (default: 40)
            rsi_neutral_high: RSI neutral zone high (default: 60)
            volume_spike_threshold: Volume spike multiplier (default: 1.5x)
            max_confidence: Maximum confidence cap (default: 95%)
        """
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.rsi_neutral_low = rsi_neutral_low
        self.rsi_neutral_high = rsi_neutral_high
        self.volume_spike_threshold = volume_spike_threshold
        self.max_confidence = max_confidence

        # Validate weights sum to 1.0
        total_weight = sum(self.WEIGHTS.values())
        if abs(total_weight - 1.0) > 0.001:
            raise ValueError(f"Signal weights must sum to 1.0, got {total_weight}")

        logger.info(
            f"ProfessionalSignalEngine initialized with weights: {self.WEIGHTS}"
        )

    @staticmethod
    def _safe_get(df: pd.DataFrame, column: str, default=None) -> float:
        """Safely extract column value from DataFrame"""
        try:
            if column in df.columns and not pd.isna(df[column].iloc[-1]):
                return float(df[column].iloc[-1])
        except (KeyError, IndexError, TypeError):
            pass
        return default

    def _calculate_ema_score(self, df: pd.DataFrame) -> Tuple[float, float, str]:
        """
        Calculate EMA trend score (buy/sell)
        
        Args:
            df: DataFrame with ema_20 and ema_50 columns
            
        Returns:
            Tuple of (buy_score, sell_score, reason)
        """
        try:
            ema_20 = self._safe_get(df, "ema_20")
            ema_50 = self._safe_get(df, "ema_50")
            price = self._safe_get(df, "close")

            if ema_20 is None or ema_50 is None or price is None:
                return 0.0, 0.0, "Missing EMA data"

            buy_score = 0.0
            sell_score = 0.0
            reason = ""

            # Golden Cross: EMA20 > EMA50
            if ema_20 > ema_50:
                strength = min((ema_20 - ema_50) / ema_50, 0.15)  # Cap at 15%
                buy_score = 100.0 * (1 + strength)
                reason = f"Golden Cross: EMA20 ({ema_20:.2f}) > EMA50 ({ema_50:.2f})"

            # Death Cross: EMA20 < EMA50
            elif ema_20 < ema_50:
                strength = min((ema_50 - ema_20) / ema_50, 0.15)
                sell_score = 100.0 * (1 + strength)
                reason = f"Death Cross: EMA20 ({ema_20:.2f}) < EMA50 ({ema_50:.2f})"

            else:
                reason = "EMA20 ≈ EMA50 (No clear trend)"

            return buy_score, sell_score, reason

        except Exception as e:
            logger.warning(f"EMA calculation error: {str(e)}")
            return 0.0, 0.0, f"EMA calc error: {str(e)}"

    def _calculate_macd_score(self, df: pd.DataFrame) -> Tuple[float, float, str]:
        """
        Calculate MACD momentum score
        
        Args:
            df: DataFrame with macd and macd_signal columns
            
        Returns:
            Tuple of (buy_score, sell_score, reason)
        """
        try:
            macd = self._safe_get(df, "macd")
            signal = self._safe_get(df, "macd_signal")
            histogram = self._safe_get(df, "macd_histogram")

            if macd is None or signal is None:
                return 0.0, 0.0, "Missing MACD data"

            buy_score = 0.0
            sell_score = 0.0
            reason = ""

            # MACD above signal line = bullish
            if macd > signal:
                strength = min(abs(macd - signal) / abs(signal) if signal != 0 else 0.1, 0.15)
                buy_score = 100.0 * (1 + strength)
                reason = f"MACD bullish: {macd:.2f} > Signal {signal:.2f}"

            # MACD below signal line = bearish
            elif macd < signal:
                strength = min(abs(macd - signal) / abs(signal) if signal != 0 else 0.1, 0.15)
                sell_score = 100.0 * (1 + strength)
                reason = f"MACD bearish: {macd:.2f} < Signal {signal:.2f}"

            else:
                reason = "MACD at signal line (Neutral)"

            return buy_score, sell_score, reason

        except Exception as e:
            logger.warning(f"MACD calculation error: {str(e)}")
            return 0.0, 0.0, f"MACD calc error: {str(e)}"

    def _calculate_rsi_score(self, df: pd.DataFrame) -> Tuple[float, float, str]:
        """
        Calculate RSI reversal score with neutral zone handling
        
        Args:
            df: DataFrame with rsi column
            
        Returns:
            Tuple of (buy_score, sell_score, reason)
        """
        try:
            rsi = self._safe_get(df, "rsi")

            if rsi is None:
                return 0.0, 0.0, "Missing RSI data"

            buy_score = 0.0
            sell_score = 0.0
            reason = ""

            # Oversold zone (RSI < 30)
            if rsi < self.rsi_oversold:
                strength = (self.rsi_oversold - rsi) / self.rsi_oversold
                buy_score = 100.0 * strength
                reason = f"RSI Oversold: {rsi:.2f}"

            # Overbought zone (RSI > 70)
            elif rsi > self.rsi_overbought:
                strength = (rsi - self.rsi_overbought) / (100 - self.rsi_overbought)
                sell_score = 100.0 * strength
                reason = f"RSI Overbought: {rsi:.2f}"

            # Neutral zone (30-70) - minimal bias
            else:
                reason = f"RSI Neutral zone: {rsi:.2f}"
                # Slight bias based on position within neutral zone
                if rsi > self.rsi_neutral_high:  # Upper neutral
                    sell_score = 30.0
                elif rsi < self.rsi_neutral_low:  # Lower neutral
                    buy_score = 30.0

            return buy_score, sell_score, reason

        except Exception as e:
            logger.warning(f"RSI calculation error: {str(e)}")
            return 0.0, 0.0, f"RSI calc error: {str(e)}"

    def _calculate_volume_confirmation(self, df: pd.DataFrame) -> Tuple[float, float, str]:
        """
        Calculate volume confirmation score
        
        Args:
            df: DataFrame with volume column
            
        Returns:
            Tuple of (volume_boost_buy, volume_boost_sell, reason)
        """
        try:
            if "volume" not in df.columns or len(df) < 20:
                return 1.0, 1.0, "Insufficient volume data"

            # Calculate 20-period average volume
            avg_volume = df["volume"].tail(20).mean()
            current_volume = self._safe_get(df, "volume")

            if current_volume is None or avg_volume == 0:
                return 1.0, 1.0, "Volume data unavailable"

            volume_ratio = current_volume / avg_volume

            # Volume spike detected
            if volume_ratio > self.volume_spike_threshold:
                # Boost whichever signal is dominant
                boost = 1.0 + (0.15 * (volume_ratio - 1))  # Max 15% boost
                reason = f"Volume Spike: {volume_ratio:.2f}x avg"
                return boost, boost, reason

            else:
                reason = f"Normal volume: {volume_ratio:.2f}x avg"
                return 1.0, 1.0, reason

        except Exception as e:
            logger.warning(f"Volume calculation error: {str(e)}")
            return 1.0, 1.0, f"Volume error: {str(e)}"

    def _calculate_price_action_bias(self, df: pd.DataFrame) -> Tuple[float, float, str]:
        """
        Calculate price action bias (recent price movement)
        
        Args:
            df: DataFrame with close prices
            
        Returns:
            Tuple of (buy_bias, sell_bias, reason)
        """
        try:
            if len(df) < 5:
                return 1.0, 1.0, "Insufficient data for price action"

            recent_prices = df["close"].tail(5)
            price_change = (recent_prices.iloc[-1] - recent_prices.iloc[0]) / recent_prices.iloc[0]

            buy_bias = 1.0
            sell_bias = 1.0
            reason = ""

            # Uptrend bias
            if price_change > 0.01:  # >1% up
                buy_bias = 1.0 + min(abs(price_change) * 0.5, 0.1)  # Max 10% boost
                reason = f"Uptrend bias: {price_change*100:.2f}%"

            # Downtrend bias
            elif price_change < -0.01:  # >1% down
                sell_bias = 1.0 + min(abs(price_change) * 0.5, 0.1)
                reason = f"Downtrend bias: {price_change*100:.2f}%"

            else:
                reason = f"Neutral price action: {price_change*100:.2f}%"

            return buy_bias, sell_bias, reason

        except Exception as e:
            logger.warning(f"Price action error: {str(e)}")
            return 1.0, 1.0, f"Price action error: {str(e)}"

    @PerformanceLogger.log_performance
    def calculate_professional_signal(
        self,
        df: pd.DataFrame
    ) -> Tuple[str, float, float, float, Dict]:
        """
        Calculate professional weighted trading signal
        
        Args:
            df: DataFrame with all indicators (close, ema_20, ema_50, macd, macd_signal, rsi, volume)
            
        Returns:
            Tuple of (signal, buy_score, sell_score, confidence, details_dict)
            - signal: 'BUY', 'SELL', or 'HOLD'
            - buy_score: Weighted buy score (0-100)
            - sell_score: Weighted sell score (0-100)
            - confidence: Confidence percentage (0-95)
            - details_dict: Detailed breakdown of calculation
        """
        try:
            if df.empty or len(df) < 2:
                metrics.record_metric("signal_calc_skipped", 1)
                return "HOLD", 0.0, 0.0, 0.0, {"reason": "Insufficient data"}

            # Calculate component scores
            ema_buy, ema_sell, ema_reason = self._calculate_ema_score(df)
            macd_buy, macd_sell, macd_reason = self._calculate_macd_score(df)
            rsi_buy, rsi_sell, rsi_reason = self._calculate_rsi_score(df)
            vol_boost_buy, vol_boost_sell, vol_reason = self._calculate_volume_confirmation(df)
            price_buy, price_sell, price_reason = self._calculate_price_action_bias(df)

            # Apply volume boost to buy/sell scores
            ema_buy *= vol_boost_buy
            ema_sell *= vol_boost_sell
            macd_buy *= vol_boost_buy
            macd_sell *= vol_boost_sell
            rsi_buy *= vol_boost_buy
            rsi_sell *= vol_boost_sell

            # Calculate weighted scores
            weighted_buy = (
                (ema_buy * self.WEIGHTS["ema_trend"]) +
                (macd_buy * self.WEIGHTS["macd_momentum"]) +
                (rsi_buy * self.WEIGHTS["rsi_reversal"]) +
                (50 * self.WEIGHTS["volume_confirmation"]) +  # Neutral base
                (100 * price_buy * self.WEIGHTS["price_action"])
            )

            weighted_sell = (
                (ema_sell * self.WEIGHTS["ema_trend"]) +
                (macd_sell * self.WEIGHTS["macd_momentum"]) +
                (rsi_sell * self.WEIGHTS["rsi_reversal"]) +
                (50 * self.WEIGHTS["volume_confirmation"]) +  # Neutral base
                (100 * price_sell * self.WEIGHTS["price_action"])
            )

            # Normalize scores to 0-100
            max_score = max(weighted_buy, weighted_sell, 1.0)
            buy_score = min((weighted_buy / max_score) * 100, 100.0)
            sell_score = min((weighted_sell / max_score) * 100, 100.0)

            # Calculate confidence (realistic professional formula)
            # - lead_pct: relative lead between buy and sell (0-1)
            # - dominance: absolute strength of the dominant side (0-1)
            # Combine with weights to reflect both margin and magnitude
            total = buy_score + sell_score
            if total > 0:
                lead = abs(buy_score - sell_score)
                lead_pct = lead / total if total > 0 else 0.0
                dominance = max(buy_score, sell_score) / 100.0

                # Weighted blend: give more importance to the lead (directional clarity)
                confidence_raw = (0.7 * lead_pct) + (0.3 * dominance)

                # Scale to percentage and clamp by configured max_confidence
                confidence = min(max(confidence_raw * 100.0, 0.0), self.max_confidence)
            else:
                confidence = 0.0

            # Determine signal
            signal = "HOLD"
            if buy_score > sell_score + 10:  # Buy signal requires 10+ point lead
                signal = "BUY"
                metrics.record_metric("signal_buy", 1)
            elif sell_score > buy_score + 10:  # Sell signal requires 10+ point lead
                signal = "SELL"
                metrics.record_metric("signal_sell", 1)
            else:
                metrics.record_metric("signal_hold", 1)

            # Build human-readable reasons list (never empty)
            reasons = []
            for comp_reason in (ema_reason, macd_reason, rsi_reason, vol_reason, price_reason):
                if comp_reason:
                    reasons.append(comp_reason)

            # Fallback: explicitly mark neutral market when both scores are zero
            if buy_score == 0 and sell_score == 0:
                signal = "HOLD"
                reasons.append("Market is neutral — no strong signals")

            # Ensure at least one explanatory reason exists
            if not reasons:
                reasons.append("No significant indicator signals detected")

            # Build details dictionary
            details = {
                "timestamp": datetime.now().isoformat(),
                "signal": signal,
                "buy_score": round(buy_score, 2),
                "sell_score": round(sell_score, 2),
                "confidence": round(confidence, 2),
                "reasons": reasons,
                "reason": "; ".join(reasons),
                "components": {
                    "ema": {"buy": round(ema_buy, 2), "sell": round(ema_sell, 2), "reason": ema_reason},
                    "macd": {"buy": round(macd_buy, 2), "sell": round(macd_sell, 2), "reason": macd_reason},
                    "rsi": {"buy": round(rsi_buy, 2), "sell": round(rsi_sell, 2), "reason": rsi_reason},
                    "volume": {"reason": vol_reason, "boost": round(vol_boost_buy, 3)},
                    "price_action": {"buy": round(price_buy, 2), "sell": round(price_sell, 2), "reason": price_reason},
                },
                "price": round(self._safe_get(df, "close"), 2),
            }

            logger.info(
                f"Signal generated: {signal} (BUY:{buy_score:.1f}% SELL:{sell_score:.1f}% Confidence:{confidence:.1f}%)"
            )
            metrics.record_metric("signal_calculation_success", 1)

            return signal, buy_score, sell_score, confidence, details

        except Exception as e:
            logger.error(f"Signal calculation error: {str(e)}")
            metrics.record_metric("signal_calculation_error", 1)
            return "HOLD", 0.0, 0.0, 0.0, {"error": str(e)}
