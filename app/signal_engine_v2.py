"""
Signal Engine V2 - Professional Production Grade
Implements weighted multi-factor signal generation with confidence scoring
"""

import logging
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
import pandas as pd
import numpy as np
from datetime import datetime

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


@dataclass
class SignalOutput:
    """Standardized signal output format"""
    signal: str  # 'BUY', 'SELL', 'HOLD'
    confidence: float  # 0-100
    reasons: List[str]
    risk_reward_ratio: float
    component_scores: Dict[str, float]
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'signal': self.signal,
            'confidence': self.confidence,
            'reasons': self.reasons,
            'risk_reward_ratio': self.risk_reward_ratio,
            'component_scores': self.component_scores,
            'timestamp': self.timestamp,
        }


class SignalEngineV2:
    """
    Professional Signal Engine V2
    Multi-factor weighted scoring with institutional-grade validation
    """
    
    # Component weights (sum = 100%)
    WEIGHTS = {
        'ema_trend': 25,        # 25%
        'macd_momentum': 20,    # 20%
        'rsi_reversal': 20,     # 20%
        'volume_confirmation': 15,  # 15%
        'price_action': 20,     # 20%
    }
    
    def __init__(
        self,
        rsi_oversold: int = 30,
        rsi_overbought: int = 70,
        rsi_neutral_low: int = 40,
        rsi_neutral_high: int = 60,
        volume_spike_threshold: float = 1.5,
        adx_threshold: float = 25.0,
        use_multi_timeframe: bool = False,
        min_confidence_for_signal: float = 50.0,
    ):
        """
        Initialize Signal Engine V2
        
        Args:
            rsi_oversold: RSI oversold threshold
            rsi_overbought: RSI overbought threshold
            rsi_neutral_low: RSI neutral zone low
            rsi_neutral_high: RSI neutral zone high
            volume_spike_threshold: Volume spike multiplier
            adx_threshold: ADX threshold for trend strength
            use_multi_timeframe: Enable multi-timeframe analysis
            min_confidence_for_signal: Minimum confidence for signal (%)
        """
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.rsi_neutral_low = rsi_neutral_low
        self.rsi_neutral_high = rsi_neutral_high
        self.volume_spike_threshold = volume_spike_threshold
        self.adx_threshold = adx_threshold
        self.use_multi_timeframe = use_multi_timeframe
        self.min_confidence_for_signal = min_confidence_for_signal
        
        logger.info(
            f"SignalEngineV2 initialized: "
            f"rsi_oversold={rsi_oversold}, "
            f"rsi_overbought={rsi_overbought}"
        )
    
    @PerformanceLogger.log_performance
    def generate_signal(self, df: pd.DataFrame) -> SignalOutput:
        """
        Generate professional signal with confidence
        
        Args:
            df: DataFrame with OHLCV + indicators
            
        Returns:
            SignalOutput with signal, confidence, reasons, and scores
        """
        try:
            if df.empty or len(df) < 2:
                logger.warning("Insufficient data for signal generation")
                return SignalOutput(
                    signal='HOLD',
                    confidence=0.0,
                    reasons=['Insufficient data'],
                    risk_reward_ratio=0.0,
                    component_scores={},
                    timestamp=datetime.now().isoformat(),
                )
            
            latest = df.iloc[-1]
            
            # Calculate component scores  (0-100 scale)
            component_scores = {}
            
            # Component 1: EMA Trend (25%)
            ema_score = self._score_ema_trend(df)
            component_scores['ema_trend'] = ema_score
            
            # Component 2: MACD Momentum (20%)
            macd_score = self._score_macd_momentum(df)
            component_scores['macd_momentum'] = macd_score
            
            # Component 3: RSI Reversal (20%)
            rsi_score = self._score_rsi_reversal(df)
            component_scores['rsi_reversal'] = rsi_score
            
            # Component 4: Volume Confirmation (15%)
            volume_score = self._score_volume_confirmation(df)
            component_scores['volume_confirmation'] = volume_score
            
            # Component 5: Price Action (20%)
            price_score = self._score_price_action(df)
            component_scores['price_action'] = price_score
            
            # Calculate weighted composite score
            composite_score = sum(
                component_scores.get(key, 0) * (self.WEIGHTS[key] / 100)
                for key in self.WEIGHTS.keys()
            )
            
            # Normalize confidence to 0-100
            confidence = self._normalize_confidence(composite_score)
            
            # Determine signal
            if confidence >= self.min_confidence_for_signal:
                if composite_score > 60:
                    signal = 'BUY'
                elif composite_score < 40:
                    signal = 'SELL'
                else:
                    signal = 'HOLD'
            else:
                signal = 'HOLD'
                confidence = min(confidence, 50)  # Cap weak signals at 50%
            
            # Calculate risk/reward ratio
            if 'atr' in df.columns:
                atr = df['atr'].iloc[-1]
                close = df['close'].iloc[-1]
                risk_reward_ratio = (3.0 * atr) / atr if atr > 0 else 0
            else:
                risk_reward_ratio = 2.0  # Default
            
            # Generate reasons
            reasons = self._generate_reasons(component_scores, df)
            
            result = SignalOutput(
                signal=signal,
                confidence=confidence,
                reasons=reasons,
                risk_reward_ratio=risk_reward_ratio,
                component_scores=component_scores,
                timestamp=datetime.now().isoformat(),
            )
            
            logger.info(
                f"Signal generated: {signal} (confidence: {confidence:.1f}%) "
                f"| Composite: {composite_score:.1f}"
            )
            metrics.record_metric(f"signal_generated_{signal}", 1)
            metrics.record_metric(f"signal_confidence_{signal}", confidence)
            
            return result
        
        except Exception as e:
            logger.error(f"Error generating signal: {str(e)}")
            metrics.record_metric("signal_generation_error", 1)
            
            return SignalOutput(
                signal='HOLD',
                confidence=0.0,
                reasons=[f"Error: {str(e)}"],
                risk_reward_ratio=0.0,
                component_scores={},
                timestamp=datetime.now().isoformat(),
            )
    
    def _score_ema_trend(self, df: pd.DataFrame) -> float:
        """Score EMA trend strength (0-100)"""
        try:
            if 'ema_20' not in df.columns or 'ema_50' not in df.columns:
                return 50.0  # Neutral
            
            ema20 = df['ema_20'].iloc[-1]
            ema50 = df['ema_50'].iloc[-1]
            price = df['close'].iloc[-1]
            
            if pd.isna([ema20, ema50, price]).any():
                return 50.0
            
            # Golden cross/death cross strength
            diff_percent = ((ema20 - ema50) / ema50) * 100
            
            if ema20 > ema50:
                # Bullish: 50-100
                score = 50 + min(30, diff_percent * 2)  # Cap at 80 for 1.5% diff
                return min(100, score)
            else:
                # Bearish: 0-50
                score = 50 - min(30, abs(diff_percent) * 2)
                return max(0, score)
        
        except Exception as e:
            logger.debug(f"Error scoring EMA: {str(e)}")
            return 50.0
    
    def _score_macd_momentum(self, df: pd.DataFrame) -> float:
        """Score MACD momentum (0-100)"""
        try:
            if 'macd' not in df.columns or 'macd_signal' not in df.columns:
                return 50.0
            
            macd = df['macd'].iloc[-1]
            signal = df['macd_signal'].iloc[-1]
            
            if pd.isna([macd, signal]).any():
                return 50.0
            
            # Check for crossover
            macd_prev = df['macd'].iloc[-2] if len(df) > 1 else macd
            signal_prev = df['macd_signal'].iloc[-2] if len(df) > 1 else signal
            
            bullish_cross = macd_prev <= signal_prev and macd > signal
            bearish_cross = macd_prev >= signal_prev and macd < signal
            
            diff = macd - signal
            strength = min(abs(diff) * 100, 20)  # Normalize
            
            if bullish_cross:
                return 70 + strength
            elif bearish_cross:
                return 30 - strength
            elif macd > signal:
                return 50 + min(15, strength)
            else:
                return 50 - min(15, strength)
        
        except Exception as e:
            logger.debug(f"Error scoring MACD: {str(e)}")
            return 50.0
    
    def _score_rsi_reversal(self, df: pd.DataFrame) -> float:
        """Score RSI reversal signals (0-100)"""
        try:
            if 'rsi' not in df.columns:
                return 50.0
            
            rsi = df['rsi'].iloc[-1]
            
            if pd.isna(rsi):
                return 50.0
            
            # Extreme zones: strong signals
            if rsi < self.rsi_oversold:
                strength = min((self.rsi_oversold - rsi) / 10, 30)
                return 70 + strength  # Bullish (70-100)
            
            elif rsi > self.rsi_overbought:
                strength = min((rsi - self.rsi_overbought) / 10, 30)
                return 30 - strength  # Bearish (0-30)
            
            # Neutral zones
            elif self.rsi_neutral_low <= rsi <= self.rsi_neutral_high:
                return 50.0  # True neutral
            
            # Weaker zones
            elif rsi < self.rsi_neutral_low:
                return 55.0  # Slightly bullish
            else:
                return 45.0  # Slightly bearish
        
        except Exception as e:
            logger.debug(f"Error scoring RSI: {str(e)}")
            return 50.0
    
    def _score_volume_confirmation(self, df: pd.DataFrame) -> float:
        """Score volume confirmation (0-100)"""
        try:
            if 'volume' not in df.columns:
                return 50.0
            
            volume = df['volume'].values
            if len(volume) < 10:
                return 50.0
            
            # Check for volume spike
            avg_volume = np.mean(volume[-10:-1])
            current_volume = volume[-1]
            
            if avg_volume == 0:
                return 50.0
            
            volume_ratio = current_volume / avg_volume
            
            # Determine price direction
            if len(df) > 1 and 'close' in df.columns:
                price_up = df['close'].iloc[-1] > df['close'].iloc[-2]
            else:
                price_up = True  # Assume bullish
            
            # Volume confirmation
            if volume_ratio > self.volume_spike_threshold:
                if price_up:
                    return 75.0  # Strong bullish confirmation
                else:
                    return 25.0  # Strong bearish confirmation
            else:
                return 50.0  # Normal volume
        
        except Exception as e:
            logger.debug(f"Error scoring volume: {str(e)}")
            return 50.0
    
    def _score_price_action(self, df: pd.DataFrame) -> float:
        """Score price action patterns (0-100)"""
        try:
            if len(df) < 3 or 'close' not in df.columns:
                return 50.0
            
            closes = df['close'].values[-3:]
            
            # Higher highs & higher lows = bullish
            if closes[0] < closes[1] < closes[2]:
                return 70.0  # Bullish trend
            
            # Lower lows & lower highs = bearish
            elif closes[0] > closes[1] > closes[2]:
                return 30.0  # Bearish trend
            
            # Consolidation
            else:
                return 50.0
        
        except Exception as e:
            logger.debug(f"Error scoring price action: {str(e)}")
            return 50.0
    
    def _normalize_confidence(self, composite_score: float) -> float:
        """Normalize composite score (0-100) to confidence (0-100)"""
        # Map 0-100 composite to 0-100 confidence with sigmoid-like curve
        # More extreme scores = higher confidence
        confidence = 100.0
        
        if 40 <= composite_score <= 60:
            # Middle range = lower confidence
            confidence = 30 + (abs(composite_score - 50) * 1.2)
        else:
            # Extremes = higher confidence
            confidence = 50 + (abs(composite_score - 50) * 1.0)
        
        return min(100, max(0, confidence))
    
    def _generate_reasons(
        self,
        component_scores: Dict[str, float],
        df: pd.DataFrame
    ) -> List[str]:
        """Generate explanations for signal components"""
        reasons = []
        
        for component, score in component_scores.items():
            if score > 65:
                if component == 'ema_trend':
                    reasons.append("✓ Strong EMA bullish trend")
                elif component == 'macd_momentum':
                    reasons.append("✓ MACD bullish momentum")
                elif component == 'rsi_reversal':
                    reasons.append("✓ RSI showing reversal potential")
                elif component == 'volume_confirmation':
                    reasons.append("✓ Volume spike confirming move")
                elif component == 'price_action':
                    reasons.append("✓ Bullish price action")
            
            elif score < 35:
                if component == 'ema_trend':
                    reasons.append("✗ EMA showing bearish trend")
                elif component == 'macd_momentum':
                    reasons.append("✗ MACD bearish momentum")
                elif component == 'rsi_reversal':
                    reasons.append("✗ RSI indicating reversal risk")
                elif component == 'volume_confirmation':
                    reasons.append("✗ Low volume confirms weakness")
                elif component == 'price_action':
                    reasons.append("✗ Bearish price action")
        
        return reasons if reasons else ["No strong component signals"]
