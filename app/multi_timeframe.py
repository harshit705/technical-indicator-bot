"""
Multi-Timeframe Filter Module - Professional Trend Confirmation
Filters signals across multiple timeframes for higher probability trades
"""

import logging
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


class MultiTimeframeFilter:
    """Professional multi-timeframe analysis and signal filtering"""

    # Signal compatibility matrix
    SIGNAL_MATRIX = {
        "BUY": {
            "BUY": True,
            "HOLD": False,  # Conflicting
            "SELL": False  # Conflicting
        },
        "SELL": {
            "BUY": False,  # Conflicting
            "HOLD": False,  # Conflicting
            "SELL": True
        },
        "HOLD": {
            "BUY": False,  # HOLD doesn't confirm
            "HOLD": True,  # Same signal is compatible
            "SELL": False  # HOLD doesn't confirm
        }
    }

    def __init__(self, strict_mode: bool = True):
        """
        Initialize Multi-Timeframe Filter
        
        Args:
            strict_mode: If True, require exact signal match across timeframes.
                        If False, allow HOLD as neutral confirmation.
        """
        self.strict_mode = strict_mode
        logger.info(f"MultiTimeframeFilter initialized: strict_mode={strict_mode}")

    @PerformanceLogger.log_performance
    def filter_signal_multi_timeframe(
        self,
        lower_tf_signal: str,
        higher_tf_signal: str,
        lower_tf_confidence: float = 50.0,
        higher_tf_confidence: float = 50.0
    ) -> Tuple[bool, str, Dict]:
        """
        Filter trading signal across multiple timeframes
        
        Rules:
        - BUY on lower TF + BUY on higher TF = VALID (higher probability)
        - BUY on lower TF + SELL on higher TF = INVALID (conflict)
        - BUY on lower TF + HOLD on higher TF = INVALID (no confirmation)
        
        Args:
            lower_tf_signal: Signal from lower timeframe (e.g., 1H) - 'BUY', 'SELL', 'HOLD'
            higher_tf_signal: Signal from higher timeframe (e.g., Daily) - 'BUY', 'SELL', 'HOLD'
            lower_tf_confidence: Confidence score of lower TF signal (0-100)
            higher_tf_confidence: Confidence score of higher TF signal (0-100)
            
        Returns:
            Tuple of (is_valid, reason, details_dict)
            - is_valid: True if signals align, False otherwise
            - reason: Detailed reason for decision
            - details_dict: Breakdown of comparison
        """
        try:
            # Validate inputs
            valid_signals = {"BUY", "SELL", "HOLD"}
            if lower_tf_signal not in valid_signals:
                logger.warning(f"Invalid lower TF signal: {lower_tf_signal}")
                return False, "Invalid lower TF signal", {"error": f"Unknown signal: {lower_tf_signal}"}

            if higher_tf_signal not in valid_signals:
                logger.warning(f"Invalid higher TF signal: {higher_tf_signal}")
                return False, "Invalid higher TF signal", {"error": f"Unknown signal: {higher_tf_signal}"}

            # Check signal compatibility
            is_compatible = self._check_signal_compatibility(lower_tf_signal, higher_tf_signal)

            # Build details
            details = {
                "timestamp": datetime.now().isoformat(),
                "lower_tf_signal": lower_tf_signal,
                "higher_tf_signal": higher_tf_signal,
                "lower_tf_confidence": round(lower_tf_confidence, 2),
                "higher_tf_confidence": round(higher_tf_confidence, 2),
                "is_compatible": is_compatible,
                "combined_confidence": self._calculate_combined_confidence(lower_tf_confidence, higher_tf_confidence, is_compatible)
            }

            if is_compatible:
                reason = (
                    f"✓ Signals align: {lower_tf_signal} (Lower TF) + "
                    f"{higher_tf_signal} (Higher TF) = CONFIRMED"
                )
                logger.info(f"Valid multi-TF signal: {reason}")
                metrics.record_metric("mtf_signal_valid", 1)

            else:
                reason = (
                    f"✗ Signal conflict: {lower_tf_signal} (Lower TF) vs "
                    f"{higher_tf_signal} (Higher TF) = INVALID"
                )
                logger.warning(f"Invalid multi-TF signal: {reason}")
                metrics.record_metric("mtf_signal_invalid", 1)

            return is_compatible, reason, details

        except Exception as e:
            logger.error(f"Multi-timeframe filter error: {str(e)}")
            metrics.record_metric("mtf_filter_error", 1)
            return False, f"Filter error: {str(e)}", {"error": str(e)}

    def _check_signal_compatibility(self, lower_tf: str, higher_tf: str) -> bool:
        """
        Check if signals are compatible
        
        Args:
            lower_tf: Lower timeframe signal
            higher_tf: Higher timeframe signal
            
        Returns:
            True if compatible, False otherwise
        """
        try:
            return self.SIGNAL_MATRIX.get(lower_tf, {}).get(higher_tf, False)
        except Exception:
            return False

    def _calculate_combined_confidence(
        self,
        lower_confidence: float,
        higher_confidence: float,
        is_compatible: bool
    ) -> float:
        """
        Calculate combined confidence across timeframes
        
        Args:
            lower_confidence: Lower TF confidence (0-100)
            higher_confidence: Higher TF confidence (0-100)
            is_compatible: Whether signals are compatible
            
        Returns:
            Combined confidence score (0-95)
        """
        try:
            if not is_compatible:
                return 0.0

            # Weight higher timeframe more heavily (70% vs 30%)
            combined = (lower_confidence * 0.3) + (higher_confidence * 0.7)

            # Cap at 95%
            return min(combined, 95.0)

        except Exception as e:
            logger.warning(f"Confidence calculation error: {str(e)}")
            return 0.0

    def get_signal_hierarchy(self, signal: str, timeframe_hours: int) -> int:
        """
        Get signal importance based on timeframe
        
        Args:
            signal: Signal type ('BUY', 'SELL', 'HOLD')
            timeframe_hours: Timeframe in hours (1, 4, 24, etc.)
            
        Returns:
            Integer priority (higher = more important)
        """
        # Higher timeframes are more important
        timeframe_priority = {
            1: 1,      # 1-hour
            4: 2,      # 4-hour
            24: 3,     # Daily
            168: 4,    # Weekly
            720: 5     # Monthly
        }

        if signal == "HOLD":
            return 0

        return timeframe_priority.get(timeframe_hours, 2)

    @PerformanceLogger.log_performance
    def filter_multi_timeframe_ensemble(
        self,
        signals_by_timeframe: Dict[str, Tuple[str, float]]
    ) -> Tuple[bool, str, Dict]:
        """
        Filter signals across multiple timeframes using ensemble voting
        
        Args:
            signals_by_timeframe: Dict of {timeframe: (signal, confidence)}
            Example: {
                "1H": ("BUY", 75.0),
                "4H": ("BUY", 80.0),
                "1D": ("BUY", 85.0)
            }
            
        Returns:
            Tuple of (is_valid, reason, details_dict)
        """
        try:
            if not signals_by_timeframe:
                return False, "No signals provided", {}

            # Count signals by type
            signal_counts = {"BUY": 0, "SELL": 0, "HOLD": 0}
            total_confidence = {"BUY": 0.0, "SELL": 0.0, "HOLD": 0.0}

            for tf, (signal, confidence) in signals_by_timeframe.items():
                if signal in signal_counts:
                    signal_counts[signal] += 1
                    total_confidence[signal] += confidence

            # Determine dominant signal
            dominant_signal = max(signal_counts, key=signal_counts.get)
            dominant_count = signal_counts[dominant_signal]
            total_timeframes = sum(signal_counts.values())

            # Calculate ensemble confidence
            if dominant_count > 0:
                avg_confidence = total_confidence[dominant_signal] / dominant_count
            else:
                avg_confidence = 0.0

            # Check for unanimous agreement (all same signal)
            is_unanimous = dominant_count == total_timeframes

            # Require majority for validity (>50%) and dominant signal not HOLD
            is_valid = (dominant_count / total_timeframes) > 0.5 and dominant_signal != "HOLD"

            details = {
                "timestamp": datetime.now().isoformat(),
                "dominant_signal": dominant_signal,
                "vote_count": dominant_count,
                "total_timeframes": total_timeframes,
                "is_unanimous": is_unanimous,
                "ensemble_confidence": round(min(avg_confidence, 95.0), 2),
                "signal_breakdown": signal_counts,
                "signals_by_timeframe": signals_by_timeframe
            }

            if is_valid:
                reason = (
                    f"✓ Ensemble confirmed: {dominant_signal} "
                    f"({dominant_count}/{total_timeframes} timeframes)"
                )
                if is_unanimous:
                    reason += " - UNANIMOUS AGREEMENT"
                logger.info(f"Valid ensemble signal: {reason}")
                metrics.record_metric("ensemble_signal_valid", 1)

            else:
                reason = (
                    f"✗ Ensemble rejected: {dominant_signal} "
                    f"({dominant_count}/{total_timeframes} timeframes) - Insufficient majority"
                )
                logger.warning(f"Invalid ensemble signal: {reason}")
                metrics.record_metric("ensemble_signal_invalid", 1)

            return is_valid, reason, details

        except Exception as e:
            logger.error(f"Ensemble filter error: {str(e)}")
            metrics.record_metric("ensemble_filter_error", 1)
            return False, f"Ensemble error: {str(e)}", {"error": str(e)}

    def suggest_timeframe_hierarchy(self) -> Dict[str, int]:
        """
        Suggest optimal timeframe hierarchy for trading
        
        Returns:
            Dict mapping timeframes to trading weights
        """
        return {
            "1H": 1,      # Entry confirmation
            "4H": 2,      # Medium trend
            "1D": 3,      # Major trend (most weight)
            "1W": 2       # Long-term bias
        }
