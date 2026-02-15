"""
AI Model Module - Production Grade
Implements multiple ML models with proper time-series validation
Features: Feature engineering, walk-forward CV, model selection, calibration
"""

import logging
import pickle
import json
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, Any, List
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from pathlib import Path
from dataclasses import dataclass, asdict

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from app.logger import PerformanceLogger, get_logger, metrics

logger = get_logger(__name__)


@dataclass
class ModelConfig:
    """Model configuration metadata"""
    model_type: str
    hyperparameters: Dict[str, Any]
    feature_names: List[str]
    training_date: str
    test_accuracy: float
    cv_mean_score: float
    cv_std_score: float
    feature_importance: Dict[str, float]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)


class AIModel:
    """Production-grade AI model with multiple algorithms and proper validation"""

    # Supported models
    SUPPORTED_MODELS = {
        'random_forest': RandomForestClassifier,
        'logistic_regression': LogisticRegression,
    }
    
    if HAS_XGBOOST:
        SUPPORTED_MODELS['xgboost'] = xgb.XGBClassifier

    def __init__(
        self,
        model_type: str = "random_forest",
        use_calibration: bool = True,
        random_state: int = 42,
        **hyperparams
    ):
        """
        Initialize AI Model with selected algorithm
        
        Args:
            model_type: 'random_forest', 'xgboost', or 'logistic_regression'
            use_calibration: Apply probability calibration
            random_state: Random seed
            **hyperparams: Model-specific hyperparameters
        """
        self.model_type = model_type.lower()
        self.use_calibration = use_calibration
        self.random_state = random_state
        self.hyperparams = hyperparams
        
        # Set model hyperparameters with sensible defaults
        if self.model_type == 'random_forest':
            self.hyperparams.setdefault('n_estimators', 100)
            self.hyperparams.setdefault('max_depth', 15)
            self.hyperparams.setdefault('min_samples_split', 5)
            self.hyperparams.setdefault('min_samples_leaf', 2)
            self.hyperparams['n_jobs'] = -1
            self.hyperparams['random_state'] = random_state
        
        elif self.model_type == 'xgboost':
            if not HAS_XGBOOST:
                raise ValueError("XGBoost not installed. Install with: pip install xgboost")
            self.hyperparams.setdefault('n_estimators', 100)
            self.hyperparams.setdefault('max_depth', 5)
            self.hyperparams.setdefault('learning_rate', 0.1)
            self.hyperparams['random_state'] = random_state
        
        elif self.model_type == 'logistic_regression':
            self.hyperparams.setdefault('max_iter', 1000)
            self.hyperparams.setdefault('solver', 'lbfgs')
            self.hyperparams['random_state'] = random_state
        
        # Create base model
        model_class = self.SUPPORTED_MODELS.get(self.model_type)
        if not model_class:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        self.base_model = model_class(**self.hyperparams)
        
        # Wrap with calibration if needed
        if self.use_calibration:
            self.model = CalibratedClassifierCV(self.base_model, cv=5)
        else:
            self.model = self.base_model
        
        # Scalers for feature normalization
        self.scaler = StandardScaler()
        self.robust_scaler = RobustScaler()
        
        # Training state
        self.is_trained = False
        self.feature_names = None
        self.classes_mapping = {'HOLD': 0, 'BUY': 1, 'SELL': 2}
        self.reverse_mapping = {v: k for k, v in self.classes_mapping.items()}
        self.config: Optional[ModelConfig] = None
        
        logger.info(
            f"AIModel initialized: type={model_type}, calibrated={use_calibration}"
        )

    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features with advanced feature engineering
        
        Features include:
        - Technical indicators (RSI, EMA, MACD)
        - Price-based features (returns, highs/lows)
        - Volume features (volume change, momentum)
        - Momentum indicators
        
        Args:
            df: DataFrame with OHLCV data and indicators
            
        Returns:
            Tuple of (X, y) feature matrix and labels
        """
        try:
            df_copy = df.copy()
            
            # === LABEL ENGINEERING ===
            # Create labels based on next day's price movement
            df_copy['future_price'] = df_copy['close'].shift(-1)
            df_copy['price_change'] = (
                (df_copy['future_price'] - df_copy['close']) / df_copy['close']
            ) * 100
            
            # Threshold-based labeling
            threshold = 0.5  # 0.5% change threshold
            def label_signal(change):
                if change > threshold:
                    return self.classes_mapping['BUY']
                elif change < -threshold:
                    return self.classes_mapping['SELL']
                else:
                    return self.classes_mapping['HOLD']
            
            df_copy['label'] = df_copy['price_change'].apply(label_signal)
            
            # === FEATURE ENGINEERING ===
            feature_columns = []
            
            # 1. Technical Indicators
            if 'rsi' in df_copy.columns:
                feature_columns.append('rsi')
            if 'ema_20' in df_copy.columns:
                feature_columns.append('ema_20')
            if 'ema_50' in df_copy.columns:
                feature_columns.append('ema_50')
            if 'macd' in df_copy.columns:
                feature_columns.append('macd')
            if 'macd_signal' in df_copy.columns:
                feature_columns.append('macd_signal')
            
            # 2. Price Features
            df_copy['returns'] = df_copy['close'].pct_change() * 100
            df_copy['hl_ratio'] = (df_copy['high'] - df_copy['low']) / df_copy['close']
            df_copy['oc_ratio'] = (df_copy['close'] - df_copy['open']) / df_copy['open']
            feature_columns.extend(['returns', 'hl_ratio', 'oc_ratio'])
            
            # 3. Volume Features
            if 'volume' in df_copy.columns:
                df_copy['volume_change'] = df_copy['volume'].pct_change()
                df_copy['volume_ma'] = df_copy['volume'].rolling(10).mean()
                df_copy['volume_ratio'] = df_copy['volume'] / (df_copy['volume_ma'] + 1e-6)
                feature_columns.extend(['volume_ratio'])
            
            # 4. Momentum Features
            df_copy['momentum_5'] = df_copy['close'].diff(5)
            df_copy['momentum_10'] = df_copy['close'].diff(10)
            df_copy['roc_5'] = df_copy['close'].pct_change(5) * 100
            feature_columns.extend(['momentum_5', 'momentum_10', 'roc_5'])
            
            # 5. Volatility
            df_copy['volatility'] = df_copy['returns'].rolling(10).std()
            feature_columns.append('volatility')
            
            # 6. EMA Crossover
            if 'ema_20' in df_copy.columns and 'ema_50' in df_copy.columns:
                df_copy['ema_diff'] = df_copy['ema_20'] - df_copy['ema_50']
                feature_columns.append('ema_diff')
            
            # Filter available features
            available_features = [f for f in feature_columns if f in df_copy.columns]
            
            if not available_features:
                logger.error("No required features found in DataFrame")
                return np.array([]), np.array([])
            
            # Drop NaN rows
            df_model = df_copy[available_features + ['label']].dropna()
            
            if len(df_model) < 10:
                logger.error(f"Insufficient data after NaN removal: {len(df_model)}")
                return np.array([]), np.array([])
            
            X = df_model[available_features].values
            y = df_model['label'].values
            
            self.feature_names = available_features
            
            logger.info(
                f"Features prepared: {len(available_features)} features, "
                f"shape={X.shape}"
            )
            
            return X, y
        
        except Exception as e:
            logger.error(f"Error preparing features: {str(e)}")
            return np.array([]), np.array([])

    @PerformanceLogger.log_performance
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Train model with time-series cross-validation
        
        Args:
            X: Feature matrix
            y: Target labels
            cv_folds: Number of CV folds
            
        Returns:
            Training metrics dictionary
        """
        try:
            if len(X) < 10:
                logger.error(f"Insufficient data: {len(X)} samples")
                return {"error": "Insufficient data"}
            
            logger.info(f"Starting model training: {len(X)} samples")
            
            # === TIME-SERIES SPLIT ===
            # Critical: No random shuffle to preserve temporal order
            tscv = TimeSeriesSplit(n_splits=cv_folds)
            
            cv_scores = []
            cv_accuracies = []
            
            for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                # Scale features
                X_train_scaled = self.scaler.fit_transform(X_train)
                X_test_scaled = self.scaler.transform(X_test)
                
                # Train fold
                self.model.fit(X_train_scaled, y_train)
                
                # Evaluate fold
                score = self.model.score(X_test_scaled, y_test)
                cv_scores.append(score)
                
                y_pred = self.model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                cv_accuracies.append(accuracy)
                
                logger.debug(
                    f"Fold {fold + 1}/{cv_folds}: score={score:.3f}, "
                    f"accuracy={accuracy:.3f}"
                )
            
            # === FINAL TRAINING ===
            # Train on all data with best scaler
            X_scaled = self.scaler.fit_transform(X)
            self.model.fit(X_scaled, y)
            
            self.is_trained = True
            
            # === METRICS ===
            cv_mean = np.mean(cv_accuracies)
            cv_std = np.std(cv_accuracies)
            
            # Feature importance (if available)
            feature_importance = {}
            if hasattr(self.base_model, 'feature_importances_'):
                importance_array = self.base_model.feature_importances_
                feature_importance = dict(
                    zip(self.feature_names, importance_array.tolist())
                )
                feature_importance = dict(
                    sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
                )
            
            # Store config
            self.config = ModelConfig(
                model_type=self.model_type,
                hyperparameters=self.hyperparams,
                feature_names=self.feature_names,
                training_date=datetime.now().isoformat(),
                test_accuracy=float(cv_mean),
                cv_mean_score=float(cv_mean),
                cv_std_score=float(cv_std),
                feature_importance=feature_importance,
            )
            
            # Record metrics
            metrics.record_metric("model_cv_mean_accuracy", cv_mean)
            metrics.record_metric("model_cv_std_accuracy", cv_std)
            
            training_result = {
                "model_type": self.model_type,
                "cv_mean_accuracy": float(cv_mean),
                "cv_std_accuracy": float(cv_std),
                "cv_accuracies": [float(a) for a in cv_accuracies],
                "feature_count": len(self.feature_names),
                "feature_importance": feature_importance,
                "training_date": self.config.training_date,
            }
            
            logger.info(
                f"✓ Training complete:\n"
                f"  CV Mean Accuracy: {cv_mean:.3f} ± {cv_std:.3f}\n"
                f"  Features: {len(self.feature_names)}\n"
                f"  Model Type: {self.model_type}"
            )
            
            return training_result
        
        except Exception as e:
            logger.error(f"Error training model: {str(e)}")
            metrics.record_metric("training_error", 1)
            return {"error": str(e)}

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with calibrated probabilities
        
        Args:
            X: Feature matrix
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        try:
            if not self.is_trained:
                logger.error("Model not trained yet")
                return np.array([]), np.array([])
            
            X_scaled = self.scaler.transform(X)
            predictions = self.model.predict(X_scaled)
            probabilities = self.model.predict_proba(X_scaled)
            
            logger.debug(f"Predictions made for {len(X)} samples")
            return predictions, probabilities
        
        except Exception as e:
            logger.error(f"Error making predictions: {str(e)}")
            return np.array([]), np.array([])

    @PerformanceLogger.log_performance
    def predict_signal(self, features: Dict[str, float]) -> Tuple[str, Dict]:
        """
        Predict signal with calibrated confidence
        
        Args:
            features: Dictionary with feature values
            
        Returns:
            Tuple of (signal, details)
        """
        try:
            if not self.is_trained:
                logger.error("Model not trained")
                return "HOLD", {"error": "Model not trained"}
            
            # Prepare input
            feature_order = self.feature_names
            X_input = np.array([[features.get(f, 0) for f in feature_order]])
            
            # Scale
            X_scaled = self.scaler.transform(X_input)
            
            # Predict
            prediction = self.model.predict(X_scaled)[0]
            probabilities = self.model.predict_proba(X_scaled)[0]
            
            signal = self.reverse_mapping[prediction]
            confidence = float(max(probabilities)) * 100  # Convert to percentage
            
            details = {
                "signal": signal,
                "confidence": confidence,
                "probabilities": {
                    "HOLD": float(probabilities[self.classes_mapping['HOLD']]) * 100,
                    "BUY": float(probabilities[self.classes_mapping['BUY']]) * 100,
                    "SELL": float(probabilities[self.classes_mapping['SELL']]) * 100,
                },
                "model_type": self.model_type,
            }
            
            logger.debug(f"Prediction: {signal} (confidence: {confidence:.1f}%)")
            metrics.record_metric(f"prediction_{signal.lower()}", 1)
            
            return signal, details
        
        except Exception as e:
            logger.error(f"Error predicting signal: {str(e)}")
            return "HOLD", {"error": str(e)}

    def save_model(self, filepath: str) -> bool:
        """Save trained model with metadata"""
        try:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'classes_mapping': self.classes_mapping,
                'is_trained': self.is_trained,
                'model_type': self.model_type,
                'config': self.config.to_dict() if self.config else None,
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info(f"Model saved: {filepath}")
            return True
        
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            return False

    def load_model(self, filepath: str) -> bool:
        """Load trained model"""
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.classes_mapping = model_data['classes_mapping']
            self.is_trained = model_data['is_trained']
            self.model_type = model_data.get('model_type', 'unknown')
            self.reverse_mapping = {v: k for k, v in self.classes_mapping.items()}
            
            logger.info(f"Model loaded: {filepath}")
            return True
        
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return False

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores"""
        try:
            if not self.is_trained or not hasattr(self.base_model, 'feature_importances_'):
                return {}
            
            importance_dict = dict(
                zip(self.feature_names, self.base_model.feature_importances_)
            )
            return dict(
                sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            )
        
        except Exception as e:
            logger.error(f"Error getting feature importance: {str(e)}")
            return {}


# Add missing imports
from datetime import datetime
