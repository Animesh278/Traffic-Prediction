"""
VANET Traffic Congestion Prediction — Model Loader & Predictor

Runtime model loading and prediction with SHAP value computation
for real-time API inference.
"""

import os
import json
import logging
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

logger = logging.getLogger(__name__)

LABEL_NAMES = ['Free-flow', 'Moderate', 'Heavy', 'Gridlock']

RISK_RANGES = {
    'Free-flow': (0, 25),
    'Moderate': (26, 50),
    'Heavy': (51, 75),
    'Gridlock': (76, 100)
}

RECOMMENDATIONS = {
    'Free-flow': 'Normal conditions. No intervention needed.',
    'Moderate': 'Monitor segment. Consider advisory speed limits.',
    'Heavy': 'Alert traffic control. Activate ramp metering.',
    'Gridlock': 'CRITICAL: Deploy emergency traffic management immediately.'
}


class VANETPredictor:
    """
    Production model predictor for VANET traffic congestion classification.

    Handles model loading, feature preprocessing, prediction with
    confidence scores, SHAP value computation, and risk scoring.

    Attributes:
        model: Loaded XGBoost model.
        scaler: Fitted StandardScaler.
        label_encoder: Fitted LabelEncoder for target labels.
        segment_encoder: Fitted LabelEncoder for road segments.
        feature_names: Ordered list of feature column names.
        explainer: SHAP TreeExplainer (lazily loaded).
    """

    def __init__(self, models_dir: str):
        """
        Initialize the predictor by loading all model artifacts.

        Args:
            models_dir: Directory containing saved model files.
        """
        self.models_dir = models_dir
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.segment_encoder = None
        self.feature_names = None
        self.explainer = None
        self._loaded = False

    def load(self) -> bool:
        """
        Load all model artifacts from disk.

        Returns:
            True if all artifacts loaded successfully.
        """
        try:
            # Load XGBoost model
            model_path = os.path.join(self.models_dir, 'xgboost_vanet.json')
            self.model = xgb.XGBClassifier()
            self.model.load_model(model_path)
            logger.info(f"Loaded XGBoost model from {model_path}")

            # Load scaler
            scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
            self.scaler = joblib.load(scaler_path)
            logger.info(f"Loaded scaler from {scaler_path}")

            # Load label encoder
            le_path = os.path.join(self.models_dir, 'label_encoder.pkl')
            self.label_encoder = joblib.load(le_path)
            logger.info(f"Loaded label encoder from {le_path}")

            # Load segment encoder
            se_path = os.path.join(self.models_dir, 'segment_encoder.pkl')
            if os.path.exists(se_path):
                self.segment_encoder = joblib.load(se_path)
                logger.info(f"Loaded segment encoder from {se_path}")

            # Load feature names
            fn_path = os.path.join(self.models_dir, 'feature_names.json')
            with open(fn_path, 'r') as f:
                self.feature_names = json.load(f)
            logger.info(f"Loaded {len(self.feature_names)} feature names")

            self._loaded = True
            return True

        except Exception as e:
            logger.error(f"Failed to load model artifacts: {e}")
            self._loaded = False
            return False

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded and ready for prediction."""
        return self._loaded

    def _get_explainer(self):
        """Lazily initialize SHAP TreeExplainer."""
        if self.explainer is None:
            try:
                import shap
                self.explainer = shap.TreeExplainer(self.model)
                logger.info("SHAP TreeExplainer initialized")
            except Exception as e:
                logger.warning(f"Could not initialize SHAP: {e}")
        return self.explainer

    def _engineer_single_row(self, features: Dict[str, Any]) -> np.ndarray:
        """
        Apply feature engineering to a single input row.

        Args:
            features: Raw feature dictionary.

        Returns:
            Scaled feature array ready for prediction.
        """
        row = {}

        # Copy all known features
        for fname in self.feature_names:
            if fname in features:
                row[fname] = features[fname]

        # Temporal features
        row.setdefault('hour_of_day', features.get('hour_of_day', 12))
        row.setdefault('day_of_week', features.get('day_of_week', 0))
        row.setdefault('is_peak_hour', features.get('is_peak_hour', 0))

        # Weather severity
        rain = features.get('rain_intensity_mmph', 0)
        vis = features.get('visibility_km', 10)
        row['weather_severity'] = (rain / 12.0 + (10 - min(vis, 10)) / 10) / 2

        # Network health score
        pl = features.get('packet_loss_pct', 0)
        cbr = features.get('channel_busy_ratio_pct', 0)
        row['network_health_score'] = 1 - (pl / 35.0 + cbr / 100.0) / 2

        # Speed drop ratio
        speed = features.get('avg_speed_kmph', 50)
        flow = features.get('flow_veh_per_hr', 1500)
        row['speed_drop_ratio'] = min(speed / (flow + 1e-8), 1)

        # Road segment encoding
        seg = features.get('road_segment_id', 'S001')
        if self.segment_encoder and seg:
            try:
                row['road_segment_encoded'] = int(
                    self.segment_encoder.transform([seg])[0]
                )
            except (ValueError, KeyError):
                row['road_segment_encoded'] = 0
        else:
            row.setdefault('road_segment_encoded', 0)

        # Fill any remaining missing features with 0
        for fname in self.feature_names:
            row.setdefault(fname, 0)

        # Build array in correct order
        X = np.array([[row[f] for f in self.feature_names]], dtype=np.float64)
        X_scaled = self.scaler.transform(X)
        return X_scaled

    def predict(self, features: Dict[str, Any], compute_shap: bool = True) -> Dict[str, Any]:
        """
        Make a single prediction with full explanation.

        Args:
            features: Dictionary of feature values.
            compute_shap: Whether to compute SHAP values (slower but explanatory).

        Returns:
            Dictionary with:
                label: Predicted congestion class
                confidence: Confidence of prediction (0-1)
                probabilities: Per-class probabilities
                risk_score: 0-100 risk score
                shap_values: SHAP values per feature (if computed)
                top_3_features: Top contributing features
                recommendation: Action recommendation text
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        start_time = time.time()

        # Preprocess
        X = self._engineer_single_row(features)

        # Predict
        proba = self.model.predict_proba(X)[0]
        pred_class = int(np.argmax(proba))
        label = self.label_encoder.inverse_transform([pred_class])[0]
        confidence = float(proba[pred_class])

        # Risk score
        risk_low, risk_high = RISK_RANGES[label]
        risk_score = risk_low + (risk_high - risk_low) * confidence

        # Probabilities dict
        probabilities = {
            name: round(float(proba[i]), 4)
            for i, name in enumerate(LABEL_NAMES)
        }

        result = {
            'label': label,
            'confidence': round(confidence, 4),
            'probabilities': probabilities,
            'risk_score': round(risk_score, 1),
            'recommendation': RECOMMENDATIONS[label],
            'inference_time_ms': round((time.time() - start_time) * 1000, 2)
        }

        # SHAP values
        if compute_shap:
            try:
                explainer = self._get_explainer()
                if explainer:
                    shap_vals = explainer.shap_values(X)
                    if isinstance(shap_vals, list):
                        # Multi-class: use values for predicted class
                        shap_for_pred = shap_vals[pred_class][0]
                    else:
                        shap_for_pred = shap_vals[0]

                    shap_dict = {
                        self.feature_names[i]: round(float(shap_for_pred[i]), 6)
                        for i in range(len(self.feature_names))
                    }
                    result['shap_values'] = shap_dict

                    # Top 3 features
                    abs_shap = np.abs(shap_for_pred)
                    top_indices = np.argsort(abs_shap)[::-1][:3]
                    result['top_3_features'] = [
                        {
                            'feature': self.feature_names[i],
                            'shap_value': round(float(shap_for_pred[i]), 6),
                            'direction': 'positive' if shap_for_pred[i] > 0 else 'negative'
                        }
                        for i in top_indices
                    ]
            except Exception as e:
                logger.warning(f"SHAP computation failed: {e}")
                result['shap_values'] = {}
                result['top_3_features'] = []

        return result

    def predict_batch(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Make predictions for a batch of inputs.

        Args:
            batch: List of feature dictionaries.

        Returns:
            Dictionary with predictions list and summary stats.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        start_time = time.time()
        predictions = []

        for features in batch:
            pred = self.predict(features, compute_shap=False)
            predictions.append(pred)

        total_time = time.time() - start_time

        # Summary stats
        labels = [p['label'] for p in predictions]
        from collections import Counter
        label_counts = Counter(labels)

        return {
            'predictions': predictions,
            'summary': {
                'total': len(predictions),
                'label_distribution': dict(label_counts),
                'avg_risk_score': round(
                    np.mean([p['risk_score'] for p in predictions]), 1
                ),
                'total_time_ms': round(total_time * 1000, 2)
            }
        }


# Singleton instance
_predictor: Optional[VANETPredictor] = None


def get_predictor(models_dir: Optional[str] = None) -> VANETPredictor:
    """
    Get or create the singleton VANETPredictor instance.

    Args:
        models_dir: Path to models directory. Uses default if None.

    Returns:
        Loaded VANETPredictor instance.
    """
    global _predictor
    if _predictor is None or not _predictor.is_loaded:
        if models_dir is None:
            models_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'models'
            )
        _predictor = VANETPredictor(models_dir)
        _predictor.load()
    return _predictor
