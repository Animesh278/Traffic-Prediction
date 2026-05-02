"""
VANET Traffic Congestion Prediction — Feature Engineering Pipeline

This module handles all data preprocessing, feature engineering, and
transformation steps for the ML models.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict, Any
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib

logger = logging.getLogger(__name__)

# Feature groups
TRAFFIC_FEATURES = [
    'avg_speed_kmph', 'density_veh_per_km', 'avg_wait_time_s',
    'occupancy_pct', 'flow_veh_per_hr', 'queue_length_veh',
    'avg_accel_ms2', 'heading_deg'
]

INFRASTRUCTURE_FEATURES = ['signal_state_num', 'incident_num']

WEATHER_FEATURES = ['temp_c', 'visibility_km', 'rain_intensity_mmph']

VANET_FEATURES = [
    'channel_busy_ratio_pct', 'msg_rate_hz', 'avg_comm_delay_ms',
    'rssi_dbm', 'packet_loss_pct'
]

DERIVED_FEATURES = [
    'speed_density_ratio', 'congestion_pressure',
    'wireless_congestion_intensity', 'throughput_per_queued_vehicle',
    'acceleration_directionality', 'weather_factor'
]

TARGET_COLUMN = 'label'
TIMESTAMP_COLUMN = 'timestamp'
SEGMENT_COLUMN = 'road_segment_id'

LABEL_ORDER = ['Free-flow', 'Moderate', 'Heavy', 'Gridlock']


def load_data(data_path: str) -> pd.DataFrame:
    """
    Load and validate the VANET traffic dataset.

    Args:
        data_path: Path to the CSV file.

    Returns:
        DataFrame with loaded data.
    """
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

    # Validate required columns
    required_cols = (
        [TIMESTAMP_COLUMN, SEGMENT_COLUMN, TARGET_COLUMN]
        + TRAFFIC_FEATURES + INFRASTRUCTURE_FEATURES
        + WEATHER_FEATURES + VANET_FEATURES + DERIVED_FEATURES
    )
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Drop rows with missing target labels or critical features
    initial_len = len(df)
    df = df.dropna(subset=[TARGET_COLUMN, TIMESTAMP_COLUMN, SEGMENT_COLUMN])
    # Fill remaining numeric NaN values with column median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    if len(df) < initial_len:
        logger.info(f"Dropped {initial_len - len(df)} rows with missing values")
    df = df.reset_index(drop=True)

    # Parse timestamp
    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN])

    # Validate target labels — keep only known labels
    df = df[df[TARGET_COLUMN].isin(LABEL_ORDER)].reset_index(drop=True)

    logger.info(f"Label distribution:\n{df[TARGET_COLUMN].value_counts()}")
    logger.info(f"Remaining missing values: {df.isnull().sum().sum()}")
    logger.info(f"Timestamp range: {df[TIMESTAMP_COLUMN].min()} to {df[TIMESTAMP_COLUMN].max()}")
    logger.info(f"Final dataset size: {len(df)} rows")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create all engineered features from the raw dataset.

    Features created:
        - hour_of_day: Hour extracted from timestamp (0-23)
        - day_of_week: Day of week (0=Monday, 6=Sunday)
        - is_peak_hour: Boolean flag for peak traffic hours (7-9, 17-19)
        - weather_severity: Normalized combination of rain and visibility
        - network_health_score: Inverse measure of network degradation
        - speed_drop_ratio: Ratio of speed to flow (capped)

    Args:
        df: Input DataFrame with raw features.

    Returns:
        DataFrame with additional engineered features.
    """
    logger.info("Engineering features...")
    df = df.copy()

    # --- Temporal features ---
    df['hour_of_day'] = df[TIMESTAMP_COLUMN].dt.hour
    df['day_of_week'] = df[TIMESTAMP_COLUMN].dt.dayofweek
    df['is_peak_hour'] = df['hour_of_day'].apply(
        lambda h: 1 if (7 <= h <= 9) or (17 <= h <= 19) else 0
    )

    # --- Weather severity ---
    rain_norm = df['rain_intensity_mmph'] / (df['rain_intensity_mmph'].max() + 1e-8)
    vis_norm = (10 - df['visibility_km'].clip(0, 10)) / 10
    df['weather_severity'] = (rain_norm + vis_norm) / 2

    # --- Network health score ---
    pl_norm = df['packet_loss_pct'] / (df['packet_loss_pct'].max() + 1e-8)
    cbr_norm = df['channel_busy_ratio_pct'] / (df['channel_busy_ratio_pct'].max() + 1e-8)
    df['network_health_score'] = 1 - (pl_norm + cbr_norm) / 2

    # --- Speed drop ratio ---
    df['speed_drop_ratio'] = (
        df['avg_speed_kmph'] / (df['flow_veh_per_hr'] + 1e-8)
    ).clip(0, 1)

    logger.info(f"Engineered features added. Total columns: {len(df.columns)}")
    return df


def encode_segments(
    df: pd.DataFrame,
    encoder: Optional[LabelEncoder] = None,
    fit: bool = True
) -> Tuple[pd.DataFrame, LabelEncoder]:
    """
    Label-encode road_segment_id (ordinal encoding).

    Args:
        df: Input DataFrame.
        encoder: Pre-fitted LabelEncoder (for inference). If None, creates new.
        fit: Whether to fit the encoder (True for training).

    Returns:
        Tuple of (modified DataFrame, fitted LabelEncoder).
    """
    df = df.copy()
    if encoder is None:
        encoder = LabelEncoder()

    if fit:
        df['road_segment_encoded'] = encoder.fit_transform(df[SEGMENT_COLUMN])
    else:
        df['road_segment_encoded'] = encoder.transform(df[SEGMENT_COLUMN])

    return df, encoder


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Get the final list of feature columns for model training.

    Excludes: timestamp, road_segment_id (raw), and label.

    Args:
        df: DataFrame with all features.

    Returns:
        List of feature column names.
    """
    exclude = {TIMESTAMP_COLUMN, SEGMENT_COLUMN, TARGET_COLUMN, 'label_encoded'}
    features = [c for c in df.columns if c not in exclude]
    return sorted(features)


def prepare_data(
    data_path: str,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    save_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Full data preparation pipeline: load, engineer, encode, split, scale.

    Args:
        data_path: Path to CSV file.
        test_size: Fraction for test set.
        val_size: Fraction for validation set.
        random_state: Random seed for reproducibility.
        save_dir: Directory to save encoder, scaler, feature names.

    Returns:
        Dictionary with:
            X_train, X_val, X_test: Feature arrays
            y_train, y_val, y_test: Label arrays (encoded)
            feature_names: List of feature column names
            label_encoder: Fitted LabelEncoder for labels
            segment_encoder: Fitted LabelEncoder for segments
            scaler: Fitted StandardScaler
            df: Full processed DataFrame
    """
    # Step 1: Load
    df = load_data(data_path)

    # Step 2: Engineer features
    df = engineer_features(df)

    # Step 3: Encode segments
    df, segment_encoder = encode_segments(df)

    # Step 4: Encode labels
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(LABEL_ORDER)
    df['label_encoded'] = label_encoder.transform(df[TARGET_COLUMN])

    # Step 5: Get feature list
    feature_names = get_feature_columns(df)
    logger.info(f"Feature count: {len(feature_names)}")
    logger.info(f"Features: {feature_names}")

    X = df[feature_names].values
    y = df['label_encoded'].values

    # Step 6: Train-Validation-Test split (70/15/15, stratified)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction, stratify=y_temp,
        random_state=random_state
    )

    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Step 7: Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Step 8: Save artifacts
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(label_encoder, os.path.join(save_dir, 'label_encoder.pkl'))
        joblib.dump(scaler, os.path.join(save_dir, 'scaler.pkl'))
        joblib.dump(segment_encoder, os.path.join(save_dir, 'segment_encoder.pkl'))
        with open(os.path.join(save_dir, 'feature_names.json'), 'w') as f:
            json.dump(feature_names, f, indent=2)
        logger.info(f"Saved preprocessing artifacts to {save_dir}")

    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
        'feature_names': feature_names,
        'label_encoder': label_encoder,
        'segment_encoder': segment_encoder,
        'scaler': scaler,
        'df': df
    }


def preprocess_single(
    features: Dict[str, float],
    scaler: StandardScaler,
    segment_encoder: LabelEncoder,
    feature_names: List[str]
) -> np.ndarray:
    """
    Preprocess a single prediction input.

    Applies feature engineering to a single row and transforms it
    using the fitted scaler.

    Args:
        features: Dictionary of raw feature values.
        scaler: Fitted StandardScaler.
        segment_encoder: Fitted LabelEncoder for segments.
        feature_names: Ordered list of feature names.

    Returns:
        Scaled feature array ready for prediction.
    """
    df = pd.DataFrame([features])

    # Parse timestamp if present
    if TIMESTAMP_COLUMN in df.columns:
        df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN])
        df['hour_of_day'] = df[TIMESTAMP_COLUMN].dt.hour
        df['day_of_week'] = df[TIMESTAMP_COLUMN].dt.dayofweek
        df['is_peak_hour'] = df['hour_of_day'].apply(
            lambda h: 1 if (7 <= h <= 9) or (17 <= h <= 19) else 0
        )
    else:
        df.setdefault('hour_of_day', 12)
        df.setdefault('day_of_week', 0)
        df.setdefault('is_peak_hour', 0)

    # Weather severity
    rain = df.get('rain_intensity_mmph', pd.Series([0])).iloc[0]
    vis = df.get('visibility_km', pd.Series([10])).iloc[0]
    df['weather_severity'] = (rain / 12.0 + (10 - min(vis, 10)) / 10) / 2

    # Network health score
    pl = df.get('packet_loss_pct', pd.Series([0])).iloc[0]
    cbr = df.get('channel_busy_ratio_pct', pd.Series([0])).iloc[0]
    df['network_health_score'] = 1 - (pl / 35.0 + cbr / 100.0) / 2

    # Speed drop ratio
    speed = df.get('avg_speed_kmph', pd.Series([50])).iloc[0]
    flow = df.get('flow_veh_per_hr', pd.Series([1500])).iloc[0]
    df['speed_drop_ratio'] = min(speed / (flow + 1e-8), 1)

    # Encode segment if present
    if SEGMENT_COLUMN in df.columns:
        try:
            df['road_segment_encoded'] = segment_encoder.transform(
                df[SEGMENT_COLUMN]
            )
        except ValueError:
            df['road_segment_encoded'] = 0
    else:
        df['road_segment_encoded'] = 0

    # Ensure all features exist with defaults
    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0

    X = df[feature_names].values.astype(np.float64)
    X_scaled = scaler.transform(X)
    return X_scaled
