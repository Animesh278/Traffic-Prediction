"""
VANET Traffic API — Prediction Routes

POST /api/predict:              Single prediction (full-feature input)
POST /api/predict/batch:        Batch predictions
POST /api/predict/location-time: Map-based prediction (segment + timestamp only)
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Prediction"])

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')


# ─── Pydantic Schemas ────────────────────────────────────────────────

class PredictionInput(BaseModel):
    """Input schema for single prediction."""
    avg_speed_kmph: float = Field(..., description="Average speed in km/h")
    density_veh_per_km: float = Field(..., description="Vehicle density per km")
    avg_wait_time_s: float = Field(0, description="Average wait time in seconds")
    occupancy_pct: float = Field(0, description="Road occupancy percentage")
    flow_veh_per_hr: float = Field(0, description="Traffic flow vehicles/hour")
    queue_length_veh: float = Field(0, description="Queue length in vehicles")
    avg_accel_ms2: float = Field(0, description="Average acceleration m/s2")
    heading_deg: float = Field(0, description="Heading in degrees")
    signal_state_num: float = Field(1, description="Signal state numeric")
    incident_num: float = Field(0, description="Incident indicator")
    temp_c: float = Field(25, description="Temperature in Celsius")
    visibility_km: float = Field(10, description="Visibility in km")
    rain_intensity_mmph: float = Field(0, description="Rain intensity mm/h")
    channel_busy_ratio_pct: float = Field(10, description="Channel busy ratio pct")
    msg_rate_hz: float = Field(10, description="Message rate Hz")
    avg_comm_delay_ms: float = Field(20, description="Average comm delay ms")
    rssi_dbm: float = Field(-55, description="RSSI in dBm")
    packet_loss_pct: float = Field(1, description="Packet loss pct")
    speed_density_ratio: Optional[float] = Field(None)
    congestion_pressure: Optional[float] = Field(None)
    wireless_congestion_intensity: Optional[float] = Field(None)
    throughput_per_queued_vehicle: Optional[float] = Field(None)
    acceleration_directionality: Optional[float] = Field(None)
    weather_factor: Optional[float] = Field(None)
    road_segment_id: Optional[str] = Field("S001")
    hour_of_day: Optional[int] = Field(None)
    day_of_week: Optional[int] = Field(None)
    is_peak_hour: Optional[int] = Field(None)


class BatchInput(BaseModel):
    """Input schema for batch prediction."""
    data: List[Dict[str, Any]] = Field(..., description="List of feature dicts")


class LocationTimeInput(BaseModel):
    """Input schema for map-based prediction (segment + time only)."""
    segment_id: str = Field(..., description="Road segment ID, e.g. S042")
    timestamp: str = Field(..., description="ISO timestamp, e.g. 2026-10-15T08:30:00")


class RouteInput(BaseModel):
    """Input schema for route prediction (start + end segment)."""
    start_segment: str = Field(..., description="Starting segment ID, e.g. S042")
    end_segment: str = Field(..., description="Ending segment ID, e.g. S350")
    timestamp: str = Field(..., description="ISO timestamp for prediction")


# ─── Segment State Manager ──────────────────────────────────────────

class SegmentStateManager:
    """
    Provides baseline feature vectors for road segments by computing
    historical medians from the dataset, grouped by segment and hour.

    The lookup table is structured as:
        { segment_id -> { hour -> { feature_name: median_value, ... } } }

    When no hour-specific data is available, falls back to the
    segment-level median, then the global median.
    """

    _instance = None

    BASELINE_FEATURES = [
        'avg_speed_kmph', 'density_veh_per_km', 'avg_wait_time_s',
        'occupancy_pct', 'flow_veh_per_hr', 'queue_length_veh',
        'avg_accel_ms2', 'heading_deg', 'signal_state_num', 'incident_num',
        'temp_c', 'visibility_km', 'rain_intensity_mmph',
        'channel_busy_ratio_pct', 'msg_rate_hz', 'avg_comm_delay_ms',
        'rssi_dbm', 'packet_loss_pct',
        'speed_density_ratio', 'congestion_pressure',
        'wireless_congestion_intensity', 'throughput_per_queued_vehicle',
        'acceleration_directionality', 'weather_factor'
    ]

    def __init__(self):
        self._segment_hour_lookup: Dict[str, Dict[int, Dict[str, float]]] = {}
        self._segment_lookup: Dict[str, Dict[str, float]] = {}
        self._global_medians: Dict[str, float] = {}
        self._loaded = False

    @classmethod
    def get_instance(cls) -> 'SegmentStateManager':
        """Singleton accessor."""
        if cls._instance is None:
            cls._instance = cls()
        if not cls._instance._loaded:
            cls._instance.load()
        return cls._instance

    def load(self):
        """Build the lookup table from the CSV dataset."""
        data_path = os.path.join(DATA_DIR, 'vanet_traffic_data__1_.csv')
        if not os.path.exists(data_path):
            logger.warning(f"Dataset not found at {data_path}")
            self._loaded = True
            return

        logger.info("SegmentStateManager: building baseline lookup table...")
        df = pd.read_csv(data_path)
        df = df.dropna(subset=['label', 'road_segment_id'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['hour'] = df['timestamp'].dt.hour

        # Ensure baseline features that might be missing get filled
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        # Available baseline features (intersect with dataset columns)
        available_features = [f for f in self.BASELINE_FEATURES if f in df.columns]

        # 1) Global medians
        self._global_medians = df[available_features].median().to_dict()

        # 2) Per-segment medians
        seg_medians = df.groupby('road_segment_id')[available_features].median()
        self._segment_lookup = seg_medians.to_dict(orient='index')

        # 3) Per-segment-per-hour medians
        seg_hour_medians = df.groupby(['road_segment_id', 'hour'])[available_features].median()
        for (seg_id, hour), row in seg_hour_medians.iterrows():
            if seg_id not in self._segment_hour_lookup:
                self._segment_hour_lookup[seg_id] = {}
            self._segment_hour_lookup[seg_id][int(hour)] = row.to_dict()

        self._loaded = True
        logger.info(
            f"SegmentStateManager: loaded {len(self._segment_lookup)} segments, "
            f"{sum(len(v) for v in self._segment_hour_lookup.values())} hourly profiles"
        )

    def get_features(self, segment_id: str, hour: int) -> Dict[str, float]:
        """
        Get the best-available baseline feature vector for a segment at
        a given hour of day.

        Priority: segment+hour median → segment median → global median.
        """
        # Start with global baseline
        features = dict(self._global_medians)

        # Override with segment-level medians
        if segment_id in self._segment_lookup:
            for k, v in self._segment_lookup[segment_id].items():
                if not np.isnan(v):
                    features[k] = v

        # Override with segment+hour medians (highest priority)
        if segment_id in self._segment_hour_lookup:
            hour_data = self._segment_hour_lookup[segment_id].get(hour, {})
            for k, v in hour_data.items():
                if not np.isnan(v):
                    features[k] = v

        return features

    def get_all_segment_ids(self) -> List[str]:
        """Return sorted list of all known segment IDs."""
        return sorted(self._segment_lookup.keys())


# ─── Helper: fill derived features ──────────────────────────────────

def _fill_derived(features: dict) -> dict:
    """Compute derived features if not already present."""
    f = features
    if 'speed_density_ratio' not in f or f.get('speed_density_ratio') is None:
        f['speed_density_ratio'] = f.get('avg_speed_kmph', 50) / (f.get('density_veh_per_km', 1) + 1e-8)
    if 'congestion_pressure' not in f or f.get('congestion_pressure') is None:
        f['congestion_pressure'] = f.get('density_veh_per_km', 0) * f.get('avg_wait_time_s', 0) / 100
    if 'wireless_congestion_intensity' not in f or f.get('wireless_congestion_intensity') is None:
        f['wireless_congestion_intensity'] = f.get('channel_busy_ratio_pct', 0) * f.get('packet_loss_pct', 0) / 100
    if 'throughput_per_queued_vehicle' not in f or f.get('throughput_per_queued_vehicle') is None:
        q = f.get('queue_length_veh', 1) or 1
        f['throughput_per_queued_vehicle'] = f.get('flow_veh_per_hr', 0) / q
    if 'acceleration_directionality' not in f or f.get('acceleration_directionality') is None:
        f['acceleration_directionality'] = f.get('avg_accel_ms2', 0) * f.get('heading_deg', 0)
    if 'weather_factor' not in f or f.get('weather_factor') is None:
        f['weather_factor'] = f.get('temp_c', 25) * f.get('visibility_km', 10)
    return f


# ─── Endpoints ───────────────────────────────────────────────────────

@router.post("/predict")
async def predict_single(input_data: PredictionInput):
    """
    Make a single congestion prediction with SHAP explanation.
    Full feature input — used by the original form-based interface.
    """
    try:
        from ml.model import get_predictor
        predictor = get_predictor(MODELS_DIR)

        if not predictor.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")

        features = input_data.model_dump()
        features = {k: v for k, v in features.items() if v is not None}
        features = _fill_derived(features)

        result = predictor.predict(features, compute_shap=True)

        return {
            "status": "success",
            "data": result,
            "message": f"Predicted: {result['label']} (confidence: {result['confidence']:.2%})",
            "timestamp": datetime.utcnow().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/batch")
async def predict_batch(input_data: BatchInput):
    """Batch predictions for multiple inputs."""
    try:
        from ml.model import get_predictor
        predictor = get_predictor(MODELS_DIR)

        if not predictor.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")

        if len(input_data.data) > 1000:
            raise HTTPException(status_code=400, detail="Max batch size is 1000")

        result = predictor.predict_batch(input_data.data)

        return {
            "status": "success",
            "data": result,
            "message": f"Processed {len(input_data.data)} predictions",
            "timestamp": datetime.utcnow().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/location-time")
async def predict_location_time(input_data: LocationTimeInput):
    """
    Map-based prediction: provide only a segment ID and timestamp.

    The SegmentStateManager fills in all remaining features from
    historical baselines, then the XGBoost model predicts.
    """
    try:
        from ml.model import get_predictor
        predictor = get_predictor(MODELS_DIR)

        if not predictor.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")

        # Parse timestamp
        try:
            ts = datetime.fromisoformat(input_data.timestamp)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid timestamp format. Use ISO 8601.")

        hour = ts.hour
        day_of_week = ts.weekday()
        is_peak = 1 if (7 <= hour <= 9) or (17 <= hour <= 19) else 0

        # Get baseline features from the state manager
        ssm = SegmentStateManager.get_instance()
        features = ssm.get_features(input_data.segment_id, hour)

        # Overlay temporal features
        features['road_segment_id'] = input_data.segment_id
        features['hour_of_day'] = hour
        features['day_of_week'] = day_of_week
        features['is_peak_hour'] = is_peak

        # Fill derived
        features = _fill_derived(features)

        result = predictor.predict(features, compute_shap=True)

        return {
            "status": "success",
            "data": result,
            "message": f"Predicted: {result['label']} (confidence: {result['confidence']:.2%})",
            "timestamp": datetime.utcnow().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Location-time prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ─── Route Prediction (Google Maps-style) ────────────────────────────

SEGMENT_LENGTH_KM = 0.35  # Must match setup_map.py

def _seg_to_grid(seg_id: str) -> tuple:
    """Convert segment ID (S001-S500) to (row, col) in the 25-col grid."""
    num = int(seg_id[1:])
    row = (num - 1) // 25
    col = (num - 1) % 25
    return row, col

def _grid_to_seg(row: int, col: int) -> str:
    """Convert (row, col) back to segment ID."""
    num = row * 25 + col + 1
    return f"S{num:03d}"

def _find_route_segments(start_seg: str, end_seg: str) -> List[str]:
    """
    Find a route between two segments using simple grid traversal.
    Moves row-by-row then column-by-column (Manhattan-style path).
    Returns the list of segment IDs along the route.
    """
    r1, c1 = _seg_to_grid(start_seg)
    r2, c2 = _seg_to_grid(end_seg)

    route = [start_seg]
    cr, cc = r1, c1

    # Move along rows first
    while cr != r2:
        cr += 1 if r2 > cr else -1
        route.append(_grid_to_seg(cr, cc))

    # Then along columns
    while cc != c2:
        cc += 1 if c2 > cc else -1
        seg = _grid_to_seg(cr, cc)
        if seg != route[-1]:
            route.append(seg)

    return route


@router.post("/predict/route")
async def predict_route(input_data: RouteInput):
    """
    Google Maps-style route prediction.

    Given a start segment, end segment, and time, this endpoint:
    1. Finds a path through the road network (grid traversal)
    2. Predicts congestion for each segment along the route
    3. Calculates ETA based on predicted speeds
    4. Returns the full route with per-segment details
    """
    try:
        from ml.model import get_predictor
        predictor = get_predictor(MODELS_DIR)

        if not predictor.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")

        # Validate segments
        start = input_data.start_segment.upper()
        end = input_data.end_segment.upper()

        try:
            sn = int(start[1:])
            en = int(end[1:])
            if sn < 1 or sn > 500 or en < 1 or en > 500:
                raise ValueError
        except (ValueError, IndexError):
            raise HTTPException(status_code=400, detail="Invalid segment IDs. Use S001-S500.")

        if start == end:
            raise HTTPException(status_code=400, detail="Start and end must be different.")

        # Parse timestamp
        try:
            ts = datetime.fromisoformat(input_data.timestamp)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid timestamp format.")

        hour = ts.hour
        day_of_week = ts.weekday()
        is_peak = 1 if (7 <= hour <= 9) or (17 <= hour <= 19) else 0

        # Find route
        route_segments = _find_route_segments(start, end)

        # Load geo data for coordinates
        geo_path = os.path.join(DATA_DIR, 'segment_geo.json')
        geo_data = {}
        if os.path.exists(geo_path):
            with open(geo_path, 'r') as f:
                geo_data = json.load(f)

        # Predict each segment
        ssm = SegmentStateManager.get_instance()
        segment_results = []
        total_eta_seconds = 0
        total_distance_km = 0
        congestion_counts = {'Free-flow': 0, 'Moderate': 0, 'Heavy': 0, 'Gridlock': 0}

        for seg_id in route_segments:
            features = ssm.get_features(seg_id, hour)
            features['road_segment_id'] = seg_id
            features['hour_of_day'] = hour
            features['day_of_week'] = day_of_week
            features['is_peak_hour'] = is_peak
            features = _fill_derived(features)

            pred = predictor.predict(features, compute_shap=False)

            # Calculate ETA for this segment
            predicted_speed = features.get('avg_speed_kmph', 30)
            if predicted_speed < 2:
                predicted_speed = 2  # minimum crawl speed
            segment_time_s = (SEGMENT_LENGTH_KM / predicted_speed) * 3600
            total_eta_seconds += segment_time_s
            total_distance_km += SEGMENT_LENGTH_KM
            congestion_counts[pred['label']] = congestion_counts.get(pred['label'], 0) + 1

            # Get geo
            geo_entry = geo_data.get(seg_id, {})

            segment_results.append({
                "segment_id": seg_id,
                "congestion": pred['label'],
                "confidence": round(pred['confidence'], 4),
                "speed_kmph": round(predicted_speed, 1),
                "segment_time_s": round(segment_time_s, 1),
                "risk_score": round(pred['risk_score'], 1),
                "coordinates": geo_entry.get('coordinates', []),
                "center": geo_entry.get('center', [0, 0]),
                "color": {
                    'Free-flow': '#10b981', 'Moderate': '#f59e0b',
                    'Heavy': '#f97316', 'Gridlock': '#ef4444'
                }.get(pred['label'], '#6366f1')
            })

        # Overall route assessment
        worst_label = max(congestion_counts, key=congestion_counts.get)
        avg_speed = total_distance_km / (total_eta_seconds / 3600) if total_eta_seconds > 0 else 0

        # ETA formatting
        eta_min = total_eta_seconds / 60
        if eta_min < 60:
            eta_display = f"{eta_min:.0f} min"
        else:
            h = int(eta_min // 60)
            m = int(eta_min % 60)
            eta_display = f"{h} hr {m} min"

        # Traffic summary in plain English
        heavy_pct = (congestion_counts.get('Heavy', 0) + congestion_counts.get('Gridlock', 0)) / len(route_segments) * 100
        if heavy_pct > 60:
            traffic_summary = "Heavy traffic on most of this route. Expect significant delays."
        elif heavy_pct > 30:
            traffic_summary = "Moderate to heavy traffic on parts of this route."
        elif congestion_counts.get('Moderate', 0) / len(route_segments) > 0.4:
            traffic_summary = "Moderate traffic. Slight delays possible."
        else:
            traffic_summary = "Traffic is flowing smoothly on this route."

        return {
            "status": "success",
            "data": {
                "start": start,
                "end": end,
                "eta_seconds": round(total_eta_seconds),
                "eta_display": eta_display,
                "distance_km": round(total_distance_km, 2),
                "avg_speed_kmph": round(avg_speed, 1),
                "total_segments": len(route_segments),
                "dominant_congestion": worst_label,
                "congestion_breakdown": congestion_counts,
                "traffic_summary": traffic_summary,
                "segments": segment_results
            },
            "message": f"Route: {start} -> {end} | ETA: {eta_display} | {total_distance_km:.1f} km",
            "timestamp": datetime.utcnow().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Route prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

