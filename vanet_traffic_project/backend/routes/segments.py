"""
VANET Traffic API — Segments Routes

GET  /api/segments:             List all segments with summary stats.
GET  /api/segments/live-status: Real-time congestion for map visualization.
GET  /api/segments/geo:         GeoJSON segment coordinates.
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Segments"])

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'vanet_traffic_data__1_.csv')
GEO_PATH = os.path.join(BASE_DIR, 'data', 'segment_geo.json')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

_segments_cache = None
_geo_cache = None

CONGESTION_COLORS = {
    'Free-flow': '#10b981',
    'Moderate': '#f59e0b',
    'Heavy': '#f97316',
    'Gridlock': '#ef4444'
}


def _load_geo() -> Dict[str, Any]:
    """Load and cache segment geographic data."""
    global _geo_cache
    if _geo_cache is None and os.path.exists(GEO_PATH):
        with open(GEO_PATH, 'r') as f:
            _geo_cache = json.load(f)
    return _geo_cache or {}


@router.get("/segments")
async def get_segments():
    """
    Get list of all unique road segments with summary statistics.

    Returns segment ID, record count, avg speed, dominant label, and risk score.
    """
    global _segments_cache
    try:
        if _segments_cache is not None:
            return _segments_cache

        df = pd.read_csv(DATA_PATH)
        df = df.dropna(subset=['label', 'road_segment_id'])

        risk_map = {'Free-flow': 12.5, 'Moderate': 37.5, 'Heavy': 62.5, 'Gridlock': 87.5}
        df['risk_score'] = df['label'].map(risk_map)

        stats = df.groupby('road_segment_id').agg({
            'avg_speed_kmph': ['mean', 'min', 'max', 'std'],
            'density_veh_per_km': 'mean',
            'risk_score': 'mean',
            'label': [lambda x: x.mode().iloc[0], 'count']
        }).reset_index()

        stats.columns = [
            'segment_id', 'avg_speed', 'min_speed', 'max_speed', 'speed_std',
            'avg_density', 'risk_score', 'dominant_label', 'record_count'
        ]

        segments = []
        for _, row in stats.iterrows():
            segments.append({
                "segment_id": row['segment_id'],
                "record_count": int(row['record_count']),
                "avg_speed": round(float(row['avg_speed']), 2),
                "min_speed": round(float(row['min_speed']), 2),
                "max_speed": round(float(row['max_speed']), 2),
                "speed_std": round(float(row['speed_std']), 2) if not np.isnan(row['speed_std']) else 0,
                "avg_density": round(float(row['avg_density']), 2),
                "risk_score": round(float(row['risk_score']), 1),
                "dominant_label": row['dominant_label']
            })

        segments.sort(key=lambda x: x['segment_id'])

        response = {
            "status": "success",
            "data": {"segments": segments, "total": len(segments)},
            "message": f"Found {len(segments)} road segments",
            "timestamp": datetime.utcnow().isoformat()
        }
        _segments_cache = response
        return response

    except Exception as e:
        logger.error(f"Segments error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/segments/geo")
async def get_segment_geo():
    """
    Return GeoJSON coordinate data for all road segments.
    Used by the Leaflet map to render segment polylines.
    """
    try:
        geo_data = _load_geo()
        if not geo_data:
            raise HTTPException(status_code=404, detail="Geo data not found. Run setup_map.py first.")

        return {
            "status": "success",
            "data": geo_data,
            "message": f"Loaded {len(geo_data)} segment geometries",
            "timestamp": datetime.utcnow().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Geo data error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/segments/live-status")
async def get_live_status():
    """
    Real-time congestion status for the map.

    Uses the current system time and the SegmentStateManager to predict
    congestion for every segment. Returns segment IDs, coordinates,
    predicted congestion label, and color for Leaflet rendering.

    This endpoint is designed to be polled every 30 seconds by the frontend.
    """
    try:
        from routes.predict import SegmentStateManager
        from ml.model import get_predictor

        predictor = get_predictor(MODELS_DIR)
        if not predictor.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")

        ssm = SegmentStateManager.get_instance()
        geo_data = _load_geo()

        now = datetime.now()
        hour = now.hour
        day_of_week = now.weekday()
        is_peak = 1 if (7 <= hour <= 9) or (17 <= hour <= 19) else 0

        all_segment_ids = ssm.get_all_segment_ids()
        results = []

        for seg_id in all_segment_ids:
            # Get baseline features
            features = ssm.get_features(seg_id, hour)
            features['road_segment_id'] = seg_id
            features['hour_of_day'] = hour
            features['day_of_week'] = day_of_week
            features['is_peak_hour'] = is_peak

            # Fill derived features
            f = features
            f.setdefault('speed_density_ratio', f.get('avg_speed_kmph', 50) / (f.get('density_veh_per_km', 1) + 1e-8))
            f.setdefault('congestion_pressure', f.get('density_veh_per_km', 0) * f.get('avg_wait_time_s', 0) / 100)
            f.setdefault('wireless_congestion_intensity', f.get('channel_busy_ratio_pct', 0) * f.get('packet_loss_pct', 0) / 100)
            q = f.get('queue_length_veh', 1) or 1
            f.setdefault('throughput_per_queued_vehicle', f.get('flow_veh_per_hr', 0) / q)
            f.setdefault('acceleration_directionality', f.get('avg_accel_ms2', 0) * f.get('heading_deg', 0))
            f.setdefault('weather_factor', f.get('temp_c', 25) * f.get('visibility_km', 10))

            # Fast prediction (no SHAP)
            pred = predictor.predict(features, compute_shap=False)

            # Get geo coordinates
            geo_entry = geo_data.get(seg_id, {})
            coords = geo_entry.get('coordinates', [])
            center = geo_entry.get('center', [0, 0])

            results.append({
                "segment_id": seg_id,
                "coordinates": coords,
                "center": center,
                "current_congestion": pred['label'],
                "confidence": pred['confidence'],
                "risk_score": pred['risk_score'],
                "color": CONGESTION_COLORS.get(pred['label'], '#6366f1'),
                "avg_speed": round(features.get('avg_speed_kmph', 0), 1)
            })

        return {
            "status": "success",
            "data": {
                "segments": results,
                "total": len(results),
                "timestamp_used": now.isoformat(),
                "hour": hour,
                "is_peak": bool(is_peak)
            },
            "message": f"Live status for {len(results)} segments at hour {hour}",
            "timestamp": datetime.utcnow().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Live status error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
