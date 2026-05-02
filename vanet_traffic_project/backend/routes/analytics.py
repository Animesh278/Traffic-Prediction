"""
VANET Traffic API — Analytics Routes

Endpoints for dataset analytics, model metrics, and visualization data.
"""

import os
import json
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Analytics"])

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'vanet_traffic_data__1_.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Cache the dataframe
_df_cache = None


def _get_dataframe() -> pd.DataFrame:
    """Load and cache the dataset."""
    global _df_cache
    if _df_cache is None:
        _df_cache = pd.read_csv(DATA_PATH)
        _df_cache['timestamp'] = pd.to_datetime(_df_cache['timestamp'])
        # Drop rows with missing labels
        _df_cache = _df_cache.dropna(subset=['label'])
    return _df_cache


@router.get("/analytics/distribution")
async def get_distribution():
    """Get label distribution counts and percentages."""
    try:
        df = _get_dataframe()
        counts = df['label'].value_counts()
        total = len(df)
        distribution = {
            label: {
                "count": int(counts.get(label, 0)),
                "percentage": round(counts.get(label, 0) / total * 100, 2)
            }
            for label in ['Free-flow', 'Moderate', 'Heavy', 'Gridlock']
        }
        return {
            "status": "success",
            "data": {"distribution": distribution, "total": total},
            "message": "Label distribution retrieved",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analytics/feature-importance")
async def get_feature_importance():
    """Get top 20 feature importances from trained XGBoost model."""
    try:
        metrics_path = os.path.join(MODELS_DIR, 'metrics.json')
        if not os.path.exists(metrics_path):
            raise HTTPException(status_code=404, detail="Model metrics not found")

        with open(metrics_path, 'r') as f:
            metrics = json.load(f)

        importances = metrics.get('xgboost', {}).get('feature_importances', [])
        return {
            "status": "success",
            "data": {"feature_importances": importances},
            "message": f"Top {len(importances)} feature importances",
            "timestamp": datetime.utcnow().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analytics/correlation")
async def get_correlation():
    """Get Pearson correlation of numeric features with congestion label."""
    try:
        df = _get_dataframe()
        label_map = {'Free-flow': 0, 'Moderate': 1, 'Heavy': 2, 'Gridlock': 3}
        df_copy = df.copy()
        df_copy['label_encoded'] = df_copy['label'].map(label_map)

        numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
        if 'label_encoded' in numeric_cols:
            numeric_cols.remove('label_encoded')

        correlations = {}
        for col in numeric_cols:
            try:
                corr = df_copy[col].corr(df_copy['label_encoded'])
                if not np.isnan(corr):
                    correlations[col] = round(float(corr), 4)
            except Exception:
                pass

        # Sort by absolute correlation
        sorted_corr = dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True))

        return {
            "status": "success",
            "data": {"correlations": sorted_corr},
            "message": f"Correlations for {len(sorted_corr)} features",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analytics/time-series")
async def get_time_series(segment: str = Query("S001", description="Road segment ID")):
    """Get hourly average speed and congestion for a road segment."""
    try:
        df = _get_dataframe()
        seg_df = df[df['road_segment_id'] == segment].copy()

        if seg_df.empty:
            raise HTTPException(status_code=404, detail=f"Segment {segment} not found")

        seg_df['hour'] = seg_df['timestamp'].dt.hour
        hourly = seg_df.groupby('hour').agg({
            'avg_speed_kmph': 'mean',
            'label': lambda x: x.mode().iloc[0] if len(x) > 0 else 'Unknown'
        }).reset_index()

        data = []
        for _, row in hourly.iterrows():
            data.append({
                "hour": int(row['hour']),
                "avg_speed": round(float(row['avg_speed_kmph']), 2),
                "dominant_label": row['label']
            })

        return {
            "status": "success",
            "data": {"segment": segment, "time_series": data},
            "message": f"Time series data for segment {segment}",
            "timestamp": datetime.utcnow().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analytics/weather-impact")
async def get_weather_impact():
    """Get average speed and congestion distribution by rain intensity buckets."""
    try:
        df = _get_dataframe()
        bins = [0, 0.01, 2, 5, float('inf')]
        labels_bucket = ['0mm (Dry)', '0-2mm (Light)', '2-5mm (Moderate)', '5mm+ (Heavy)']
        df_copy = df.copy()
        df_copy['rain_bucket'] = pd.cut(
            df_copy['rain_intensity_mmph'], bins=bins, labels=labels_bucket, include_lowest=True
        )

        result = []
        for bucket in labels_bucket:
            bucket_df = df_copy[df_copy['rain_bucket'] == bucket]
            if len(bucket_df) > 0:
                label_dist = bucket_df['label'].value_counts(normalize=True).to_dict()
                result.append({
                    "bucket": bucket,
                    "avg_speed": round(float(bucket_df['avg_speed_kmph'].mean()), 2),
                    "count": int(len(bucket_df)),
                    "label_distribution": {k: round(v * 100, 1) for k, v in label_dist.items()}
                })

        return {
            "status": "success",
            "data": {"weather_impact": result},
            "message": "Weather impact analysis",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analytics/segment-heatmap")
async def get_segment_heatmap():
    """Get all road segments with average congestion scores."""
    try:
        df = _get_dataframe()
        label_map = {'Free-flow': 0, 'Moderate': 1, 'Heavy': 2, 'Gridlock': 3}
        risk_map = {'Free-flow': 12.5, 'Moderate': 37.5, 'Heavy': 62.5, 'Gridlock': 87.5}

        df_copy = df.copy()
        df_copy['congestion_score'] = df_copy['label'].map(label_map)
        df_copy['risk_score'] = df_copy['label'].map(risk_map)

        segment_stats = df_copy.groupby('road_segment_id').agg({
            'avg_speed_kmph': 'mean',
            'congestion_score': 'mean',
            'risk_score': 'mean',
            'label': lambda x: x.mode().iloc[0]
        }).reset_index()

        segments = []
        for _, row in segment_stats.iterrows():
            segments.append({
                "segment_id": row['road_segment_id'],
                "avg_speed": round(float(row['avg_speed_kmph']), 2),
                "avg_congestion_score": round(float(row['congestion_score']), 3),
                "risk_score": round(float(row['risk_score']), 1),
                "dominant_label": row['label']
            })

        # Sort by risk score descending
        segments.sort(key=lambda x: x['risk_score'], reverse=True)

        return {
            "status": "success",
            "data": {"segments": segments, "total": len(segments)},
            "message": f"Heatmap data for {len(segments)} segments",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/metrics")
async def get_model_metrics():
    """Get model evaluation metrics, confusion matrix, and comparison data."""
    try:
        metrics_path = os.path.join(MODELS_DIR, 'metrics.json')
        if not os.path.exists(metrics_path):
            raise HTTPException(status_code=404, detail="Model metrics not found. Train model first.")

        with open(metrics_path, 'r') as f:
            metrics = json.load(f)

        return {
            "status": "success",
            "data": metrics,
            "message": "Model metrics retrieved",
            "timestamp": datetime.utcnow().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
