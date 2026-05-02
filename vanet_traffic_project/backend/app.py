"""
VANET Traffic Congestion Prediction API

FastAPI main application with CORS, routing, and health endpoint.
"""

import os
import json
import logging
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes import predict, analytics, segments

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s — %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model on startup."""
    logger.info("Starting VANET Traffic API...")
    try:
        from ml.model import get_predictor
        predictor = get_predictor(MODELS_DIR)
        if predictor.is_loaded:
            logger.info("✅ ML model loaded successfully")
        else:
            logger.warning("⚠️ ML model not found. Prediction endpoints will fail.")
    except Exception as e:
        logger.warning(f"⚠️ Could not load ML model: {e}")
    yield
    logger.info("Shutting down VANET Traffic API...")


app = FastAPI(
    title="VANET Traffic Congestion Prediction API",
    description="Final Year Project — ML-powered traffic analysis system using VANET data and XGBoost classification.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predict.router, prefix="/api")
app.include_router(analytics.router, prefix="/api")
app.include_router(segments.router, prefix="/api")


@app.get("/api/health")
async def health_check():
    """API health check endpoint."""
    model_loaded = False
    dataset_rows = 0

    try:
        from ml.model import get_predictor
        predictor = get_predictor(MODELS_DIR)
        model_loaded = predictor.is_loaded
    except Exception:
        pass

    try:
        import pandas as pd
        data_path = os.path.join(DATA_DIR, 'vanet_traffic_data__1_.csv')
        if os.path.exists(data_path):
            dataset_rows = sum(1 for _ in open(data_path)) - 1
    except Exception:
        pass

    return {
        "status": "healthy",
        "data": {
            "api_status": "running",
            "model_loaded": model_loaded,
            "dataset_rows": dataset_rows
        },
        "message": "VANET Traffic API is operational",
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "status": "success",
        "data": {
            "name": "VANET Traffic Congestion Prediction API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/api/health"
        },
        "message": "Welcome to the VANET Traffic API",
        "timestamp": datetime.utcnow().isoformat()
    }
