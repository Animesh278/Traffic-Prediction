# VANET-Based Urban Traffic Congestion Prediction System

## Using Machine Learning for Intelligent Traffic Management

---

## Abstract

This project presents a comprehensive machine learning system for predicting urban traffic congestion levels using data from Vehicular Ad-hoc Networks (VANETs). By integrating traffic flow measurements, environmental weather conditions, and wireless network metrics collected from VANET-enabled vehicles across 500 road segments, our XGBoost-based classifier achieves **99.04% accuracy** in categorizing road conditions into four congestion states: Free-flow, Moderate, Heavy, and Gridlock.

**Key highlight:** An interactive **real-time traffic map** powered by Leaflet.js allows users to click any road segment, select a time, and receive instant ML-powered congestion predictions with SHAP-based explainability.

---

## NEW: Interactive Map-Based Prediction

The prediction interface has been upgraded from a manual-entry form to a **live traffic map** UI:

- **Real-time Map**: 500 road segments rendered as color-coded polylines (Green/Yellow/Orange/Red) on a dark Leaflet.js map, updating every 30 seconds.
- **Click-to-Predict**: Click any segment on the map, pick a date/time, and get an instant prediction with confidence scores, risk gauge, and SHAP feature explanations.
- **SegmentStateManager**: A backend component that bridges the gap between the 2 user inputs (segment + time) and the 31 model features by looking up historical baseline sensor data for each segment at each hour.
- **Live Polling**: The map auto-refreshes congestion colors every 30 seconds using batch predictions at the current system time.

### How It Works

```
User clicks segment S042 at 08:30 AM
         |
         v
[POST /api/predict/location-time]
  {"segment_id": "S042", "timestamp": "2026-10-15T08:30:00"}
         |
         v
SegmentStateManager.get_features("S042", hour=8)
  -> Returns 24 baseline features (historical medians for S042 at 8 AM)
  -> Adds temporal features (hour=8, day=Tue, is_peak=1)
  -> Fills derived features (speed_density_ratio, congestion_pressure, ...)
         |
         v
XGBoost.predict(31-feature vector)
         |
         v
Response: { label: "Heavy", confidence: 0.93, risk_score: 68, ... }
```

---

## Architecture

```
+-------------------------------------------------------------------+
|                        Frontend (Nginx / Static)                   |
|  +----------+ +-------------------+ +-----------+ +------------+  |
|  |  Home    | | Dashboard (Charts)| |  Predict  | |  Analysis  |  |
|  |  Page    | | KPIs, Doughnut,   | | Leaflet   | | Confusion, |  |
|  |          | | TimeSeries, Radar | | Map + Live| | ROC, SHAP  |  |
|  +----------+ +-------------------+ | Polling   | +------------+  |
|                                      +-----------+                 |
|              Chart.js  |  Leaflet.js  |  api.js                    |
+-------------------------------------------------------------------+
|                      REST API (FastAPI)                            |
|  +-----------------+ +--------------------+ +------------------+  |
|  | /predict        | | /analytics/*       | | /segments        |  |
|  | /predict/batch  | | /distribution      | | /segments/geo    |  |
|  | /predict/       | | /feature-importance| | /segments/       |  |
|  |  location-time  | | /correlation       | |  live-status     |  |
|  +-----------------+ | /time-series       | +------------------+  |
|         |            | /weather-impact     |                       |
|         v            +--------------------+                        |
|  SegmentStateManager                                               |
|  (Historical baseline lookup: segment+hour -> 24 features)         |
+-------------------------------------------------------------------+
|                     ML Pipeline                                    |
|  +-----------+ +-----------+ +-----------+ +----------------+     |
|  | Preprocess| |  XGBoost  | | LightGBM  | | SHAP Explainer |     |
|  | + Feature | |  + Optuna | | (Baseline)| | (TreeExplainer)|     |
|  | Engineer  | |  Tuning   | |           | |                |     |
|  +-----------+ +-----------+ +-----------+ +----------------+     |
+-------------------------------------------------------------------+
|                   Dataset (134K rows, 500 segments)                |
|  Traffic Flow | VANET Wireless | Weather | Infrastructure          |
+-------------------------------------------------------------------+
```

---

## Dataset Description

| Property | Value |
|----------|-------|
| **Total Records** | 194,050 (134,016 after cleaning) |
| **Features** | 27 raw + 4 engineered = 31 total |
| **Target Classes** | Free-flow, Moderate, Heavy, Gridlock |
| **Timestamp Range** | 2025-09-28 to 2025-09-30 |
| **Road Segments** | S001 to S500 |
| **Missing Values** | Handled (60K rows dropped) |

### Feature Groups

| Group | Features | Count |
|-------|----------|-------|
| Traffic Flow | avg_speed, density, wait_time, occupancy, flow, queue_length, accel, heading | 8 |
| Infrastructure | signal_state, incident | 2 |
| Weather | temp, visibility, rain_intensity | 3 |
| VANET Wireless | channel_busy, msg_rate, comm_delay, rssi, packet_loss | 5 |
| Derived/Engineered | speed_density_ratio, congestion_pressure, wireless_intensity, throughput, accel_direction, weather_factor | 6 |
| Temporal (new) | hour_of_day, day_of_week, is_peak_hour | 3 |
| Computed (new) | weather_severity, network_health_score, speed_drop_ratio, road_segment_encoded | 4 |

---

## Installation

### Prerequisites
- Python 3.9+
- pip
- Docker & Docker Compose (optional)

### Option 1: Local Setup

```bash
cd vanet_traffic_project

# Install dependencies
pip install -r backend/requirements.txt

# Generate map coordinates (required for map UI)
cd backend
python setup_map.py

# Train the model (takes ~15-30 minutes)
python ml/train.py

# Start the API server
uvicorn app:app --reload --host 0.0.0.0 --port 8000

# In another terminal — serve the frontend
cd ../frontend
python -m http.server 3000
```

### Option 2: Docker Setup

```bash
docker-compose up --build
# Backend: http://localhost:8000
# Frontend: http://localhost:3000
```

---

## API Documentation

### Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | API health check |
| POST | `/api/predict` | Single prediction (full feature input) |
| POST | `/api/predict/batch` | Batch predictions |
| **POST** | **`/api/predict/location-time`** | **Map prediction (segment + timestamp)** |
| GET | `/api/analytics/distribution` | Label distribution |
| GET | `/api/analytics/feature-importance` | Feature importances |
| GET | `/api/analytics/correlation` | Feature correlations |
| GET | `/api/analytics/time-series?segment=S001` | Hourly speed data |
| GET | `/api/analytics/weather-impact` | Weather impact analysis |
| GET | `/api/analytics/segment-heatmap` | All segments with scores |
| GET | `/api/segments` | Segment summary stats |
| **GET** | **`/api/segments/geo`** | **GeoJSON coordinates for map** |
| **GET** | **`/api/segments/live-status`** | **Real-time congestion for all segments** |
| GET | `/api/model/metrics` | Full model metrics |

### Example: POST /api/predict/location-time

**Request:**
```json
{
    "segment_id": "S042",
    "timestamp": "2026-10-15T08:30:00"
}
```

**Response:**
```json
{
    "status": "success",
    "data": {
        "label": "Heavy",
        "confidence": 0.9312,
        "probabilities": {
            "Free-flow": 0.02,
            "Moderate": 0.03,
            "Heavy": 0.93,
            "Gridlock": 0.02
        },
        "risk_score": 68.2,
        "top_3_features": [
            { "feature": "avg_speed_kmph", "shap_value": -0.42, "direction": "negative" },
            { "feature": "density_veh_per_km", "shap_value": 0.35, "direction": "positive" },
            { "feature": "is_peak_hour", "shap_value": 0.21, "direction": "positive" }
        ],
        "recommendation": "Alert traffic control. Activate ramp metering.",
        "inference_time_ms": 2.1
    },
    "message": "Predicted: Heavy (confidence: 93.12%)",
    "timestamp": "2026-10-15T03:00:00.000000"
}
```

---

## Results

| Metric | XGBoost | LightGBM |
|--------|---------|----------|
| **Accuracy** | **99.04%** | 99.04% |
| **Macro F1** | **0.9903** | 0.9903 |
| **Free-flow F1** | 0.994 | 0.993 |
| **Moderate F1** | 0.989 | 0.988 |
| **Heavy F1** | 0.988 | 0.986 |
| **Gridlock F1** | 0.991 | 0.990 |
| **Inference** | 0.0015ms | 0.0078ms |

---

## Screenshots

> Launch the frontend at `http://localhost:3000`

- **Landing Page**: Project overview with stats and technology badges
- **Dashboard**: KPIs, distribution chart, feature importance, time series
- **Prediction Map**: Leaflet.js dark map with color-coded segments, click-to-predict, risk gauge
- **Analysis**: Confusion matrix, ROC curves, model comparison

---

## Technology Stack

| Layer | Technologies |
|-------|-------------|
| **ML** | XGBoost, LightGBM, scikit-learn, Optuna, SHAP |
| **Backend** | Python 3.11, FastAPI, Uvicorn, Pandas, NumPy |
| **Frontend** | HTML5, CSS3, JavaScript, Chart.js, Leaflet.js |
| **DevOps** | Docker, Docker Compose, Nginx |
| **Notebooks** | Jupyter (EDA, Feature Eng, Training, Eval, LSTM) |

---

## References

[1] S. Djahel et al., "A communications-oriented perspective on traffic management systems for smart cities," *IEEE Communications Surveys & Tutorials*, vol. 17, no. 1, pp. 125-151, 2015.

[2] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," *ACM SIGKDD*, pp. 785-794, 2016.

[3] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, vol. 30, pp. 4765-4774, 2017.

[4] T. Akiba et al., "Optuna: A next-generation hyperparameter optimization framework," *ACM SIGKDD*, pp. 2623-2631, 2019.

[5] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," *NeurIPS*, vol. 30, pp. 3146-3154, 2017.

---

## License

This project is developed as a Final Year Project for academic purposes.

---

*Built with Python, XGBoost, FastAPI, Leaflet.js & Chart.js*
