"""
VANET Traffic — Map Segment Generator

Generates mock geographic coordinates (GeoJSON polylines) for 500 road
segments laid out across a realistic grid-city centered on (28.6139, 77.2090)
— a New Delhi–like mock layout. Each segment is a short polyline of 2-4
points, arranged in a grid of avenues (N-S) and streets (E-W).

Output: backend/data/segment_geo.json
"""

import json
import os
import math
import random

random.seed(42)

# Center coordinates (New Delhi–like)
CENTER_LAT = 28.6139
CENTER_LNG = 77.2090

# Grid dimensions: 25 columns × 20 rows = 500 segments
COLS = 25
ROWS = 20
SEGMENT_LENGTH_KM = 0.35   # Each segment ≈ 350m
GAP_KM = 0.05              # Gap between segments

# Conversion factors (approximate at this latitude)
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LNG = 111.32 * math.cos(math.radians(CENTER_LAT))


def km_to_deg_lat(km):
    return km / KM_PER_DEG_LAT


def km_to_deg_lng(km):
    return km / KM_PER_DEG_LNG


def generate_segments():
    """
    Generate 500 road segment polylines in a grid layout.
    
    - Even-numbered segments run East-West (streets)
    - Odd-numbered segments run North-South (avenues)
    - Small random perturbations create a realistic non-uniform feel
    """
    segments = {}
    seg_num = 1
    
    # Total grid span
    total_width_km = COLS * (SEGMENT_LENGTH_KM + GAP_KM)
    total_height_km = ROWS * (SEGMENT_LENGTH_KM + GAP_KM)
    
    # Starting corner (bottom-left of grid)
    start_lat = CENTER_LAT - km_to_deg_lat(total_height_km / 2)
    start_lng = CENTER_LNG - km_to_deg_lng(total_width_km / 2)
    
    for row in range(ROWS):
        for col in range(COLS):
            seg_id = f"S{seg_num:03d}"
            
            # Base position
            base_lat = start_lat + km_to_deg_lat(row * (SEGMENT_LENGTH_KM + GAP_KM))
            base_lng = start_lng + km_to_deg_lng(col * (SEGMENT_LENGTH_KM + GAP_KM))
            
            # Add slight random offset for realism
            jitter_lat = km_to_deg_lat(random.uniform(-0.02, 0.02))
            jitter_lng = km_to_deg_lng(random.uniform(-0.02, 0.02))
            base_lat += jitter_lat
            base_lng += jitter_lng
            
            # Alternate direction: even rows → E-W, odd rows → N-S
            if row % 2 == 0:
                # East-West segment
                end_lat = base_lat + km_to_deg_lat(random.uniform(-0.01, 0.01))
                end_lng = base_lng + km_to_deg_lng(SEGMENT_LENGTH_KM)
                # Optional midpoint for curve
                mid_lat = (base_lat + end_lat) / 2 + km_to_deg_lat(random.uniform(-0.015, 0.015))
                mid_lng = (base_lng + end_lng) / 2
                coords = [
                    [round(base_lng, 6), round(base_lat, 6)],
                    [round(mid_lng, 6), round(mid_lat, 6)],
                    [round(end_lng, 6), round(end_lat, 6)]
                ]
            else:
                # North-South segment
                end_lat = base_lat + km_to_deg_lat(SEGMENT_LENGTH_KM)
                end_lng = base_lng + km_to_deg_lng(random.uniform(-0.01, 0.01))
                mid_lat = (base_lat + end_lat) / 2
                mid_lng = (base_lng + end_lng) / 2 + km_to_deg_lng(random.uniform(-0.015, 0.015))
                coords = [
                    [round(base_lng, 6), round(base_lat, 6)],
                    [round(mid_lng, 6), round(mid_lat, 6)],
                    [round(end_lng, 6), round(end_lat, 6)]
                ]
            
            # Center point for markers / labels
            center_lat = round(sum(c[1] for c in coords) / len(coords), 6)
            center_lng = round(sum(c[0] for c in coords) / len(coords), 6)
            
            segments[seg_id] = {
                "segment_id": seg_id,
                "coordinates": coords,         # [lng, lat] GeoJSON order
                "center": [center_lng, center_lat],
                "direction": "EW" if row % 2 == 0 else "NS",
                "row": row,
                "col": col
            }
            
            seg_num += 1
    
    return segments


def build_geojson(segments):
    """Build a GeoJSON FeatureCollection from segment data."""
    features = []
    for seg_id, seg in segments.items():
        features.append({
            "type": "Feature",
            "properties": {
                "segment_id": seg["segment_id"],
                "direction": seg["direction"]
            },
            "geometry": {
                "type": "LineString",
                "coordinates": seg["coordinates"]
            }
        })
    return {
        "type": "FeatureCollection",
        "features": features
    }


def main():
    print("Generating mock segment coordinates...")
    segments = generate_segments()
    
    # Save raw segment data
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'segment_geo.json')
    with open(out_path, 'w') as f:
        json.dump(segments, f, indent=1)
    print(f"[OK] Saved {len(segments)} segments to {out_path}")
    
    # Save GeoJSON
    geojson = build_geojson(segments)
    geojson_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'segments.geojson')
    with open(geojson_path, 'w') as f:
        json.dump(geojson, f, indent=1)
    print(f"[OK] Saved GeoJSON to {geojson_path}")
    
    # Also copy a minified version for the frontend
    frontend_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'frontend', 'assets', 'data'
    )
    os.makedirs(frontend_path, exist_ok=True)
    with open(os.path.join(frontend_path, 'segment_geo.json'), 'w') as f:
        json.dump(segments, f, separators=(',', ':'))
    print(f"[OK] Saved minified copy to frontend/assets/data/")
    
    # Stats
    lats = [seg['center'][1] for seg in segments.values()]
    lngs = [seg['center'][0] for seg in segments.values()]
    print(f"\nMap bounds:")
    print(f"   Lat: {min(lats):.4f} — {max(lats):.4f}")
    print(f"   Lng: {min(lngs):.4f} — {max(lngs):.4f}")
    print(f"   Center: ({CENTER_LAT}, {CENTER_LNG})")


if __name__ == '__main__':
    main()
