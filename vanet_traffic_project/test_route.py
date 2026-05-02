import urllib.request, json, time

t = time.time()
data = json.dumps({
    "start_segment": "S050",
    "end_segment": "S350",
    "timestamp": "2026-10-15T08:30:00"
}).encode()

req = urllib.request.Request(
    "http://localhost:8000/api/predict/route",
    data=data,
    headers={"Content-Type": "application/json"}
)
r = urllib.request.urlopen(req, timeout=30)
d = json.loads(r.read())
rd = d["data"]

print(f"Request time: {time.time()-t:.1f}s")
print(f"ETA: {rd['eta_display']}")
print(f"Distance: {rd['distance_km']} km")
print(f"Segments: {rd['total_segments']}")
print(f"Avg Speed: {rd['avg_speed_kmph']} km/h")
print(f"Dominant: {rd['dominant_congestion']}")
print(f"Breakdown: {rd['congestion_breakdown']}")
print(f"Summary: {rd['traffic_summary']}")
print()
# Show first 3 and last 3 segments
for seg in rd["segments"][:3]:
    print(f"  {seg['segment_id']}: {seg['congestion']} @ {seg['speed_kmph']} km/h")
print("  ...")
for seg in rd["segments"][-3:]:
    print(f"  {seg['segment_id']}: {seg['congestion']} @ {seg['speed_kmph']} km/h")
