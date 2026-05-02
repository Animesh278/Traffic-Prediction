/**
 * VANET Traffic API Client
 * Handles all communication with the FastAPI backend.
 * Includes mock-data fallbacks for offline/demo mode.
 */

const API = (() => {
    const BASE_URL = 'http://localhost:8000/api';
    let mockMode = false;

    // ── Connection ──────────────────────────────────────────────
    async function checkBackend() {
        try {
            const res = await fetch(`${BASE_URL}/health`, { signal: AbortSignal.timeout(3000) });
            return res.ok;
        } catch { return false; }
    }

    async function init() {
        const available = await checkBackend();
        mockMode = !available;
        if (mockMode) console.warn('Backend not available. Running in MOCK mode.');
        else console.info('Backend connected.');
        return !mockMode;
    }

    async function request(endpoint, options = {}) {
        if (mockMode) return getMockData(endpoint, options);
        try {
            const url = `${BASE_URL}${endpoint}`;
            const res = await fetch(url, {
                headers: { 'Content-Type': 'application/json' },
                ...options,
                signal: AbortSignal.timeout(30000)
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);
            return await res.json();
        } catch (err) {
            console.error(`API Error [${endpoint}]:`, err);
            return getMockData(endpoint, options);
        }
    }

    const get  = (ep) => request(ep);
    const post = (ep, body) => request(ep, { method: 'POST', body: JSON.stringify(body) });

    // ── Public API methods ──────────────────────────────────────
    const health              = () => get('/health');
    const predict             = (features) => post('/predict', features);
    const predictBatch        = (data) => post('/predict/batch', { data });
    const predictLocationTime = (segment_id, timestamp) => post('/predict/location-time', { segment_id, timestamp });
    const predictRoute        = (start_segment, end_segment, timestamp) => post('/predict/route', { start_segment, end_segment, timestamp });
    const getDistribution     = () => get('/analytics/distribution');
    const getFeatureImportance= () => get('/analytics/feature-importance');
    const getCorrelation      = () => get('/analytics/correlation');
    const getTimeSeries       = (segment) => get(`/analytics/time-series?segment=${segment}`);
    const getWeatherImpact    = () => get('/analytics/weather-impact');
    const getSegmentHeatmap   = () => get('/analytics/segment-heatmap');
    const getSegments         = () => get('/segments');
    const getSegmentGeo       = () => get('/segments/geo');
    const getLiveStatus       = () => get('/segments/live-status');
    const getModelMetrics     = () => get('/model/metrics');

    // ── Mock Data ───────────────────────────────────────────────
    function getMockData(endpoint, options) {

        // ─ Static mocks ─
        const mocks = {
            '/health': {
                status:'success', data:{api_status:'mock',model_loaded:true,dataset_rows:194050},
                message:'Mock mode', timestamp:new Date().toISOString()
            },
            '/analytics/distribution': {
                status:'success',
                data:{distribution:{'Free-flow':{count:39652,percentage:29.58},'Moderate':{count:36934,percentage:27.56},'Heavy':{count:32498,percentage:24.25},'Gridlock':{count:24932,percentage:18.61}},total:134016},
                message:'Mock', timestamp:new Date().toISOString()
            },
            '/analytics/feature-importance': {
                status:'success',
                data:{feature_importances:[
                    {feature:'avg_speed_kmph',importance:0.182},{feature:'density_veh_per_km',importance:0.145},
                    {feature:'congestion_pressure',importance:0.098},{feature:'avg_wait_time_s',importance:0.087},
                    {feature:'occupancy_pct',importance:0.076},{feature:'channel_busy_ratio_pct',importance:0.065},
                    {feature:'queue_length_veh',importance:0.054},{feature:'packet_loss_pct',importance:0.048},
                    {feature:'avg_comm_delay_ms',importance:0.042},{feature:'speed_density_ratio',importance:0.038}
                ]},
                message:'Mock', timestamp:new Date().toISOString()
            },
            '/model/metrics': {
                status:'success',
                data:{xgboost:{accuracy:0.9904,macro_f1:0.9903,
                    per_class:{'Free-flow':{precision:0.9928,recall:0.9953,f1_score:0.994,support:5948},'Moderate':{precision:0.9906,recall:0.9872,f1_score:0.9889,support:5540},'Heavy':{precision:0.9881,recall:0.9869,f1_score:0.9875,support:4875},'Gridlock':{precision:0.9893,recall:0.992,f1_score:0.9907,support:3740}},
                    confusion_matrix_normalized:[[0.995,0.005,0,0],[0.008,0.987,0.005,0],[0,0.005,0.987,0.008],[0,0,0.008,0.992]],
                    training_time:4.07,inference_time:0.0015,model_size:0.4,
                    auc_scores:{'Free-flow':0.9998,'Moderate':0.9987,'Heavy':0.9976,'Gridlock':0.9999}},
                lightgbm:{accuracy:0.9904,macro_f1:0.9903,training_time:3.17,inference_time:0.0078,model_size:2.72}},
                message:'Mock', timestamp:new Date().toISOString()
            },
            '/analytics/correlation': {
                status:'success',
                data:{correlations:{avg_speed_kmph:-0.925,density_veh_per_km:0.908,avg_wait_time_s:0.892,occupancy_pct:0.875,congestion_pressure:0.856,channel_busy_ratio_pct:0.834,avg_comm_delay_ms:0.812,packet_loss_pct:0.798,queue_length_veh:0.785,flow_veh_per_hr:-0.756,signal_state_num:0.724,msg_rate_hz:0.689,rssi_dbm:-0.654,visibility_km:-0.623,rain_intensity_mmph:0.587,speed_density_ratio:-0.545,temp_c:-0.089}},
                message:'Mock', timestamp:new Date().toISOString()
            },
            '/analytics/weather-impact': {
                status:'success',
                data:{weather_impact:[
                    {bucket:'0mm (Dry)',avg_speed:55.2,count:48000,label_distribution:{'Free-flow':45,'Moderate':30,'Heavy':15,'Gridlock':10}},
                    {bucket:'0-2mm (Light)',avg_speed:42.1,count:35000,label_distribution:{'Free-flow':28,'Moderate':35,'Heavy':22,'Gridlock':15}},
                    {bucket:'2-5mm (Moderate)',avg_speed:28.4,count:30000,label_distribution:{'Free-flow':12,'Moderate':25,'Heavy':35,'Gridlock':28}},
                    {bucket:'5mm+ (Heavy)',avg_speed:12.8,count:21000,label_distribution:{'Free-flow':3,'Moderate':10,'Heavy':30,'Gridlock':57}}
                ]},
                message:'Mock', timestamp:new Date().toISOString()
            }
        };

        // ─ Dynamic endpoint matching ─

        if (endpoint.startsWith('/analytics/time-series')) {
            return {status:'success',data:{segment:'S001',time_series:Array.from({length:24},(_,i)=>({hour:i,avg_speed:30+Math.sin(i/3)*25+Math.random()*10,dominant_label:i>=7&&i<=19?(i>=8&&i<=9||i>=17&&i<=18?'Heavy':'Moderate'):'Free-flow'}))},message:'Mock',timestamp:new Date().toISOString()};
        }

        if (endpoint === '/segments') {
            const labels = ['Free-flow','Moderate','Heavy','Gridlock'];
            return {status:'success',data:{segments:Array.from({length:20},(_,i)=>({segment_id:`S${String(i+1).padStart(3,'0')}`,record_count:250+Math.floor(Math.random()*100),avg_speed:20+Math.random()*50,risk_score:10+Math.random()*80,dominant_label:labels[Math.floor(Math.random()*4)]})),total:500},message:'Mock',timestamp:new Date().toISOString()};
        }

        if (endpoint === '/analytics/segment-heatmap') return mocks['/segments'] || {};

        // ── Predict mock (original form) ──
        if (endpoint === '/predict' && !endpoint.includes('location-time')) {
            const labels = ['Free-flow','Moderate','Heavy','Gridlock'];
            const idx = Math.floor(Math.random()*4);
            return {status:'success',data:{label:labels[idx],confidence:0.85+Math.random()*0.14,probabilities:{'Free-flow':0.05,'Moderate':0.1,'Heavy':0.15,'Gridlock':0.7},risk_score:[15,40,65,90][idx],shap_values:{},top_3_features:[{feature:'avg_speed_kmph',shap_value:-0.45,direction:'negative'},{feature:'density_veh_per_km',shap_value:0.32,direction:'positive'},{feature:'congestion_pressure',shap_value:0.28,direction:'positive'}],recommendation:'Monitor traffic conditions.',inference_time_ms:12.3},message:'Mock',timestamp:new Date().toISOString()};
        }

        // ── Location-time predict mock ──
        if (endpoint === '/predict/location-time') {
            const hour = new Date().getHours();
            const isPeak = (hour >= 7 && hour <= 9) || (hour >= 17 && hour <= 19);
            const labels = isPeak ? ['Heavy','Gridlock','Moderate','Heavy'] : ['Free-flow','Moderate','Free-flow','Moderate'];
            const label = labels[Math.floor(Math.random()*4)];
            const confMap = {'Free-flow':0.95,'Moderate':0.89,'Heavy':0.92,'Gridlock':0.97};
            const riskMap = {'Free-flow':12,'Moderate':38,'Heavy':63,'Gridlock':88};
            return {status:'success',data:{label,confidence:confMap[label]+Math.random()*0.05,probabilities:{'Free-flow':label==='Free-flow'?0.92:0.03,'Moderate':label==='Moderate'?0.88:0.06,'Heavy':label==='Heavy'?0.9:0.04,'Gridlock':label==='Gridlock'?0.95:0.02},risk_score:riskMap[label]+Math.random()*10,shap_values:{},top_3_features:[{feature:'avg_speed_kmph',shap_value:-0.42,direction:'negative'},{feature:'density_veh_per_km',shap_value:0.35,direction:'positive'},{feature:'is_peak_hour',shap_value:0.21,direction:'positive'}],recommendation:label==='Gridlock'?'CRITICAL: Deploy emergency traffic management immediately.':label==='Heavy'?'Alert traffic control. Activate ramp metering.':label==='Moderate'?'Monitor segment. Consider advisory speed limits.':'Normal conditions. No intervention needed.',inference_time_ms:2.1},message:`Predicted: ${label}`,timestamp:new Date().toISOString()};
        }

        // ── Live status mock ──
        if (endpoint === '/segments/live-status') {
            const labels = ['Free-flow','Moderate','Heavy','Gridlock'];
            const colors = {'Free-flow':'#10b981','Moderate':'#f59e0b','Heavy':'#f97316','Gridlock':'#ef4444'};
            const hour = new Date().getHours();
            const segments = [];
            for (let i = 1; i <= 100; i++) {
                const isPeak = (hour >= 7 && hour <= 9) || (hour >= 17 && hour <= 19);
                const weights = isPeak ? [0.15, 0.25, 0.35, 0.25] : [0.45, 0.30, 0.15, 0.10];
                const r = Math.random();
                let label;
                if (r < weights[0]) label = 'Free-flow';
                else if (r < weights[0]+weights[1]) label = 'Moderate';
                else if (r < weights[0]+weights[1]+weights[2]) label = 'Heavy';
                else label = 'Gridlock';
                // Mock coordinates in a grid (Delhi-like)
                const row = Math.floor((i-1) / 25);
                const col = (i-1) % 25;
                const lat = 28.578 + row * 0.0037;
                const lng = 77.158 + col * 0.004;
                segments.push({
                    segment_id: `S${String(i).padStart(3,'0')}`,
                    coordinates: [[lng,lat],[lng+0.002,lat],[lng+0.003,lat+0.0001]],
                    center: [lng+0.0015, lat],
                    current_congestion: label,
                    confidence: 0.85+Math.random()*0.14,
                    risk_score: {'Free-flow':12,'Moderate':38,'Heavy':63,'Gridlock':88}[label],
                    color: colors[label],
                    avg_speed: label==='Free-flow'?60+Math.random()*20:label==='Moderate'?35+Math.random()*15:label==='Heavy'?15+Math.random()*10:2+Math.random()*5
                });
            }
            return {status:'success',data:{segments,total:segments.length,timestamp_used:new Date().toISOString(),hour,is_peak:(hour>=7&&hour<=9)||(hour>=17&&hour<=19)},message:`Live status for ${segments.length} segments`,timestamp:new Date().toISOString()};
        }

        // ── Segment geo mock ──
        if (endpoint === '/segments/geo') {
            const data = {};
            for (let i = 1; i <= 100; i++) {
                const id = `S${String(i).padStart(3,'0')}`;
                const row = Math.floor((i-1) / 25);
                const col = (i-1) % 25;
                const lat = 28.578 + row * 0.0037;
                const lng = 77.158 + col * 0.004;
                data[id] = {segment_id:id,coordinates:[[lng,lat],[lng+0.002,lat+0.0001],[lng+0.003,lat]],center:[lng+0.0015,lat],direction:row%2===0?'EW':'NS'};
            }
            return {status:'success',data,message:'Mock geo',timestamp:new Date().toISOString()};
        }

        // Route prediction mock
        if (endpoint === '/predict/route') {
            const body = options?.body ? JSON.parse(options.body) : {};
            const labels = ['Free-flow','Moderate','Heavy','Gridlock'];
            const colors = {'Free-flow':'#10b981','Moderate':'#f59e0b','Heavy':'#f97316','Gridlock':'#ef4444'};
            const segs = [];
            const count = 8 + Math.floor(Math.random()*10);
            const breakdown = {'Free-flow':0,'Moderate':0,'Heavy':0,'Gridlock':0};
            let totalTime = 0;
            for (let i=0;i<count;i++) {
                const label = labels[Math.floor(Math.random()*4)];
                const spd = label==='Free-flow'?55+Math.random()*20:label==='Moderate'?30+Math.random()*15:label==='Heavy'?12+Math.random()*8:2+Math.random()*3;
                const t = (0.35/spd)*3600;
                totalTime += t;
                breakdown[label]++;
                const lat = 28.58+i*0.003;
                const lng = 77.16+i*0.003;
                segs.push({segment_id:`S${String(i+100).padStart(3,'0')}`,congestion:label,confidence:0.85+Math.random()*0.14,speed_kmph:Math.round(spd*10)/10,segment_time_s:Math.round(t),risk_score:{'Free-flow':12,'Moderate':38,'Heavy':63,'Gridlock':88}[label],coordinates:[[lng,lat],[lng+0.002,lat+0.001],[lng+0.003,lat]],center:[lng+0.0015,lat],color:colors[label]});
            }
            const dist = count*0.35;
            const eta = totalTime/60;
            return {status:'success',data:{start:body.start_segment||'S100',end:body.end_segment||'S400',eta_seconds:Math.round(totalTime),eta_display:eta<60?Math.round(eta)+' min':Math.floor(eta/60)+' hr '+Math.round(eta%60)+' min',distance_km:Math.round(dist*100)/100,avg_speed_kmph:Math.round(dist/(totalTime/3600)*10)/10,total_segments:count,dominant_congestion:Object.entries(breakdown).sort((a,b)=>b[1]-a[1])[0][0],congestion_breakdown:breakdown,traffic_summary:'Moderate to heavy traffic on parts of this route.',segments:segs},message:'Mock route',timestamp:new Date().toISOString()};
        }

        return mocks[endpoint] || {status:'error',data:null,message:'No mock data'};
    }

    return {
        init, health, predict, predictBatch, predictLocationTime, predictRoute,
        getDistribution, getFeatureImportance, getCorrelation,
        getTimeSeries, getWeatherImpact, getSegmentHeatmap,
        getSegments, getSegmentGeo, getLiveStatus, getModelMetrics,
        isMock: () => mockMode
    };
})();
