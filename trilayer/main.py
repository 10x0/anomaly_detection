import os
import csv
import time
import gc
import numpy as np
import paho.mqtt.client as mqtt
from sklearn.decomposition import IncrementalPCA
from sklearn.ensemble import IsolationForest

# ---------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------
LOG_DIR = "/app/logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "edge_metrics.csv")

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Frame", "Event_Type", "Latency_ms", "Anomaly_Score", "Ground_Truth"])

def log_to_csv(frame, event_type, latency, score, truth):
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([frame, event_type, f"{latency:.4f}", f"{score:.4f}", truth])

# ---------------------------------------------------------
# System Hyperparameters (Extreme Edge Optimization)
# ---------------------------------------------------------
MQTT_BROKER = "mqtt-broker"
MQTT_PORT = 1883
MQTT_TOPIC = "skab/telemetry"

WINDOW_SIZE = 64           # Power of 2
NUM_SENSORS = 8            # Physical sensors only (prevents data leakage)
TARGET_DIMENSIONS = 4      
RETRAIN_INTERVAL = 64

# O(1) Pre-Allocated Numpy Ring Buffer
data_buffer = np.zeros((WINDOW_SIZE, NUM_SENSORS), dtype=np.float32)
buffer_index = 0
buffer_full = False
total_frames = 0
latency_logs = []
anomaly_count = 0

gaussian_mean = 0.0
gaussian_var = 0.0

# Initialize Models
ipca = IncrementalPCA(n_components=TARGET_DIMENSIONS)
forest = IsolationForest(n_estimators=20, max_samples='auto')

# Resolve Cold-Start Initialization
dummy_noise = (np.random.randn(WINDOW_SIZE, NUM_SENSORS) * 0.01).astype(np.float32)
ipca.partial_fit(dummy_noise)
forest.fit(ipca.transform(dummy_noise))
del dummy_noise
gc.collect()

def on_message(client, userdata, msg):
    global data_buffer, buffer_index, buffer_full, total_frames, anomaly_count
    global gaussian_mean, gaussian_var, latency_logs
    
    start_time = time.perf_counter()
    
    # 1. Payload Serialization & Array Slicing
    payload_str = msg.payload.decode("utf-8")
    incoming_data = np.array([float(x) for x in payload_str.split(",")], dtype=np.float32)
    
    current_features = incoming_data[:8]  # AI input
    ground_truth = int(incoming_data[8])  # Hidden answer key
    
    # 2. In-Place Ring Buffer Update (O(1) Space Complexity)
    data_buffer[buffer_index] = current_features
    buffer_index += 1
    total_frames += 1
    
    if buffer_index >= WINDOW_SIZE:
        buffer_index = 0
        buffer_full = True
        
    if buffer_full:
        # 3. Latency Decoupling (Modulo Retraining Loop)
        if total_frames % RETRAIN_INTERVAL == 0:
            ipca.partial_fit(data_buffer)
            compressed_space = ipca.transform(data_buffer)
            forest.fit(compressed_space)
            
            del compressed_space
            gc.collect() # Force GC to prevent 2x memory spike
            
        # 4. Continuous Sub-4ms Inference Path
        current_reshaped = current_features.reshape(1, -1)
        compressed_frame = ipca.transform(current_reshaped)
        anomaly_score = -forest.decision_function(compressed_frame)[0]
        
        # 5. Dynamic Gaussian Thresholding
        alpha = 0.05
        gaussian_mean = (1 - alpha) * gaussian_mean + alpha * anomaly_score
        gaussian_var = (1 - alpha) * gaussian_var + alpha * ((anomaly_score - gaussian_mean)**2)
        std_dev = np.sqrt(gaussian_var)
        
        # 6. Profiling and Alerts
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        latency_logs.append(latency_ms)
        
        threshold = gaussian_mean + (1.5 * std_dev)
        
        if anomaly_score > threshold and anomaly_score > 0:
            anomaly_count += 1
            print(f"[ANOMALY] Frame: {total_frames} | Score: {anomaly_score:.3f} | Actual: {ground_truth}")
            log_to_csv(total_frames, "ANOMALY", latency_ms, anomaly_score, ground_truth)
            
        if total_frames % 200 == 0:
            mean_lat = np.mean(latency_logs[-200:])
            print(f"--- [HEARTBEAT] Frame {total_frames} | Mean Latency: {mean_lat:.4f}ms | Stable ---", flush=True)
            log_to_csv(total_frames, "HEARTBEAT", mean_lat, 0.0, ground_truth)

# ---------------------------------------------------------
# MQTT QoS 0 Initialization
# ---------------------------------------------------------
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
client.on_message = on_message

print("Tri-Layer Inference Engine Online. Awaiting telemetry...", flush=True)
while True:
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        break
    except Exception:
        time.sleep(2)

client.subscribe(MQTT_TOPIC, qos=0)
client.loop_forever()