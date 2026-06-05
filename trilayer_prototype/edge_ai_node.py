import numpy as np
import time
import os
import csv
from sklearn.decomposition import IncrementalPCA
from sklearn.ensemble import IsolationForest
import paho.mqtt.client as mqtt

# --- LOGGING SETUP ---
LOG_DIR = "/app/logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "edge_metrics.csv")

# Create CSV and write headers if it doesn't exist
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp_or_Frame", "Event_Type", "Latency_ms", "Anomaly_Score", "Discrepancy", "Details"])

def log_to_csv(timestamp, event_type, latency, score, discrepancy, details):
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, event_type, f"{latency:.4f}", f"{score:.4f}", f"{discrepancy:.4f}", details])

# --- SYSTEM CONFIGURATION ---
MQTT_BROKER = "mqtt-broker"
MQTT_PORT = 1883
MQTT_TOPIC = "industrial/sensor/skab"

WINDOW_SIZE = 128
LOCAL_LEN = 16
GLOBAL_LEN = 256
NUM_SENSORS = 8

data_buffer = []
latency_logs = []
anomaly_count = 0
total_processed = 0

# Layer 1: Compress 8 dimensions down to 2
ipca = IncrementalPCA(n_components=2)
forest = IsolationForest(n_estimators=15, max_samples=WINDOW_SIZE, random_state=42)

gaussian_mean = 0.0
gaussian_variance = 1.0
alpha = 0.05

# ipca.partial_fit(np.zeros((WINDOW_SIZE, NUM_SENSORS)))
ipca.partial_fit(np.random.randn(WINDOW_SIZE, NUM_SENSORS) * 0.01)
# if total_processed % 100 == 0:
#         # Inject microscopic noise to prevent zero-variance flatline crashes
#         noise = np.random.normal(0, 1e-5, window_data.shape)
#         ipca.partial_fit(window_data + noise)

def on_message(client, userdata, msg):
    global gaussian_mean, gaussian_variance, anomaly_count, total_processed
    
    start_time = time.perf_counter()
    payload = msg.payload.decode("utf-8")
    current_values = [float(x) for x in payload.split(",")]
    
    data_buffer.append(current_values)
    total_processed += 1
    
    if len(data_buffer) > GLOBAL_LEN:
        data_buffer.pop(0)
    else:
        return

    # Tri-Layer Pipeline Execution
    window_data = np.array(data_buffer[-WINDOW_SIZE:])
    current_sample = np.array([current_values])
    
    compressed_window = ipca.transform(window_data)
    compressed_sample = ipca.transform(current_sample)
    
    if total_processed % 100 == 0:
        ipca.partial_fit(window_data)
        
    forest.fit(compressed_window)
    isolation_score = -forest.decision_function(compressed_sample)[0]
    
    local_neighborhood = np.array(data_buffer[-LOCAL_LEN:])
    global_neighborhood = np.array(data_buffer[:-LOCAL_LEN])
    
    local_sim = np.mean(np.linalg.norm(current_sample - local_neighborhood, axis=1))
    global_sim = np.mean(np.linalg.norm(current_sample - global_neighborhood, axis=1))
    discrepancy = np.abs(local_sim - global_sim)
    
    gaussian_mean = (1 - alpha) * gaussian_mean + alpha * discrepancy
    gaussian_variance = (1 - alpha) * gaussian_variance + alpha * (discrepancy - gaussian_mean)**2
    std_dev = np.sqrt(gaussian_variance)
    
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000
    latency_logs.append(latency_ms)
    
    # Check for Anomaly
    if isolation_score > 0.00 and discrepancy > (gaussian_mean + 1.5 * std_dev):
        anomaly_count += 1
        print(f"[ANOMALY DETECTED] Frame: {total_processed} | Discrepancy: {discrepancy:.2f} | Score: {isolation_score:.3f}")
        log_to_csv(total_processed, "ANOMALY", latency_ms, isolation_score, discrepancy, f"Value Sample: {current_values[0]:.2f}")
    
    # Periodic Performance Logging
    if total_processed % 200 == 0:
        mean_lat = np.mean(latency_logs)
        print(f"--- [Metrics Saved] Frame: {total_processed} | Mean Latency: {mean_lat:.4f}ms ---")
        log_to_csv(total_processed, "METRIC_REPORT", mean_lat, 0.0, 0.0, f"Total Anomalies Caught: {anomaly_count}")

client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
client.on_message = on_message

print(f"[Edge AI Node] Connecting to broker...")
while True:
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        break
    except Exception:
        time.sleep(2)

client.subscribe(MQTT_TOPIC)
print("[Edge AI Node] Subscribed to telemetry. Logging to /app/logs/edge_metrics.csv...")
client.loop_forever()