import time
import pandas as pd
import paho.mqtt.client as mqtt

MQTT_BROKER = "mqtt-broker"
MQTT_PORT = 1883
MQTT_TOPIC = "skab/telemetry" # FIXED: Matches the AI Node
DATA_FILE = "/app/valve1_merged.csv"

print(f"[Sensor Node] Loading local SKAB dataset from {DATA_FILE}...")
try:
    df = pd.read_csv(DATA_FILE, sep=',') 
    # Added 'anomaly' to the end so the AI nodes can grade themselves later
    sensor_cols = ['Accelerometer1RMS', 'Accelerometer2RMS', 'Current', 'Pressure', 
                   'Temperature', 'Thermocouple', 'Voltage', 'Volume Flow RateRMS', 'anomaly']
    df_sensors = df[sensor_cols]
    print(f"[Sensor Node] Successfully loaded {len(df)} records.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit(1)

# FIXED: Explicit API version to silence warnings
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)

while True:
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        break
    except Exception:
        time.sleep(2)

print("[Sensor Node] Connected. Streaming EXACTLY ONE PASS for Comparative Evaluation...")

for index, row in df_sensors.iterrows():
    payload = ",".join([str(val) for val in row.values])
    client.publish(MQTT_TOPIC, payload)
    time.sleep(0.05) 

print("[Sensor Node] Stream complete. Exiting cleanly.")
client.disconnect()

client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
while True:
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        break
    except Exception:
        time.sleep(2)

print("[Sensor Node] Connected. Streaming EXACTLY ONE PASS for Comparative Evaluation...")

for index, row in df_sensors.iterrows():
    payload = ",".join([str(val) for val in row.values])
    client.publish(MQTT_TOPIC, payload)
    time.sleep(0.05) 

print("[Sensor Node] Stream complete. Exiting cleanly.")
client.disconnect()