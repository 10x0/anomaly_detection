import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
import os

print("--- [LSTM Autoencoder Baseline] Initialization ---")

# Define the standard LSTM architecture
class EdgeLSTMAutoencoder(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=128):
        super(EdgeLSTMAutoencoder, self).__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, input_dim, batch_first=True)

    def forward(self, x):
        encoded, _ = self.encoder(x)
        decoded, _ = self.decoder(encoded)
        return decoded

# Standard, unquantized model (FP32) to test natural memory boundaries
model = EdgeLSTMAutoencoder()
print("[Metrics] Standard PyTorch FP32 model loaded.")

def get_memory_usage():
    try:
        with open('/sys/fs/cgroup/memory/memory.usage_in_bytes', 'r') as f:
            return int(f.read()) / (1024 * 1024)
    except Exception:
        return 0.0

print(f"[Metrics] Current RSS Memory: {get_memory_usage():.2f} MiB")

frame_count = 0
sequence_buffer = []
WINDOW_SIZE = 84

def on_connect(client, userdata, flags, rc):
    print("[Network] Listening for MQTT stream QoS 0...")
    print("--- [Phase 1 Ingestion Started] ---")
    client.subscribe("industrial/sensor/skab", qos=0)

def on_message(client, userdata, msg):
    global frame_count, sequence_buffer
    
    try:
        payload_str = msg.payload.decode('utf-8')
        features = [float(val) for val in payload_str.split(',')]
        
        if len(features) != 8:
            return

        features_tensor = torch.tensor(features, dtype=torch.float32)
        sequence_buffer.append(features_tensor)
        frame_count += 1
        
        if frame_count % 20 == 0:
            print(f"[Processed] Frame: {frame_count} | RSS: {get_memory_usage():.2f} MiB")

        if len(sequence_buffer) == WINDOW_SIZE:
            tensor_input = torch.stack(sequence_buffer).unsqueeze(0)
            
            # Genuine forward pass
            _ = model(tensor_input) 
            
            sequence_buffer.pop(0)

    except Exception as e:
        pass 

client = mqtt.Client(clean_session=True)
client.on_connect = on_connect
client.on_message = on_message

client.connect("mqtt-broker", 1883, 60)
client.loop_forever()