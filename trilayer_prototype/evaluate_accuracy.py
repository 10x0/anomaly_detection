import pandas as pd
import numpy as np
import os

print("Loading local SKAB Ground Truth from valve1_merged.csv...")
DATA_FILE = "valve1_merged.csv"
if not os.path.exists(DATA_FILE):
    print(f"Error: {DATA_FILE} not found in the current folder.")
    exit(1)

# Load Answer Key
df_actual = pd.read_csv(DATA_FILE, sep=',')
full_ground_truth = df_actual['anomaly'].values

print("Loading your Edge Node's predictions...")
LOG_FILE = "logs/edge_metrics.csv"
if not os.path.exists(LOG_FILE):
    print(f"Error: {LOG_FILE} not found. Ensure the simulation ran and completed.")
    exit(1)

df_preds = pd.read_csv(LOG_FILE)

# CRITICAL FIX: Find the exact frame the AI stopped at (e.g., 6800)
max_processed_frame = int(df_preds['Timestamp_or_Frame'].astype(int).max())

# Slice the answer key so it ONLY grades the frames we actually processed
ground_truth = full_ground_truth[:max_processed_frame]
predictions = np.zeros(max_processed_frame, dtype=int)

# Map anomalies
anomaly_frames = df_preds[df_preds['Event_Type'] == 'ANOMALY']['Timestamp_or_Frame'].astype(int).values
for frame in anomaly_frames:
    idx = frame - 1  # AI logs are 1-indexed, Python arrays are 0-indexed
    if 0 <= idx < max_processed_frame:
        predictions[idx] = 1

# Calculate Academic Metrics
tp = np.sum((ground_truth == 1) & (predictions == 1))
fp = np.sum((ground_truth == 0) & (predictions == 1))
fn = np.sum((ground_truth == 1) & (predictions == 0))
tn = np.sum((ground_truth == 0) & (predictions == 0))

accuracy = (tp + tn) / max_processed_frame if max_processed_frame > 0 else 0
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print("\n" + "="*50)
print("       FINAL PHASE 2 ACCURACY METRICS")
print("="*50)
print(f"Total Frames Processed : {max_processed_frame} (Matched to Logs)")
print(f"Accuracy               : {accuracy:.4f}")
print(f"Precision              : {precision:.4f} (Validity of Flags)")
print(f"Recall                 : {recall:.4f} (Capture Rate)")
print(f"F1-Score               : {f1_score:.4f} (Overall Grade)")
print("="*50)