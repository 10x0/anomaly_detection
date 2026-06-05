import subprocess
import time
import csv
from datetime import datetime
import os

# --- CONFIGURATION ---
TARGET_CONTAINER = "trilayer"  # FIXED: Matches your final docker-compose.yml
LOG_DIR = "logs"
LOG_FILE = f"{LOG_DIR}/system_profiling.csv"

os.makedirs(LOG_DIR, exist_ok=True)
print(f"--- Starting Extreme Edge Resource Monitor for [{TARGET_CONTAINER}] ---")
print(f"Logging metrics to: {LOG_FILE}\n")

def parse_memory_to_mib(mem_str):
    """Safely converts Docker memory output (KiB, MiB, GiB, B) to a pure MiB float."""
    mem_str = mem_str.upper().replace('B', '').strip() 
    try:
        if 'GI' in mem_str:
            return float(mem_str.replace('GI', '')) * 1024
        elif 'MI' in mem_str:
            return float(mem_str.replace('MI', ''))
        elif 'KI' in mem_str:
            return float(mem_str.replace('KI', '')) / 1024
        else: # Raw Bytes
            return float(mem_str) / (1024 * 1024)
    except ValueError:
        return 0.0

with open(LOG_FILE, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Timestamp', 'CPU_Percent', 'Memory_MiB'])

    try:
        while True:
            # Execute docker stats
            result = subprocess.run(
                ['docker', 'stats', TARGET_CONTAINER, '--no-stream', '--format', '{{.CPUPerc}},{{.MemUsage}}'],
                capture_output=True, text=True
            )
            
            output = result.stdout.strip()
            
            # Check if Docker actually returned valid data (handles container booting/restarting)
            if output and "--" not in output:
                try:
                    cpu_str, mem_str = output.split(',')
                    cpu_val = float(cpu_str.replace('%', '').strip())
                    
                    # MemUsage format is usually "63.9MiB / 64MiB"
                    current_mem_str = mem_str.split('/')[0].strip()
                    mem_val = parse_memory_to_mib(current_mem_str)
                    
                    # Write to CSV
                    timestamp = datetime.now().strftime('%H:%M:%S')
                    writer.writerow([timestamp, f"{cpu_val:.2f}", f"{mem_val:.2f}"])
                    file.flush()
                    
                    # Terminal UI (with Dissertation-friendly OOM Warning)
                    alert = " [WARNING: APPROACHING 64 MiB LIMIT!]" if mem_val > 61.0 else ""
                    print(f"[{timestamp}] CPU: {cpu_val:5.2f}% | RAM: {mem_val:5.2f} MiB {alert}")
                    
                except ValueError:
                    print(f"[Warning] Could not parse Docker output: {output}")
            else:
                print(f"[Waiting] Container '{TARGET_CONTAINER}' not running. Awaiting startup...")
            
            time.sleep(1)
            
    except KeyboardInterrupt:
        print(f"\n--- Monitoring safely stopped. Data saved to {LOG_FILE} ---")