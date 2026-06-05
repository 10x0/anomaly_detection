import subprocess
import time
import matplotlib.pyplot as plt

# Check your exact container name with `docker ps` (usually projectname-edge-ai-node-1)
CONTAINER_NAME = "new-edge-ai-node-1" 

timestamps = []
cpu_usage = []
mem_usage = []

print(f"Tracking resources for {CONTAINER_NAME}...")
print("Press Ctrl+C when the simulation finishes to generate the graph.")

start_time = time.time()

try:
    while True:
        # Fetch a single, clean snapshot of the container's stats
        result = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}},{{.MemUsage}}", CONTAINER_NAME],
            capture_output=True, text=True
        )
        
        output = result.stdout.strip()
        
        if output:
            # Example output: "49.82%, 63.92MiB / 64MiB"
            parts = output.split(',')
            if len(parts) == 2:
                cpu_str = parts[0].replace('%', '').strip()
                # Isolate just the active usage number before the slash
                mem_str = parts[1].split('/')[0].replace('MiB', '').strip()
                
                try:
                    cpu = float(cpu_str)
                    mem = float(mem_str)
                    
                    elapsed_time = time.time() - start_time
                    timestamps.append(elapsed_time)
                    cpu_usage.append(cpu)
                    mem_usage.append(mem)
                    
                    print(f"Elapsed: {elapsed_time:.0f}s | CPU: {cpu}% | RAM: {mem} MiB")
                except ValueError:
                    pass
        
        # Ping Docker every 1 second
        time.sleep(1)

except KeyboardInterrupt:
    print("\nSimulation complete. Generating academic graph...")

# --- Generate the Publication-Ready Graph ---
plt.figure(figsize=(10, 6))

# Plot the actual memory usage
plt.plot(timestamps, mem_usage, label='Tri-Layer Memory Footprint (MiB)', color='#00529B', linewidth=2)

# Draw a bright red line at your absolute hardware limit
plt.axhline(y=64, color='red', linestyle='--', linewidth=2, label='Hardware Limit (64 MiB)')

# Format the graph for academic presentation
plt.title('Edge Node Memory Utilization Over Time (Multivariate Stream)', fontsize=14, pad=15)
plt.xlabel('Execution Time (Seconds)', fontsize=12)
plt.ylabel('Memory Allocated (MiB)', fontsize=12)
plt.ylim(0, 80) # Locks the Y-axis so the 64MiB line is clearly visible near the top
plt.legend(loc='lower right')
plt.grid(True, linestyle=':', alpha=0.7)

# Save the high-resolution image directly to your folder
plt.tight_layout()
plt.savefig('memory_validation_graph.png', dpi=300)
print("Success! The graph has been saved as 'memory_validation_graph.png'.")

# --- Generate the Publication-Ready Dual-Axis Graph ---
fig, ax1 = plt.subplots(figsize=(10, 6))

# Plot Memory on the primary (Left) Y-axis
color_mem = '#00529B'
ax1.set_xlabel('Execution Time (Seconds)', fontsize=12)
ax1.set_ylabel('Memory Allocated (MiB)', color=color_mem, fontsize=12)
line1 = ax1.plot(timestamps, mem_usage, label='Memory Footprint (MiB)', color=color_mem, linewidth=2)
ax1.tick_params(axis='y', labelcolor=color_mem)
ax1.set_ylim(0, 80)

# Draw the Memory Hardware Limit
line_limit = ax1.axhline(y=64, color='red', linestyle='--', linewidth=2, label='Memory Limit (64 MiB)')

# Create a secondary (Right) Y-axis for CPU
ax2 = ax1.twinx()  
color_cpu = '#2ca02c' # Academic Green
ax2.set_ylabel('CPU Utilization (%)', color=color_cpu, fontsize=12)
line2 = ax2.plot(timestamps, cpu_usage, label='CPU Utilization (%)', color=color_cpu, linewidth=1.5, alpha=0.8)
ax2.tick_params(axis='y', labelcolor=color_cpu)
ax2.set_ylim(0, 100) # CPU percentage goes from 0 to 100

# Combine legends from both axes
lines = line1 + [line_limit] + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='lower right')

# Format the graph
plt.title('Edge AI Node: Dual-Resource Utilization Over Time', fontsize=14, pad=15)
ax1.grid(True, linestyle=':', alpha=0.7)

# Save the high-resolution image
plt.tight_layout()
plt.savefig('dual_resource_validation_graph.png', dpi=300)
print("Success! The graph has been saved as 'dual_resource_validation_graph.png'.")