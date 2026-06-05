# Micro-Edge Anomaly Detection for IIoT Gateways

[![GitHub Repository](https://img.shields.io/badge/GitHub-View_Source_Code-blue?logo=github)](https://github.com/yourusername/micro-edge-anomaly-detection)

This repository contains the source code and orchestration files for a **Memory-Constrained Tri-Layer Anomaly Detection Pipeline**, engineered specifically for extreme Industrial Internet of Things (IIoT) edge environments.

The system provides real-time, multivariate fault detection while strictly enforcing an immutable **64 MiB Resident Set Size (RSS)** memory boundary and a **0.5 vCPU core** computational limit.

---

## 🏗️ Architecture

The pipeline resolves the edge computing hardware paradox by avoiding memory-heavy deep neural networks, instead implementing a lightweight, mathematically deterministic architecture:

1. **Layer 1: The Ingestion Layer** Utilizes an Eclipse Mosquitto MQTT broker operating at Quality of Service (QoS) 0 to decouple data producers from consumers, mathematically preventing heap fragmentation during network partitions.
2. **Layer 2: The Spatial Compression Layer**
   Ingests 8-dimensional telemetry and processes it through Incremental Principal Component Analysis (IPCA), mapping high-dimensional variance into a 2D feature space using continuous $\mathcal{O}(S)$ circular buffers.
3. **Layer 3: The Unsupervised Inference Layer**
   Evaluates the compressed spatial data using an Isolation Forest ensemble paired with a dynamically updating Gaussian discrepancy baseline to flag mechanical faults while ignoring normal sensor drift.

---

## 📊 Dataset

The system is calibrated and evaluated using the **Skoltech Anomaly Benchmark (SKAB)** dataset, representing physical telemetry from a water treatment testbed.

- **Requirement:** To run the pipeline, ensure the `valve1_merged.csv` file is placed in the root directory prior to building the containers.

---

## 🛠️ Prerequisites

To locally replicate the empirical evaluations detailed in the dissertation, ensure you have the following installed:

- **Docker** (v20.10.0+)
- **Docker Compose** (v1.29.0+)
- A host machine capable of simulating the defined Linux `cgroups` resource limits (Native on Linux; supported via WSL2 on Windows or Docker Desktop on macOS).

---

## 🚀 Complete Execution & Replication Guide

This section provides step-by-step instructions to verify both the catastrophic memory failure of traditional deep learning at the micro-edge (The Hardware Paradox) and the successful memory stabilization of the Tri-Layer architecture.

### Part 1: Reproducing the Deep Learning Baseline (OOM Crash)

To empirically observe the limitations of deep neural networks under edge constraints, first execute the LSTM Autoencoder baseline.

1. **Clone the Repository:**

   ```bash
   git clone https://github.com/yourusername/micro-edge-anomaly-detection.git
   cd micro-edge-anomaly-detection
   ```

2. **Launch the Baseline Compose File:**
   _(This loads a quantized PyTorch LSTM model while enforcing the 64 MiB constraint)._

   ```bash
   docker-compose -f docker-compose.baseline.yml up --build
   ```

3. **Observe the Failure:**
   Watch the terminal output. As the MQTT stream begins and the model attempts to allocate a tensor for the forward pass, the memory ceiling will be breached. The container will violently terminate around Frame 84, outputting `exited with code 137` (OOM-killer).

4. **Tear Down the Crashed Environment:**
   ```bash
   docker-compose -f docker-compose.baseline.yml down
   ```

### Part 2: Executing the Tri-Layer Architecture

Execute the proposed pipeline (IPCA + Isolation Forest) under the identical 64 MiB constraint.

1. **Launch the Tri-Layer Pipeline:**

   ```bash
   docker-compose up --build
   ```

   _The system will initialize the MQTT broker, wait 15 seconds for the network to stabilize via health checks, and then begin streaming the 18,000+ frames._

2. **Monitor the Live Evaluation:**
   View the continuous ingestion process, the dynamically updated anomaly scores, and the sub-20ms inference latency:

   ```bash
   docker logs -f edge-ai-node-1
   ```

3. **Verify the 64 MiB Hardware Survival:**
   Open a **new, separate terminal window** and run Docker's native resource profiler to verify the memory ceiling is not breached:

   ```bash
   docker stats edge-ai-node-1
   ```

   _You will observe the `MEM USAGE / LIMIT` flatline and stabilize between `63.6 MiB` and `63.9 MiB / 64 MiB`. It will run indefinitely without crashing._

4. **View Final Metrics & Shutdown:**
   Once the simulated stream completes, the script will output the final F1-Score, Precision, and Recall metrics to the console. Cleanly tear down the network and containers:
   ```bash
   docker-compose down
   ```

---

## 📁 Repository Structure

```text
├── Dockerfile.ai               # Minimal Debian/Python environment for the inference node
├── Dockerfile.sensor           # Environment for the SKAB data publisher
├── docker-compose.yml          # Orchestration and hardware constraint definitions
├── docker-compose.baseline.yml # Configuration for the LSTM control experiment
├── baseline.py                 # PyTorch LSTM Autoencoder evaluation script
├── main.py                     # Core Tri-Layer execution logic (IPCA + iForest)
├── sensor.py                   # MQTT publishing logic for the SKAB dataset
├── valve1_merged.csv           # SKAB telemetry dataset (Required)
└── logs/                       # Directory for outputted metrics and anomaly timestamps
```

---

## 📄 Academic Context

This software artifact was developed in partial fulfilment of the requirements for an MSc in Software Engineering. The full source code is publicly available at [GitHub](https://github.com/10x0/anomaly_detection) for academic review, auditability, and reproducibility.
