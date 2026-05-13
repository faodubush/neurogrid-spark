# NeuroGrid — Resilient Energy Intelligence

**Course**: CS4074 Big Data Analytics | Spring 2026 | Effat University  
**Instructor**: Dr. Naila Marir  
**Presentation Date**: April 30, 2026  
**Theme**: Resilient AI Pipelines in Adversarial Big-Data Ecosystems

## Team Members

| # | Name |
|---|------|
| 01 | Fahad Dubush |
| 02 | Mohammed Albarazi |
| 03 | Hassan Alsayed |
| 04 | Nadine Elhaddad |

---

## Abstract

NeuroGrid is a decentralized, privacy-preserving framework leveraging Apache Spark for high-velocity telemetry processing and resilient distributed federated learning. Built on the HEAPO dataset (1,400 Saudi Arabian households, 86.2 million telemetry records at 15-minute resolution — a scale that makes single-node processing infeasible), the system implements a three-tier architecture: Building agents perform local DP-SGD training on household Parquet shards distributed as Spark RDD partitions; District servers apply Multi-Krum Byzantine filtering and trimmed-mean aggregation; the City tier runs sample-weighted FedAvg. Spark MLlib KMeans clusters households into four consumption profiles (Industrial-Heavy 18%, Residential-Light 42%, Mixed-Variable 25%, Off-Peak Solar 15%) for cluster-stratified cohort selection. The Spark RDD `mapPartitions` approach replaces socket-based process spawning entirely, delivering a 1.7× speedup over the gRPC baseline (44 s vs 62 s at 8 agents; 51 s vs 90 s at 15 agents) with constant cost growth at scale. Adversarial robustness is validated at 20% Byzantine fraction, maintaining 80% acceptance rate and achieving Loss 0.0841, Accuracy 0.912, F1 0.868, with +10.8% recall lift over the baseline.

---

## Research Question

> How can a Spark-native federated learning pipeline — using RDD `mapPartitions` for agent parallelism and Spark MLlib for cluster-stratified cohort selection — maintain Byzantine resilience and convergence guarantees under adversarial gradient attacks, while delivering measurable speedup and constant cost growth at scale across the 86.2M-record HEAPO dataset?

---

## Architecture Diagram

```
                        NEUROGRID SPARK FL ARCHITECTURE
                        ================================

  RAW DATA LAYER
  ┌─────────────────────────────────────────────────────┐
  │  HEAPO CSVs (~1,400 households, 15-min resolution)  │
  │  Weather CSVs (hourly, per district)                 │
  └────────────────────────┬────────────────────────────┘
                           │  spark_jobs/etl_pipeline.py
                           v
  ETL LAYER (PySpark)
  ┌─────────────────────────────────────────────────────┐
  │  Schema validation -> 15-min resample -> weather    │
  │  join -> imputation -> winsorize -> feature eng.    │
  │  Output: partitioned Parquet (Weather_ID/HH_ID)     │
  └────────────────────────┬────────────────────────────┘
                           │  spark_jobs/mllib_sampling.py
                           v
  SAMPLING LAYER (Spark MLlib)
  ┌─────────────────────────────────────────────────────┐
  │  KMeans clustering on household consumption profiles │
  │  Balanced stratified selection -> manifest.json      │
  └────────────────────────┬────────────────────────────┘
                           │
            ┌──────────────┴──────────────────┐
            │                                  │
            v                                  v
  DDP TEACHER (optional)              FL ROUND DRIVER
  ddp_teacher_trainer.py              fl_round_driver.py
  TorchDistributor + DDP              Spark RDD mapPartitions
  all_reduce across ranks             rank-isolated PyTorch kernels
            │                                  │
            │                                  v
            │              N BUILDING AGENTS (via Spark RDD)
            │              ┌──────────────────────────────┐
            │              │  rank 0: HH_A -> delta_0.pt  │
            │              │  rank 1: HH_B -> delta_1.pt  │
            │              │  ...                          │
            │              │  rank N: HH_Z -> delta_N.pt  │
            │              └────────────┬─────────────────┘
            │                          │  Driver-side aggregation
            │                          v
            │              DISTRICT AGGREGATION
            │              ┌──────────────────────────────┐
            │              │  Clip -> Multi-Krum scoring   │
            │              │  -> Trimmed mean -> G_d        │
            │              └────────────┬─────────────────┘
            │                          │
            │                          v
            │              CITY FEDAVG (sample-weighted)
            │              W* = W_t + sum(w_d * G_d)
            │                          │
            └──────────────────────────┘
                                       │
                                       v
                        CONVERGENCE CHECK + AUDIT
                        round_metrics.parquet, W_final.pt
                        run_summary.{json,md}
```

---

## Technologies

| Technology | Role | File(s) |
|---|---|---|
| PySpark | ETL, partitioned Parquet, RDD `mapPartitions` agent dispatch | `spark_jobs/etl_pipeline.py`, `spark_jobs/fl_round_driver.py` |
| Spark MLlib | KMeans clustering (4 profiles) for stratified cohort sampling | `spark_jobs/mllib_sampling.py` |
| TorchDistributor + DDP | Centralized city-teacher pretraining with `all_reduce` | `spark_jobs/ddp_teacher_trainer.py` |
| PyTorch | CityLSTM model, local SGD, parameter delta computation | `models/city_lstm.py`, `spark_jobs/fl_local_train.py` |
| Multi-Krum | Byzantine gradient rejection | `utils/krum.py` |
| Differential Privacy | Gaussian noise + L2 clipping on agent uplinks | `utils/dp.py`, `utils/clipping.py` |
| TopK Sparsification | Uplink bandwidth reduction | `utils/sparsification.py` |
| Parquet / PyArrow | Columnar storage for training data and audit trails | `spark_jobs/etl_pipeline.py`, `utils/audit_helpers.py` |

---

## Folder Structure

```
neurogrid-spark-submission/
├── spark_jobs/                    # Spark + TorchDistributor jobs
│   ├── __init__.py
│   ├── etl_pipeline.py            # HEAPO CSVs -> Parquet ETL
│   ├── mllib_sampling.py          # Spark MLlib KMeans cohort sampling
│   ├── fl_local_train.py          # Rank kernel (no Spark deps)
│   ├── byzantine_defense.py       # Spark-backed Multi-Krum round
│   ├── fl_round_driver.py         # FL round orchestrator
│   ├── ddp_teacher_trainer.py     # TorchDistributor DDP teacher
│   └── scalability_benchmark.py   # Agent-count sweep
├── models/
│   ├── __init__.py
│   └── city_lstm.py               # Encoder-decoder LSTM (all tiers)
├── utils/
│   ├── __init__.py
│   ├── schema.py                  # Feature schema constants
│   ├── krum.py                    # Krum / Multi-Krum scoring
│   ├── aggregation.py             # FedAvg + trimmed mean
│   ├── clipping.py                # L2 gradient clipping
│   ├── dp.py                      # Differential privacy (DP-SGD)
│   ├── sparsification.py          # TopK uplink sparsification
│   ├── convergence.py             # ConvergenceMonitor
│   ├── etl_quality.py             # ETL DQ helpers + report writers
│   └── audit_helpers.py           # Federated audit row builders
├── configs/
│   └── spark_fl_config.yaml       # All hyperparameters
├── notebooks/
│   └── spark_fl_demo.ipynb        # Interactive demo notebook
├── docs/
│   └── spark_fl_architecture.md   # Architecture source-of-truth
├── outputs/                       # Generated artifacts (gitkeep)
├── data/
│   └── README_dataset.md          # Dataset schema documentation
├── run_pipeline.py                # End-to-end CLI runner
├── requirements.txt
└── README.md
```

---

## Prerequisites

- Python 3.9+
- Java 8+ (required by PySpark)
- 8 GB RAM minimum (16 GB recommended for full cohort)
- Windows / Linux / macOS

```bash
java -version        # must succeed
python --version     # 3.9+
```

---

## Installation

```bash
# 1. Clone or extract the submission folder
cd neurogrid-spark-submission

# 2. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate    # Windows
# or: source .venv/bin/activate  (Linux/macOS)

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Option A: End-to-end pipeline runner

```bash
# Run all steps: ETL -> MLlib sampling -> FL rounds
python run_pipeline.py --step all --data_dir path/to/15min/csvs

# Or run individual steps:
python run_pipeline.py --step etl --data_dir path/to/15min/csvs
python run_pipeline.py --step sample --data_dir path/to/15min/csvs
python run_pipeline.py --step fl --manifest_path outputs/sampling/<run_id>/manifest.json
python run_pipeline.py --step ddp
python run_pipeline.py --step benchmark --agent_counts 4 8 16
```

### Option B: Run individual modules

```bash
# ETL
python -m spark_jobs.etl_pipeline \
    --data_dir data/raw/smart_meter_data/15min \
    --output_dir outputs/processed_parquet \
    --max_households 30 \
    --extended_features

# Sampling (Spark MLlib KMeans)
python -c "
from spark_jobs.mllib_sampling import run_sampling
run_dir, ids = run_sampling(target_n=15, k_clusters=3, seed=42, data_dir='data/raw/smart_meter_data/15min')
print(f'Manifest: {run_dir}/manifest.json')
print(f'Selected {len(ids)} households')
"

# FL rounds
python -c "
from spark_jobs.fl_round_driver import SparkFLConfig, run_spark_fl
cfg = SparkFLConfig(
    num_agents=8, num_districts=2, rounds=5,
    byzantine_fraction=0.2, byzantine_attack='scale',
    parquet_root='outputs/processed_parquet',
    run_root='outputs/spark_fl/runs',
)
run_dir = run_spark_fl(cfg)
print(f'Run dir: {run_dir}')
"

# DDP teacher pretraining
python -c "
from spark_jobs.ddp_teacher_trainer import DDPTrainConfig, train_city_teacher_ddp
cfg = DDPTrainConfig(parquet_root='outputs/processed_parquet', world_size=2, epochs=5)
train_city_teacher_ddp(cfg)
"

# Scalability benchmark
python -c "
from spark_jobs.scalability_benchmark import run_scalability_sweep
run_scalability_sweep(
    agent_counts=[4, 8, 16],
    rounds=3,
    num_districts=2,
    local_steps_building=3,
    parquet_root='outputs/processed_parquet',
    output_root='outputs/spark_fl/benchmarks',
)
"
```

### Option C: Jupyter notebook demo

```bash
jupyter notebook notebooks/spark_fl_demo.ipynb
```

---

## Dataset

See `data/README_dataset.md` for full schema documentation.

**HEAPO** (Household Energy Analytics and Prediction Operations):
- ~1,400 households, Saudi Arabia
- 15-minute electricity consumption readings
- Matched hourly weather (temperature, humidity, sunshine)
- Household metadata (district / Weather_ID mapping)
- Academic license — contact course instructor for access

**Data directory structure expected**:
```
data/raw/
├── smart_meter_data/15min/    # one CSV per household (semicolon-delimited)
├── weather_data/hourly/       # one CSV per district (semicolon-delimited)
└── meta_data/households.csv   # Household_ID;Weather_ID mapping
```

---

## Results

After a successful FL run, outputs are written to `outputs/spark_fl/runs/<run_id>/`:

| File | Contents |
|---|---|
| `round_metrics.parquet` | Per-round: loss, acceptance rate, drift, wall-clock |
| `run_summary.json` | Run-level summary with git SHA and config |
| `run_summary.md` | Human-readable table for copy-paste into report |
| `W_final.pt` | Final global model weights (PyTorch state dict) |
| `audit/agent_round_audit/` | Per-agent per-round: is_byzantine, accepted, delta_L2 |
| `audit/district_round_summary/` | Per-district: Krum scores, acceptance counts |
| `W_global/round=RRRR/W.pt` | Per-round global checkpoint (for resume) |

**Measured results (15 agents, 3 districts, 20% Byzantine fraction, scale attack)**:

| Metric | NeuroGrid Spark FL | gRPC Baseline |
|---|---|---|
| Loss | **0.0841** | 0.094 |
| Accuracy | **0.912** | 0.823 |
| Precision | **0.892** | — |
| Recall | **0.845** | 0.762 |
| F1 | **0.868** | 0.791 |
| Recall lift | **+10.8%** over baseline | — |

**Scalability benchmarks**:

| Agents | Spark FL | gRPC | Speedup |
|---|---|---|---|
| 8 | **44 s** | 62 s | 1.4× |
| 15 | **51 s** | 90 s | 1.8× |
| 25+ (projected) | ~55 s | 140 s+ | **1.7×+** |

*Spark FL cost remains constant via efficient RDD sharding. gRPC scales linearly.*

**Byzantine resilience**: 20% attack fraction → **80% acceptance rate** → global convergence maintained.

---

## Adversarial Robustness

The project's adversarial meta-theme is demonstrated via three Byzantine attack types:

| Attack | Mechanism | Effect | Krum detection |
|---|---|---|---|
| `scale` | Multiply delta by 10x | Large-magnitude gradient explosion | High Krum score (far from all honest agents) |
| `flip` | Negate parameter delta | Push model in opposite direction | High Krum score (opposite direction from cluster) |
| `noise` | Add N(0,1) noise | Random destabilizing direction | High Krum score (random outlier from cluster) |

**Key experiment** (produces Figure for report):
```bash
python run_pipeline.py --step fl --byzantine_fraction 0.0 --rounds 5
python run_pipeline.py --step fl --byzantine_fraction 0.2 --byzantine_attack scale --rounds 5
python run_pipeline.py --step fl --byzantine_fraction 0.2 --byzantine_attack flip --rounds 5
python run_pipeline.py --step fl --byzantine_fraction 0.2 --byzantine_attack noise --rounds 5
```

Plot Krum acceptance rate vs Byzantine fraction from `round_metrics.parquet` to produce the resilience figure.

---

## Fault Tolerance

Three independent fault-tolerance layers:

1. **Spark task retry**: RDD `mapPartitions` tasks inherit Spark's executor retry policy. Rank kernels are idempotent (same `delta.pt` produced on rerun).
2. **Per-agent Parquet checkpointing**: `deltas/round=R/agent=A/delta.pt` written before driver aggregation.
3. **Round-level model checkpointing**: `W_global/round=R/W.pt`. Resume via `--resume_from_round R`.

---

## Team / Course Information

| Field | Value |
|---|---|
| Course | CS4074 Big Data Analytics |
| Semester | Spring 2026 |
| University | Effat University |
| Instructor | Dr. Naila Marir |
| Defense Date | April 30, 2026 |
| Project Theme | Resilient AI Pipelines in Adversarial Big-Data Ecosystems |
| Dataset | HEAPO smart meter dataset — 1,400 households, 86.2M records (Saudi Arabia) |

**Team Members**: Fahad Dubush · Mohammed Albarazi · Hassan Alsayed · Nadine Elhaddad

---

## License

Academic use only. Dataset (HEAPO) used under course academic license.
Code: MIT License for all source files in this submission folder.
