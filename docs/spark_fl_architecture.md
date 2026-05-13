# Spark + TorchDistributor Federated-Learning Path

This document is the architectural source-of-truth for the Spark FL implementation
in this submission folder. It is the primary reference for the report's section 4
(Data Pipeline Architecture) and section 5 (Methodology). Read it before defending
the design in the oral exam — every claim here is backed by a specific file and
function.

## 1. Why two paths?

| Concern | gRPC path | Spark FL path |
|---|---|---|
| Topology shape | 1 City + K District + N Building processes | Driver + N rank processes |
| Transport | gRPC bidirectional streams | Spark broadcast + Parquet |
| Tick semantics | continuous, time-driven | discrete FL rounds |
| Failure handling | manual restart per process | Spark task retry + per-delta_theta Parquet checkpoint |
| Cluster portability | single host | `local[*]` -> `spark-submit` zero code change |
| Best for | realtime/online demo, paper-faithful simulation | scalability benchmarking, batch-mode training, defendable Big-Data story |

Neither path subsumes the other. The gRPC path stays load-bearing for the
ISMC paper's online tick-driven semantics; the Spark FL path is the answer to
the CS4074 rubric's *"distributed ML, Spark, fault tolerance, scalability"*
column.

## 2. End-to-end dataflow

```
       (1) raw HEAPO CSVs                     data/raw/...
              |
              v  python spark_jobs/etl_pipeline.py
       (2) Spark ETL (validation + DQ)        outputs/processed_parquet/
              |      partitionBy(Weather_ID, Household_ID)
              |
              v  python run_pipeline.py --step sample
       (2b) Spark MLlib KMeans cohort         outputs/sampling/<run_id>/manifest.json
              |      cluster-stratified, generalization-friendly
              |      (cluster IDs reused for district assignment)
              |
              v  python run_pipeline.py --step ddp   (optional)
       (3) DDP teacher pretraining            outputs/spark_ddp_teacher/
              |      TorchDistributor + DistributedDataParallel + all_reduce
              |      trains on the cluster-stratified slice from (2b)
              |
              v  python run_pipeline.py --step fl
       (4) Spark FL rounds                    outputs/spark_fl/runs/<run_id>/
              |
              |   Per round R:
              |   +- driver writes W_R*  -> W_global/round=R/W.pt
              |   +- TorchDistributor.run(local_train_fn, num_processes=N)
              |   |     each rank reads its Parquet shard,
              |   |     runs local SGD, persists deltas/round=R/agent=*/delta.pt
              |   +- driver groupBy(district_id) -> Multi-Krum + trimmed mean
              |   +- city-level FedAvg over surviving district summaries
              |   +- ConvergenceMonitor: stop if ||delta_W*|| < epsilon for K rounds
              |   +- persist round_metrics.parquet (lineage + perf)
              |
              v  python run_pipeline.py --step benchmark
       (5) Scalability sweep                  outputs/spark_fl/benchmarks/<run_id>/
                     scalability_results.{parquet, md}
```

## 3. TorchDistributor: two distinct, honest usages

The project uses TorchDistributor **twice**, in two different modes. This is
deliberate and is the strongest defensibility point of the design:

### 3a. Native DDP mode — ddp_teacher_trainer.py

Conventional TorchDistributor usage. Each rank wraps the same model in
`torch.nn.parallel.DistributedDataParallel`, gradients are synchronously
all-reduced (`backend="gloo"` so it runs CPU-only on a laptop), and a single
optimizer step advances all ranks together. The teacher model produced here
can warm-start the FL rounds.

**What this demonstrates**: textbook scalable distributed SGD on Spark, the
"Distributed ML with Spark MLlib" rubric tick.

### 3b. Rank-isolated mode — fl_round_driver.py / fl_local_train.py

TorchDistributor is used **as a Spark-aware torch process spawner only**. We
do *not* call `torch.distributed.init_process_group` and we do *not* wrap the
model in DDP. Each rank trains an isolated copy of the global model on its
own household Parquet shard for `local_steps_building` SGD steps, then emits
its parameter delta. Aggregation is Multi-Krum + trimmed mean on the driver.

**Why this is honest**: TorchDistributor's contract is "spawn N torch
processes with Spark scheduling". DDP and `all_reduce` are tools you can use
*inside* those processes -- but the contract does not require it. FL semantics
explicitly forbid mid-training synchronization between agents (otherwise it's
just data-parallel SGD with extra steps), so we use TorchDistributor for what
it natively provides -- the spawning -- and not for what would compromise FL
isolation.

**What this demonstrates**: novel use of Spark+Torch integration to
parallelize a non-DDP training pattern with full audit trails. Rubric tick
for both "Distributed ML" and "Innovation & Creativity".

## 4. Adversarial story (rubric meta-theme)

Project meta-theme: *Resilient AI Pipelines in Adversarial Big-Data Ecosystems*.
Our adversarial dimension is **Pipeline Manipulation via malicious agents**:

* `--byzantine_fraction f` designates `floor(f*N)` ranks as attackers
* `--byzantine_attack {scale, flip, noise}` selects the attack
  - `scale`: 10x magnitude amplification (classic gradient-explosion attack)
  - `flip`: negate the parameter delta (push opposite of honest direction)
  - `noise`: add unit-variance Gaussian (random destabilizing direction)
* The defender (Multi-Krum) runs identically to the gRPC path
* `audit/agent_round_audit/` records `is_byzantine` and `accepted` per agent
  per round, so the resilience plot is directly available from Parquet

Plot to produce in section 5 of the report: **Krum acceptance rate (y) vs Byzantine
fraction (x), broken out by attack type**.

## 5. Fault tolerance

Three layers, each independently defendable:

1. **Spark task retry**: TorchDistributor inherits Spark's executor retry
   policy. If a rank crashes, Spark reschedules it. The kernel is idempotent
   -- rerunning round R produces the same `delta.pt` files.
2. **Per-delta_theta Parquet checkpointing**: every rank writes its `delta.pt` to disk
   *before* the driver aggregates. If aggregation crashes, the deltas are
   still on disk and `--resume_from_round R` will pick up cleanly.
3. **Round-level checkpointing**: `W_global/round=R/W.pt` is written before
   each round. Any earlier-round W can be recovered without rerunning.

## 6. Reproducibility

Every round persists, in `round_metrics.parquet`:

* `git_sha` -- git HEAD at run start
* `w_global_sha256` -- content hash of the W* checkpoint the ranks read
* `manifest_sha256` -- content hash of the rank-to-agent assignment
* `byzantine_ranks_n`, `byzantine_attack` -- adversarial config
* All hyperparameters via `run_summary.json[config]`

Identical inputs -> identical SHAs -> bit-for-bit reproducible W*.

## 7. Performance benchmarking at scale

`python run_pipeline.py --step benchmark --agent_counts 16 64 256`

Sweeps agent count, runs each configuration end-to-end, captures wall-clock
distributions and Krum acceptance rates. Output is both Parquet (machine
readable) and Markdown (drops straight into the report).

What we measure honestly:
* `wallclock_total_observed_s` -- wall-clock around the entire driver call
* `wallclock_p50_s`, `wallclock_p95_s` -- per-round latency distribution
* `rounds_per_sec` -- actually-executed rounds / wall-clock (not planned)
* `krum_acceptance_rate_final` -- defender behavior at the last round
* `loss_last_mean_final` -- convergence sanity check

What we do not synthesize: every failed run is reported with
`status="failed"` and the exception, never silently dropped.

## 8. File map

| Concern | File |
|---|---|
| Rank kernel (no Spark deps) | `spark_jobs/fl_local_train.py` |
| Round driver (Spark + driver-side aggregation) | `spark_jobs/fl_round_driver.py` |
| DDP teacher pretraining | `spark_jobs/ddp_teacher_trainer.py` |
| Scalability sweep | `spark_jobs/scalability_benchmark.py` |
| ETL pipeline | `spark_jobs/etl_pipeline.py` |
| MLlib KMeans sampling | `spark_jobs/mllib_sampling.py` |
| Byzantine defense (Spark-backed) | `spark_jobs/byzantine_defense.py` |
| Aggregation primitives | `utils/{krum,aggregation,clipping}.py` |
| DP + sparsification | `utils/{dp,sparsification}.py` |
| Convergence monitor | `utils/convergence.py` |
| Feature schema | `utils/schema.py` |
| ETL quality helpers | `utils/etl_quality.py` |
| CityLSTM model | `models/city_lstm.py` |
| End-to-end runner | `run_pipeline.py` |

## 9. Q&A -- anticipated questions

**Q: Why isn't the FL aggregation done in Spark instead of on the driver?**
The aggregation operates on parameter tensors with O(10^5-10^6) coordinates per
agent. Spark DataFrames are columnar and shine for row-shaped data; trying to
shuffle million-element float arrays through a SQL plan would be both slow
and memory-thrashing. Krum is also inherently O(N^2) in agent count -- fine on
the driver for cohorts up to a few thousand, which is the entire HEAPO scale.
Spark earns its keep at the *cohort level* (per-district groupBy as the
control plane, audit Parquet writes), not the *tensor level*.

**Q: Local mode is not a real cluster -- how do we know this scales?**
The TorchDistributor + Spark code path is identical between `local[*]` and a
real `spark-submit` to a standalone/YARN/k8s cluster -- only the master URL
changes. We commit to demonstrating only `local[*]` for the demo, but the
benchmark sweep at `num_agents=256` with multiple TorchDistributor processes
exercises the same scheduling pressures the cluster would.

**Q: Spark MLlib doesn't appear in the FL path itself -- where is it?**
Spark MLlib's KMeans drives `mllib_sampling.py` which produces the
cluster-stratified household manifest used to ensure FL train/val/test splits
don't leak across the cohort. That is a foundational correctness requirement
for the FL evaluation, not decoration.

**Q: The DDP trainer uses `gloo` not `nccl`. Isn't that inferior?**
`nccl` requires NVIDIA GPUs and is the right choice on a real cluster.
`gloo` is the standard CPU backend and runs everywhere, including the demo
laptop. The DDP semantics (`all_reduce` of gradients, sync barrier per
optimizer step) are identical between backends -- only the wire protocol
differs. Switching to `nccl` for a GPU demo is one config line.
