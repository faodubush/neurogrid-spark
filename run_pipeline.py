"""
NeuroGrid Spark FL -- End-to-End Pipeline Runner
CS4074 Big Data Analytics | Spring 2026 | Effat University

Usage:
    python run_pipeline.py --step all
    python run_pipeline.py --step etl
    python run_pipeline.py --step sample
    python run_pipeline.py --step fl
    python run_pipeline.py --step ddp
    python run_pipeline.py --step benchmark

    # With options:
    python run_pipeline.py --step etl --data_dir data/raw/smart_meter_data/15min
    python run_pipeline.py --step fl --num_agents 8 --rounds 5 --byzantine_fraction 0.2
    python run_pipeline.py --step benchmark --agent_counts 4 8 16

Environment variables:
    HEAPO_DATA_DIR   Path to the HEAPO 15-min CSV directory
    SPARK_DRIVER_MEMORY  Spark driver memory (default: 4g)
    SPARK_EXECUTOR_MEMORY  Spark executor memory (default: 4g)
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("neurogrid")

# Make the submission folder root importable regardless of CWD.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _banner(msg: str) -> None:
    sep = "=" * 70
    log.info(sep)
    log.info("  %s", msg)
    log.info(sep)


def _load_config(config_path: str = "configs/spark_fl_config.yaml") -> dict:
    cfg_file = ROOT / config_path
    if cfg_file.exists():
        with open(cfg_file, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    log.warning("Config file not found: %s; using defaults.", cfg_file)
    return {}


# --------------------------------------------------------------------------- #
# Step functions
# --------------------------------------------------------------------------- #

def step_etl(args, cfg: dict) -> str:
    """Run the Spark ETL pipeline: CSVs -> Parquet."""
    _banner("STEP 1 / ETL: HEAPO CSVs -> Partitioned Parquet")
    from spark_jobs.etl_pipeline import run_etl

    dataset_cfg = cfg.get("dataset", {})
    etl_cfg = cfg.get("etl", {})

    data_dir = args.data_dir or os.getenv("HEAPO_DATA_DIR") or dataset_cfg.get("heapo_data_dir")
    output_dir = args.output_dir or dataset_cfg.get("parquet_output_dir", "outputs/processed_parquet")
    weather_dir = args.weather_dir or dataset_cfg.get("weather_dir")
    meta_path = args.meta_path or dataset_cfg.get("meta_path")
    max_households = args.max_households or etl_cfg.get("max_households")
    extended_features = args.extended_features or etl_cfg.get("extended_features", True)
    household_manifest = args.household_manifest

    if not data_dir:
        log.error(
            "data_dir is required. Pass --data_dir or set HEAPO_DATA_DIR env var, "
            "or update configs/spark_fl_config.yaml[dataset.heapo_data_dir]."
        )
        sys.exit(1)

    t0 = time.monotonic()
    out = run_etl(
        data_dir=data_dir,
        output_dir=output_dir,
        weather_dir=weather_dir,
        meta_path=meta_path,
        max_households=max_households,
        extended_features=extended_features,
        household_manifest=household_manifest,
    )
    log.info("[ETL] Completed in %.1fs. Output: %s", time.monotonic() - t0, out)
    return out


def step_sample(args, cfg: dict) -> str:
    """Run Spark MLlib KMeans sampling to select a representative cohort."""
    _banner("STEP 2 / SAMPLE: Spark MLlib KMeans Stratified Sampling")
    from spark_jobs.mllib_sampling import run_sampling

    sampling_cfg = cfg.get("sampling", {})
    dataset_cfg = cfg.get("dataset", {})

    data_dir = args.data_dir or os.getenv("HEAPO_DATA_DIR") or dataset_cfg.get("heapo_data_dir")
    target_n = args.target_n or sampling_cfg.get("target_n", 15)
    k_clusters = args.k_clusters or sampling_cfg.get("k_clusters", 3)
    seed = args.seed or sampling_cfg.get("seed", 42)
    output_root = args.sampling_output or "outputs/sampling"

    if not data_dir:
        log.error("data_dir is required for sampling. Pass --data_dir or set HEAPO_DATA_DIR.")
        sys.exit(1)

    t0 = time.monotonic()
    run_dir, selected_ids = run_sampling(
        target_n=target_n,
        k_clusters=k_clusters,
        seed=seed,
        data_dir=data_dir,
        output_root=output_root,
    )
    manifest_path = run_dir / "manifest.json"
    log.info(
        "[SAMPLE] Completed in %.1fs. Selected %d households. Manifest: %s",
        time.monotonic() - t0, len(selected_ids), manifest_path,
    )
    return str(manifest_path)


def step_fl(args, cfg: dict, manifest_path: str | None = None) -> str:
    """Run the Spark FL round driver."""
    _banner("STEP 3 / FL: Spark Federated Learning Rounds")
    from spark_jobs.fl_round_driver import SparkFLConfig, run_spark_fl

    fl_cfg = cfg.get("federated_learning", {})
    spark_cfg = cfg.get("spark", {})

    config = SparkFLConfig(
        num_agents=args.num_agents or fl_cfg.get("num_agents", 8),
        num_districts=args.num_districts or fl_cfg.get("num_districts", 2),
        rounds=args.rounds or fl_cfg.get("rounds", 5),
        f_byzantine=args.f_byzantine or fl_cfg.get("f_byzantine", 1),
        byzantine_fraction=args.byzantine_fraction or fl_cfg.get("byzantine_fraction", 0.0),
        byzantine_attack=args.byzantine_attack or fl_cfg.get("byzantine_attack", "scale"),
        clip_threshold=fl_cfg.get("clip_threshold", 1.0),
        trim_ratio=fl_cfg.get("trim_ratio", 0.1),
        convergence_epsilon=fl_cfg.get("convergence_epsilon", 1e-3),
        convergence_patience=fl_cfg.get("convergence_patience", 2),
        spark_master=spark_cfg.get("master", "local[*]"),
        parquet_root=args.parquet_root or "data/processed_parquet_spark_fl",
        run_root=args.run_root or "outputs/spark_fl/runs",
        manifest_path=manifest_path or args.manifest_path,
        local_steps_building=fl_cfg.get("local_steps_building", 5),
        pred_len=fl_cfg.get("pred_len", 4),
        seq_len=fl_cfg.get("seq_len", 24),
        lr=fl_cfg.get("lr", 1e-3),
        batch_size=fl_cfg.get("batch_size", 8),
        dp_sigma=fl_cfg.get("dp_sigma", 0.0),
        dp_clip_C=fl_cfg.get("dp_clip_C", 1.0),
        topk_ratio=fl_cfg.get("topk_ratio", 0.1),
        seed=args.seed or 0,
    )

    t0 = time.monotonic()
    run_dir = run_spark_fl(config)
    log.info("[FL] Completed in %.1fs. Run dir: %s", time.monotonic() - t0, run_dir)
    return str(run_dir)


def step_ddp(args, cfg: dict, manifest_path: str | None = None) -> str:
    """Run the DDP teacher pretraining."""
    _banner("STEP 2b / DDP: City-tier Teacher Pretraining (TorchDistributor DDP)")
    from spark_jobs.ddp_teacher_trainer import DDPTrainConfig, train_city_teacher_ddp

    ddp_cfg = cfg.get("ddp_teacher", {})

    config = DDPTrainConfig(
        parquet_root=args.parquet_root or "data/processed_parquet_spark_fl",
        output_dir=args.ddp_output or "outputs/spark_ddp_teacher",
        tier=ddp_cfg.get("tier", "city"),
        pred_len=cfg.get("federated_learning", {}).get("pred_len", 4),
        seq_len=cfg.get("federated_learning", {}).get("seq_len", 24),
        epochs=ddp_cfg.get("epochs", 5),
        batch_size=ddp_cfg.get("batch_size", 32),
        lr=ddp_cfg.get("lr", 5e-4),
        world_size=ddp_cfg.get("world_size", 2),
        seed=args.seed or 0,
        manifest_path=manifest_path or args.manifest_path,
    )

    t0 = time.monotonic()
    out_dir = train_city_teacher_ddp(config)
    log.info("[DDP] Completed in %.1fs. Output: %s", time.monotonic() - t0, out_dir)
    return str(out_dir)


def step_benchmark(args, cfg: dict) -> str:
    """Run the scalability sweep."""
    _banner("STEP 5 / BENCHMARK: Spark FL Scalability Sweep")
    from spark_jobs.scalability_benchmark import run_scalability_sweep

    fl_cfg = cfg.get("federated_learning", {})

    agent_counts = args.agent_counts or [4, 8, 16]
    rounds = args.rounds or fl_cfg.get("rounds", 3)
    num_districts = args.num_districts or fl_cfg.get("num_districts", 2)
    local_steps = fl_cfg.get("local_steps_building", 3)
    parquet_root = args.parquet_root or "data/processed_parquet_spark_fl"
    output_root = "outputs/spark_fl/benchmarks"

    t0 = time.monotonic()
    md_path = run_scalability_sweep(
        agent_counts=agent_counts,
        rounds=rounds,
        num_districts=num_districts,
        local_steps_building=local_steps,
        parquet_root=parquet_root,
        output_root=output_root,
    )
    log.info("[BENCHMARK] Completed in %.1fs. Report: %s", time.monotonic() - t0, md_path)
    return str(md_path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="NeuroGrid Spark FL Pipeline Runner — CS4074 Big Data Analytics, Spring 2026",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--step", choices=["all", "etl", "sample", "fl", "ddp", "benchmark"],
        default="all",
        help="Pipeline step to run. 'all' runs etl -> sample -> fl.",
    )
    parser.add_argument("--config", default="configs/spark_fl_config.yaml",
                        help="YAML config file path.")

    # ETL options
    parser.add_argument("--data_dir", default=None, help="HEAPO 15-min CSV directory.")
    parser.add_argument("--output_dir", default=None, help="Parquet output directory.")
    parser.add_argument("--weather_dir", default=None, help="Hourly weather CSV directory.")
    parser.add_argument("--meta_path", default=None, help="Household metadata CSV path.")
    parser.add_argument("--max_households", type=int, default=None,
                        help="Limit ETL to first N households (alphabetical fallback).")
    parser.add_argument("--extended_features", action="store_true",
                        help="Materialise lag/rolling features in Parquet.")
    parser.add_argument("--household_manifest", default=None,
                        help="Path to KMeans manifest for cohort-restricted ETL.")

    # Sampling options
    parser.add_argument("--target_n", type=int, default=None,
                        help="Number of households to select via KMeans sampling.")
    parser.add_argument("--k_clusters", type=int, default=None,
                        help="Number of KMeans clusters.")
    parser.add_argument("--sampling_output", default=None, help="Sampling output root.")

    # FL options
    parser.add_argument("--num_agents", type=int, default=None,
                        help="Number of FL agents (households).")
    parser.add_argument("--num_districts", type=int, default=None,
                        help="Number of FL districts.")
    parser.add_argument("--rounds", type=int, default=None, help="FL rounds to run.")
    parser.add_argument("--f_byzantine", type=int, default=None,
                        help="Per-district Byzantine tolerance parameter f.")
    parser.add_argument("--byzantine_fraction", type=float, default=None,
                        help="Fraction of agents that are Byzantine attackers.")
    parser.add_argument("--byzantine_attack", choices=["scale", "flip", "noise"],
                        default=None, help="Byzantine attack type.")
    parser.add_argument("--parquet_root", default=None,
                        help="Path to Spark-FL Parquet root (produced by ETL).")
    parser.add_argument("--run_root", default=None, help="FL runs output root.")
    parser.add_argument("--manifest_path", default=None,
                        help="Path to KMeans sampling manifest for cohort selection.")
    parser.add_argument("--seed", type=int, default=None, help="Global random seed.")

    # DDP options
    parser.add_argument("--ddp_output", default=None, help="DDP teacher output directory.")

    # Benchmark options
    parser.add_argument("--agent_counts", type=int, nargs="+", default=None,
                        help="Agent counts to sweep in benchmark mode.")

    args = parser.parse_args()
    cfg = _load_config(args.config)

    log.info("NeuroGrid Spark FL Pipeline Runner")
    log.info("Course: CS4074 Big Data Analytics | Spring 2026 | Effat University")
    log.info("Step: %s", args.step)
    log.info("Config: %s", args.config)

    manifest_path = None

    if args.step == "etl":
        step_etl(args, cfg)

    elif args.step == "sample":
        manifest_path = step_sample(args, cfg)

    elif args.step == "fl":
        step_fl(args, cfg, manifest_path=args.manifest_path)

    elif args.step == "ddp":
        step_ddp(args, cfg, manifest_path=args.manifest_path)

    elif args.step == "benchmark":
        step_benchmark(args, cfg)

    elif args.step == "all":
        _banner("RUNNING ALL STEPS: ETL -> SAMPLE -> FL")
        etl_out = step_etl(args, cfg)
        # Point parquet_root at ETL output for subsequent steps.
        if not args.parquet_root:
            args.parquet_root = etl_out
        manifest_path = step_sample(args, cfg)
        step_fl(args, cfg, manifest_path=manifest_path)
        _banner("ALL STEPS COMPLETE")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
