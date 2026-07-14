#!/usr/bin/env python3
"""
run.py - Minimal MLOps-style batch job.

Loads a YAML config, reads an OHLCV CSV dataset, computes a rolling mean on
`close`, derives a binary trading signal (close > rolling_mean), and writes
structured metrics (metrics.json) plus detailed logs (run.log).

Usage:
    python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log

Exit codes:
    0 - success
    1 - failure (validation error, missing file, malformed data, etc.)
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REQUIRED_CONFIG_FIELDS = ("seed", "window", "version")
REQUIRED_COLUMN = "close"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Deterministic batch job: rolling-mean signal generator."
    )
    parser.add_argument("--input", required=True, help="Path to input OHLCV CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to write log file")
    return parser.parse_args()


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()  # avoid duplicate handlers on re-invocation

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.DEBUG)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    stream_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


class JobError(Exception):
    """Raised for any validation / processing error that should abort the job cleanly."""


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise JobError(f"Config file not found: {config_path}")
    if path.stat().st_size == 0:
        raise JobError(f"Config file is empty: {config_path}")

    try:
        with open(path, "r") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise JobError(f"Invalid YAML in config file: {e}")

    if not isinstance(config, dict):
        raise JobError("Config file must contain a YAML mapping (key: value pairs)")

    missing = [field for field in REQUIRED_CONFIG_FIELDS if field not in config]
    if missing:
        raise JobError(f"Config missing required field(s): {', '.join(missing)}")

    seed, window, version = config["seed"], config["window"], config["version"]

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise JobError(f"Config field 'seed' must be an integer, got: {seed!r}")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise JobError(f"Config field 'window' must be a positive integer, got: {window!r}")
    if not isinstance(version, str) or not version:
        raise JobError(f"Config field 'version' must be a non-empty string, got: {version!r}")

    logger.info(f"Config loaded + validated: seed={seed}, window={window}, version={version}")
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise JobError(f"Input file not found: {input_path}")
    if path.stat().st_size == 0:
        raise JobError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise JobError(f"Input file has no parseable data: {input_path}")
    except pd.errors.ParserError as e:
        raise JobError(f"Invalid CSV format in input file: {e}")
    except Exception as e:
        raise JobError(f"Failed to read input file: {e}")

    if df.empty:
        raise JobError(f"Input file contains no rows: {input_path}")

    if REQUIRED_COLUMN not in df.columns:
        raise JobError(
            f"Required column '{REQUIRED_COLUMN}' not found. "
            f"Columns present: {list(df.columns)}"
        )

    if not pd.api.types.is_numeric_dtype(df[REQUIRED_COLUMN]):
        try:
            df[REQUIRED_COLUMN] = pd.to_numeric(df[REQUIRED_COLUMN])
        except (ValueError, TypeError) as e:
            raise JobError(f"Column '{REQUIRED_COLUMN}' contains non-numeric values: {e}")

    if df[REQUIRED_COLUMN].isna().all():
        raise JobError(f"Column '{REQUIRED_COLUMN}' contains no valid numeric values")

    logger.info(f"Rows loaded: {len(df)} from {input_path}")
    return df


def compute_rolling_signal(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    """
    Compute rolling mean of `close` over `window` periods and derive a binary
    signal. The first (window - 1) rows will have NaN rolling means (standard
    pandas behavior, min_periods=window) and are excluded from signal_rate
    computation for consistency and determinism.
    """
    logger.info(f"Computing rolling mean on 'close' with window={window}")
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    logger.info("Generating binary signal (1 if close > rolling_mean else 0)")
    df["signal"] = np.where(df["close"] > df["rolling_mean"], 1, 0)
    # Rows where rolling_mean is NaN (insufficient history) have no valid signal.
    df.loc[df["rolling_mean"].isna(), "signal"] = np.nan

    return df


def compute_metrics(df: pd.DataFrame, config: dict, latency_ms: int) -> dict:
    valid_signals = df["signal"].dropna()
    signal_rate = float(valid_signals.mean()) if len(valid_signals) > 0 else 0.0

    return {
        "version": config["version"],
        "rows_processed": int(len(df)),
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": int(latency_ms),
        "seed": int(config["seed"]),
        "status": "success",
    }


def write_metrics(metrics: dict, output_path: str, logger: logging.Logger):
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics written to {output_path}")


def write_error_metrics(error_message: str, output_path: str, version: str = "v1"):
    error_metrics = {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }
    with open(output_path, "w") as f:
        json.dump(error_metrics, f, indent=2)
    return error_metrics


def main():
    args = parse_args()
    logger = setup_logging(args.log_file)

    start_time = time.perf_counter()
    logger.info("=" * 60)
    logger.info("Job start")
    logger.info(
        f"Args: input={args.input}, config={args.config}, "
        f"output={args.output}, log_file={args.log_file}"
    )

    # Best-effort version for error payloads if config hasn't loaded yet
    fallback_version = "v1"

    try:
        config = load_config(args.config, logger)
        fallback_version = config.get("version", fallback_version)

        # Set seed for determinism (numpy + Python random, in case either is used downstream)
        np.random.seed(config["seed"])
        logger.info(f"Random seed set to {config['seed']}")

        df = load_dataset(args.input, logger)
        df = compute_rolling_signal(df, config["window"], logger)

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        metrics = compute_metrics(df, config, elapsed_ms)

        logger.info(
            f"Metrics summary: rows_processed={metrics['rows_processed']}, "
            f"signal_rate={metrics['value']}, latency_ms={metrics['latency_ms']}"
        )

        write_metrics(metrics, args.output, logger)
        logger.info("Job end | status=success")
        logger.info("=" * 60)

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except JobError as e:
        logger.error(f"Validation/processing error: {e}")
        error_metrics = write_error_metrics(str(e), args.output, fallback_version)
        logger.info("Job end | status=error")
        logger.info("=" * 60)
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)

    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        error_metrics = write_error_metrics(f"Unexpected error: {e}", args.output, fallback_version)
        logger.info("Job end | status=error")
        logger.info("=" * 60)
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
