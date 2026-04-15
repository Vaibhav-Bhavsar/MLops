import argparse
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file):
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers = [
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


def write_metrics(output_path, payload):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_config(config_path):
    try:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        raise RuntimeError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise RuntimeError(f"Invalid YAML in config: {e}")

    required = {"seed", "window", "version"}
    missing = required - set(cfg.keys())
    if missing:
        raise RuntimeError(f"Config missing required fields: {missing}")

    if not isinstance(cfg["seed"], int):
        raise RuntimeError("Config field 'seed' must be an integer")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise RuntimeError("Config field 'window' must be a positive integer")
    if not isinstance(cfg["version"], str):
        raise RuntimeError("Config field 'version' must be a string")

    return cfg


def load_dataset(input_path):
    try:
        # handle rows quoted as a whole (like "col1,col2,col3")
        df = pd.read_csv(input_path, quoting=0)
    except FileNotFoundError:
        raise RuntimeError(f"Input file not found: {input_path}")
    except Exception as e:
        raise RuntimeError(f"Could not read CSV: {e}")

    if df.empty:
        raise RuntimeError("Input CSV is empty")

    # if the entire row was wrapped in quotes, all data ends up in one column
    if len(df.columns) == 1 and "," in df.columns[0]:
        from io import StringIO
        raw = open(input_path).read()
        # strip outer quotes from each line
        lines = []
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith('"') and line.endswith('"'):
                line = line[1:-1]
            lines.append(line)
        df = pd.read_csv(StringIO("\n".join(lines)))

    if "close" not in df.columns:
        raise RuntimeError(f"Required column 'close' not found. Columns present: {list(df.columns)}")

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    if df["close"].isna().all():
        raise RuntimeError("Column 'close' contains no valid numeric values")

    return df


def main():
    parser = argparse.ArgumentParser(description="MLOps batch signal job")
    parser.add_argument("--input",   required=True, help="Path to input CSV")
    parser.add_argument("--config",  required=True, help="Path to config YAML")
    parser.add_argument("--output",  required=True, help="Path for metrics JSON output")
    parser.add_argument("--log-file", required=True, help="Path for log file")
    args = parser.parse_args()

    setup_logging(args.log_file)
    log = logging.getLogger(__name__)

    start_time = time.time()
    log.info("=== Job started ===")

    version = "unknown"

    try:
        # 1. load + validate config
        log.info(f"Loading config from: {args.config}")
        cfg = load_config(args.config)
        version = cfg["version"]
        seed   = cfg["seed"]
        window = cfg["window"]
        log.info(f"Config loaded — version={version}, seed={seed}, window={window}")

        # set seed for reproducibility
        np.random.seed(seed)
        log.info(f"NumPy random seed set to {seed}")

        # 2. load + validate dataset
        log.info(f"Loading dataset from: {args.input}")
        df = load_dataset(args.input)
        log.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")

        # 3. rolling mean
        log.info(f"Computing rolling mean with window={window}")
        df["rolling_mean"] = df["close"].rolling(window=window).mean()
        # first (window-1) rows will be NaN — excluded from signal computation
        valid = df.dropna(subset=["rolling_mean"]).copy()
        log.info(f"Rows with valid rolling mean: {len(valid)} (excluded first {window - 1} rows)")

        # 4. signal generation
        log.info("Generating binary signal (1 if close > rolling_mean, else 0)")
        valid["signal"] = (valid["close"] > valid["rolling_mean"]).astype(int)
        signal_rate = float(valid["signal"].mean())
        rows_processed = len(valid)
        log.info(f"Signal computed — rows_processed={rows_processed}, signal_rate={signal_rate:.4f}")

        # 5. metrics + timing
        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        write_metrics(args.output, metrics)
        log.info(f"Metrics written to: {args.output}")
        log.info(f"Final metrics: {json.dumps(metrics)}")
        log.info(f"=== Job finished successfully — latency={latency_ms}ms ===")

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        latency_ms = int((time.time() - start_time) * 1000)
        log.error(f"Job failed: {exc}", exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
        }
        try:
            write_metrics(args.output, error_metrics)
            log.info(f"Error metrics written to: {args.output}")
        except Exception as write_exc:
            log.error(f"Could not write error metrics: {write_exc}")

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
