# MLOps Batch Signal Job

A minimal MLOps-style batch pipeline that loads OHLCV data, computes a rolling mean on `close`, generates a binary trading signal, and outputs structured metrics.

---

## Files

```
run.py           main pipeline script
config.yaml      job configuration
data.csv         input OHLCV dataset (10,000 rows)
requirements.txt python dependencies
Dockerfile       container definition
metrics.json     sample output from a successful run
run.log          sample log from a successful run
```

---

## Local run

**Requirements:** Python 3.9+

```bash
pip install -r requirements.txt

python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

The final metrics JSON is printed to stdout and written to `metrics.json`. Logs go to both `run.log` and stdout.

---

## Docker build & run

```bash
docker build -t mlops-task .

docker run --rm mlops-task
```

- Exit code `0` on success, non-zero on failure.
- `metrics.json` and `run.log` are written inside the container.
- Final metrics JSON is printed to stdout.

---

## Config reference (`config.yaml`)

| Field     | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility |
| `window`  | int    | Rolling mean window size             |
| `version` | string | Pipeline version tag                 |

---

## Signal logic

- Rolling mean computed on `close` using the configured `window`.
- First `window - 1` rows have no valid rolling mean (NaN) and are excluded from signal computation.
- `signal = 1` if `close > rolling_mean`, else `signal = 0`.
- `signal_rate = mean(signal)` across all valid rows.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 44,
  "seed": 42,
  "status": "success"
}
```

> `rows_processed` is 9996 (not 10000) because the first 4 rows are excluded — they lack a complete rolling window of size 5.

---

## Error output format

If the job fails for any reason (bad config, missing file, invalid CSV), it still writes `metrics.json`:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

---

## Reproducibility

Running with the same `config.yaml` will always produce identical outputs. The seed is applied via `numpy.random.seed(seed)` at startup.
