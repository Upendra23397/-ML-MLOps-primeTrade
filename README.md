# MLOps Task 0 — Batch Signal Job

A minimal, reproducible batch job that reads OHLCV data, computes a rolling
mean on `close`, derives a binary trading signal, and writes structured
metrics and logs. Built for the MetaStackerBandit internship technical
assessment.

## What it does

1. Loads and validates `config.yaml` (`seed`, `window`, `version`)
2. Sets the random seed (`numpy.random.seed(seed)`) for determinism
3. Loads and validates `data.csv` (must contain a `close` column)
4. Computes a rolling mean of `close` over `window` periods
   (`min_periods=window`, so the first `window - 1` rows have no rolling
   mean and are excluded from the signal / signal_rate calculation — this
   keeps the metric deterministic and avoids fabricating signal on
   insufficient history)
5. Derives `signal = 1 if close > rolling_mean else 0`
6. Writes `metrics.json` (machine-readable) and `run.log` (human-readable)
7. Prints the final metrics JSON to stdout and exits `0` on success, `1` on
   any error

## Note on `data.csv`

The dataset provided in the assessment was linked via Google Sheets, which
wasn't reachable from this environment. The `data.csv` included here is a
synthetically generated 10,000-row OHLCV dataset (deterministic random walk,
seed 42) with the same shape/columns (`timestamp, open, high, low, close,
volume`) that the job expects. Swap in the real `data.csv` and the pipeline
works identically — only `close` is used.

## Repo contents

```
run.py            # main batch job
config.yaml        # seed / window / version
data.csv            # sample OHLCV dataset (10,000 rows)
requirements.txt   # pinned Python deps
Dockerfile          # container build
README.md           # this file
metrics.json         # sample output from a successful run
run.log              # sample log from a successful run
```

## Local run

Requires Python 3.9+.

```bash
pip install -r requirements.txt

python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

No paths are hard-coded — all four arguments are required and read at
runtime. You can point `--input`/`--config` at any file and `--output`/
`--log-file` at any destination.

### Exit codes

- `0` — success, `metrics.json` contains `"status": "success"`
- `1` — failure (bad config, missing/invalid/empty CSV, missing `close`
  column, unexpected error). `metrics.json` is **always** written, even on
  failure, with `"status": "error"` and an `error_message`.

## Docker

Build:

```bash
docker build -t mlops-task .
```

Run:

```bash
docker run --rm mlops-task
```

This uses the `config.yaml` and `data.csv` baked into the image (via the
Dockerfile's `COPY` steps) and the exact CLI documented above. It prints the
final `metrics.json` contents to stdout and exits `0` on success. `metrics.json`
and `run.log` are written inside the container at `/app/`; to persist them on
the host, mount a volume, e.g.:

```bash
docker run --rm -v "$(pwd)/out:/app" mlops-task
```

(Since the container's `WORKDIR` is `/app` and it writes `metrics.json`/
`run.log` there, mounting `/app` to a host directory captures both files.)

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4982,
  "latency_ms": 13,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: ['a', 'b', 'c']"
}
```

## Determinism

- The random seed from `config.yaml` is applied via `numpy.random.seed(seed)`
  before any processing.
- The rolling mean / signal computation is a deterministic function of the
  input data and `window` — no randomness is involved in the core logic
  itself (the seed step is included per the assessment spec and to keep the
  pipeline ready for any future stochastic components).
- Running the job twice on the same `data.csv`/`config.yaml` produces
  identical `rows_processed`, `signal_rate`, `seed`, and `version` values.
  Only `latency_ms` (wall-clock runtime) varies between runs, as expected.

## Error handling covered

- Missing input file
- Empty input file
- Invalid / malformed CSV
- Missing `close` column
- Non-numeric `close` values
- Missing config file / empty config file
- Invalid YAML syntax
- Missing required config fields (`seed`, `window`, `version`)
- Invalid config field types (e.g. non-integer `window`)
- Any unexpected exception (caught, logged with traceback, written to
  `metrics.json` as an error, non-zero exit)

## Logging

`run.log` includes, in order: job start timestamp, config load/validation
result, rows loaded, rolling mean computation step, signal generation step,
metrics summary, job end with final status, and any exceptions/validation
errors with context.
