# Energy Forecast MLOps

MLOps pipeline for day-ahead electricity price forecasting (Poland, ENTSO-E).

## Overview

This project implements a complete MLOps pipeline for forecasting day-ahead electricity prices in Poland using data from ENTSO-E (European Network of Transmission System Operators for Electricity).

### Pipeline Stages

1. **Ingest** — Download raw electricity price data from ENTSO-E API
2. **Featurise** — Engineer calendar, holiday, and lag features
3. **Train** — Train the configured model (XGBoost by default; LightGBM, CatBoost,
   scikit-learn, LSTM and a Temporal Fusion Transformer via `model.type`) with
   baseline comparisons, single-step or multi-step (`temporal.strategy`)
4. **Evaluate** — Compute metrics, generate plots, and analyze residuals
5. **Serve** — Deploy model via FastAPI endpoint

## Prerequisites

- Python >= 3.14
- Docker & Docker Compose (for MLflow tracking server)
- ENTSO-E API key — `ENTSOE_API_KEY` env var for local runs, or
  `secrets/entsoe_api_token.txt` (mounted as `ENTSOE_API_TOKEN_FILE`)
  for the Docker `api` service. Configure exactly one source.
  Without a key, `make ingest` aborts unless
  `data.entsoe.allow_synthetic: true` is set explicitly (offline dev/CI
  only — never production training). Local example (PowerShell):
  `$env:ENTSOE_API_KEY = (Get-Content secrets/entsoe_api_token.txt -Raw).Trim()`
- **GNU Make** — required to run `make` commands. Linux/macOS include it by default. **Windows users must install it separately**, e.g. via [Chocolatey](https://chocolatey.org/): `choco install make` (requires admin shell), or [Scoop](https://scoop.sh/): `scoop install make`. Alternatively, you can run the commands directly (see table below).

## Installation

```bash
# Clone the repository
git clone https://github.com/MyJunkyard/Projekt_MLOps.git
cd Projekt_MLOps

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\activate  # Windows

# Install with development dependencies
pip install -e ".[dev]"

# Create the local config from the committed template (never overwrites)
make init
```

`params.yaml` is local and gitignored. `params.example.yaml` is the committed
template. After `make init`, set the machine-specific values listed in its
header:

- `evaluation.dm_reference_run_id`: the run id of the run that other runs
  are DM-tested against, once it exists on your MLflow server.
- `data.entsoe.end_date`: the last delivery day of your ingest window.

A change to the defaults goes into `params.example.yaml` (the schema test
validates it); mirror it into your `params.yaml`.

## Configuration

Pipeline configuration is managed through `params.yaml`. Another file can be
used for any stage without editing `params.yaml`:
`python -m src --config configs/series_a/exp_001_calendar.yaml train`
(or `make train CONFIG=...`, or `$ENERGY_FORECAST_CONFIG`). Key sections:

- `data` — Data source settings, target column, split dates
- `temporal` — Time resolution (`hourly`/`daily`/`weekly`; raw data is always
  ingested hourly and aggregated in `featurise`), forecast `horizon` and
  `strategy`: `single_step`, `direct` (one model per step), `shared` (one
  model with a `horizon_step` feature) or `native` (natively multi-horizon
  models — the TFT). Multi-step runs log `{metric}_h{h}` and `{metric}_h_mean`
- `mlflow` — Tracking server URI and model registry
- `evaluation` — Metrics and plot generation settings
- `logging` — Log level configuration

### Known data notes

- **ENTSO-E currency switch**: PL day-ahead prices were published in **PLN**
  for delivery days up to 2019-11-19 and in **EUR** from 2019-11-20 onward
  (the API response declares the unit in `<currency_Unit.name>`; entsoe-py
  performs no FX conversion). `data.entsoe.start_date` is therefore set to
  `2019-11-20` so `price_eur_mwh` is always EUR. *Possible follow-up*:
  convert the 2018-01-01..2019-11-19 era with ECB reference exchange rates
  and move `start_date` back to recover ~22 months of history.
- **No `nuclear` in the generation mix**: Poland has no operating nuclear
  plants, so ENTSO-E publishes no nuclear values and `nuclear_mw` would be
  0 MW throughout. It is therefore absent from
  `features.external.generation.sources`.
- **Generation is mapped by exact ENTSO-E production type**
  (`src/ingestion/entsoe_frames.py`): "Fossil Coal-derived gas" counts as
  coal, and `hydro_mw` is generation only (pumped-storage consumption,
  published from 2025, is ignored). A production type that is not published
  yet makes its source missing, except Wind Offshore and Nuclear (0 MW).
  ENTSO-E publishes PL solar only from 2020-04-10, so `solar_mw` is missing
  before; training drops those rows only for runs that select solar.
- **"Other" production types start on 2024-06-14**, so the hourly energy
  balance (generation + net imports − load) has a level step of about 1 GW
  there. It is a publication change, not a reading error.
- **No imputation of training data**: a missing price hour stops ingest,
  and input gaps are not filled (`data.max_gap_periods: 0`). Only live
  serving fills short gaps (`serving.forecast.max_fill_hours`). The December
  2026 audit of every source is in `docs/data_audit_2026-12.md`.

## Usage

### 1. Build and Deploy Containers

The project uses Docker Compose to run three services: **PostgreSQL** (MLflow backend), **MLflow** (tracking server), and **API** (FastAPI model serving).

```bash
# Build images and start PostgreSQL + MLflow in the background
make up
```

This command:
- Builds the MLflow image from `Dockerfile.mlflow`
- Pulls and starts the PostgreSQL 17 container
- Starts the MLflow tracking server (waits for PostgreSQL to be healthy before starting)

**Verify the containers are running:**

```bash
docker compose ps
```

Expected output — both services should show `healthy` or `running`:

```
NAME            IMAGE                          STATUS
energy-postgres postgres:17-alpine             Up X seconds (healthy)
energy-mlflow   projekt_mlops-mlflow           Up X seconds (healthy)
```

**Check MLflow health directly:**

```bash
curl http://localhost:5000/health
```

Once MLflow is healthy, start the API container:

```bash
make serve
```

This builds the API image from `Dockerfile` and starts the FastAPI container. The API loads the model tagged with the `champion` alias from MLflow at startup.

The default image installs the `models,deep` extras (CPU PyTorch, versions
pinned by `constraints.txt`), so it serves every model type, LSTM and TFT
included. `docker compose build --build-arg EXTRAS=models api` builds a
smaller image without PyTorch; there, LSTM/TFT requests answer HTTP 503
naming the missing extra.

**Verify the API is running:**

```bash
curl http://localhost:8000/health
```

Expected response when a model is registered (one entry per
`mlflow.supported_model_types`):

```json
{"status": "ok", "models": {"xgboost": {"loaded": true, "version": "32",
  "run_id": "...", "strategy": "shared",
  "predict": "servable", "forecast": "servable"}, "...": {}}}
```

If no model is registered yet, the API starts in degraded mode
(`"status": "degraded"`, `"loaded": false`). `predict` / `forecast` give,
per endpoint, either `"servable"` or why the champion is refused there:
multi-output models (the `direct` strategy) and sequence models (LSTM, TFT,
which need the history before the forecast origin) are served by `/forecast`
only. Refused requests return HTTP 400.

**Rebuilding images after Dockerfile changes:**

```bash
make rebuild          # rebuild all images and restart the stack
make rebuild-mlflow   # rebuild only the MLflow tracking server
make rebuild-api      # rebuild only the API
make rebuild-fresh    # rebuild all images without cache
```

> **Known symptom:** if the MLflow tracking API returns HTTP 500 while
> `GET /health` still returns 200, the running image predates the psycopg3
> dependency fix in `Dockerfile.mlflow` (SQLAlchemy ≥ 2.1 resolves
> `postgresql://` URLs to the psycopg3 dialect) — `make rebuild-mlflow`
> resolves it.

### 2. What to Do Once Containers Are Ready

#### MLflow UI

Open **http://localhost:5000** in your browser to access the MLflow tracking UI. Here you can:

- View all experiment runs and their metrics (RMSE, MAE, MAPE, R²)
- Compare runs side-by-side
- Inspect artifacts (evaluation plots, residual breakdowns)
- Manage the model registry (view versions, aliases, and stages)

#### API Endpoints

Once a model is trained and registered (see below), the API at **http://localhost:8000** exposes:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check — per model: version, strategy, which endpoints serve it |
| POST | `/forecast` | Day-ahead prices of one delivery day (default tomorrow) from its saved input snapshot |
| POST | `/predict` | Send feature vectors, receive price predictions |
| POST | `/admin/reload` | Reload the champions after `python -m src promote` |
| GET | `/docs` | Interactive Swagger UI (auto-generated) |
| GET | `/redoc` | Alternative API documentation (ReDoc) |

**Example forecast request:** the API computes the forecast from the
day's input snapshot, which `python -m src forecast --date D` (live inputs,
run before the 12:00 gate closure) or `... --inputs archive` (backfills)
writes under `data/serving/inputs/{builder}/{model_type}/`; without it the
answer is HTTP 503 naming that command. Each model type has its own snapshot:
for another type than the default, add `--model-type lstm` (or `tft`) to the
command and `"model_type": "lstm"` to the request. The LSTM/TFT snapshots
also hold the week of history before D the models read.

```bash
curl -X POST http://localhost:8000/forecast   -H "Content-Type: application/json" -d '{"delivery_date": "2026-12-10"}'
```

The response lists one point per market hour (23/24/25 on DST days) with the
model version and the inputs it used (`builder`, `decision_time`, and the
`stale_hours` of inputs that were late and featurised at their last known
hour). For the LSTM/TFT, `encoder_filled` lists the history hours that had
gaps and were filled as in training.

**Example prediction request:**

Schema-backed requests must contain **exactly** the champion model's
`FEATURE` columns (24 as of the current champion — the authoritative list is
`data/processed/features_schema.json`, mirrored in MLflow); missing or extra
keys return HTTP 422. An optional `timestamp` key must be timezone-aware.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [{
    "hour": 12, "day_of_week": 3, "month": 6, "week_of_year": 24,
    "is_holiday": 0, "is_workday": 1,
    "days_to_next_holiday": 5, "days_since_last_holiday": 3,
    "coal_mw_lag1h": 5200, "gas_mw_lag1h": 1800, "hydro_mw_lag1h": 300,
    "load_mw_lag1h": 15400, "solar_mw_lag1h": 4100, "wind_mw_lag1h": 6900,
    "lag_1h": 82.4, "lag_2h": 79.1, "lag_3h": 76.8,
    "lag_24h": 84.0, "lag_48h": 88.3, "lag_168h": 91.7,
    "rolling_mean_24h": 81.2, "rolling_std_24h": 6.4,
    "rolling_mean_168h": 85.9, "rolling_std_168h": 11.2
  }]}'
```

#### Run the Pipeline

With MLflow running in Docker, execute the pipeline locally (requires activated virtual environment):

```bash
make ingest      # Download raw data from ENTSO-E API
make featurise   # Engineer calendar, holiday, and lag features
make train       # Train XGBoost model, log to MLflow, register as champion
make evaluate    # Compute metrics, generate plots
```

Or run the full pipeline in one command:

```bash
make all
```

After training, the model is automatically registered in MLflow with the `champion` alias. The API will load it on next restart (or immediately if already running, since it retries on startup).

#### Stop Containers

```bash
make down
```

This stops and removes all containers but preserves data (PostgreSQL data and MLflow artifacts persist in Docker volumes).

To also remove stored data:

```bash
docker compose down -v
```

### Run experiments

Experiment configs live under `configs/series_a` … `series_i` (one file per
experiment arm). Run them without touching `params.yaml`:

```bash
python scripts/run_experiment.py configs/series_a/*.yaml --evaluate
python scripts/run_experiment.py configs/series_c/exp_012_daily_shared.yaml --featurise --evaluate
make report EXP_ID=EXP-012
```

`--featurise` is needed once per resolution (each resolution has its own
superset). LightGBM/CatBoost need `pip install -e ".[models]"`; LSTM/TFT need
`pip install -e ".[deep]"`.

#### Recommended setup so far

The production setup (`configs/production.example.yaml`, experiment EXP-033 in
`configs/series_h/`) uses XGBoost with the `shared` strategy, predicting
H = 24 hours from the daily 12:00 D−1 origin. Its inputs are:

- the calendar, recent/seasonal/rolling target lags and weather level features;
- `target.scale` together with the asinh `model.target_transform`;
- the `_z_` relative external columns and `external.residual_relative`;
- day-ahead forecasts for the delivery day (`features.forecast.*`): JMA GSM
  weather forecasts from Open-Meteo Previous Runs, the ENTSO-E day-ahead load
  forecast, and wind/solar generation implied from the weather forecasts.

On the test period this setup has about 30 % lower MAE than the persistence
baseline; the forecast features alone account for about 14 %. Swapping the
relative residual features for the absolute ones (EXP-034) or XGBoost for
CatBoost gives results that are statistically tied. Details for every arm are
in `EXPERIMENTS.md`.

The LSTM and TFT have their own production configs
(`configs/production_lstm.example.yaml`, `production_tft.example.yaml`;
experiments EXP-039 and EXP-042 in `configs/series_i/`). They share the
data, features and serving blocks with `production.yaml`, so one ingest and
one featurise serve all three; each is trained and promoted on its own
(`make train CONFIG=…`, `make promote MODEL_TYPE=lstm CONFIG=…`). XGBoost stays
the default model; the sequence models are served for comparison.

Known problems that are still open:

- Price extremes are smoothed: spikes are under-predicted and negative-price
  hours over-predicted.
- Midday hours are the weakest part of the day.
- The model beats persistence on only about two thirds of the days.
- Accuracy decays with distance from the training period. Production
  retrains on a rolling split, but there is no scheduler yet (Stage 5 WS6).
- The 182-day validation window cannot separate arms whose results are close.
- The daily/weekly resolutions cannot be served yet.
- The LSTM and TFT are still less accurate than XGBoost, and a TFT forecast
  takes about 1 s of CPU; concurrent requests to one sequence model are
  served one at a time.
- The ENTSO-E day-ahead wind/solar forecast is published only after the
  12:00 gate closure, so the model relies on wind/solar implied from weather
  forecasts.
- The production ENTSO-E availability lag (3 h) is provisional: it rests on a
  few days of publication-time data and will be checked against a few weeks.

Accuracy and input drift of fixed runs by distance from the end of training
(skill vs persistence per bucket, same-season table, gap trends, input drift
per feature family):

```bash
python scripts/drift_by_distance.py --series A F --pair EXP-004 EXP-029 --plot reports/drift.png
```

Diagnostics beyond the metric set (bias, error quantiles, skill and days won
vs the naive baselines, spike / negative-price regimes, day shape, MAE by hour)
are logged on every train (val) and evaluate (test) as `diag_{split}_*`;
`make report SERIES=F DIAG=1` shows them, and
`python scripts/diagnose_runs.py --series A F` adds them to existing runs.

`model.target_transform` (with the `target.scale` family selected) fits on
`asinh((price − median) / MAD)` of the last 28 days and maps predictions back
to €/MWh. It works with every strategy; for the LSTM/TFT (`native`) each
history day is scaled by its own median/MAD and the forecast day by the
origin's, which also stay model inputs. The scale-free external families are `external.relative` and
`external.residual_relative` (see `params.example.yaml`).

### Run Tests

```bash
make test
# or directly:
pytest tests/ -v
pytest -m unit            # or: integration / functional
pytest -m "deep or models"   # tests needing the optional extras
```

## Makefile Reference

| Command | Description |
|---------|-------------|
| `make init` | Create `params.yaml` from `params.example.yaml` (skips an existing file) |
| `make up` | Build images and start PostgreSQL + MLflow containers |
| `make serve` | Build and start the API container |
| `make down` | Stop all containers |
| `make rebuild` | Rebuild all images and restart the stack |
| `make rebuild-api` | Rebuild only the API image |
| `make rebuild-mlflow` | Rebuild only the MLflow image |
| `make rebuild-fresh` | Rebuild all images with `--no-cache` and restart |
| `make ingest` | Download raw data from ENTSO-E |
| `make featurise` | Engineer features |
| `make train` | Train model and register in MLflow |
| `make evaluate` | Evaluate the champion model and generate plots (`RUN_ID=<id>` scores a specific run) |
| `make report` | Compare MLflow runs as a table (filters `SERIES=` / `EXP_ID=` / `RUN_ID=`) |
| `make all` | Run full pipeline (ingest → featurise → train → evaluate) |
| `make test` | Run test suite |
| `make lint` | Run ruff + mypy |
| `CONFIG=<file>` | Any pipeline target with another config file (default `params.yaml`) |
| `make clean` | Remove processed and reference data files |
| `make clean-raw` | Remove raw data + manifests (keeps `.gitkeep` placeholders) |

## Project Structure

```
.
├── data/
│   ├── raw/            # Raw CSVs + manifests (local; regenerated by make ingest)
│   ├── processed/      # features.parquet + features_schema.json (local)
│   └── reference/      # Reference data for drift detection (local)
├── docs/               # Documentation (local only; gitignored by design)
├── logs/               # Per-stage run logs (local)
├── models/             # Saved models (local)
├── notebooks/          # Exploration notebooks (local)
├── reports/            # Evaluation plots and reports (local)
├── secrets/            # API token, env, passwords (local; .env.example committed)
├── src/
│   ├── cli.py          # `python -m src <stage>` dispatch
│   ├── common/         # Shared utilities: metrics, splits, schema
│   ├── config/         # Config loading and validation
│   ├── evaluation/     # Stage 4: metrics, plots, reporting
│   ├── features/       # Stage 2: calendar, lags, availability, weather merge
│   ├── ingestion/      # Stage 1: ENTSO-E, validation, generation, weather cache
│   ├── modeling/       # Horizon grid, sequence samples, baselines, DM test
│   ├── monitoring/     # Drift monitoring
│   ├── promotion/      # Challenger → champion gate
│   ├── serving/        # Stage 5: FastAPI app + request validation
│   ├── tracking/       # MLflow access: run reads, run logging, registry
│   ├── training/       # Stage 3: loader, fitting, model wrappers
│   └── workflows/      # Commands chaining stages (train + post-train hooks)
├── tests/              # Test suite (mirrors src/ packages)
│   ├── unit/           # Unit tests
│   ├── integration/    # Integration tests
│   └── functional/     # End-to-end tests
├── params.example.yaml # Config template (`make init` copies it to params.yaml)
├── params.yaml         # Local pipeline configuration (gitignored)
├── pyproject.toml      # Project metadata and dependencies (single source of truth)
├── Dockerfile          # API image
├── Dockerfile.mlflow   # MLflow tracking-server image
├── docker-compose.yml  # Postgres + MLflow + API services
└── Makefile            # Build automation
```

## What's Committed vs. Local

The repository deliberately tracks **source** and **templates**, and leaves
**generated output** on your machine (or in MLflow). The rule is:

> Commit what you **author**; ignore what you **generate**.
> Provenance travels with its artifact, in the store of record.

| Class | Committed? | Where it lives |
|-------|-----------|----------------|
| Authored source (`src/`, `tests/`, `.github/`, `pyproject.toml`, `Makefile`, `Dockerfile*`, `docker-compose.yml`, `README.md`) | ✅ yes | GitHub |
| Bootstrap templates (`secrets/.env.example`, `params.example.yaml`, `.gitkeep` placeholders) | ✅ yes | GitHub |
| Pipeline output (`data/**` incl. **every `manifest.json`**, `models/`, `reports/`, `logs/`) | ❌ no | local disk |
| MLflow runs, artifacts and registry (`mlruns/`, `mlartifacts/`) | ❌ no | local Docker volume |
| Secrets (`secrets/.env`, `secrets/*.txt`) | ❌ no | local disk |
| Local config (`params.yaml`; every run logs it to MLflow) | ❌ no | local disk |
| Caches and build artifacts (`__pycache__/`, `*_cache/`, `.venv/`, `build/`, `dist/`, `*.egg-info/`, `backups/`) | ❌ no | local disk |
| Docs and notebooks (`docs/`, `notebooks/` scratch) | ❌ no | local disk |

MLflow artifacts are proxied (`mlflow-artifacts:/`): local `make` runs and the
API container upload and download them through the tracking server, which
stores them in the `mlartifacts` volume. Nothing is written to a host path.

**Why aren't the data manifests committed?** A manifest is *generated* by
`make ingest` (it records `downloaded_at`, so it changes on every run) and its
only consumer is the model it describes. `src/tracking/training_runs.py` logs
`manifest.json` into the model's own MLflow run as a `config/` artifact and
tags that run with `manifest_sha256`, so any model can always be traced back to
the exact raw-data snapshot it was trained on — without a single file in git.
Since `models/` and `mlruns/` are local, the manifest that describes them is
local for exactly the same reason; committing it would only add churn.

Everything ignored can be regenerated from `params.yaml` (created by
`make init`):
`make ingest` → `make featurise` → `make train` → `make evaluate`
(or simply `make all`). The full policy lives as a header comment in
`.gitignore`.

## License

MIT