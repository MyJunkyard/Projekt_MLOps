# =============================================================================
# MLOps Energy Forecast — Makefile
# =============================================================================
# Single-command workflow for the full pipeline.
#
# Prerequisites:
#   - GNU Make installed (Linux/macOS: built-in; Windows: install via
#     Chocolatey `choco install make` or Scoop `scoop install make`)
#   - Docker Compose running (run `make up` first)
#   - Python .venv activated for local commands
#
# NOTE: pipeline stages are invoked via the single CLI entry point
# `python -m src <command>` (src/cli.py), so the `src` package and its
# role-based subpackages (common/, ingestion/, features/, training/,
# evaluation/) are importable. Stage 5's Airflow DAG adopts the same
# commands.
# =============================================================================

.PHONY: init ingest featurise train evaluate promote monitor store-fetch forecast report report-dm serve test lint lock all up down rebuild rebuild-api rebuild-mlflow rebuild-fresh airflow-up airflow-down rebuild-airflow airflow-password clean clean-raw check-env check-config check-params

# --- Setup ---

# params.yaml is local (gitignored); params.example.yaml is the committed
# template. `init` creates params.yaml from it and never overwrites one; the
# same for configs/production.yaml (template configs/production.example.yaml).
init:
	@if [ -f params.yaml ]; then echo "params.yaml exists, left untouched."; else cp params.example.yaml params.yaml && echo "Created params.yaml from params.example.yaml. Set the local values listed in its header (dm_reference_run_id, end_date)."; fi
	@if [ -f configs/production.yaml ]; then echo "configs/production.yaml exists, left untouched."; else cp configs/production.example.yaml configs/production.yaml && echo "Created configs/production.yaml from configs/production.example.yaml."; fi
	@if [ -f configs/production_lstm.yaml ]; then echo "configs/production_lstm.yaml exists, left untouched."; else cp configs/production_lstm.example.yaml configs/production_lstm.yaml && echo "Created configs/production_lstm.yaml from configs/production_lstm.example.yaml."; fi
	@if [ -f configs/production_tft.yaml ]; then echo "configs/production_tft.yaml exists, left untouched."; else cp configs/production_tft.example.yaml configs/production_tft.yaml && echo "Created configs/production_tft.yaml from configs/production_tft.example.yaml."; fi

# Preflight: fail early when the config file is missing. Pipeline stages check
# $(CONFIG); Docker targets check params.yaml, which compose bind-mounts (a
# missing bind-mount source would be created as an empty directory).
# Recipes stay on one line: GNU Make on Windows mangles continued lines.
INIT_HINT = Run 'make init' (copies params.example.yaml) and set the local values.
require_config = @if [ ! -f "$(1)" ]; then echo "Config file $(1) not found."; if [ "$(1)" = params.yaml ]; then echo "$(INIT_HINT)"; fi; exit 1; fi

check-config:
	$(call require_config,$(CONFIG))

check-params:
	$(call require_config,params.yaml)

# --- Pipeline steps (run locally, need MLflow running in Docker) ---

# RUN_ID / SERIES / EXP_ID let `make evaluate` and `make report` target a
# specific run or a tagged subset (WS6). Empty by default: `make evaluate`
# scores the champion alias, `make report` shows the whole experiment.
# CONFIG selects the config file for every stage (e.g. an experiment config
# under configs/) without copying it over params.yaml.
CONFIG ?= params.yaml
RUN_ID ?=
SERIES ?=
EXP_ID ?=
MODEL_TYPE ?=
CHALLENGER ?=
DRY_RUN ?=

# Preflight: fail `make ingest` early with an actionable message when no
# ENTSO-E key source is configured and synthetic fallback is not opted in.
# Local runs use ENTSOE_API_KEY; Docker uses ENTSOE_API_TOKEN_FILE — exactly
# one source (see _read_api_key in src/ingestion/entsoe.py). Never auto-load
# secrets/entsoe_api_token.txt locally: that would break the single-source
# invariant and risk leaking the key into child processes.
check-env:
ifndef ENTSOE_API_KEY
ifndef ENTSOE_API_TOKEN_FILE
		@echo "ENTSO-E API key not configured."
		@echo "Local: set ENTSOE_API_KEY (PowerShell: \$$env:ENTSOE_API_KEY = (Get-Content secrets/entsoe_api_token.txt -Raw).Trim())"
		@echo "Docker: mount the token as ENTSOE_API_TOKEN_FILE (see docker-compose.yml)."
		@echo "Or set data.entsoe.allow_synthetic: true explicitly for offline dev/CI runs only."
		@exit 1
endif
endif

ingest: check-config check-env
	python -m src --config $(CONFIG) ingest $(if $(FULL),--full-refresh)

featurise: check-config
	python -m src --config $(CONFIG) featurise

train: check-config
	python -m src --config $(CONFIG) train

# CHALLENGER=1 scores the challenger alias (the model the last train
# registered) instead of the champion; RUN_ID scores one run.
evaluate: check-config
	python -m src --config $(CONFIG) evaluate $(if $(RUN_ID),--run-id $(RUN_ID)) $(if $(CHALLENGER),--challenger)

# Challenger -> champion gate (src/training/promote.py). MODEL_TYPE picks the
# registered model (default serving.default_model_type); DRY_RUN=1 only
# prints the decision.
promote: check-config
	python -m src --config $(CONFIG) promote $(if $(MODEL_TYPE),--model-type $(MODEL_TYPE)) $(if $(DRY_RUN),--dry-run)

# Input-drift report (src/monitoring/main.py) of the champion, or RUN_ID:
# Evidently HTML in reports/monitoring/ plus a kind=monitoring MLflow run.
# Exits 2 when monitoring.oor_share_fail is reached.
monitor: check-config
	python -m src --config $(CONFIG) monitor $(if $(RUN_ID),--run-id $(RUN_ID)) $(if $(MODEL_TYPE),--model-type $(MODEL_TYPE))

# Information store of the day-ahead forecast inputs (src/store/): ENTSO-E
# actuals, Open-Meteo forecast vintages and ENTSO-E day-ahead forecasts into
# serving.forecast.store_dir. ONLY=actuals|weather|forecasts fetches one part;
# DAYS=N only the last N days (the availability probe). Exits 4 when a
# request group failed.
store-fetch: check-config
	python -m src --config $(CONFIG) store fetch $(if $(ONLY),--$(ONLY)) $(if $(DAYS),--days $(DAYS))

# Day-ahead forecast (src/serving/forecast.py) of DATE (default tomorrow) by
# the champion of MODEL_TYPE. INPUTS=archive backfills from the training raw
# store; NO_FETCH=1 uses the store as it is. Exits 3 on incomplete inputs.
forecast: check-config
	python -m src --config $(CONFIG) forecast $(if $(DATE),--date $(DATE)) $(if $(MODEL_TYPE),--model-type $(MODEL_TYPE)) $(if $(INPUTS),--inputs $(INPUTS)) $(if $(NO_FETCH),--no-fetch)

# --- Cross-run comparison (WS6): read the tracking store, print a table ---

report: check-config
	python -m src --config $(CONFIG) report $(if $(RUN_ID),--run-id $(RUN_ID)) \
		$(if $(SERIES),--series $(SERIES)) $(if $(EXP_ID),--exp-id $(EXP_ID)) \
		$(if $(DIAG),--diagnostics)

# --- Cross-run DM comparison (WS7): candidate vs reference runs ---
report-dm: check-config
	python -m src --config $(CONFIG) report --dm \
		$(if $(CANDIDATE),--run-id $(CANDIDATE)) \
		$(if $(REFERENCE),--reference $(REFERENCE)) \
		$(if $(SERIES),--series $(SERIES)) $(if $(EXP_ID),--exp-id $(EXP_ID)) \
		$(if $(SPLIT),--split $(SPLIT)) $(if $(DM_MODE),--dm-mode $(DM_MODE))

# --- Docker management ---

# The commit the app image is built from (its runs' git_commit tag; the
# containers have no .git). Exported, so compose passes it as a build arg.
export GIT_COMMIT ?= $(shell git rev-parse HEAD 2>/dev/null)

up: check-params
	docker compose --env-file secrets/.env up -d

# --profile airflow: also stops the Airflow services when they run.
down:
	docker compose --profile airflow down

serve: check-params
	docker compose --env-file secrets/.env up -d api

rebuild: check-params
	docker compose --env-file secrets/.env up -d --build

rebuild-api: check-params
	docker compose --env-file secrets/.env up -d --build api

rebuild-mlflow: check-params
	docker compose --env-file secrets/.env up -d --build mlflow

rebuild-fresh: check-params
	docker compose --env-file secrets/.env build --no-cache
	docker compose --env-file secrets/.env up -d

# --- Airflow (compose profile "airflow"; UI at http://localhost:8080) ---
# airflow-init creates the metadata database and pools, then the scheduler,
# API server and DAG processor start (`airflow standalone`). Each pipeline task
# runs in its own container of the energy-app image (the api's image, built by
# `make rebuild-api`), which needs the project's host path for its mounts.
# Every DAG starts paused; enable them in the UI. Login: user admin, password
# from `make airflow-password`.
AIRFLOW_COMPOSE = HOST_PROJECT_DIR="$(CURDIR)" docker compose --profile airflow --env-file secrets/.env

airflow-up: check-params
	$(AIRFLOW_COMPOSE) up -d airflow

airflow-down:
	docker compose --profile airflow stop airflow docker-proxy
	docker compose --profile airflow rm -f airflow airflow-init docker-proxy

rebuild-airflow: check-params
	$(AIRFLOW_COMPOSE) build airflow-init api
	$(AIRFLOW_COMPOSE) up -d --force-recreate airflow

airflow-password:
	docker exec energy-airflow cat /opt/airflow/state/passwords.json

# --- Testing and static analysis ---

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/ scripts/ orchestration/
	mypy

# --- Dependency lock ---

# Snapshot the active venv (all extras installed) into constraints.txt, the
# exact versions CI installs. Run after upgrading a package and once the
# suite passes locally.
lock:
	@echo "# Generated by 'make lock' from a venv with .[dev,models,deep] installed." > constraints.txt
	@echo "# Exact versions CI installs; pyproject.toml keeps the loose ranges." >> constraints.txt
	python -m pip freeze --exclude-editable >> constraints.txt

# --- Full pipeline ---

all: ingest featurise train evaluate
	@echo "=== Pipeline complete ==="

# --- Cleanup ---

clean:
	rm -rf data/processed/*.parquet data/reference/*.parquet
	@echo "Cleaned processed and reference data."

# Raw data AND its manifests are local (gitignored). This removes them so the
# next `make ingest` performs a clean download; .gitkeep placeholders and the
# empty cache directories are preserved.
clean-raw:
	find data/raw -type f -name '*.csv' -delete
	find data/raw -type f -name 'manifest.json' -delete
	@echo "Cleaned raw data and manifests (kept .gitkeep placeholders)."