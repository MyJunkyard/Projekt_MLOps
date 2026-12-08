FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install production dependencies from pyproject.toml (single source of truth).
# EXTRAS selects optional extras. The default `models` lets the API serve
# lightgbm/catboost champions; `--build-arg EXTRAS=` builds without them.
# TODO: Stage 5 - add `deep` once /predict serves sequence models (lstm/tft);
# until then they are refused, so torch would only bloat the image.
ARG EXTRAS="models"
# LightGBM's Linux wheel links the system OpenMP runtime (libgomp.so.1).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir ".${EXTRAS:+[$EXTRAS]}"

# Default configuration: the committed template. docker-compose bind-mounts
# the local params.yaml over it, so the image carries no local values.
COPY params.example.yaml params.yaml

# Expose FastAPI port
EXPOSE 8000

# Run FastAPI with uvicorn
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
