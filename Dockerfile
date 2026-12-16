FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install production dependencies from pyproject.toml (single source of truth),
# pinned to the versions the models were trained with (constraints.txt, from
# `make lock`), so a pickled model unpickles with the same libraries.
# EXTRAS selects optional extras. The default `models,deep` serves every model
# type: lightgbm/catboost and the sequence models (lstm/tft, CPU torch from the
# PyTorch CPU index). `--build-arg EXTRAS=models` builds a smaller image whose
# lstm/tft requests answer 503 naming the missing extra; `EXTRAS=` builds
# without any extra.
ARG EXTRAS="models,deep"
# LightGBM's Linux wheel links the system OpenMP runtime (libgomp.so.1).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md constraints.txt ./
COPY src/ ./src/
RUN pip install --no-cache-dir ".${EXTRAS:+[$EXTRAS]}"         -c constraints.txt         --extra-index-url https://download.pytorch.org/whl/cpu

# Default configuration: the committed template. docker-compose bind-mounts
# the local params.yaml over it, so the image carries no local values.
COPY params.example.yaml params.yaml

# The commit this image was built from (Make passes `git rev-parse HEAD`):
# containers have no .git, so runs record it from here (git_commit tag).
# Declared after the install so a new commit does not invalidate that layer.
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}

# Expose FastAPI port
EXPOSE 8000

# Run FastAPI with uvicorn
CMD ["uvicorn", "--factory", "src.serving.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
