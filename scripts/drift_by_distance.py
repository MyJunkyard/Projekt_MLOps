r"""scripts/drift_by_distance.py — accuracy and input drift by distance from training.

Usage (from the repository root, venv active, MLflow up)::

    python scripts/drift_by_distance.py --series A B \
        --pair EXP-004 EXP-005 --pair EXP-004 REF
    python scripts/drift_by_distance.py --runs <run_id> <run_id> --no-input-drift
    python scripts/drift_by_distance.py --series A --plot reports/drift_a.png

Scores fixed (never retrained) runs on their val + test periods as a function
of the time since ``data.train_end`` (``src/evaluation/drift.py``):

1. **Skill by distance** — run MAE / persistence MAE per bucket (< 1 beats
   persistence), plus the persistence MAE as a volatility gauge. Val buckets
   are early-stopping-optimistic.
2. **Same season** — skill per quarter-of-year × year, which separates the
   seasonal pattern from distance.
3. **Gap trends** (``--pair A B``) — slope per year of the daily MAE gap
   ``B − A`` with a Newey–West standard error.
4. **Input drift** — per feature family and bucket, the median share of values
   outside the training [p1, p99] range (≈ 0.02 without drift), plus the most
   drifting columns.

``--config`` supplies the superset, resolution and ``train_end``; it must
match the runs (default ``configs/ref.yaml``: hourly). Runs come from
``--runs`` or the ``series`` tag (``--series``; baselines excluded, the latest
run per label kept); the DM reference (``evaluation.dm_reference_run_id``) is
added as ``REF`` unless ``--no-ref``. Only hourly runs are verified. Nothing is
written unless ``--plot`` is given.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.schema import FeatureSchema  # noqa: E402
from src.common.splits import get_split_masks, resolve_split_for_frame  # noqa: E402
from src.config.loader import CONFIG_ENV_VAR, load_config  # noqa: E402
from src.config.models import PipelineConfig  # noqa: E402
from src.evaluation import drift  # noqa: E402

MODULE_LOGGER_NAME = "scripts.drift_by_distance"
logger = logging.getLogger(MODULE_LOGGER_NAME)

DEFAULT_CONFIG = Path("configs/ref.yaml")
REF_LABEL = "REF"


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        prog="drift_by_distance",
        description="Accuracy and input drift of fixed runs by distance from "
        "the end of training.",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="Config YAML file."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", nargs="+", metavar="RUN_ID", help="MLflow run ids.")
    source.add_argument(
        "--series", nargs="+", metavar="SERIES", help="Series tags (e.g. A B)."
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        default=[],
        metavar=("A", "B"),
        help="Gap trend of run B minus run A (labels); repeatable.",
    )
    parser.add_argument(
        "--bucket-months", type=int, default=3, help="Bucket length in months."
    )
    parser.add_argument(
        "--reference",
        choices=drift.BASELINES,
        default=drift.PERSISTENCE,
        help="Baseline used as the skill denominator.",
    )
    parser.add_argument(
        "--no-ref", action="store_true", help="Do not add the DM reference run."
    )
    parser.add_argument(
        "--no-input-drift", action="store_true", help="Skip the input-drift tables."
    )
    parser.add_argument("--plot", type=Path, help="Save a PNG summary here.")
    return parser


def _label(tags: dict[str, str], run_id: str) -> str:
    label = tags.get("exp_id") or run_id[:8]
    return f"{label}-{tags['arm']}" if tags.get("arm") else label


def select_runs(
    cfg: PipelineConfig,
    run_ids: Sequence[str] | None,
    series: Sequence[str] | None,
    add_reference: bool,
) -> dict[str, str]:
    """Resolve the runs to analyse as label → run id (in display order).

    Args:
        cfg: Pipeline config (tracking URI, experiment, DM reference).
        run_ids: Explicit run ids, or ``None``.
        series: Series tags, or ``None``.
        add_reference: Prepend ``evaluation.dm_reference_run_id`` as ``REF``.

    Returns:
        Ordered mapping label → run id. Within a series the latest run per
        label wins.

    Raises:
        ValueError: If no run matches.
    """
    import mlflow

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    client = mlflow.MlflowClient()
    selected: dict[str, str] = {}
    ref_id = cfg.evaluation.dm_reference_run_id
    if add_reference and ref_id:
        selected[REF_LABEL] = ref_id
    if run_ids:
        for run_id in run_ids:
            run = client.get_run(run_id)
            selected.setdefault(_label(run.data.tags, run_id), run_id)
    else:
        experiment = client.get_experiment_by_name(cfg.mlflow.experiment_name)
        if experiment is None:
            raise ValueError(
                f"MLflow experiment {cfg.mlflow.experiment_name!r} not found"
            )
        for tag in series or []:
            runs = client.search_runs(
                [experiment.experiment_id],
                filter_string=f"tags.series = '{tag}' and tags.is_baseline = 'false'",
                order_by=["attributes.start_time DESC"],
            )
            found: dict[str, str] = {}
            for run in runs:
                found.setdefault(
                    _label(run.data.tags, run.info.run_id), run.info.run_id
                )
            selected.update(dict(sorted(found.items())))
    if not selected:
        raise ValueError("no runs selected")
    return selected


def load_errors(
    cfg: PipelineConfig, runs: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame, FeatureSchema]:
    """Val + test errors of every run and both baselines; also the superset.

    Returns:
        ``(errors, superset, schema)``.
    """
    from src.common.selection import open_superset
    from src.modeling.baselines import target_lookup
    from src.modeling.bundle import resolve_naive_period, target_publication_lag
    from src.modeling.comparison import load_predictions
    from src.tracking.runs import read_predictions

    predictions: dict[str, pd.DataFrame] = {}
    for label, run_id in runs.items():
        parts = []
        for split in ("val", "test"):
            part = load_predictions(read_predictions, run_id, split)
            part[drift.SPLIT_COL] = split
            parts.append(part)
        predictions[label] = pd.concat(parts, ignore_index=True)
        logger.info(
            "Loaded %s (%s): %d periods", label, run_id, len(predictions[label])
        )

    frame, schema = open_superset(cfg)
    keys = (
        pd.concat(predictions.values(), ignore_index=True)
        .drop_duplicates(["delivery_date", "slot"])
        .reset_index(drop=True)
    )
    forecasts = drift.baseline_forecasts(
        keys,
        target_lookup(frame, cfg.data.target_col),
        resolution=cfg.temporal.resolution,
        season_length=resolve_naive_period(
            cfg.temporal.resolution, cfg.evaluation.naive_period
        ),
        publication_lag_hours=target_publication_lag(cfg),
    )
    forecasts.index = pd.MultiIndex.from_frame(keys[["delivery_date", "slot"]])
    return drift.error_frame(predictions, forecasts), frame, schema


def _plot(
    path: Path, skill: pd.DataFrame, runs: Sequence[str], families: pd.DataFrame | None
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_panels = 2 if families is not None else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 4 * n_panels), squeeze=False)
    ax = axes[0, 0]
    for run in runs:
        ax.plot(skill.index, skill[run], marker="o", label=run)
    ax.axhline(1.0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("bucket (distance from train_end)")
    ax.set_ylabel("MAE / persistence MAE")
    ax.set_title("Skill by distance from training")
    ax.legend(fontsize=8, ncol=3)
    if families is not None:
        ax2 = axes[1, 0]
        for family, row in families.iterrows():
            ax2.plot(row.index, row.to_numpy(), marker=".", label=str(family))
        ax2.axhline(0.02, color="grey", lw=0.8, ls="--")
        ax2.set_xlabel("bucket (distance from train_end)")
        ax2.set_ylabel("share outside train [p1, p99]")
        ax2.set_title("Input drift by family (median over columns)")
        ax2.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Plot saved to %s", path)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the drift tables for the selected runs.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        Process exit code (0 = success).
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    previous = os.environ.get(CONFIG_ENV_VAR)
    try:
        os.environ[CONFIG_ENV_VAR] = str(args.config)
        cfg = load_config()
        runs = select_runs(cfg, args.runs, args.series, not args.no_ref)
        errors, frame, schema = load_errors(cfg, runs)
        split_data = resolve_split_for_frame(cfg.data, frame)
        train_end = split_data.train_end
        if train_end is None:  # resolve_split_for_frame always sets it
            raise ValueError("data.train_end is not resolved")
        months = args.bucket_months
        labels = list(runs)

        print(
            f"## Skill by distance (MAE / {args.reference} MAE, buckets of "
            f"{drift.bucket_days(months)} days from {train_end})\n"
        )
        skill = drift.skill_by_bucket(errors, train_end, months, args.reference)
        print(drift.to_markdown(skill))
        print(f"\n## Same season (MAE / {args.reference} MAE)\n")
        print(drift.to_markdown(drift.same_season(errors, args.reference)))

        if args.pair:
            print("\n## Gap trends (daily MAE of B minus A)\n")
            trends = []
            for run_a, run_b in args.pair:
                res = drift.gap_trend(errors, run_a, run_b, train_end)
                gap = drift.daily_gap(errors, run_a, run_b)
                rel = gap.groupby(
                    drift.distance_buckets(gap.index, train_end, months)
                ).mean()
                trends.append(
                    {
                        "A": run_a,
                        "B": run_b,
                        "n_days": res.n_days,
                        "mean_gap": res.mean_gap,
                        "gap_at_0": res.intercept,
                        "slope_per_year": res.slope_per_year,
                        "se": res.se,
                        "p_value": res.p_value,
                        "gap_by_bucket": " ".join(f"{v:+.2f}" for v in rel),
                    }
                )
            print(drift.to_markdown(pd.DataFrame(trends), index=False))

        families = None
        if not args.no_input_drift:
            train_mask, _, _ = get_split_masks(frame, split_data)
            buckets = drift.distance_buckets(frame["delivery_date"], train_end, months)
            columns = drift.column_drift(frame, schema, train_mask, buckets)
            families = drift.family_drift(columns)
            print("\n## Input drift: median share outside train [p1, p99] by family\n")
            print(drift.to_markdown(families))
            print("\n## Input drift: median standardised mean shift by family\n")
            print(drift.to_markdown(drift.family_drift(columns, "shift")))
            print("\n## Most drifting columns (all buckets)\n")
            print(
                drift.to_markdown(
                    drift.top_drifting_columns(columns, n=15), index=False
                )
            )

        if args.plot:
            _plot(args.plot, skill, labels, families)
    except Exception:
        logger.exception("drift analysis failed")
        return 1
    finally:
        if previous is None:
            os.environ.pop(CONFIG_ENV_VAR, None)
        else:
            os.environ[CONFIG_ENV_VAR] = previous
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
