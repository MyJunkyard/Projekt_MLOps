"""common/columns.py — Names of the columns the pipeline stages share.

Every frame that crosses a stage boundary (raw data, the feature superset,
the forecast frames, the prediction artifacts) uses these names. Modules
import the constant instead of spelling the string.
"""

#: UTC hour stamp of a row (tz-aware, ``datetime64[ns, UTC]``).
TIMESTAMP_COL = "timestamp"

#: Local delivery day of a row (market timezone).
DELIVERY_DATE_COL = "delivery_date"

#: Local hour slot ``0..23`` of a row within its delivery day.
SLOT_COL = "slot"

#: Flag column marking the interpolated spring-DST slot.
DST_FILLED_COL = "is_dst_filled"

#: Flag column marking target values filled by ingest.
IS_IMPUTED_COL = "is_imputed"

#: Lead of a stacked direct-multi-step row (``1..horizon``).
HORIZON_STEP_COL = "horizon_step"

#: Observed target in a predictions frame.
Y_TRUE_COL = "y_true"

#: Predicted target in a predictions frame.
Y_PRED_COL = "y_pred"
