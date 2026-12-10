# ENTSO-E golden fixtures

Recorded real answers of the ENTSO-E Transparency Platform, replayed without
network by `tests/unit/ingestion/test_entsoe_golden.py`. The tests run them
through entsoe-py's own parsers and the pipeline's readers, so a library
upgrade or a reader change that alters the values fails a test.

These files are committed test data, not output of a test or an ingest run.

## Contents

Each `{case}.json.gz` holds, for one fixed window, every HTTP request the
pipeline's download functions made (query parameters without the API key)
and the response text. Cases are chosen where the published format changes
or is easy to misread:

| Case | What it covers |
|---|---|
| `generation_2020-06-15` | hourly, single-level production-type columns |
| `generation_2024-07-15` | quarter-hourly generation |
| `generation_2025-01-15` | two-level columns with pumped-storage consumption |
| `generation_2024-12-31_2025-01-01` | year boundary between both formats |
| `generation_2026-11-15`, `generation_2026-12-04` | recent types (Energy storage); hydro spot check |
| `prices_load_2025-09-30_2025-10-01` | price switch from hourly to quarter-hourly |
| `prices_load_2026-03-29` | 23-hour DST day |
| `flows_cz_2026-10-25` | cross-border flows on the 25-hour DST day |
| `load_forecast_2026-10-25` | day-ahead load forecast on the 25-hour DST day |
| `wind_solar_forecast_2026-12-08` | wind/solar forecast with Wind Offshore |

The expected values in the tests come from the independent reference reader
in `scripts/audit_ingest.py`, not from the code under test.

## Re-recording

Needs an ENTSO-E API key (`ENTSOE_API_KEY` or `ENTSOE_API_TOKEN_FILE`):

```
python scripts/record_entsoe_fixtures.py                        # all cases
python scripts/record_entsoe_fixtures.py generation_2025-01-15  # one case
```

The recorder strips the key from every request and checks that it appears
nowhere in the file. Cases are defined in `CASES` in that script; a new case
also needs a test and its expected values. ENTSO-E may revise published
data, so after re-recording an existing case, recheck its expected values
with `scripts/audit_ingest.py` rather than copying the new output.
