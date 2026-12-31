"""Read the six forecast files, recompute scores and count timing once per origin."""

import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUT = HERE / "inputs"
MANIFEST = json.loads((INPUT / "manifest.json").read_text(encoding="utf-8"))
KEY = ["dataset", "scenario", "context", "horizon"]
CONFIG = KEY + ["input_length", "model", "family", "device"]
NAB = "nab_machine_temperature"
FC, FH, MIXED = "FixedContextScenario", "FixedHorizonScenario", "MixedScenario"


def check_file(path, item):
    if path.stat().st_size != item["bytes"]:
        raise ValueError(
            f"{path.name} has the wrong size. Check for an incomplete download or an LFS pointer."
        )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def data_files(directory=None):
    """Use one complete set. Never mix in a legacy sample or partial download."""
    choices = (
        [Path(directory).expanduser().resolve()]
        if directory is not None
        else [ROOT / "data", ROOT.parent / "TSFM-Eval-parquet", ROOT]
    )
    for folder in choices:
        paths = {m["dataset"]: folder / m["file"] for m in MANIFEST["files"]}
        if all(path.is_file() for path in paths.values()):
            break
    else:
        missing = [m["file"] for m in MANIFEST["files"] if not (choices[0] / m["file"]).is_file()]
        raise FileNotFoundError(
            f"Place the six forecast files in {choices[0]}. Missing: {', '.join(missing)}"
        )
    for item in MANIFEST["files"]:
        check_file(paths[item["dataset"]], item)
    for item in MANIFEST["auxiliary"]:
        check_file(INPUT / item["file"], item)
    return paths


# The original column 'ice' is a per-target miss indicator. The aggregate
# coverage error is calculated later, after selecting the forecast pool.
SCORING_SQL = """
CREATE VIEW results AS
WITH bounds AS (
  SELECT * EXCLUDE (sape, ice, iae, quantile_crossed),
         sape AS saved_sape, ice AS saved_miss, iae AS saved_iae,
         quantile_crossed AS saved_crossed,
         least(p10,p90) AS lo, greatest(p10,p90) AS hi,
         abs(target_true) + abs(p50) AS denominator
  FROM forecasts
)
SELECT *,
       CASE WHEN denominator = 0 THEN 0
            ELSE 200 * abs(target_true - p50) / denominator END AS sape,
       CAST(target_true < lo OR target_true > hi AS INTEGER) AS ice,
       greatest(0, lo - target_true, target_true - hi) AS iae,
       CAST(p10 > p90 AS INTEGER) AS quantile_crossed
FROM bounds
"""


def connect(directory=None):
    paths = data_files(directory)
    db = duckdb.connect(config={"threads": 2, "memory_limit": "1500MB"})
    db.read_parquet([str(p) for p in paths.values()]).create_view("forecasts")
    db.execute(SCORING_SQL)
    return db


# Group by setting and model. All targets contribute equally to score means.
SCORES_SQL = """
SELECT dataset_name AS dataset, data_scenario AS scenario,
       configured_context_length AS context, horizon_length AS horizon,
       context_length AS input_length, model_name AS model,
       model_scenario AS family, device_type AS device,
       count(*) AS n, sum(ice)::BIGINT AS misses, sum(quantile_crossed)::BIGINT AS crossed,
       avg(sape) AS smape, avg(iae) AS imae, avg(hi-lo) AS width,
       count_if(ice IS DISTINCT FROM saved_miss OR iae IS DISTINCT FROM saved_iae
                OR quantile_crossed IS DISTINCT FROM saved_crossed
                OR saved_sape IS NULL OR abs(sape-saved_sape)>1e-10
                OR NOT coalesce(isfinite(p10) AND isfinite(p50) AND isfinite(p90)
                                AND isfinite(target_true), false)) AS score_errors,
       count_if(context_length <> configured_context_length + horizon_length
                OR context_start_idx <> window_idx * horizon_length
                OR context_end_idx <> context_start_idx + context_length
                OR horizon_start_idx <> context_end_idx
                OR horizon_end_idx <> horizon_start_idx + horizon_length
                OR horizon_idx < horizon_start_idx OR horizon_idx >= horizon_end_idx
                OR horizon_idx >= dataset_size) AS alignment_errors
FROM results
WHERE dataset_name = ?
GROUP BY ALL
"""

# The fit and prediction durations in seconds repeat for each lead of a
# forecast. Validate repetition, add the stages per window and then take
# quantiles. The median of the sum can differ from the sum of medians.
TIMING_SQL = """
WITH windows AS (
    SELECT dataset_name AS dataset, data_scenario AS scenario,
           configured_context_length AS context, horizon_length AS horizon,
           context_length AS input_length, model_name AS model,
           model_scenario AS family, device_type AS device, window_idx,
           count(*) AS targets, count(fit_wall_time) AS fits,
           count(predict_wall_time) AS predictions,
           coalesce(min(fit_wall_time), 0.0)*1000 AS fit,
           min(predict_wall_time)*1000 AS pred,
           min(fit_wall_time) IS DISTINCT FROM max(fit_wall_time) OR
           min(predict_wall_time) IS DISTINCT FROM max(predict_wall_time) AS conflict
    FROM forecasts WHERE dataset_name = ?
    GROUP BY ALL
)
SELECT dataset, scenario, context, horizon, input_length, model, family, device,
       count(*) AS n_windows, min(window_idx) AS first_window, max(window_idx) AS last_window,
       count_if(conflict OR targets <> horizon OR predictions <> targets OR pred <= 0
                OR NOT isfinite(pred) OR NOT isfinite(fit) OR fit < 0 OR
                fits <> CASE WHEN family='FoundationModel' THEN 0 ELSE targets END) AS errors,
       avg(fit) AS fit_mean, median(fit) AS fit_p50, quantile_cont(fit,.9) AS fit_p90,
       avg(pred) AS predict_mean, median(pred) AS predict_p50, quantile_cont(pred,.9) AS predict_p90,
       avg(fit+pred) AS total_mean, median(fit+pred) AS total_p50,
       quantile_cont(fit+pred,.9) AS total_p90, sum(fit)/sum(fit+pred) AS fit_share
FROM windows GROUP BY ALL
"""


def configuration_scores(db):
    parts = []
    for item in MANIFEST["files"]:
        ds = item["dataset"]
        scores = db.execute(SCORES_SQL, [ds]).df()
        timing = db.execute(TIMING_SQL, [ds]).df()
        if scores.pop("score_errors").sum() or scores.pop("alignment_errors").sum():
            raise ValueError(f"Recomputed scores or target positions differ on {ds}")
        if (
            timing.pop("errors").sum()
            or timing.pop("first_window").ne(0).any()
            or timing.pop("last_window").ne(timing.n_windows - 1).any()
        ):
            raise ValueError(f"Invalid timing or incomplete windows on {ds}")
        scores["coverage"] = 1 - scores.misses / scores.n
        scores["ice"] = (scores.coverage - 0.8).abs()
        scores["interval_score"] = scores.width + 10 * scores.imae
        # The experiment exported timings in milliseconds to six decimals.
        timing = timing.round(6)
        part = scores.merge(timing, on=CONFIG, validate="one_to_one")
        if (
            len(part) != 368
            or part.n.sum() != item["rows"]
            or not part.n.eq(part.n_windows * part.horizon).all()
            or not part.groupby(KEY).model.nunique().eq(16).all()
        ):
            raise ValueError(f"Incomplete grid on {ds}")
        parts.append(part)
    table = pd.concat(parts, ignore_index=True).sort_values(CONFIG).reset_index(drop=True)
    if table.n.sum() != MANIFEST["rows"] or table.n_windows.sum() != 1_691_184:
        raise ValueError("Unexpected totals")
    return table


def pool(scores, keys=("dataset", "model"), equal=False):
    """Average coverage first. Take its absolute distance from 80% once per pool."""
    keys = list(keys)
    fields = ["smape", "coverage", "width", "imae", "interval_score"]
    groups = scores.groupby(keys)
    if equal:
        out = groups[fields].mean()
    else:
        weighted = scores[fields].mul(scores.n, axis=0).join(scores[keys])
        out = weighted.groupby(keys).sum().div(groups.n.sum(), axis=0)
    out["ice"] = (out.coverage - 0.8).abs()
    np.testing.assert_allclose(out.interval_score, out.width + 10 * out.imae)
    return out


def prepared_series():
    """Load the original single-target CSVs independently of the forecast archive."""
    series = {}
    for item in MANIFEST["prepared_series"]:
        ds = item["dataset"]
        path = ROOT / "datasets_ready" / item["file"]
        check_file(path, item)
        frame = pd.read_csv(path, float_precision="round_trip")
        if list(frame) != [item["time"], item["target"]] or frame[item["time"]].isna().any():
            raise ValueError(f"Unexpected time or target column for {ds}")
        y = frame[item["target"]].to_numpy(dtype=np.float64, copy=True)
        if len(y) != item["rows"] or not np.isfinite(y).all():
            raise ValueError(f"Unexpected input length or missing values for {ds}")
        series[ds] = y
    return series


def series_values(db):
    """Align the CSVs with scored observations by row position, never by timestamp."""
    series = prepared_series()
    targets = db.execute("""
        SELECT dataset_name AS dataset, horizon_idx AS idx, min(target_true) AS y,
               max(target_true) AS upper_y, max(dataset_size) AS length
        FROM forecasts GROUP BY ALL
    """).df()
    if set(targets.dataset) != set(series) or not targets.y.eq(targets.upper_y).all():
        raise ValueError("Inconsistent datasets or observed values in the forecast archive.")
    for ds, rows in targets.groupby("dataset"):
        values = series[ds]
        if not rows.length.eq(len(values)).all() or not rows.idx.between(0, len(values)-1).all():
            raise ValueError(f"Unexpected source indices for {ds}")
        # Decimal CSV readers can differ in the last binary digits. Preserve
        # the archived float at scored positions after checking the agreement.
        np.testing.assert_allclose(values[rows.idx], rows.y, rtol=0, atol=2e-11, err_msg=ds)
        values[rows.idx] = rows.y
    return series


def order_counts(db):
    """Match the fitted orders to the individual AutoARIMA windows."""
    keys = KEY + ["window_idx"]
    fitted = pd.read_csv(INPUT / "fit_orders.csv.gz")
    windows = db.execute("""
        SELECT DISTINCT dataset_name AS dataset, data_scenario AS scenario,
               configured_context_length AS context, horizon_length AS horizon, window_idx
        FROM forecasts WHERE model_name='AutoARIMA'
    """).df()
    matched = windows.merge(fitted, on=keys, how="outer", validate="one_to_one", indicator=True)
    if len(matched) != 105_699 or not matched["_merge"].eq("both").all():
        raise ValueError("AutoARIMA orders and forecast windows differ")
    return matched.groupby(["dataset", "p", "d", "q"]).size().rename("windows").reset_index()


def examples(db, series):
    """Select the EdgeTraffic illustration and the largest eligible NAB drop."""
    traffic = (
        db.execute("""
        SELECT horizon_idx - 960 AS idx, target_true, p50, lo AS p10, hi AS p90,
               ice::BOOLEAN AS interval_violation
        FROM results WHERE dataset_name='EdgeTraffic' AND model_name='TiRex'
        AND data_scenario='FixedContextScenario' AND configured_context_length=900
        AND horizon_length=60 AND horizon_idx BETWEEN 2960 AND 3960 ORDER BY idx
    """)
        .df()
        .set_index("idx")
    )
    np.testing.assert_array_equal(traffic.index, np.arange(2000, 3001))
    y = series[NAB]
    h = 24
    changes = np.diff(y, prepend=y[0])
    origin = min(range(240 + h, len(y) - h + 1, h), key=lambda i: changes[i : i + h].min())
    example = {
        "configured_context": 240,
        "horizon": h,
        "origin": origin,
        "drop_index": origin + int(changes[origin : origin + h].argmin()),
        "history_tail": y[origin - 120 : origin].tolist(),
        "predictions": {},
    }
    for model in ["Toto2_313M", "TiRex"]:
        rows = db.execute(
            """
            SELECT horizon_idx, target_true, p10, p50, p90 FROM forecasts
            WHERE dataset_name=? AND model_name=? AND data_scenario='FixedContextScenario'
            AND configured_context_length=240 AND horizon_length=24 AND horizon_start_idx=?
            ORDER BY horizon_idx
        """,
            [NAB, model, origin],
        ).df()
        np.testing.assert_array_equal(rows.horizon_idx, np.arange(origin, origin + h))
        np.testing.assert_array_equal(rows.target_true, y[origin : origin + h])
        example["predictions"][model] = rows.to_dict("list")
    return traffic, example
