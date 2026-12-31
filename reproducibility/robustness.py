"""Recreate paired block bootstrap intervals and matched-origin comparisons."""

from itertools import combinations

import numpy as np
import pandas as pd

NAB = "nab_machine_temperature"
NAB_MODELS = ("Toto2_313M", "ARIMA", "AutoARIMA", "TiRex", "Naive")
NAB_ROWS = 511_176
NAB_LENGTH = 22_695
NAB_KEYS = ["data_scenario", "context_length", "horizon_length", "window_idx", "horizon_idx"]
CONTEXT_SWEEPS = {"EdgeTraffic": (60, 7_478), "MixGridPL": (24, 12_407)}
BOOTSTRAP_REPLICATES = 10_000
BLOCK_LENGTHS = (288, 2016)
SEED = 20261123


def read_nab(connection, model):
    fields = ", ".join(NAB_KEYS + ["target_true", "sape", "ice", "iae"])
    ordering = ", ".join(NAB_KEYS)
    frame = connection.execute(
        f"SELECT {fields} FROM results WHERE dataset_name=? AND model_name=? ORDER BY {ordering}",
        (NAB, model),
    ).df()
    if len(frame) != NAB_ROWS or not np.isfinite(frame.iloc[:, -4:]).all().all():
        raise ValueError(f"Unexpected NAB data for {model}: {len(frame):,} rows")
    if frame.duplicated(NAB_KEYS).any():
        raise ValueError(f"Duplicate NAB forecast key for {model}")
    return frame


def circular_blocks(values, length):
    padded = np.concatenate([values, values[: length - 1]])
    sums = np.concatenate([[0.0], np.cumsum(padded)])
    return sums[length:] - sums[:-length]


def bootstrap_statistics(values, weights, block_lengths=BLOCK_LENGTHS):
    """Resample calendar-ordered groups while retaining each group's row weight."""
    point = values.sum(axis=0) / weights.sum()
    results = {}
    for length in block_lengths:
        rng = np.random.default_rng(SEED)
        n = len(weights)
        full_blocks, remainder = divmod(n, length)
        starts = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, full_blocks))
        weight_sum = circular_blocks(weights, length)[starts].sum(axis=1)
        remainder_start = rng.integers(0, n, BOOTSTRAP_REPLICATES)
        if remainder:
            weight_sum += circular_blocks(weights, remainder)[remainder_start]
        measures = []
        for column in values.T:
            numerator = circular_blocks(column, length)[starts].sum(axis=1)
            if remainder:
                numerator += circular_blocks(column, remainder)[remainder_start]
            measures.append(numerator / weight_sum)
        results[str(length)] = np.asarray(measures).T
    return point, results


def nab_comparisons(connection):
    reference = read_nab(connection, NAB_MODELS[0])
    idx = reference.horizon_idx.to_numpy()
    weights = np.bincount(idx, minlength=NAB_LENGTH)
    if len(weights) != NAB_LENGTH or weights.sum() != NAB_ROWS:
        raise ValueError("NAB target indices fall outside the verified input series.")
    grouped = []
    for model in NAB_MODELS:
        frame = reference if model == NAB_MODELS[0] else read_nab(connection, model)
        pd.testing.assert_frame_equal(frame[NAB_KEYS], reference[NAB_KEYS])
        np.testing.assert_allclose(frame.target_true, reference.target_true, rtol=0, atol=1e-9)
        grouped.extend(
            np.bincount(idx, weights=frame[field], minlength=NAB_LENGTH)
            for field in ("sape", "ice", "iae")
        )
        print(f"Verified matched forecast keys and targets for {model}", flush=True)
    points, distributions = bootstrap_statistics(np.column_stack(grouped), weights)
    pair_results = []
    for left, right in combinations(range(len(NAB_MODELS)), 2):
        point = points.reshape(-1, 3).copy()
        point[:, 1] = np.abs(point[:, 1] - 0.20)
        entry = {
            "models": [NAB_MODELS[left], NAB_MODELS[right]],
            "delta": (point[left] - point[right]).tolist(),
        }
        for length, values in distributions.items():
            metrics = values.reshape(BOOTSTRAP_REPLICATES, -1, 3).copy()
            metrics[:, :, 1] = np.abs(metrics[:, :, 1] - 0.20)
            delta = metrics[:, left, :] - metrics[:, right, :]
            entry[length] = np.quantile(delta, [0.025, 0.975], axis=0).T.tolist()
        pair_results.append(entry)
    return {
        "comparison_order": ["sMAPE", "ICE", "IMAE"],
        "matched_rows_per_model": NAB_ROWS,
        "distinct_scored_targets": int(np.count_nonzero(weights)),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "seed": SEED,
        "block_lengths": list(BLOCK_LENGTHS),
        "paired": pair_results,
    }


def matched_contexts(connection, dataset, horizon, series_length):
    frame = connection.execute(
        """
        SELECT configured_context_length, context_length, window_idx, horizon_start_idx,
               horizon_idx, target_true, sape, ice, iae
        FROM results
        WHERE dataset_name=? AND model_name='TimesFM3'
          AND data_scenario='FixedHorizonScenario' AND horizon_length=?
        ORDER BY configured_context_length, horizon_start_idx, horizon_idx
        """,
        (dataset, horizon),
    ).df()
    origins = None
    for context, group in frame.groupby("configured_context_length"):
        n_windows = (series_length - int(context) - horizon) // horizon
        starts = group.horizon_start_idx.unique()
        expected = np.arange(
            int(context) + horizon, int(context) + horizon + n_windows * horizon, horizon
        )
        np.testing.assert_array_equal(starts, expected)
        np.testing.assert_array_equal(
            group.horizon_idx.to_numpy(), (expected[:, None] + np.arange(horizon)).ravel()
        )
        if (
            len(group) != n_windows * horizon
            or not group.context_length.eq(context + horizon).all()
        ):
            raise ValueError(f"Unexpected {dataset} window layout at C={context}.")
        if not np.isfinite(group[["target_true", "sape", "ice", "iae"]]).all().all():
            raise ValueError(f"Nonfinite forecast scores at {dataset}, C={context}.")
        origins = set(starts) if origins is None else origins.intersection(starts)
    if not origins or frame.configured_context_length.nunique() != 7:
        raise ValueError(f"Expected seven context lengths with shared origins on {dataset}.")
    summary = []
    ref = None
    for context, group in frame.groupby("configured_context_length"):
        paired = group[group.horizon_start_idx.isin(origins)]
        if len(paired) != len(origins) * horizon:
            raise ValueError(f"Incomplete shared blocks at {dataset}, C={context}.")
        keys = paired[["horizon_start_idx", "horizon_idx", "target_true"]].reset_index(drop=True)
        if ref is None:
            ref = keys
        else:
            pd.testing.assert_frame_equal(keys, ref)
        summary.append(
            {
                "configured_context": int(context),
                "observed_context": int(context + horizon),
                "original_origins": int(group.horizon_start_idx.nunique()),
                "original_smape": float(group.sape.mean()),
                "paired_smape": float(paired.sape.mean()),
                "paired_ice": float(abs(paired.ice.mean() - 0.2)),
                "paired_imae": float(paired.iae.mean()),
            }
        )
    print(f"{dataset}: matched all seven contexts on {len(origins)} origins", flush=True)
    return {"horizon": horizon, "shared_origins": len(origins), "rows": summary}


def analyze(conn):
    nab = nab_comparisons(conn)
    contexts = {
        dataset: matched_contexts(conn, dataset, horizon, length)
        for dataset, (horizon, length) in CONTEXT_SWEEPS.items()
    }
    return {"nab": nab, "context": contexts}
