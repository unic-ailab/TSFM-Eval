"""Derive the manuscript tables, the underlying comparisons and the figure data."""

import numpy as np
import pandas as pd

from .extract import FC, FH, KEY, MIXED, NAB, pool
from .supplement import DATASETS, LABELS, METRICS, best, leaders

TSFM = "FoundationModel"
ANCHOR = {d: {"EdgeTraffic": 60, "SPY": 5}.get(d, 24) for d in DATASETS}
PAIRS = [("Toto", "Toto2_313M"), ("TimesFM", "TimesFM3"), ("TiRex", "TiRex2")]
NAMES = {
    **LABELS,
    "ARIMA": "ARIMA(1,1,1)",
    "RunningAverage": "Historic average",
    "Toto": "Toto 1.0",
}


def design(s, series):
    # Units, target descriptions, checkpoint names and sizes are study metadata.
    info = {
        "EdgeTraffic": ("1 s", "Vehicle counts at road intersection"),
        "MixGridCY": ("1 h", "Electricity demand in Cyprus"),
        "MixGridPL": ("1 h", "Electricity demand in Poland"),
        "pv_energy": ("1 h", "Photovoltaic energy production"),
        "SPY": ("1 trading day", "SPDR S&P 500 ETF closing price"),
        NAB: ("5 min (nominal)", "Machine temperature"),
    }
    datasets = pd.DataFrame(
        [(DATASETS[d], len(series[d]), *info[d]) for d in info],
        columns=["dataset", "observations", "resolution", "target"],
    )
    grid = []
    for ds in info:
        by_series = s[s.dataset.eq(ds)]
        row = {"dataset": DATASETS[ds]}
        for scenario, label in [(FC, "FixedC"), (FH, "FixedH"), (MIXED, "Mixed")]:
            sub = by_series[by_series.scenario.eq(scenario)]
            for col in ("context", "horizon"):
                row[label + "_" + col] = ", ".join(map(str, sorted(sub[col].unique())))
        grid.append(row)
    checkpoints = pd.DataFrame(
        [
            ("Chronos-2", "amazon/chronos-2", 119.5),
            ("Moirai-2.0", "Salesforce/moirai-2.0-R-small", 11.4),
            ("Sundial", "thuml/sundial-base-128m", 128.3),
            ("TiRex", "NX-AI/TiRex", 35),
            ("TiRex2", "NX-AI/TiRex-2", 82.5),
            ("TimesFM", "google/timesfm-2.5-200m-pytorch", 231.3),
            ("TimesFM3", "google/timesfm-3.0-pytorch", 330.7),
            ("Toto", "Datadog/Toto-Open-Base-1.0", 151.3),
            ("Toto2_313M", "Datadog/Toto-2.0-313m", 312.7),
        ],
        columns=["model", "checkpoint", "approx_parameters_millions"],
    )
    if set(checkpoints.model) != set(s[s.family.eq(TSFM)].model):
        raise ValueError("Unexpected checkpoint roster")
    checkpoints["model"] = checkpoints.model.map(NAMES)
    return {
        "01_datasets": datasets,
        "02_settings": pd.DataFrame(grid),
        "03_checkpoints": checkpoints,
    }


def nondominated(rows, objectives):
    x = rows[list(objectives)].to_numpy()
    dominates = (x[:, None] <= x).all(axis=2) & (x[:, None] < x).any(axis=2)
    return rows.loc[~dominates.any(axis=0)]


def compare_settings(s):
    """Count ties once at the family level. Evaluate the same candidate for all quality filters."""
    settings = []
    flags = []
    for key, block in s.groupby(KEY):
        row = dict(zip(KEY, key))
        row["windows"] = int(block.n_windows.iloc[0])
        for metric in METRICS:
            row["tsfm_" + metric] = best(block, metric).family.eq(TSFM).any()
        for label, family in [("foundation", TSFM), ("statistical", "StatisticalModel")]:
            group = best(block[block.family.eq(family)], "smape")
            row[label + "_model"] = " / ".join(group.model)
            row[label + "_smape"] = group.smape.iloc[0]
        gpu = block[block.device.eq("gpu")].copy()
        if len(gpu) != 10 or len(best(gpu, "smape")) != 1:
            raise ValueError(f"Unexpected GPU roster or tied reference on {key}")
        leader = best(gpu, "smape").iloc[0]
        for metric in ["smape", "total_p50", "total_p90", "interval_score", "ice"]:
            winners = best(gpu, metric)
            row["gpu_" + metric] = " / ".join(winners.model)
            gpu["wins_" + metric] = gpu.index.isin(winners.index)
        for tol in (2.5, 5, 10):
            allowed = gpu[gpu.smape <= (1 + tol / 100) * leader.smape]
            row[f"candidate_{tol}"] = gpu.loc[allowed.total_p50.idxmin(), "model"]
            row[f"ratio_{tol}"] = leader.total_p50 / allowed.total_p50.min()
            row[f"half_p50_{tol}"] = row[f"ratio_{tol}"] >= 2
        close = gpu[gpu.smape <= 1.05 * leader.smape]
        row["half_p90_5"] = close.total_p90.min() <= leader.total_p90 / 2
        fast = close[close.total_p50 <= leader.total_p50 / 2]
        quality = fast[fast.interval_score <= leader.interval_score]
        gpu["half_within_5"] = gpu.index.isin(fast.index)
        gpu["also_IS"] = gpu.index.isin(quality.index)
        gpu["also_IS_ICE"] = gpu.also_IS & (
            (5 * gpu.misses - gpu.n).abs() <= abs(5 * leader.misses - leader.n)
        )
        row["also_IS"] = not quality.empty
        row["also_IS_ICE"] = gpu.also_IS_ICE.any()
        for objectives in [("total_p50", "smape"), ("total_p50", "smape", "interval_score")]:
            members = nondominated(gpu, objectives)
            gpu[f"frontier_{len(objectives)}"] = gpu.index.isin(members.index)
        settings.append(row)
        flags.append(gpu)
    return pd.DataFrame(settings), pd.concat(flags, ignore_index=True)


def paired_rows(report):
    """One row per model pair and metric, first model minus second model."""
    rows = []
    for pair in report["paired"]:
        for i, metric in enumerate(report["comparison_order"]):
            rows.append(
                [
                    *map(NAMES.get, pair["models"]),
                    metric,
                    pair["delta"][i],
                    *pair["288"][i],
                    *pair["2016"][i],
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "first",
            "second",
            "metric",
            "difference",
            "low_288",
            "high_288",
            "low_2016",
            "high_2016",
        ],
    )


def accuracy_tables(s, pooled, equal, wins, cases, rob, orders):
    t, detail = {}, {}
    families = s.set_index("model").family.to_dict()
    nab = pooled.loc[NAB].sort_values("smape").reset_index()
    nab.insert(1, "family", nab.model.map(families))
    nab["model"] = nab.model.map(NAMES)
    t["04_nab_models"] = nab[
        ["model", "family", "smape", "coverage", "ice", "imae", "width", "interval_score"]
    ]
    horizons = wins[wins.dataset.eq(NAB) & wins.scenario.eq(FC)].sort_values("horizon").copy()
    horizons.insert(0, "hours", horizons.horizon / 12)
    t["05_nab_horizons"] = horizons[
        [
            "hours",
            "windows",
            "smape_models",
            "smape",
            "ice_models",
            "ice",
            "interval_score_models",
            "interval_score",
        ]
    ]
    detail["paired_differences"] = paired = paired_rows(rob["nab"])
    t["06_nab_pairs"] = paired[paired.metric.eq("sMAPE")].copy()

    leaders_by_metric, sensitivity, coverage = [], [], []
    for ds in DATASETS:
        row = {"dataset": DATASETS[ds]}
        for metric in METRICS:
            field = pooled.loc[ds, metric]
            model = field.idxmin()
            row[metric + "_model"] = NAMES[model]
            row[metric] = field.min()
            alternate = equal.loc[ds, metric].idxmin()
            sensitivity.append([ds, metric, model, alternate, model == alternate])
        leaders_by_metric.append(row)
        model = pooled.loc[ds, "ice"].idxmin()
        b = s[s.dataset.eq(ds) & s.model.eq(model)]
        coverage.append(
            [
                ds,
                model,
                pooled.loc[(ds, model), "ice"],
                np.average(b.ice, weights=b.n),
                b.coverage.min(),
                b.coverage.max(),
            ]
        )
    t["07_pooled_leaders"] = pd.DataFrame(leaders_by_metric)
    detail["sensitivity"] = pd.DataFrame(
        sensitivity, columns=["dataset", "metric", "pooled", "equal", "agree"]
    )
    detail["coverage"] = pd.DataFrame(
        coverage, columns=["dataset", "model", "pooled", "mean_abs", "min", "max"]
    )
    detail["equal_settings"] = equal.reset_index()
    detail["scenario_pools"] = pool(s, ["dataset", "scenario", "model"]).reset_index()
    t["08_arima"] = (
        pooled.reset_index()
        .query("model in ['ARIMA','AutoARIMA']")[
            ["dataset", "model", "smape", "coverage", "interval_score"]
        ]
        .copy()
    )

    mixed = s[s.scenario.eq(MIXED) & s.family.eq(TSFM)].sort_values("input_length")
    ends = mixed.groupby(["dataset", "model", "horizon"]).smape.agg(["first", "last", "size"])
    if not ends["size"].eq(3).all():
        raise ValueError("Missing mixed history length")
    ends["lower_long"] = ends["last"] < ends["first"]
    detail["history_endpoints"] = ends.reset_index()
    tsfm_wins = cases[cases.scenario.eq(MIXED)].groupby("dataset").tsfm_smape.sum()
    detail["mixed_by_horizon"] = (
        ends.groupby(level=["dataset", "horizon"]).lower_long.agg(["sum", "count"]).reset_index()
    )
    t["09_mixed_history"] = pd.DataFrame(
        {
            "wins_of_9": tsfm_wins,
            "longer_wins_of_27": ends.groupby(level="dataset").lower_long.sum(),
        }
    ).reset_index()

    changes = {}
    for old, new in PAIRS:
        changes[NAMES[new]] = pooled.xs(new, level="model") - pooled.xs(old, level="model")
    detail["checkpoint_deltas"] = pd.concat(changes, names=["successor"]).reset_index()
    delta = pd.DataFrame({name: df.smape for name, df in changes.items()})
    for metric in ("smape", "ice", "imae"):
        delta.loc[metric + " improved (out of 6)"] = [
            int(df[metric].lt(0).sum()) for df in changes.values()
        ]
    t["A1_checkpoint_scores"] = delta.rename_axis("dataset").reset_index()

    dist = orders.groupby("dataset").windows.agg(["sum", "size"])
    mode = orders.loc[orders.groupby("dataset").windows.idxmax()].set_index("dataset")
    dist = dist.rename(columns={"sum": "total_windows", "size": "distinct_orders"}).join(mode)
    dist["share_pct"] = 100 * dist.windows / dist.total_windows
    t["A4_orders"] = dist.reset_index()
    return t, detail


def timing_tables(s, cases, flags):
    t, detail = {}, {}
    ref = s[s.scenario.eq(FC) & s.horizon.eq(s.dataset.map(ANCHOR))]
    detail["reference"] = ref
    tsfm = ref[ref.family.eq(TSFM)]
    base = tsfm.loc[tsfm.groupby("dataset").total_p50.idxmin()].set_index("dataset")
    best_point = tsfm.loc[tsfm.groupby("dataset").smape.idxmin()].set_index("dataset")
    cols = ["model", "smape", "total_p50", "total_p90"]
    summary = base[["n_windows", *cols]].join(
        best_point[cols], lsuffix="_fast", rsuffix="_accurate"
    )
    summary["fit_share_pct"] = 100 * ref[ref.model.eq("PatchTST")].set_index("dataset").fit_share
    summary["median_ratio"] = summary.total_p50_accurate / summary.total_p50_fast
    t["10_reference"] = summary.reset_index()

    def counts(cols):
        out = cases.groupby("dataset")[cols].sum()
        out.insert(0, "settings", cases.groupby("dataset").size())
        out.loc["Total"] = out.sum()
        return out.reset_index()

    t["11_tolerance"] = counts(["half_p50_2.5", "half_p50_5", "half_p50_10", "half_p90_5"])
    t["12_evidence"] = counts(
        ["tsfm_smape", "tsfm_imae", "tsfm_interval_score", "half_p50_5", "also_IS", "also_IS_ICE"]
    )
    nab = s[s.scenario.eq(FC) & s.dataset.eq(NAB) & s.horizon.isin([24, 672])]
    selected = ["Chronos-2", "Toto2_313M", "TiRex", "PatchTST", "ARIMA", "AutoARIMA", "Naive"]
    t["13_nab_time"] = nab[nab.model.isin(selected)][
        [
            "model",
            "device",
            "horizon",
            "n_windows",
            "fit_p50",
            "predict_p50",
            "total_p50",
            "total_p90",
        ]
    ]
    checkpoint_runs = pd.concat([ref, nab[nab.horizon.eq(672)]])
    t["A2_prediction_ms"] = checkpoint_runs.pivot(
        index=["dataset", "horizon"], columns="model", values="predict_mean"
    )[[m for pair in (PAIRS[1], PAIRS[2], PAIRS[0]) for m in pair]].reset_index()
    gpu_cols = [
        "wins_total_p50",
        "wins_total_p90",
        "wins_smape",
        "wins_interval_score",
        "frontier_3",
    ]
    t["A3_gpu"] = (
        flags.groupby("model")[gpu_cols]
        .sum()
        .sort_values("frontier_3", ascending=False)
        .reset_index()
    )
    t["A5_cpu"] = ref[ref.device.eq("cpu")][
        ["dataset", "n_windows", "model", "total_p50", "total_p90"]
    ]
    detail["gpu"] = flags
    cpu = s[s.model.isin(["ARIMA", "AutoARIMA"])].pivot(
        index=KEY, columns="model", values=["total_p50", "smape"]
    )
    detail["cpu"] = pd.DataFrame(
        {
            "point_win": cpu.smape.AutoARIMA < cpu.smape.ARIMA,
            "ratio": cpu.total_p50.AutoARIMA / cpu.total_p50.ARIMA,
        }
    ).reset_index()
    ratios = []
    for scenario, field in [(FC, "horizon"), (FH, "input_length")]:
        sweep = s[s.family.eq(TSFM) & s.scenario.eq(scenario)].sort_values(field)
        times = sweep.groupby(["dataset", "model"]).total_p50.agg(["first", "last"])
        times["ratio"] = times["last"] / times["first"]
        ratios.append(times.assign(scenario=scenario).reset_index())
    detail["sweep_ratios"] = pd.concat(ratios, ignore_index=True)
    return t, detail


def compute(db, s, series, orders, rob, samples):
    """All calculations use the current run. Reference files are checked separately."""
    traffic, drop = samples
    pooled = pool(s)
    wins = leaders(s)
    cases, flags = compare_settings(s)
    tables = design(s, series)
    a, ad = accuracy_tables(s, pooled, pool(s, equal=True), wins, cases, rob, orders)
    b, bd = timing_tables(s, cases, flags)
    tables.update(a)
    tables.update(b)
    context = pd.concat(
        [
            pd.DataFrame(case["rows"]).assign(
                dataset=ds, horizon=case["horizon"], shared_origins=case["shared_origins"]
            )
            for ds, case in rob["context"].items()
        ],
        ignore_index=True,
    )
    detail = {
        "scores": s,
        "pooled": pooled.reset_index(),
        "autoarima_orders": orders,
        "winners": wins,
        "settings": cases,
        "shared_origins": context,
        "traffic_example": traffic.reset_index(),
        **ad,
        **bd,
    }
    detail["nab_example"] = pd.concat(
        [pd.DataFrame(data).assign(model=m) for m, data in drop["predictions"].items()],
        ignore_index=True,
    )
    event = detail["nab_example"]
    event["covered"] = event.target_true.between(
        np.minimum(event.p10, event.p90), np.maximum(event.p10, event.p90)
    )
    detail["nab_history"] = pd.DataFrame(
        {
            "horizon_idx": np.arange(drop["origin"] - 72, drop["origin"]),
            "observed": drop["history_tail"][-72:],
        }
    )
    detail["crossings"] = s.groupby("model")[["crossed", "n"]].sum().reset_index()
    detail["patchtst_raw_vs_ordered"] = db.execute("""
        SELECT count(*) AS n, sum(quantile_crossed)::BIGINT AS crossed,
               abs(avg((target_true<p10 OR target_true>p90)::INT)-.2) AS raw_ice,
               -- The earlier scorer tested the lower endpoint first. When bounds
               -- cross, the branches overlap. Keep this only for the historical check.
               avg(CASE WHEN target_true<p10 THEN p10-target_true
                        WHEN target_true>p90 THEN target_true-p90 ELSE 0 END) AS raw_imae,
               abs(avg(ice)-.2) AS ordered_ice, avg(iae) AS ordered_imae
        FROM results WHERE dataset_name='EdgeTraffic' AND model_name='PatchTST'
        AND data_scenario='FixedContextScenario' AND horizon_length=1800
    """).df()
    return dict(sorted(tables.items())), detail
