"""Write the analysis, then check it against the archived results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import extract, figures, supplement


def compare_frame(frame, name, keys):
    """Match identifiers and counts exactly. Allow only numeric summation noise."""
    saved = pd.read_csv(extract.HERE / f"{name}.csv", float_precision="round_trip")
    if set(frame.columns) != set(saved.columns):
        raise ValueError(f"{name}: columns differ")
    a = frame[saved.columns].sort_values(keys).reset_index(drop=True)
    b = saved.sort_values(keys).reset_index(drop=True)
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        raise ValueError(f"{name}: duplicate keys")
    max_delta = 0.0
    for col in b:
        if b[col].dtype.kind == "f":
            np.testing.assert_allclose(
                a[col], b[col], atol=1e-10, rtol=1e-10, err_msg=f"{name}.{col}"
            )
            max_delta = max(max_delta, float((a[col] - b[col]).abs().max()))
        else:
            pd.testing.assert_series_equal(a[col], b[col], check_dtype=False, check_exact=True)
    return {"rows": len(a), "max_abs_difference": max_delta}


def compare_json(a, b):
    if isinstance(b, dict):
        if a.keys() != b.keys():
            raise ValueError("Robustness keys differ")
        for key in b:
            compare_json(a[key], b[key])
    elif isinstance(b, list):
        for x, y in zip(a, b, strict=True):
            compare_json(x, y)
    elif isinstance(b, float):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    elif a != b:
        raise ValueError(f"Robustness mismatch: {a} versus {b}")


def check(tables, detail, rob):
    """These files and published counts are used only for checking the new run."""
    s = detail["scores"]
    cases = detail["settings"]
    report = {}
    for name, keys in [
        ("scores", extract.CONFIG),
        ("pooled", ["dataset", "model"]),
        ("autoarima_orders", ["dataset", "p", "d", "q"]),
    ]:
        report[name] = compare_frame(detail[name], name, keys)
    compare_json(rob, json.loads((extract.HERE / "robustness.json").read_text(encoding="utf-8")))
    report["robustness"] = "Matched paired scores, intervals and shared origins"
    np.testing.assert_array_equal(tables["11_tolerance"].iloc[-1, 1:], [138, 49, 78, 103, 77])
    np.testing.assert_array_equal(
        tables["12_evidence"].iloc[-1, 1:], [138, 121, 53, 127, 78, 17, 8]
    )
    np.testing.assert_array_equal(tables["09_mixed_history"].iloc[:, 1:].sum(), [45, 138])
    np.testing.assert_array_equal(
        tables["A1_checkpoint_scores"].iloc[-3:, 1:], [[6, 4, 3], [5, 3, 0], [6, 4, 0]]
    )
    np.testing.assert_array_equal(
        [
            len(tables),
            len(s),
            s.n.sum(),
            s.n_windows.sum(),
            s.loc[s.device.eq("gpu"), "n_windows"].sum(),
        ],
        [18, 2208, 26_053_728, 1_691_184, 1_056_990],
    )
    enough = cases[cases.windows.ge(30)]
    np.testing.assert_array_equal(
        [
            len(enough),
            enough.half_p50_5.sum(),
            cases.gpu_total_p50.eq(cases.gpu_total_p90).sum(),
            cases.gpu_total_p50.eq(cases.gpu_smape).sum(),
            cases.gpu_interval_score.eq(cases.gpu_smape).sum(),
            detail["cpu"].point_win.sum(),
        ],
        [121, 74, 136, 1, 68, 95],
    )
    for scenario, expected in [(extract.FC, [54, 45, 33]), (extract.FH, [54, 38, 2])]:
        times = detail["sweep_ratios"]
        ratios = times.loc[times.scenario.eq(scenario), "ratio"]
        np.testing.assert_array_equal(
            [len(ratios), ratios.gt(1).sum(), ratios.ge(2).sum()], expected
        )
    counts = detail["crossings"].set_index("model").crossed
    if counts[counts.gt(0)].to_dict() != {"PatchTST": 96315, "TiRex": 123, "Moirai-2.0": 3}:
        raise ValueError("Unexpected crossing counts")
    event = detail["nab_example"]
    hits = event.target_true.between(
        np.minimum(event.p10, event.p90), np.maximum(event.p10, event.p90)
    )
    np.testing.assert_array_equal(hits.groupby(event.model).sum(), [7, 7])
    fixed = cases.loc[cases.scenario.eq(extract.FC)]
    np.testing.assert_array_equal(
        [
            int((fixed.foundation_smape < fixed.statistical_smape).sum()),
            detail["sensitivity"].agree.sum(),
            detail["gpu"].frontier_3.sum(),
        ],
        [38, 24, 557],
    )
    report["paper"] = (
        "Verified grid, timing comparisons, scenario counts, checkpoint wins, crossings and example coverage"
    )
    return report


def export(output, tables, detail, rob, series, samples):
    """Keep archived references separate from the regenerated outputs."""
    output = Path(output).expanduser().resolve()
    if output in {extract.ROOT, extract.HERE, extract.INPUT}:
        raise ValueError("Select a separate output directory to protect the reference files.")
    for subdir, data in [("tables", tables), ("analysis", detail)]:
        d = output / subdir
        d.mkdir(exist_ok=True, parents=True)
        for key, frame in data.items():
            frame.to_csv(d / f"{key}.csv", index=False)
    (output / "robustness.json").write_text(json.dumps(rob, indent=2) + "\n", encoding="utf-8")
    figures.render(detail["scores"], series, samples, detail, rob, output / "figures")
    with plt.rc_context():
        supplement.render(detail["scores"], output / "Supplement_S1.pdf")
    return output


def verify(output, tables, detail, rob):
    report = check(tables, detail, rob)
    for i in range(1, 15):
        for ext in ["pdf", "png"]:
            files = list((output / "figures").glob(f"{i:02}_*.{ext}"))
            if len(files) != 1 or not files[0].stat().st_size:
                raise ValueError(f"Check output for Figure {i} ({ext})")
    report.update(
        tables=len(tables),
        figures=14,
        settings=len(detail["settings"]),
        forecast_rows=int(detail["scores"].n.sum()),
    )
    (output / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
