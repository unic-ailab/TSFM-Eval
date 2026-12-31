"""Render the 18 pages of Supplement S1 from recomputed configuration scores."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

NAB = "nab_machine_temperature"
DATASETS = {
    "EdgeTraffic": "EdgeTraffic",
    "MixGridCY": "MixGridCY",
    "MixGridPL": "MixGridPL",
    "SPY": "SPY",
    NAB: "NAB Temperature",
    "pv_energy": "PV Energy",
}
ORDER = ["EdgeTraffic", "MixGridPL", "SPY", "MixGridCY", "pv_energy", NAB]
LABELS = {
    "ARIMA": "ARIMA",
    "RunningAverage": "Hist. avg.",
    "RWD": "RWD",
    "PatchTST": "PatchTST",
    "Chronos-2": "Chronos-2",
    "Moirai-2.0": "Moirai 2.0",
    "Sundial": "Sundial",
    "TiRex": "TiRex 1",
    "TimesFM": "TimesFM 2.5",
    "Toto": "Toto 1",
    "Naive": "Naive",
    "Theta": "Theta",
    "AutoARIMA": "AutoARIMA",
    "TiRex2": "TiRex 2",
    "TimesFM3": "TimesFM 3",
    "Toto2_313M": "Toto 2.0",
}
SCENARIOS = ["FixedContextScenario", "FixedHorizonScenario", "MixedScenario"]
METRICS = ["smape", "ice", "imae", "interval_score"]
KEY = ["dataset", "scenario", "context", "horizon"]
COLORS = ["#245883", "#dc8b24", "#579974", "#965b83", "#568fa5", "#9d7253", "#4d4d55"]
UNITS = {"EdgeTraffic": ("s", 1), "SPY": ("trading days", 1), NAB: ("h", 12)}


def ranking_values(rows, metric):
    # All models in a setting have n identical. Rank exact 80% ICE by |5*misses-n|.
    if metric == "ice":
        return (5 * rows.misses.astype("int64") - rows.n).abs()
    return rows[metric]


def best(rows, metric):
    values = ranking_values(rows, metric)
    return rows.loc[values.eq(values.min())]


def leaders(scores):
    records = []
    for key, block in scores.groupby(KEY):
        if (
            len(block) != len(LABELS)
            or set(block.model) != set(LABELS)
            or block.n_windows.nunique() != 1
            or block.n.nunique() != 1
        ):
            raise ValueError(f"Incomplete or unbalanced setting {key}")
        row = dict(zip(KEY, key))
        row["windows"] = int(block.n_windows.iloc[0])
        for metric in METRICS:
            winners = best(block, metric)
            row[metric] = float(winners[metric].iloc[0])
            row[metric + "_models"] = " / ".join(
                LABELS[m] for m in LABELS if m in set(winners.model)
            )
        records.append(row)
    result = pd.DataFrame(records)
    counts = result.groupby(["dataset", "scenario"]).size().unstack()
    assert set(counts.index) == set(ORDER) and len(result) == 138
    assert (counts[SCENARIOS].to_numpy() == [7, 7, 9]).all()
    return result


def bars(rows, scenario, levels, colors, size, heading=""):
    fig, axes = plt.subplots(3, 1, figsize=size, sharex=True, layout="constrained")
    ds = rows.dataset.iloc[0]
    unit, scale = UNITS.get(ds, ("h", 1))
    field = "horizon" if scenario == SCENARIOS[0] else "input_length"
    name = "Horizon" if field == "horizon" else "Observed input"
    ticks = np.arange(len(LABELS))
    width = 0.84 / len(levels)
    for axis, (metric, ylabel) in zip(
        axes, [("ice", "ICE"), ("smape", "sMAPE (%)"), ("imae", "IMAE")]
    ):
        for i, (level, color) in enumerate(zip(levels, colors, strict=True)):
            values = rows.loc[rows[field].eq(level)].set_index("model").loc[list(LABELS), metric]
            offset = (i - (len(levels) - 1) / 2) * width
            axis.bar(
                ticks + offset,
                values,
                width=width * 0.94,
                color=color,
                label=f"{level / scale:g}",
                linewidth=0,
            )
        axis.set_ylim(bottom=0)
        axis.set_ylabel(ylabel)
        axis.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
        axis.grid(axis="y", color="#dce1e4", linewidth=0.5)
        axis.set_xlim(-0.6, len(LABELS) - 0.4)
    axes[-1].set_xticks(ticks, LABELS.values(), rotation=36, ha="right", rotation_mode="anchor")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title=f"{heading}{name} ({unit})",
        loc="outside upper center",
        ncols=len(levels),
        frameon=False,
        handlelength=1.35,
    )
    return fig


def leaders_page(dataset, rows):
    fig, ax = plt.subplots(figsize=(11.7, 8.3))
    fig.subplots_adjust(left=0.035, right=0.965, bottom=0.08, top=0.88)
    ax.axis("off")
    data = []
    for scenario, shorthand in zip(SCENARIOS, ["Fixed C", "Fixed H", "Mixed"]):
        for r in rows[rows.scenario.eq(scenario)].sort_values(["context", "horizon"]).itertuples():
            cells = [shorthand, str(r.context), str(r.horizon), f"{r.windows:,}"]
            for field, decimals in zip(METRICS, [3, 5, 3, 3]):
                cells.append(f"{getattr(r, field + '_models')}   {getattr(r, field):,.{decimals}f}")
            data.append(cells)
    obj = ax.table(
        cellText=data,
        colLabels=["Scenario", "C", "H", "Windows", "sMAPE (%)", "ICE", "IMAE", "Interval score"],
        colWidths=[0.068, 0.043, 0.045, 0.066, 0.175, 0.21, 0.185, 0.208],
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0.02, 1, 0.97],
    )
    obj.auto_set_font_size(False)
    obj.set_fontsize(8.7)
    for (r, c), cell in obj.get_celld().items():
        cell.set_linewidth(0.35)
        cell.set_edgecolor("#d6dde1")
        if r == 0:
            cell.set_facecolor("#244963")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor(
                ("#f0f5f7" if r % 2 else "white") if r not in [1, 8, 15] else "#dce9ec"
            )
    fig.suptitle(
        f"{DATASETS[dataset]}  |  Lowest observed scores in all 23 settings",
        x=0.035,
        ha="left",
        fontsize=15,
    )
    fig.text(
        0.035,
        0.917,
        "C and H are configured lengths in observations. Each cell gives the leading model and its score. A slash marks a tie.",
        fontsize=10,
    )
    fig.text(
        0.035,
        0.045,
        "ICE is a fraction. IMAE and interval score use the target’s native units. ARIMA is ARIMA(1,1,1).",
        fontsize=9,
    )
    return fig


def render(scores, output):
    cases = leaders(scores)
    plt.rcParams.update(
        {
            "axes.grid": False,
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    )
    with PdfPages(
        output, metadata={"Title": "Benchmark results by series and forecast setting"}
    ) as pdf:
        for dataset in ORDER:
            unit, scale = UNITS.get(dataset, ("h", 1))
            for scenario in SCENARIOS[:2]:
                data = scores[scores.dataset.eq(dataset) & scores.scenario.eq(scenario)]
                fixed_c = scenario == SCENARIOS[0]
                field = "horizon" if fixed_c else "input_length"
                levels = sorted(data[field].unique())
                assert len(levels) == 7
                fixed = "Configured context" if fixed_c else "Horizon"
                value = data["context" if fixed_c else "horizon"].iloc[0] / scale
                heading = f"{DATASETS[dataset]}   |   {fixed} = {value:g} {unit}\n"
                fig = bars(data, scenario, levels, COLORS, (11.7, 8.3), heading)
                # Reserve the original bottom margin beneath the rotated model names.
                margin = 15.00634 / (72 * fig.get_figheight())
                fig.get_layout_engine().set(rect=(0, margin, 1, 1 - margin))
                pdf.savefig(fig)
                plt.close(fig)
            fig = leaders_page(dataset, cases[cases.dataset.eq(dataset)])
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory holding all six Parquet files")
    parser.add_argument("--output", type=Path, default=Path("S1_rebuilt.pdf"))
    args = parser.parse_args()
    if __package__:
        from .extract import configuration_scores, connect
    else:
        from extract import configuration_scores, connect
    with connect(args.data) as conn:
        render(configuration_scores(conn), args.output)


if __name__ == "__main__":
    main()
