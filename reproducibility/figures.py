"""Redraw Figures 1–14 from the current analysis, preserving the paper's panel order."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator, NullFormatter

from .analysis import ANCHOR, nondominated
from .extract import FC, NAB
from .supplement import COLORS, DATASETS, LABELS, ORDER, bars

DISPLAY = {
    "Toto2_313M": "Toto 2.0",
    "Toto": "Toto 1",
    "TiRex": "TiRex 1",
    "TiRex2": "TiRex 2",
    "TimesFM3": "TimesFM 3",
    "TimesFM": "TimesFM 2.5",
    "Moirai-2.0": "Moirai 2.0",
    "ARIMA": "ARIMA(1,1,1)",
    "RWD": "Random walk with drift",
    "RunningAverage": "Historic average",
}


MODELS = {
    "Toto2_313M": ("#006b78", "o"),
    "TimesFM3": ("#355692", "D"),
    "TiRex": ("#347837", "^"),
    "ARIMA": ("#844474", "v"),
    "AutoARIMA": ("#ad6c2b", "P"),
    "Naive": ("#ac4d26", "s"),
    "PatchTST": ("#525963", "X"),
}


GPU_STYLES = {
    "Moirai-2.0": ("#647d9a", "<"),
    "Chronos-2": ("#9b7110", "P"),
    "Sundial": ("#94578b", "h"),
    "Toto": ("#a45b2f", "p"),
    "TimesFM": ("#a64158", "s"),
    "TiRex2": ("#68823d", "v"),
    **{model: MODELS[model] for model in ("Toto2_313M", "TimesFM3", "TiRex", "PatchTST")},
}


def save(fig, destination):
    fig.savefig(destination)
    fig.savefig(destination.with_suffix(".png"), dpi=112)


def trace_points(series):
    """Keep the min and max in each of 1,100 consecutive bins, in source order."""
    traces = {}
    for ds, values in series.items():
        positions = []
        for group in np.array_split(np.arange(len(values)), min(len(values), 1100)):
            y = values[group]
            positions.extend(sorted({group[y.argmin()], group[y.argmax()]}))
        traces[ds] = {"index": positions, "value": values[positions]}
    return traces


def datasets_figure(series, destination):
    labels = [
        ("EdgeTraffic", "Mean vehicle count", "Elapsed minutes", 60),
        ("MixGridCY", "Generation", "Day index", 24),
        ("MixGridPL", "Generation", "Day index", 24),
        ("pv_energy", "Modeled generation", "Day index", 24),
        ("SPY", "Adjusted closing price", "Trading observation", 1),
        (NAB, "Temperature", "Nominal day index", 288),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(8.2, 5.7), layout="constrained")
    for panel, (axis, (name, y, x, scale)) in enumerate(zip(axes.flat, labels)):
        sample = series[name]
        title = DATASETS[name]
        axis.plot(np.asarray(sample["index"]) / scale, sample["value"], lw=0.66, color="#136987")
        axis.set(xlabel=x, ylabel=y, title=f"({chr(97 + panel)}) {title}", xmargin=0)
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.xaxis.set_major_locator(MaxNLocator(5))
    save(fig, destination)
    plt.close(fig)


def traffic_figure(a, destination):
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 7.4,
            "axes.linewidth": 0.37,
            "axes.edgecolor": "#A1A7B0",
            "xtick.color": "#21252C",
            "path.simplify": False,
            "savefig.facecolor": "white",
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
        }
    )
    W, H = 525, 113
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)

    def draw(x0, y0, x1, y1, s, major, minor):
        ax = fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])
        x = s.index.to_numpy()
        ax.fill_between(x, s.p10, s.p90, facecolor="#EBE5F5", edgecolor="#D7CAED", linewidth=0.38)
        ax.plot(x, s.target_true, color="#1E88E5", lw=0.93)
        ax.plot(x, s.p50, ls=(0, (3.7, 2.1)), color="#5E35B1", lw=1.0)
        bad = s[s.interval_violation]
        ax.scatter(bad.index, bad.target_true, s=6.9, c="#D81B60", linewidths=0, zorder=5)
        ax.set_xlim(x[0], x[-1])
        ax.margins(y=0.05)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MultipleLocator(major))
        ax.xaxis.set_minor_locator(MultipleLocator(minor))
        ax.tick_params(which="both", top=True, direction="in", width=0.42, length=1.55, pad=3.1)
        ax.tick_params(which="major", length=2.2)
        return ax

    left = draw(18, 30, 249, 98, a, 200, 50)
    draw(282, 30, 510, 98, a.iloc[-400:], 50, 10)
    left.tick_params(which="major", pad=6.9)
    left.set_ylabel("Car Count", fontsize=8.2, labelpad=5)
    left.set_xlabel("Intervals", fontsize=8.2, labelpad=2)

    def rect(x, y, r, t):
        fig.add_artist(
            Rectangle(
                (x / W, y / H),
                (r - x) / W,
                (t - y) / H,
                transform=fig.transFigure,
                facecolor="none",
                ls=(0, (3.2, 3.0)),
                lw=1.05,
                edgecolor="#181B20",
                zorder=8,
            )
        )

    def connector(y, t):
        fig.add_artist(
            Line2D(
                (259 / W, 273 / W),
                (y / H, t / H),
                transform=fig.transFigure,
                ls=(0, (3.2, 3.0)),
                lw=1.05,
                color="#181B20",
                zorder=8,
            )
        )

    rect(156.8, 27, 259, 101)
    rect(273, 12, 522, 109)
    connector(101, 109)
    connector(27, 12)
    save(fig, destination)
    plt.close(fig)


def example_figure(example, destination):
    horizon = example["horizon"]
    history = example["history_tail"][-72:]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=True, layout="constrained")
    for panel, (axis, (model, forecast)) in enumerate(zip(axes, example["predictions"].items())):
        history_x = np.arange(-len(history), 0) * 5
        horizon_x = np.arange(horizon) * 5
        lower = np.minimum(forecast["p10"], forecast["p90"])
        upper = np.maximum(forecast["p10"], forecast["p90"])
        miss = (forecast["target_true"] < lower) | (forecast["target_true"] > upper)
        color, _ = MODELS[model]
        axis.axvline(-2.5, color="#63737e", linestyle=":", lw=1)
        axis.fill_between(horizon_x, lower, upper, color=color, alpha=0.24, label="80% interval")
        axis.plot(
            np.concatenate([history_x, horizon_x]),
            history + forecast["target_true"],
            color="#24323b",
            linewidth=1.1,
            label="Observed",
        )
        axis.plot(
            horizon_x,
            forecast["p50"],
            color=color,
            linestyle="--",
            linewidth=1.2,
            label="Median forecast",
        )
        axis.scatter(
            horizon_x[miss],
            np.asarray(forecast["target_true"])[miss],
            color="#a33724",
            marker="x",
            s=12,
            linewidth=0.8,
            label="Interval miss",
        )
        axis.set(
            title=f"({chr(97 + panel)}) {DISPLAY[model]}",
            xlabel="Minutes from forecast start",
            xlim=(history_x[0], horizon_x[-1] + 4),
        )
    axes[0].set_ylabel("Machine temperature (source units)")
    handles, labels = axes[-1].get_legend_handles_labels()
    order = [1, 2, 0, 3]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="outside upper center",
        ncols=4,
        frameon=False,
        fontsize=8,
    )
    save(fig, destination)
    plt.close(fig)


def plot_sweep(gpu_sweep, destination):
    assert gpu_sweep.device.eq("gpu").all()
    models = ("Moirai-2.0", "Chronos-2", "Sundial", "Toto2_313M", "TimesFM3", "TiRex", "PatchTST")
    sweep = gpu_sweep[gpu_sweep.model.isin(models)]
    units = {"EdgeTraffic": ("s", 1), "SPY": ("trading days", 1), NAB: ("h", 12)}
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.0), sharey=True, layout="constrained")
    lo = sweep.total_p50.min()
    hi = sweep.total_p50.max()
    for index, (axis, (dataset, label)) in enumerate(zip(axes.flat, DATASETS.items())):
        unit, scale = units.get(dataset, ("h", 1))
        group = sweep[sweep.dataset.eq(dataset)]
        horizons = sorted(group.horizon.unique())
        for model in models:
            rows = group[group.model.eq(model)].sort_values("horizon")
            assert rows.horizon.tolist() == horizons
            color, marker = GPU_STYLES[model]
            axis.plot(
                range(len(rows)),
                rows.total_p50,
                label=DISPLAY.get(model, model),
                color=color,
                marker=marker,
                markersize=3.55,
                linewidth=1.12,
            )
        axis.set(
            title=f"({chr(97 + index)}) {label}",
            xlabel=f"Forecast horizon ({unit})",
            yscale="log",
            xticks=range(len(horizons)),
            xticklabels=[f"{h / scale:g}" for h in horizons],
            ylim=(lo / 1.5, hi * 1.4),
        )
        if index % 3 == 0:
            axis.set_ylabel("Median inference time (ms)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=4, frameon=False, fontsize=8)
    save(fig, destination)
    plt.close(fig)


def plot_tradeoffs(gpu_reference, destination):
    assert gpu_reference.device.eq("gpu").all()
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.0), sharex=True, layout="constrained")
    lower = gpu_reference.total_p50.min() * 0.83
    upper = gpu_reference.total_p50.max() * 1.15
    ticks = [tick for tick in (20, 50, 100, 200, 500) if lower <= tick <= upper]
    for index, (axis, (dataset, label)) in enumerate(zip(axes.flat, DATASETS.items())):
        rows = gpu_reference[gpu_reference.dataset.eq(dataset)].set_index("model")
        frontier = nondominated(rows, ("total_p50", "smape")).sort_values("total_p50")
        axis.axhline(rows.smape.min() * 1.05, color="#889499", linewidth=0.8, linestyle=":")
        axis.plot(frontier.total_p50, frontier.smape, color="#afb9bf", linewidth=0.9, zorder=1)
        for model, (color, marker) in GPU_STYLES.items():
            point = rows.loc[model]
            axis.scatter(
                point.total_p50,
                point.smape,
                label=DISPLAY.get(model, model),
                color=color,
                marker=marker,
                s=26,
                zorder=3,
            )
        axis.set(
            title=f"({chr(97 + index)}) {label}",
            xscale="log",
            xlim=(lower, upper),
            xticks=ticks,
            xticklabels=list(map(str, ticks)),
        )
        axis.xaxis.set_minor_formatter(NullFormatter())
        if index >= 3:
            axis.set_xlabel("Median inference time (ms)")
        if index % 3 == 0:
            axis.set_ylabel("sMAPE (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=5, frameon=False, fontsize=8)
    save(fig, destination)
    plt.close(fig)


def shared_figure(context, destination):
    edge, grid = context["EdgeTraffic"], context["MixGridPL"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.85), layout="constrained")
    for panel, (ax, name, ctx, unit) in enumerate(
        zip(axes, ("EdgeTraffic", "MixGridPL"), (edge, grid), ("s", "h"))
    ):
        rows = ctx["rows"]
        assert len(rows) == 7 and rows[-1]["original_origins"] == ctx["shared_origins"]
        x = np.arange(len(rows))
        ax.bar(
            x - 0.18,
            [r["original_smape"] for r in rows],
            width=0.36,
            color="#245883",
            label="All available origins",
        )
        ax.bar(
            x + 0.18,
            [r["paired_smape"] for r in rows],
            width=0.36,
            color="#dc8b24",
            label="Shared origins",
        )
        ax.set(
            title=f"({chr(97 + panel)}) {name} ({ctx['shared_origins']} shared origins)",
            xlabel=f"Observed context ({unit})",
            ylabel="sMAPE (%)",
            xticks=x,
            xticklabels=[str(r["observed_context"]) for r in rows],
            ylim=(0, None),
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.5, color="#dae1e7")
    axes[0].legend(loc="upper right", fontsize=7, frameon=False)
    save(fig, destination)
    plt.close(fig)


def coverage_figure(diag, destination):
    diag = diag.set_index("dataset").loc[ORDER].reset_index()
    fig, ax = plt.subplots(figsize=(8.4, 2.85), layout="constrained")
    x = np.arange(len(diag))
    ax.bar(
        x - 0.17, 100 * diag.pooled, 0.34, label="Absolute deviation after pooling", color=COLORS[0]
    )
    ax.bar(
        x + 0.17,
        100 * diag.mean_abs,
        0.34,
        label="Mean absolute deviation by setting",
        color=COLORS[1],
    )
    ax.set_xticks(x, [f"{DATASETS[d]}\n{LABELS[m]}" for d, m in zip(diag.dataset, diag.model)])
    ax.set_ylabel("Coverage error\n(percentage points)")
    ax.legend(loc="upper left", frameon=False, ncols=2)
    ax.set_ylim(0, 100 * diag.mean_abs.max() * 1.25)
    ax.grid(axis="y", color="#dce1e4", linewidth=0.5)
    save(fig, destination)
    plt.close(fig)


def reference_bars(gpu, destination):
    names = [m for m in LABELS if m in set(gpu.model)]
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.25), sharey=True, layout="constrained")
    for ax, d in zip(axes.flat, ORDER):
        b = gpu[gpu.dataset.eq(d) & gpu.horizon.eq(ANCHOR[d])].set_index("model").loc[names]
        y = np.arange(len(names))
        for shift, field, label, color in [
            (-0.2, "total_p50", "Median", COLORS[0]),
            (0.2, "total_p90", "90th percentile", COLORS[1]),
        ]:
            ax.barh(y + shift, b[field], height=0.37, color=color, label=label)
        ax.set_yticks(y, [LABELS[m] for m in names])
        ax.set_title(DATASETS[d])
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.grid(axis="x", color="#dce1e4", linewidth=0.5)
    axes[0, 0].invert_yaxis()
    fig.supxlabel("Recorded inference time per window (ms)", fontsize=10)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False
    )
    save(fig, destination)
    plt.close(fig)


def render(s, series, samples, detail, rob, output):
    """Produce a fresh set of vector PDFs, including both individual examples."""
    output.mkdir(exist_ok=True, parents=True)
    fixed = s[s.scenario.eq(FC)]
    gpu = fixed[fixed.device.eq("gpu")]
    anchor = gpu[gpu.horizon.eq(gpu.dataset.map(ANCHOR))]
    traffic, drop = samples
    base = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e2e8ee",
        "grid.linewidth": 0.55,
    }
    with plt.rc_context(base):
        datasets_figure(trace_points(series), output / "01_series.pdf")
        example_figure(drop, output / "09_nab_drop.pdf")
        plot_sweep(gpu, output / "12_gpu_horizons.pdf")
        plot_tradeoffs(anchor, output / "14_frontiers.pdf")
    with plt.rc_context():
        traffic_figure(traffic, output / "02_traffic.pdf")
    with plt.rc_context({**base, "font.size": 8.4, "axes.grid": False}):
        order = ["EdgeTraffic", "MixGridPL", "MixGridCY", "SPY", "pv_energy", NAB]
        for number, ds in enumerate(order, 3):
            block = fixed[fixed.dataset.eq(ds)]
            levels = [block.horizon.min(), ANCHOR[ds], block.horizon.max()]
            fig = bars(block, FC, levels, [COLORS[0], COLORS[2], COLORS[1]], (8.4, 4.35))
            save(fig, output / f"{number:02}_{ds}.pdf")
            plt.close(fig)
        coverage_figure(detail["coverage"], output / "10_coverage.pdf")
        reference_bars(anchor, output / "13_gpu_reference.pdf")
        shared_figure(rob["context"], output / "11_shared_origins.pdf")
