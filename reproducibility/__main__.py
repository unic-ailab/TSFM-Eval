"""Reproduce the benchmark from the six archived forecast files."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from . import analysis, extract, robustness, workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory with the six forecast files")
    parser.add_argument("--output", type=Path, default=extract.ROOT / "reproduced")
    args = parser.parse_args()
    print("Checking the six files and recomputing scores and per-window timings.", flush=True)
    with extract.connect(args.data) as db:
        scores = extract.configuration_scores(db)
        series = extract.series_values(db)
        orders = extract.order_counts(db)
        samples = extract.examples(db, series)
        rob = robustness.analyze(db)
        tables, detail = analysis.compute(db, scores, series, orders, rob, samples)
    print("Rendering the figures and Supplement S1.", flush=True)
    out = workflow.export(args.output, tables, detail, rob, series, samples)
    print(json.dumps(workflow.verify(out, tables, detail, rob), indent=2))
    print("Reproduced results in", out)


if __name__ == "__main__":
    main()
