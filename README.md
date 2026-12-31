# TSFM-Eval

**Benchmarking Point Accuracy, Prediction Interval Quality, and Forecast Latency in Zero-Shot Time Series Foundation Models**<br>
Panagiotis Michael, Moysis Symeonides and Demetris Trihinas

[Analysis notebook](jupyter_code.ipynb) · [Figures and tables](reproducibility/figures_and_tables.pdf) · [Supplement S1](Supplement_S1.pdf)

The benchmark compares nine zero-shot time series foundation models, PatchTST and six statistical baselines. Each of six series has seven fixed-context settings, seven fixed-horizon settings and nine mixed settings. Across all models, the 138 settings cover 1,691,184 model–window evaluations and 26,053,728 individual predictions.

## Prepared datasets

The six [prepared CSV files](datasets_ready/) contain the original timestamps or trading dates and the single target used for each experiment. They are ready to use independently of the forecast archive. Keep the saved row order, including repeated timestamps in NAB Temperature. See the [preparation notes](datasets_ready/README.md) for the time grid and handling of missing observations.

## Reproduce the results

Download **TSFM-Eval-complete.zip** from [GitHub Releases](https://github.com/unic-ailab/TSFM-Eval/releases) and extract it. It includes the notebook, scripts, prepared datasets and all six compressed Parquet files in `data/` (689 MB of forecasts). If you already cloned the repository, copy the extracted `data/` folder next to `jupyter_code.ipynb`.

The [original ADBIS benchmark](https://github.com/unic-ailab/TSFM-Eval/tree/809480c0d2830a4b5939c969806bc82a47645f83) remains available at its original commit. The journal analysis ignores the older `forecast_results.parquet` sample.

| File | Forecast rows |
| --- | ---: |
| `EdgeTraffic.parquet` | 2,144,960 |
| `MixGridCY.parquet` | 7,620,480 |
| `MixGridPL.parquet` | 4,406,016 |
| `SPY.parquet` | 3,002,272 |
| `nab_machine_temperature.parquet` | 8,178,816 |
| `pv_energy.parquet` | 701,184 |

From the repository root, use a Python 3.11–3.13 environment and choose **Run All** in the notebook.

```sh
python -m pip install -r requirements.txt
jupyter notebook jupyter_code.ipynb
```

Alternatively, run the same analysis from the terminal.

```sh
python -m reproducibility
```

For an external data folder, set `data_dir` in the first notebook cell or run `python -m reproducibility --data /path/to/forecasts`. The default search order is `data/`, a sibling directory named `TSFM-Eval-parquet/`, then the repository root. The [loader](reproducibility/extract.py) verifies the files against the [SHA-256 manifest](reproducibility/inputs/manifest.json) and reads them with DuckDB. No SQLite database, GPU, cloud access or model downloads are required for the analysis.

The verification run used Python 3.13.5, DuckDB 2.0.1, NumPy 2.5.2, pandas 3.0.5 and Matplotlib 3.11.1.

## Outputs

Every run writes to `reproduced/`. The [notebook](jupyter_code.ipynb) displays the tables and figure previews. The [paper exhibits](reproducibility/figures_and_tables.pdf) and [original supplement](Supplement_S1.pdf) are included for visual comparison.

| Output | Contents |
| --- | --- |
| `tables/` | Tables 1–13 and A1–A5 as numbered CSV files, retaining analysis precision |
| `figures/` | Figures 1–14 as vector PDFs and PNG previews |
| `analysis/` | Configuration and pooled results, scenario breakdowns, ties, forecast examples, order counts, model comparisons and timing frontiers |
| `robustness.json` | Paired NAB Temperature block bootstrap with 10,000 replicates per block length and TimesFM 3 comparisons at shared origins |
| `Supplement_S1.pdf` | Both fixed sweeps and the setting leaders for each series, 18 pages |
| `checks.json` | Comparison with the archived summaries and selected counts from the paper |

The [validation code](reproducibility/workflow.py) reads `scores.csv`, `pooled.csv`, `autoarima_orders.csv` and `robustness.json` in `reproducibility/` only after computing the results. It checks identifiers and counts exactly and allows small differences in floating-point sums. The notebook and the command-line run use the same [analysis](reproducibility/analysis.py), [robustness](reproducibility/robustness.py), [figure](reproducibility/figures.py) and [supplement](reproducibility/supplement.py) code.

### Scope and supporting inputs

This reproduces the analysis of the saved forecasts and timings. It does not retrain the models, regenerate the predictions or benchmark hardware. Series descriptions, checkpoint identifiers and model sizes are study metadata. Table layouts and plotting fonts can differ from the typeset paper.

The [prepared series](datasets_ready/) supply the 627 observations outside the forecast targets for Figure 1. The loader checks all scored observations against the saved targets. [fit_orders.csv.gz](reproducibility/inputs/fit_orders.csv.gz) records the selected AutoARIMA order for each of 105,699 fits. Table A4 matches these records to forecast windows by series, scenario, configured context, horizon and window index.

## Read the results

A setting consists of a dataset, scenario, configured context `context` and forecast horizon `horizon`. Lengths are in observation steps. The observed history is `input_length = context + horizon`, stored as `context_length` in the Parquet files. The same lengths in two scenarios count as separate settings.

- **Point accuracy.** `smape` is a percentage. Lower is better.
- **Intervals.** Order the two endpoints before scoring. `crossed` counts original crossings. Coverage and ICE are fractions. ICE is the absolute difference between empirical coverage and 0.80. IMAE averages the distance to the interval over all targets, including zero for covered targets. The 80% interval score is mean width plus ten times IMAE.
- **Pooling.** Weight each setting by its forecast count `n`. Compute pooled coverage before taking the absolute deviation. The notebook also gives every setting equal weight as a sensitivity check.
- **Timing.** Each window counts once. Fit, prediction and total times in the CSV are in milliseconds. Total latency includes fitting for PatchTST and the statistical models. The p50 and p90 columns summarize per-window times. The recorded times reflect the original runs and their respective warm-up and timing procedures.

[Tables 1–3](reproducibility/figures_and_tables.pdf#page=15) list dataset characteristics, the evaluation grid and checkpoint identifiers. The source series are [EdgeTraffic](https://github.com/unic-ailab/EdgeTraffic), [MixGridPL][pl], [MixGridCY][cy], [PV Energy][pv], [SPY](https://finance.yahoo.com/quote/SPY/history/) and [NAB Temperature](https://github.com/numenta/NAB/blob/master/data/realKnownCause/machine_temperature_system_failure.csv).

The repository code uses the [Apache 2.0 license](https://github.com/unic-ailab/TSFM-Eval/blob/main/LICENSE). Source datasets retain their respective terms.

[pl]: https://github.com/UCY-LINC-LAB/GreenAnalyzer-Project/blob/main/Analysis%20%26%20Datasets/energy_mix_prediction/EnergyMix_PL_historical_estimated.csv
[cy]: https://github.com/UCY-LINC-LAB/GreenAnalyzer-Project/blob/main/Analysis%20%26%20Datasets/energy_mix_prediction/EnergyMix_CY_historical_estimated_01-01-2022_30-05-2024.csv
[pv]: https://github.com/UCY-LINC-LAB/GreenAnalyzer-Project/blob/main/Analysis%20%26%20Datasets/pv_panels_energy_production/csvs/math_model_all_inverters_03.11.2023-25.06.2024.csv
