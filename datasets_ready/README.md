# Prepared time series

These are the six CSV files read by the benchmark. Each file has a time column and one numeric target. Preserve row order when loading it. Row positions start at zero and correspond to the forecast archive's `horizon_idx`. The study uses only the target history for forecasting.

| Series | File | Time | Target | Observations |
| --- | --- | --- | --- | ---: |
| EdgeTraffic | [cars_ready.csv](cars_ready.csv) | `timestamp` | `results` | 7,478 |
| MixGridCY | [mix_grid_cy_ready.csv](mix_grid_cy_ready.csv) | `timestamp` | `grid_energy_cy` | 21,143 |
| MixGridPL | [mix_grid_pl_ready.csv](mix_grid_pl_ready.csv) | `timestamp` | `grid_energy_pl` | 12,407 |
| PV Energy | [pv_energy_ready.csv](pv_energy_ready.csv) | `timestamp` | `pv_energy` | 2,351 |
| SPY | [spy_ready.csv](spy_ready.csv) | `date` | `close` | 8,324 |
| NAB Temperature | [machine_temperature_system_failure.csv](machine_temperature_system_failure.csv) | `timestamp` | `value` | 22,695 |

## How to read the series

- **EdgeTraffic.** Each observation is the mean vehicle count per frame over one second, so fractional values are expected. Averaging frame counts by second and linearly interpolating 69 missing seconds reproduces the first 7,201 rows of this file from the [public trial](https://github.com/unic-ailab/EdgeTraffic/blob/644906cda8c61611e9bd02795992bed9288109ec/dataset/v100_yolov8x_live_001/data.csv). That trial ends 277 seconds before the prepared series ends.
- **MixGridCY and MixGridPL.** The hourly series represent total electricity generation in Cyprus and Poland, respectively. They use the `total` field of the source energy mix files with UTC timestamps. The Cyprus series contains 24 missing hours filled by linear interpolation. The Polish series has a complete hourly index.
- **PV Energy.** Each hourly value represents modeled photovoltaic generation, summed across the `energy` fields of three inverters. The benchmark uses the first 2,351 hours.
- **SPY.** The `close` column contains the adjusted closing price of the SPDR S&P 500 ETF on each trading day from 1 February 1993 through 25 February 2026. Preserve this snapshot when comparing with the saved forecasts.
- **NAB Temperature.** The original observation order is retained, including the backward change in timestamps. One step nominally represents five minutes.

Interpolation preceded the rolling-origin evaluation. For some EdgeTraffic and MixGridCY windows, an interpolated history value depends on a reading from the forecast horizon. A strict real-time evaluation would require a separate treatment of these gaps.

The [manifest](../reproducibility/inputs/manifest.json) records the filenames, target fields, row counts and SHA-256 digests. The [repository README](../README.md#read-the-results) links to the source datasets. The original source terms apply.
