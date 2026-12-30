# Air Quality Analysis and Prediction

**Live Dashboard:** [Open the Streamlit App](https://banglore-air-quality.streamlit.app)

End-to-end data analysis, SQLite querying, next-day `PM2.5` forecasting, and an interactive Streamlit dashboard built from Central Pollution Control Board (CPCB) 24-hour daily readings for the **BTM Layout, Bengaluru** monitoring station (2024).

## Project Highlights & Data-Quality Catches

- **Duplicate export check:** Raw file inspection caught that an initial `bengaluru_2025.xlsx` download contained 2024 dates (`2024-01-01` to `2024-12-30`), so the analysis scopes strictly to the verified 2024 dataset (`365` rows).
- **Honest sensor-outage handling:** Plotting the first linearly interpolated series revealed an artificial straight diagonal line across a ~2-month outage (May–July 2024). The cleaned v2 pipeline (`bengaluru_clean_v2.csv`) interpolates only short gaps (`<= 3` consecutive missing days) and keeps longer outages as `NaN` (`57` remaining missing days for `PM2.5` and `PM10`, `38` for `NO`/`NO2`, `42` for `SO2`, and `47` for `CO`).
- **Event signatures in the data:**
  - **May 7–8, 2024 (likely coarse dust):** `PM10` spiked to `250.87` and `467.99 µg/m³` while `PM2.5` stayed under `20 µg/m³` (`19.96` and `18.25 µg/m³`). Because May has only **9 valid `PM2.5` days**, its monthly average (`134.98 µg/m³` `PM10`) reflects small-sample skew.
  - **Oct 31–Nov 1, 2024 (Diwali smoke):** Both `PM2.5` (`48.33 → 71.39 µg/m³`) and `PM10` (`189.34` and `179.18 µg/m³`) surged together, pushing `PM2.5` above CPCB's 24-hour NAAQS limit of `60 µg/m³`.

## SQLite Monthly Summary (`air_quality.db`)

Querying the cleaned table with `COUNT("PM2.5")` alongside `AVG` exposes missing-data coverage instead of hiding it (`308` valid `PM2.5` days across 2024):

| Month | Valid `PM2.5` Days | Avg `PM2.5` (µg/m³) | Avg `PM10` (µg/m³) |
| :--- | :---: | :---: | :---: |
| 2024-01 | 31 | 17.84 | 72.68 |
| 2024-02 | 29 | 25.29 | 61.68 |
| 2024-03 | 31 | 30.27 | 68.84 |
| 2024-04 | 30 | 21.54 | 59.61 |
| 2024-05 | 9 | 21.75 | 134.98 |
| 2024-06 | 0 | N/A | N/A |
| 2024-07 | 26 | 10.97 | 29.74 |
| 2024-08 | 31 | 15.57 | 34.82 |
| 2024-09 | 30 | 19.55 | 37.98 |
| 2024-10 | 31 | 23.15 | 62.10 |
| 2024-11 | 30 | 32.98 | 90.67 |
| 2024-12 | 30 | 28.67 | 70.54 |

*Monsoon washout pulls July `PM2.5` down to roughly one-third of November's peak.*

## Next-Day `PM2.5` Forecasting (Scikit-learn)

- **Time-based split (no leakage):** `289` usable rows after computing 7-day rolling averages and next-day targets *before* dropping missing rows — **Train:** `231` days (`2024-01-07` to `2024-11-01`) | **Test:** `58` days (`2024-11-02` to `2024-12-29`).

| Model | Test MAE (µg/m³) | Notes |
| :--- | :---: | :--- |
| Baseline (`Tomorrow = Today`) | 4.58 | Naive persistence benchmark |
| Linear Regression (with `month`) | 4.52 | Slightly sensitive to unseen month values |
| **Linear Regression (no `month`)** | **4.49** | **Selected model** (~2% better than baseline, fully interpretable) |
| Random Forest Default (no `month`) | 5.80 | Overfit on 231 training rows |
| Random Forest Tuned (no `month`) | 4.51 | `max_depth=4`, `min_samples_leaf=5` |

- **Feature drivers (standardized Linear Regression coefficients):** Today's `PM2.5` (`5.05`) carries nearly 3.8× the weight of the next strongest feature (`pm25_7d_avg` at `1.33`, `PM10` at `1.16`, `NO2` at `0.73`, `CO` at `0.69`, `NO` at `-0.67`, `SO2` at `0.13`, `day_of_week` at `-0.00`).
- **Error analysis:** The five worst test misses all fell between Nov 3 and Nov 13, 2024, led by `2024-11-03` (`27.87` actual vs `47.20` predicted, error `19.33`) and `2024-11-13` (`17.88` actual vs `33.32` predicted, error `15.44`). Without weather features, the model likely lagged behind sharp rain-driven washouts reported around Bengaluru airports on Nov 2–3 and Nov 12–13.

## How to Run Locally

## How to Run Locally

```bash
git clone https://github.com/pavanbindhu225-ops/air-quality-analysis.git
cd air-quality-analysis
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
streamlit run app.py
```

## Planned Improvements

- Integrate daily meteorological data (rainfall, wind speed, humidity, temperature) to capture weather-driven drops.
- Add verified 2025 CPCB readings once exported cleanly from the portal for multi-year validation across full seasons.
- Expand beyond BTM Layout to compare multiple Bengaluru monitoring stations.
## Planned Improvements

- Integrate daily meteorological data (rainfall, wind speed, humidity, temperature) to capture weather-driven drops.
- Add verified 2025 CPCB readings once exported cleanly from the portal for multi-year validation across full seasons.
- Expand beyond BTM Layout to compare multiple Bengaluru monitoring stations.
