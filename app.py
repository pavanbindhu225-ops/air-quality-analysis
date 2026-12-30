from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------- Page Setup ----------
st.set_page_config(
    page_title="Bengaluru Air Quality (2024)",
    layout="wide",
)

DB_PATH = Path(__file__).resolve().parent / "data" / "processed" / "air_quality.db"
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "SO2", "CO"]

# CPCB NAAQS 24-hour limits (CO and NO do not have 24-hour NAAQS thresholds)
CPCB_24H_LIMITS = {
    "PM2.5": (60, "µg/m³"),
    "PM10": (100, "µg/m³"),
    "NO2": (80, "µg/m³"),
    "SO2": (80, "µg/m³"),
}
UNITS = {
    "PM2.5": "µg/m³",
    "PM10": "µg/m³",
    "NO": "µg/m³",
    "NO2": "µg/m³",
    "SO2": "µg/m³",
    "CO": "mg/m³",
}

FEATURES_WITH_MONTH = [
    "PM2.5", "PM10", "NO", "NO2", "SO2", "CO", "month", "day_of_week", "pm25_7d_avg"
]
FEATURES_NO_MONTH = [
    "PM2.5", "PM10", "NO", "NO2", "SO2", "CO", "day_of_week", "pm25_7d_avg"
]


# ---------- Data & Model Loading ----------
@st.cache_data
def load_data() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM air_quality ORDER BY date",
            conn,
            parse_dates=["date"],
        )
    return df


@st.cache_data
def load_monthly_sql(pollutant: str) -> pd.DataFrame:
    # pollutant is validated against the fixed POLLUTANTS list
    query = f"""
        SELECT
            strftime('%Y-%m', date) AS month,
            COUNT("{pollutant}") AS valid_days,
            ROUND(AVG("{pollutant}"), 2) AS avg_value,
            ROUND(MAX("{pollutant}"), 2) AS max_value
        FROM air_quality
        GROUP BY month
        ORDER BY month;
    """
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)


@st.cache_resource
def train_models(df: pd.DataFrame) -> dict:
    work = df.copy().sort_values("date").reset_index(drop=True)
    work["month"] = work["date"].dt.month
    work["day_of_week"] = work["date"].dt.day_of_week
    work["pm25_7d_avg"] = work["PM2.5"].rolling(7).mean()
    work["target_pm25"] = work["PM2.5"].shift(-1)
    work["target_date"] = work["date"] + pd.Timedelta(days=1)

    df_model = work.dropna(subset=FEATURES_WITH_MONTH + ["target_pm25"]).reset_index(drop=True)
    split = int(len(df_model) * 0.8)
    train_df, test_df = df_model.iloc[:split], df_model.iloc[split:]
    y_train, y_test = train_df["target_pm25"], test_df["target_pm25"]

    baseline_pred = test_df["PM2.5"]
    lr_with_mo = LinearRegression().fit(train_df[FEATURES_WITH_MONTH], y_train)
    lr_no_mo = LinearRegression().fit(train_df[FEATURES_NO_MONTH], y_train)
    rf_default = RandomForestRegressor(n_estimators=100, random_state=42).fit(
        train_df[FEATURES_NO_MONTH], y_train
    )
    rf_tuned = RandomForestRegressor(
        n_estimators=100, max_depth=4, min_samples_leaf=5, random_state=42
    ).fit(train_df[FEATURES_NO_MONTH], y_train)

    lr_pred = lr_no_mo.predict(test_df[FEATURES_NO_MONTH])
    rf_tuned_pred = rf_tuned.predict(test_df[FEATURES_NO_MONTH])

    results = pd.DataFrame(
        [
            {"Model": "Baseline (Tomorrow = Today)", "MAE (µg/m³)": round(mean_absolute_error(y_test, baseline_pred), 2)},
            {"Model": "Linear Regression (with month)", "MAE (µg/m³)": round(mean_absolute_error(y_test, lr_with_mo.predict(test_df[FEATURES_WITH_MONTH])), 2)},
            {"Model": "Linear Regression (no month) — Selected", "MAE (µg/m³)": round(mean_absolute_error(y_test, lr_pred), 2)},
            {"Model": "Random Forest Default (no month)", "MAE (µg/m³)": round(mean_absolute_error(y_test, rf_default.predict(test_df[FEATURES_NO_MONTH])), 2)},
            {"Model": "Random Forest Tuned (no month)", "MAE (µg/m³)": round(mean_absolute_error(y_test, rf_tuned_pred), 2)},
        ]
    )

    lr_std = make_pipeline(StandardScaler(), LinearRegression()).fit(
        train_df[FEATURES_NO_MONTH], y_train
    )
    coef_df = pd.DataFrame(
        {
            "feature": FEATURES_NO_MONTH,
            "std_coef": lr_std.named_steps["linearregression"].coef_,
        }
    ).sort_values("std_coef", key=abs, ascending=True)

    return {
        "model": lr_no_mo,
        "results": results,
        "coef_df": coef_df,
        "test_dates": test_df["target_date"],
        "y_test": y_test.values,
        "lr_pred": lr_pred,
        "rf_tuned_pred": rf_tuned_pred,
        "train_range": f"{train_df['date'].iloc[0].date()} to {train_df['date'].iloc[-1].date()} ({len(train_df)} days)",
        "test_range": f"{test_df['date'].iloc[0].date()} to {test_df['date'].iloc[-1].date()} ({len(test_df)} days)",
        "latest_row": df_model.iloc[-1],
    }


# ---------- App Body ----------
st.title("Bengaluru Air Quality Analysis & Forecasting (2024)")
st.caption("Source: CPCB 24-hour daily readings — BTM Layout monitoring station | Local SQLite + Scikit-learn")

if not DB_PATH.exists():
    st.error(f"Database not found at `{DB_PATH}`. Run the cleaning and SQLite notebook cells first.")
    st.stop()

df = load_data()
ml = train_models(df)

# Sidebar Controls
st.sidebar.header("Explorer Filters")
selected_pollutant = st.sidebar.selectbox("Pollutant", POLLUTANTS, index=0)
month_range = st.sidebar.slider("Month Range (2024)", 1, 12, (1, 12))
show_rolling = st.sidebar.checkbox("Show 7-day rolling average", value=True)

filtered = df[df["date"].dt.month.between(month_range[0], month_range[1])].copy()
unit = UNITS[selected_pollutant]
valid_series = filtered[selected_pollutant].dropna()

# KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Valid Days", f"{len(valid_series)} / {len(filtered)}")
c2.metric(f"Avg {selected_pollutant}", f"{valid_series.mean():.2f} {unit}" if not valid_series.empty else "N/A")
c3.metric(f"Peak {selected_pollutant}", f"{valid_series.max():.2f} {unit}" if not valid_series.empty else "N/A")
if selected_pollutant in CPCB_24H_LIMITS:
    limit_val, _ = CPCB_24H_LIMITS[selected_pollutant]
    exceed_days = int((valid_series > limit_val).sum())
    c4.metric(f"Days > CPCB Limit ({limit_val})", f"{exceed_days}")
else:
    c4.metric("CPCB 24-hr Limit", "Not applicable")

tab1, tab2, tab3 = st.tabs(["Trends & SQL Summary", "ML Model & Predictor", "Data Quality Notes"])

# ---------- Tab 1: Trends & SQL ----------
with tab1:
    st.subheader(f"Daily {selected_pollutant} ({unit}) — Honest Sensor Gaps")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(filtered["date"], filtered[selected_pollutant], alpha=0.5, label=f"Daily {selected_pollutant}")
    if show_rolling:
        roll = filtered[selected_pollutant].rolling(window=7, min_periods=4).mean()
        ax.plot(filtered["date"], roll, color="crimson", linewidth=2, label="7-Day Rolling Avg")
    if selected_pollutant in CPCB_24H_LIMITS:
        limit_val, lim_unit = CPCB_24H_LIMITS[selected_pollutant]
        ax.axhline(
            limit_val,
            color="darkgreen",
            linestyle="--",
            linewidth=1.3,
            label=f"CPCB 24-hr limit ({limit_val} {lim_unit})",
        )
    ax.set_ylabel(f"{selected_pollutant} ({unit})")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    col_left, col_right = st.columns([1.2, 1])
    monthly_df = load_monthly_sql(selected_pollutant)

    with col_left:
        st.subheader(f"Monthly Average {selected_pollutant}")
        fig2, ax2 = plt.subplots(figsize=(7, 3.6))
        plot_vals = monthly_df["avg_value"].fillna(0)
        colors = ["steelblue" if days > 0 else "lightgray" for days in monthly_df["valid_days"]]
        ax2.bar(monthly_df["month"], plot_vals, color=colors)
        ax2.set_ylabel(f"Avg {selected_pollutant} ({unit})")
        ax2.tick_params(axis="x", rotation=45)
        ax2.grid(axis="y", alpha=0.3)
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)

    with col_right:
        st.subheader("SQLite Monthly Summary")
        st.dataframe(monthly_df, width="stretch", hide_index=True)

# ---------- Tab 2: ML & Interactive Predictor ----------
with tab2:
    st.subheader("Next-Day PM2.5 Forecasting (Time-Based Split)")
    st.write(f"**Train:** {ml['train_range']}  |  **Test:** {ml['test_range']}")

    m_col1, m_col2 = st.columns([1.15, 1])
    with m_col1:
        st.dataframe(ml["results"], width="stretch", hide_index=True)
    with m_col2:
        fig_c, ax_c = plt.subplots(figsize=(6, 3.2))
        ax_c.barh(ml["coef_df"]["feature"], ml["coef_df"]["std_coef"], color="teal")
        ax_c.axvline(0, color="black", linewidth=0.8)
        ax_c.set_title("Linear Regression Drivers (Standardized Coef)")
        ax_c.grid(axis="x", alpha=0.3)
        st.pyplot(fig_c, width="stretch")
        plt.close(fig_c)

    st.subheader("Actual vs Predicted — Nov–Dec 2024 Test Window")
    fig_p, ax_p = plt.subplots(figsize=(11, 3.8))
    ax_p.plot(ml["test_dates"], ml["y_test"], label="Actual PM2.5", color="black", linewidth=2)
    ax_p.plot(ml["test_dates"], ml["lr_pred"], label="Linear Reg (no month)", linestyle="--", color="tab:blue")
    ax_p.plot(ml["test_dates"], ml["rf_tuned_pred"], label="Random Forest Tuned (no month)", linestyle=":", color="tab:orange")
    ax_p.set_ylabel("PM2.5 (µg/m³)")
    ax_p.legend()
    ax_p.grid(alpha=0.3)
    st.pyplot(fig_p, width="stretch")
    plt.close(fig_p)

    st.subheader("Interactive Next-Day PM2.5 Estimator")
    latest = ml["latest_row"]
    with st.form("predict_form"):
        p1, p2, p3, p4 = st.columns(4)
        pm25_in = p1.number_input("Today's PM2.5 (µg/m³)", 0.0, 500.0, float(round(latest["PM2.5"], 2)))
        pm10_in = p2.number_input("Today's PM10 (µg/m³)", 0.0, 800.0, float(round(latest["PM10"], 2)))
        no_in = p3.number_input("Today's NO (µg/m³)", 0.0, 200.0, float(round(latest["NO"], 2)))
        no2_in = p4.number_input("Today's NO2 (µg/m³)", 0.0, 200.0, float(round(latest["NO2"], 2)))

        p5, p6, p7, p8 = st.columns(4)
        so2_in = p5.number_input("Today's SO2 (µg/m³)", 0.0, 200.0, float(round(latest["SO2"], 2)))
        co_in = p6.number_input("Today's CO (mg/m³)", 0.0, 20.0, float(round(latest["CO"], 2)))
        avg7_in = p7.number_input("7-Day Avg PM2.5 (µg/m³)", 0.0, 500.0, float(round(latest["pm25_7d_avg"], 2)))
        dow_in = p8.selectbox(
            "Day of Week",
            options=list(range(7)),
            index=int(latest["day_of_week"]),
            format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x],
        )
        submitted = st.form_submit_button("Predict Tomorrow's PM2.5")

    if submitted:
        input_row = pd.DataFrame(
            [{
                "PM2.5": pm25_in,
                "PM10": pm10_in,
                "NO": no_in,
                "NO2": no2_in,
                "SO2": so2_in,
                "CO": co_in,
                "day_of_week": dow_in,
                "pm25_7d_avg": avg7_in,
            }]
        )
        pred_val = max(0.0, float(ml["model"].predict(input_row)[0]))
        st.success(f"Estimated tomorrow's PM2.5: **{pred_val:.2f} µg/m³** (test MAE: ±4.49 µg/m³)")

# ---------- Tab 3: Data Quality Notes ----------
with tab3:
    st.subheader("Key Data-Quality Findings & Limitations")
    st.markdown(
        """
- **Honest sensor-outage handling:** Initial linear interpolation created a fake straight line across a ~2-month outage (May–July 2024). The cleaned v2 pipeline only interpolates short gaps (`≤ 3` consecutive missing days) and leaves longer outages as `NaN` (57 days missing for `PM2.5`, including **all 30 days of June**).
- **Small-sample caution in May:** May 2024 has only **9 valid `PM2.5` days**, and those readings include the May 7–8 coarse dust spikes (`PM10` reached `250.87` and `467.99 µg/m³` while `PM2.5` stayed under `20 µg/m³`).
- **Diwali smoke spike vs dust:** Oct 31–Nov 1, 2024 saw both `PM2.5` (`48.33 → 71.39 µg/m³`) and `PM10` jump together—crossing the CPCB 24-hour `PM2.5` limit of `60 µg/m³`.
- **Why error spikes happened in Nov 2024:** Without meteorological features (rain, wind speed, humidity), the model lagged behind sharp weather-driven drops in early and mid-November (for example, Bengaluru airport logs recorded rain/drizzle around Nov 2–3 and Nov 12–13). Adding weather data and a second full year (2025) are the top next iterations.
        """
    )