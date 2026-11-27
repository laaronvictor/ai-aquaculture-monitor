import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"

# 1. Configure dashboard — keep this before other Streamlit commands
st.set_page_config(
    page_title="Aqua Intelligence",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize selected tank
if "selected_tank" not in st.session_state:
    st.session_state.selected_tank = "All Tanks"
# ==========================================
# AQUA INTELLIGENCE - CUSTOM DASHBOARD THEME
# ==========================================


st.markdown("""
<style>

/* MAIN APPLICATION */
.stApp {
    background-color: #101C2C;
    color: #E8F0F5;
}

/* MAIN CONTENT */
[data-testid="stMainBlockContainer"] {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    display: block !important;
    min-width: 280px !important;
    width: 280px !important;
    background-color: #0B1523 !important;
    border-right: 1px solid #26394D !important;
}

[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
}

/* HEADINGS */
h1, h2, h3 {
    color: #F1F6FA !important;
    font-weight: 600 !important;
}

/* GENERAL TEXT */
p, label {
    color: #D1DCE6;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background-color: #172A3D;
    border: 1px solid #263E52;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #AABCCB !important;
}

[data-testid="stMetricValue"] {
    color: #20B8A6 !important;
}

/* BUTTONS */
.stButton > button {
    background-color: #172A3D;
    color: #E8F0F5;
    border: 1px solid #20B8A6;
    border-radius: 8px;
    padding: 8px 18px;
}

.stButton > button:hover {
    background-color: #20B8A6;
    color: #FFFFFF;
}

/* TABLES */
[data-testid="stDataFrame"] {
    border: 1px solid #263E52;
    border-radius: 10px;
}

/* DIVIDERS */
hr {
    border-color: #26394D;
}

/* HEADER */
[data-testid="stHeader"] {
    background-color: transparent;
}

/* MAKE WARNING AND SUCCESS TEXT DARKER */
[data-testid="stAlert"] p {
    color: #26394D !important;
}

[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    color: #26394D !important;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# DASHBOARD HEADER
# ==========================================

header_col1, header_col2 = st.columns([4, 1])

with header_col1:
    st.markdown("""
        <div style="display:flex; align-items:center; gap:15px;">
            <div style="
                background:#173D4A;
                padding:12px;
                border-radius:12px;
                font-size:28px;">
                🌊
            </div>
            <div>
                <h1 style="
                    margin:0;
                    color:#F1F6FA;
                    font-size:32px;">
                    Aqua Intelligence
                </h1>
                <p style="
                    margin:4px 0 0 0;
                    color:#8FA8BA;
                    font-size:13px;
                    letter-spacing:1px;">
                    AI-POWERED AQUACULTURE MONITORING SYSTEM
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

with header_col2:
    st.markdown(
        "<div style='text-align:right; padding-top:15px;'>"
        "<span style='color:#20B8A6;'>●</span> "
        "<span style='color:#D1DCE6;'>System Active</span>"
        "</div>",
        unsafe_allow_html=True
    )

st.divider()

st.subheader("Aquaculture Facility")

st.caption(
    "Monitor tank conditions, water quality and AI-generated insights."
)
st.write("Water Quality Monitoring and Anomaly Detection")


# 2. Load and validate dataset

df = pd.read_csv("data/historical_water_quality.csv")

# Check required columns
required_columns = [
    "timestamp", "tank_id", "temperature", "ph",
    "dissolved_oxygen", "ammonia", "nitrite",
    "nitrate", "chloride"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.stop()

# Convert timestamps
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

# Sort observations chronologically
df = df.sort_values(
    ["tank_id", "timestamp"]
).reset_index(drop=True)

# Identify data quality issues
missing_values = int(df[required_columns].isnull().sum().sum())

duplicate_records = int(
    df.duplicated(
        subset=["tank_id", "timestamp"]
    ).sum()
)

invalid_timestamps = int(df["timestamp"].isnull().sum())

# Check pH values outside the usual measurement scale
invalid_ph = int(
    ((df["ph"] < 0) | (df["ph"] > 14)).sum()
)

# Check for negative measurements
nonnegative_columns = [
    "dissolved_oxygen", "ammonia",
    "nitrite", "nitrate", "chloride"
]

negative_measurements = int(
    (df[nonnegative_columns] < 0).sum().sum()
)

# Display data quality section
st.subheader("Data Quality Report")

col1, col2, col3 = st.columns(3)

col1.metric("Missing Values", missing_values)
col2.metric("Duplicate Records", duplicate_records)
col3.metric("Invalid Timestamps", invalid_timestamps)

col4, col5 = st.columns(2)

col4.metric("Invalid pH Readings", invalid_ph)
col5.metric("Negative Measurements", negative_measurements)

if (
    missing_values == 0
    and duplicate_records == 0
    and invalid_timestamps == 0
    and invalid_ph == 0
    and negative_measurements == 0
):
    st.success("All basic data quality checks passed.")
else:
    st.warning(
        "Data quality issues detected. Review the dataset "
        "before interpreting AI results."
    )

# Stop if model inputs contain missing values
model_columns = [
    "temperature", "dissolved_oxygen",
    "ammonia", "nitrite"
]

if df[model_columns].isnull().any().any():
    st.error(
        "The AI model cannot run until missing model inputs "
        "are corrected."
    )
    st.stop()


# 3. Run anomaly detection
features = df[
    ["temperature", "dissolved_oxygen", "ammonia", "nitrite"]
]

model = IsolationForest(
    contamination=0.1,
    random_state=42
)

df["anomaly"] = model.fit_predict(features)


# ==========================================
# AQUA INTELLIGENCE - SIDEBAR
# ==========================================

# SIDEBAR BRANDING

st.sidebar.markdown(
    """
<div style="display:flex; align-items:center; gap:12px; padding:12px 0 20px 0;">
    <div style="background:#173D4A; border-radius:10px; padding:10px; font-size:24px;">
        🌊
    </div>
    <div>
        <div style="color:#F1F6FA; font-size:17px; font-weight:700;">
            Aqua Intelligence
        </div>
        <div style="color:#8FA8BA; font-size:10px; letter-spacing:1px;">
            MONITORING PLATFORM
        </div>
    </div>
</div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.markdown("### WORKSPACE")

st.sidebar.markdown("""
<div style="
    background: #173D4A;
    border-left: 3px solid #20B8A6;
    padding: 11px;
    border-radius: 6px;
    color: #FFFFFF;
    font-weight: 600;
">
    ▦ &nbsp; Overview
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.markdown("### DATA FILTERS")

# Find earliest and latest dates
min_date = df["timestamp"].min().date()
max_date = df["timestamp"].max().date()

# Allow the user to select a date range
date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Filter dataset using selected dates
if len(date_range) == 2:

    start_date, end_date = date_range

    df = df[
        (df["timestamp"].dt.date >= start_date) &
        (df["timestamp"].dt.date <= end_date)
    ].copy()

else:
    st.sidebar.info(
        "Please select both a start date and an end date."
    )
    st.stop()

st.sidebar.divider()

st.sidebar.markdown("""
<div style="
    color:#8FA8BA;
    font-size:11px;
    line-height:1.8;
">
    AQUA INTELLIGENCE<br>
    AI-POWERED AQUACULTURE MONITORING<br>
    VERSION 1.0
</div>
""", unsafe_allow_html=True)

# 4. Tank selection
tank_options = ["All Tanks"] + sorted(df["tank_id"].unique())



# Tank Selection Interface
st.subheader("Aquaculture Facility")

col1, col2, col3 = st.columns(3)

with col1:
    image_path = ASSETS_DIR / "tank1.jpg"

    if image_path.exists():
        st.image(str(image_path), width="stretch")
    else:
        st.warning("Tank 1 image not found")

    if st.button("Select Tank 1", width="stretch"):
        st.session_state.selected_tank = "T01"

with col2:
    image_path = ASSETS_DIR / "tank2.jpg"

    if image_path.exists():
        st.image(str(image_path), width="stretch")
    else:
        st.warning("Tank 2 image not found")

    if st.button("Select Tank 2", width="stretch"):
        st.session_state.selected_tank = "T02"

with col3:
    image_path = ASSETS_DIR / "background.jpg"

    if image_path.exists():
        st.image(str(image_path), width="stretch")
    else:
        st.warning("Background image not found")

    if st.button("View All Tanks", width="stretch"):
        st.session_state.selected_tank = "All Tanks"

selected_tank = st.session_state.selected_tank

if selected_tank == "All Tanks":
    filtered_df = df.copy()
else:
    filtered_df = df[df["tank_id"] == selected_tank]

# Identify anomalies in the selected tank(s)
anomalies = filtered_df[filtered_df["anomaly"] == -1]



# ==================================
# SELECTED TANK DETAIL PANEL
# ==================================

if selected_tank != "All Tanks":

    st.divider()
    st.subheader(f"Tank Monitoring: {selected_tank}")

    # Select the correct tank photograph
    if selected_tank == "T01":
        tank_image = ASSETS_DIR / "tank1.jpg"
    else:
        tank_image = ASSETS_DIR / "tank2.jpg"

    col1, col2 = st.columns([1, 2])

    with col1:
        st.image(str(tank_image), width="stretch")

    with col2:
        tank_data = filtered_df.copy()

        st.markdown(f"### {selected_tank} — Live Monitoring")

        if not tank_data.empty:

            avg_ammonia = tank_data["ammonia"].mean()
            avg_do = tank_data["dissolved_oxygen"].mean()
            avg_ph = tank_data["ph"].mean()
            avg_temp = tank_data["temperature"].mean()

            metric1, metric2 = st.columns(2)

            metric1.metric(
                "Average Ammonia",
                f"{avg_ammonia:.3f} ppm"
            )

            metric2.metric(
                "Average Dissolved Oxygen",
                f"{avg_do:.2f} mg/L"
            )

            metric3, metric4 = st.columns(2)

            metric3.metric(
                "Average pH",
                f"{avg_ph:.2f}"
            )

            metric4.metric(
                "Average Temperature",
                f"{avg_temp:.2f} °C"
            )

        else:
            st.info("No readings available for this tank.")

else:
    st.info("Select a tank above to view its detailed monitoring panel.")

# 5. AI-POWERED AMMONIA FORECASTING

st.divider()
st.subheader("AI Ammonia Forecasting")

st.caption(
    "Predict next-day ammonia concentrations using "
    "historical water-quality observations."
)

all_comparisons = []
all_forecasts = {}

for tank_id, group in filtered_df.groupby("tank_id"):

    group = group.sort_values("timestamp").copy()

    if len(group) < 2:
        st.info(f"Not enough observations to forecast {tank_id}.")
        continue

    # Calculate elapsed hours
    start_time = group["timestamp"].min()

    group["hours"] = (
        group["timestamp"] - start_time
    ).dt.total_seconds() / 3600

    X = group[["hours"]]
    y = group["ammonia"]

    # Chronological 80/20 training and testing split
    split_index = int(len(group) * 0.8)

    if split_index < 1 or split_index >= len(group):
        st.info(f"Not enough observations to evaluate {tank_id}.")
        continue

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate model
    test_predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, test_predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, test_predictions)
    )

    # Retrain using all available observations
    model.fit(X, y)

    # Generate next-day forecast
    last_time = group["timestamp"].max()

    next_day = (
        last_time.normalize() + pd.Timedelta(days=1)
    )

    future_times = pd.date_range(
        start=next_day + pd.Timedelta(hours=8),
        periods=5,
        freq="2h"
    )

    future_hours = (
        future_times - start_time
    ).total_seconds() / 3600

    future_X = pd.DataFrame({
        "hours": future_hours
    })

    predictions = model.predict(future_X)

    forecast_df = pd.DataFrame({
        "Timestamp": future_times,
        "Predicted Ammonia (ppm)": predictions
    })

    # Store forecast for later dashboard use
    all_forecasts[tank_id] = forecast_df.copy()

    # Store actual vs predicted test results
    comparison_df = pd.DataFrame({
        "Actual Ammonia": y_test.values,
        "Predicted Ammonia": test_predictions,
        "Timestamp": group.iloc[split_index:]["timestamp"].values,
        "Tank": tank_id
    })

    all_comparisons.append(comparison_df)

    # TANK FORECAST DISPLAY
    with st.container(border=True):

        st.markdown(f"### Tank {tank_id}")

        st.caption(
            f"Forecast period: {next_day.strftime('%B %d, %Y')}"
        )

        # Forecast accuracy metrics
        metric1, metric2 = st.columns(2)

        metric1.metric(
            "Mean Absolute Error (MAE)",
            f"{mae:.4f} ppm"
        )

        metric2.metric(
            "Root Mean Squared Error (RMSE)",
            f"{rmse:.4f} ppm"
        )

        st.divider()

        # Forecast table
        st.markdown("#### Predicted Ammonia Readings")

        st.dataframe(
            forecast_df.round({
                "Predicted Ammonia (ppm)": 3
            }),
            hide_index=True,
            width="stretch"
        )

        # Historical and predicted chart
        fig, ax = plt.subplots(figsize=(10, 4))

        fig.patch.set_facecolor("#172A3D")
        ax.set_facecolor("#172A3D")

        ax.plot(
            group["timestamp"],
            group["ammonia"],
            marker="o",
            color="#20B8A6",
            linewidth=2,
            label="Historical Ammonia"
        )

        ax.plot(
            future_times,
            predictions,
            marker="X",
            linestyle="--",
            color="#F4B942",
            linewidth=2,
            markersize=8,
            label="AI Predicted Ammonia"
        )

        ax.set_title(
            f"Ammonia Forecast - {tank_id}",
            color="#F1F6FA"
        )

        ax.set_xlabel("Date and Time", color="#D1DCE6")
        ax.set_ylabel("Ammonia (ppm)", color="#D1DCE6")

        ax.tick_params(colors="#D1DCE6")

        ax.grid(
            True,
            alpha=0.2
        )

        ax.legend(
            facecolor="#172A3D",
            labelcolor="#F1F6FA"
        )

        for spine in ax.spines.values():
            spine.set_color("#526579")

        plt.xticks(rotation=30)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

st.caption(
    "Forecasts are estimates from a linear regression model. "
    "They are not validated toxicity predictions or operational alerts."
)

# 5. Display key metrics
st.subheader("Water Quality Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Ammonia",
    f"{filtered_df['ammonia'].mean():.3f} ppm"
)

col2.metric(
    "Average Dissolved Oxygen",
    f"{filtered_df['dissolved_oxygen'].mean():.2f}"
)

col3.metric(
    "Detected Anomalies",
    int((filtered_df["anomaly"] == -1).sum())
)


# 6. Multi-parameter water quality monitoring

st.subheader("Water Quality Trends")

# Available water quality parameters
parameters = {
    "Temperature": "temperature",
    "pH": "ph",
    "Dissolved Oxygen": "dissolved_oxygen",
    "Ammonia": "ammonia",
    "Nitrite": "nitrite",
    "Nitrate": "nitrate",
    "Chloride": "chloride"
}

# Let the user select a parameter
selected_parameter = st.selectbox(
    "Select Water Quality Parameter",
    list(parameters.keys())
)

column_name = parameters[selected_parameter]

# Create graph
fig, ax = plt.subplots(figsize=(10, 5))

for tank_id, group in filtered_df.groupby("tank_id"):
    ax.plot(
        group["timestamp"],
        group[column_name],
        marker="o",
        label=tank_id
    )

# Highlight AI-detected anomalies
ax.scatter(
    anomalies["timestamp"],
    anomalies[column_name],
    color="red",
    marker="X",
    s=150,
    label="AI Detected Anomaly",
    zorder=5
)

ax.set_xlabel("Time")
ax.set_ylabel(selected_parameter)
ax.set_title(f"{selected_parameter} Trends Across Tanks")

ax.legend()
ax.grid(True)

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# 7. Display anomaly records

st.divider()
st.subheader("AI Detection Alerts")

if anomalies.empty:

    st.success("No unusual observations detected.")

else:

    st.warning(
        f"{len(anomalies)} unusual water-quality "
        "observation(s) detected. Please review the readings."
    )

    st.dataframe(
        anomalies[
            [
                "timestamp",
                "tank_id",
                "ammonia",
                "nitrite",
                "dissolved_oxygen"
            ]
        ],
        hide_index=True,
        width="stretch"
    )


# 8. Display complete dataset
with st.expander("View Complete Water Quality Dataset"):
    st.dataframe(filtered_df, use_container_width=True)

st.caption(
    "Educational prototype using synthetic data. "
    "AI anomaly flags require human review and are not toxicity assessments."
)
