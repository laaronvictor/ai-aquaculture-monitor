# Aqua Intelligence — AI-Powered Aquaculture Monitoring System

<p align="center">
  <img src="dashboard-overview.png" width="100%">
</p>

An AI-powered aquaculture monitoring dashboard built with Python and Streamlit to monitor water quality, identify unusual readings, and forecast ammonia trends in Recirculating Aquaculture Systems (RAS).

## Project Overview

Water quality is one of the most important factors affecting fish health and production in aquaculture systems. Parameters such as temperature, dissolved oxygen, pH, ammonia, and nitrite must be monitored regularly to maintain suitable rearing conditions.

**Aqua Intelligence** is a data-driven monitoring application designed to demonstrate how data analytics and machine learning can support aquaculture water-quality monitoring.

The application combines water-quality data visualization, automated data validation, anomaly detection, and ammonia forecasting in an interactive dashboard.

## Project Objectives

- Monitor important water-quality parameters in aquaculture systems.
- Visualize water-quality trends across different tanks.
- Identify unusual water-quality readings using machine learning.
- Forecast short-term ammonia trends using linear regression.
- Demonstrate the application of Python and data analytics to aquaculture operations.

## Dashboard Features

### 1. Water Quality Monitoring

The dashboard displays key water-quality parameters:

- Temperature
- Dissolved Oxygen (DO)
- pH
- Ammonia
- Nitrite
- Nitrate
- Chloride

Users can select individual tanks or view data across all tanks.

### 2. Data Quality Validation

The application performs data-quality checks to identify missing values and invalid records before analysis.

### 3. AI-Based Anomaly Detection

An Isolation Forest model is used to identify unusual water-quality observations.

The model evaluates selected parameters, including temperature, dissolved oxygen, ammonia, and nitrite, to distinguish between normal and potentially unusual readings.

Anomaly detection identifies statistical patterns that differ from the dataset. It does not independently establish whether a reading is biologically toxic or unsafe for fish.

### 4. Ammonia Forecasting

A Linear Regression model is used to forecast short-term ammonia trends.

The forecasting component includes:

- Chronological training and testing split.
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Predictions for the following day.

<p align="center">
  <img src="ammonia-forecast.png" width="100%">
</p>

## Machine Learning Methodology

| Component | Method | Purpose |
|---|---|---|
| Anomaly Detection | Isolation Forest | Identify unusual water-quality observations |
| Ammonia Forecasting | Linear Regression | Estimate short-term ammonia trends |
| Model Evaluation | MAE and RMSE | Evaluate forecasting performance |

### Forecasting Model Results

The following results were obtained from the synthetic dataset's chronological test split.

| Tank | MAE (ppm) | RMSE (ppm) |
|---|---:|---:|
| T01 | 0.0320 | 0.0358 |
| T02 | 0.0126 | 0.0140 |

These results demonstrate model performance on the generated dataset. They should not be interpreted as evidence of real-world forecasting accuracy.

## Technologies Used

- **Python** — Programming language
- **Pandas** — Data manipulation and analysis
- **NumPy** — Numerical computing
- **Matplotlib** — Data visualization
- **Scikit-learn** — Machine learning
- **Streamlit** — Interactive dashboard development

## Project Structure

```text
ai-aquaculture-monitor/
│
├── app.py
├── README.md
├── .gitignore
│
├── data/
│
├── assets/
│
├── notebooks/
│
├── src/
│
├── dashboard-overview.png
└── ammonia-forecast.png
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/USERNAME/ai-aquaculture-monitor.git
```

Replace `USERNAME` with your GitHub username.

### 2. Navigate to the project directory

```bash
cd ai-aquaculture-monitor
```

### 3. Create a virtual environment

```bash
python3 -m venv venv
```

### 4. Activate the virtual environment

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn streamlit openpyxl
```

### 6. Run the application

```bash
streamlit run app.py
```

The dashboard will open in your web browser.

## Dataset

This project currently uses a **synthetic aquaculture water-quality dataset** created for development and demonstration purposes.

The dataset represents:

- Two aquaculture tanks (T01 and T02).
- Seven days of observations.
- Five daily measurements per tank.
- A total of 70 observations.

The dataset is intended to demonstrate the monitoring and analytical workflow. It does not represent measurements collected from a commercial hatchery or validated production environment.

## Limitations

- The current dataset is synthetic rather than real-world hatchery data.
- Ammonia forecasting uses a time-based Linear Regression model.
- Anomaly detection identifies statistical deviations and does not determine biological toxicity.
- Model performance requires validation using real aquaculture datasets before operational application.

## Future Improvements

Potential future development includes:

- Integration with real-time water-quality sensors.
- Historical database integration.
- More advanced time-series forecasting.
- Species-specific water-quality reference ranges.
- Automated alerts for potentially concerning water-quality changes.

## Project Motivation

With an academic background in Aquaculture and practical experience in hatchery operations and Recirculating Aquaculture Systems (RAS), I wanted to explore how data analytics and machine learning could be applied to everyday aquaculture monitoring.

This project combines my interest in aquaculture, Python programming, and data analytics to explore how technology can support data-driven decision-making in aquaculture environments.

---

**Project:** Aqua Intelligence  
**Version:** 1.0  
**Status:** Initial release