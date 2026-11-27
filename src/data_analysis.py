import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# 1. Load our water-quality dataset
df = pd.read_csv("data/water_quality.csv")

# 2. Display the complete dataset
print("\n--- WATER QUALITY DATA ---")
print(df)

# 3. Check the dimensions of our dataset
print("\n--- DATASET DIMENSIONS ---")
print(df.shape)

# 4. Check the column information
print("\n--- DATASET INFORMATION ---")
df.info()

# 5. Calculate average water-quality parameters
print("\n--- AVERAGE WATER QUALITY ---")
print(df.mean(numeric_only=True))

# 6. Check for missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 7. Convert timestamp into datetime format
df["timestamp"] = pd.to_datetime(df["timestamp"])

# 8. Calculate average water quality for each tank
print("\n--- WATER QUALITY BY TANK ---")

tank_summary = df.groupby("tank_id")[
    ["temperature", "ph", "dissolved_oxygen",
     "ammonia", "nitrite", "nitrate", "chloride"]
].mean()

print(tank_summary.to_string())

# 10. AI ANOMALY DETECTION

# Select water-quality parameters for our model
features = df[
    ["temperature", "dissolved_oxygen", "ammonia", "nitrite"]
]

# Create the Isolation Forest model
model = IsolationForest(
    contamination=0.1,
    random_state=42
)

# Train the model and identify unusual observations
df["anomaly"] = model.fit_predict(features)

# Display the results
print("\n--- AI ANOMALY DETECTION RESULTS ---")

print(
    df[["tank_id", "timestamp", "ammonia",
        "nitrite", "anomaly"]].to_string(index=False)
)

# Display only observations flagged as unusual
print("\n--- FLAGGED OBSERVATIONS ---")

anomalies = df[df["anomaly"] == -1]

print(anomalies.to_string(index=False))


# 11. Visualise detected anomalies

plt.figure(figsize=(10, 5))

for tank_id, group in df.groupby("tank_id"):

    # Plot all observations
    plt.plot(
        group["timestamp"],
        group["ammonia"],
        marker="o",
        label=tank_id
    )

# Highlight observations flagged as anomalies
anomalies = df[df["anomaly"] == -1]

plt.scatter(
    anomalies["timestamp"],
    anomalies["ammonia"],
    color="red",
    marker="X",
    s=150,
    label="AI Detected Anomaly",
    zorder=5
)

plt.xlabel("Time")
plt.ylabel("Ammonia")
plt.title("AI Aquaculture Monitoring - Anomaly Detection")

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.show()
