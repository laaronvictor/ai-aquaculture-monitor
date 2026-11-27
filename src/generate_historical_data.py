
import pandas as pd

# Generate synthetic historical water-quality data

records = []

# Two tanks
tanks = ["T01", "T02"]

# Five daily measurements
hours = [8, 10, 12, 14, 16]

# Generate seven days of data
for day in range(7):

    for tank in tanks:

        for reading, hour in enumerate(hours):

            if tank == "T01":

                temperature = 14.0 + day * 0.05 + reading * 0.1
                ph = 7.5 - day * 0.015 - reading * 0.03
                dissolved_oxygen = 9.2 - day * 0.04 - reading * 0.15
                ammonia = 0.12 + day * 0.025 + reading * 0.025
                nitrite = 0.02 + day * 0.006 + reading * 0.008
                nitrate = 10 + day * 1.5 + reading * 1.0
                chloride = 440

            else:

                temperature = 13.7 + day * 0.04 + reading * 0.1
                ph = 7.55 - day * 0.01 - reading * 0.02
                dissolved_oxygen = 9.4 - day * 0.025 - reading * 0.08
                ammonia = 0.10 + day * 0.012 + reading * 0.01
                nitrite = 0.01 + day * 0.003 + reading * 0.003
                nitrate = 9 + day * 1.0 + reading * 0.7
                chloride = 420

            timestamp = (
                pd.Timestamp("2026-11-01")
                + pd.Timedelta(days=day)
                + pd.Timedelta(hours=hour)
            )

            records.append({
                "timestamp": timestamp,
                "tank_id": tank,
                "temperature": round(temperature, 2),
                "ph": round(ph, 2),
                "dissolved_oxygen": round(dissolved_oxygen, 2),
                "ammonia": round(ammonia, 3),
                "nitrite": round(nitrite, 3),
                "nitrate": round(nitrate, 2),
                "chloride": chloride
            })

# Convert records into a DataFrame
df = pd.DataFrame(records)

# Save historical dataset
df.to_csv(
    "data/historical_water_quality.csv",
    index=False
)

print("Historical dataset created successfully!")
print("Dataset dimensions:", df.shape)

print("\nFirst five observations:")
print(df.head())

print("\nLast five observations:")
print(df.tail())
