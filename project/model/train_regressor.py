
import joblib
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor


DATA_PATH = Path("sniffy_labeled.csv")

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

SENSOR_COLS = [
    "Temperature[C]",
    "Humidity[%]",
    "TVOC[ppb]",
    "eCO2[ppm]",
    "Raw H2",
    "Raw Ethanol",
    "Pressure[hPa]",
    "PM1.0",
    "PM2.5",
    "NC0.5",
    "NC1.0",
    "NC2.5"
]


# Load dataset
df = pd.read_csv(DATA_PATH)

# Keep only samples before Fire Alarm
model_df = df[
    (df["Fire Alarm"] == 0) &
    (df["secs_to_fire"] > 0)
].copy()

# Features
X = model_df[SENSOR_COLS]

# Target
y = model_df["secs_to_fire"]


# Build the same pipeline used in the notebook
regression_model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "regressor",
        RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    )
])


# Train on all available regression samples
regression_model.fit(X, y)


# Save model
joblib.dump(
    regression_model,
    MODEL_DIR / "fire_time_regressor.joblib"
)

print("Regression model saved successfully!")

print("Training samples:", len(X))
print("Features:", len(SENSOR_COLS))
