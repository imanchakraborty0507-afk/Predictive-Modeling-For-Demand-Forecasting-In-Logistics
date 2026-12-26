from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# Find the project directory even if the script is run from another folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "logistics_demand.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. Load data and parse dates.
data = pd.read_csv(DATA_PATH, parse_dates=["date"])
data = data.sort_values("date").reset_index(drop=True)

# 2. Create calendar and historical-demand features.
data["day_of_week"] = data["date"].dt.dayofweek  # Monday=0, Sunday=6
data["day_of_month"] = data["date"].dt.day
data["month"] = data["date"].dt.month
data["week_of_year"] = data["date"].dt.isocalendar().week.astype(int)
data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

# Shift by one day so today's target is not used to predict itself.
data["lag_1"] = data["demand"].shift(1)
data["lag_7"] = data["demand"].shift(7)
data["rolling_mean_7"] = data["demand"].shift(1).rolling(7).mean()
data["rolling_std_7"] = data["demand"].shift(1).rolling(7).std()
data = data.dropna().reset_index(drop=True)

FEATURES = [
    "day_of_week", "day_of_month", "month", "week_of_year", "is_weekend",
    "promotion", "holiday_period", "lag_1", "lag_7",
    "rolling_mean_7", "rolling_std_7"
]
TARGET = "demand"

# 3. Split chronologically: first 80% for training, last 20% for testing.
# Do not randomly shuffle time-series data, because that leaks future patterns.
split_point = int(len(data) * 0.80)
train = data.iloc[:split_point]
test = data.iloc[split_point:]
X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]

# 4. Train a Random Forest regression model.
model = RandomForestRegressor(
    n_estimators=250, max_depth=12, min_samples_leaf=2,
    random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

# 5. Predict demand for the test period.
predictions = model.predict(X_test)

# 6. Evaluate against a simple seasonal-naive baseline (last week's same day).
baseline_predictions = test["lag_7"].to_numpy()

def calculate_metrics(actual, predicted):
    """Return three common regression/forecasting error metrics."""
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE (%)": mean_absolute_percentage_error(actual, predicted) * 100
    }

results = pd.DataFrame([
    {"Model": "Random Forest", **calculate_metrics(y_test, predictions)},
    {"Model": "Seasonal naive (lag 7)", **calculate_metrics(y_test, baseline_predictions)}
])
results.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

# Save row-level predictions so results can be checked in Excel.
prediction_table = pd.DataFrame({
    "date": test["date"].dt.strftime("%Y-%m-%d"),
    "actual_demand": y_test.to_numpy(),
    "predicted_demand": np.round(predictions, 1),
    "seasonal_naive_prediction": baseline_predictions
})
prediction_table.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

# 7. Plot actual demand against model predictions.
plt.figure(figsize=(12, 5))
plt.plot(test["date"], y_test, label="Actual demand", linewidth=1.5)
plt.plot(test["date"], predictions, label="Random Forest prediction", linewidth=1.3)
plt.title("Actual vs Predicted Daily Logistics Demand (Test Period)")
plt.xlabel("Date")
plt.ylabel("Number of shipments")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=180)
plt.close()

# 8. Plot feature importance to understand which inputs influenced the model.
importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
plt.figure(figsize=(9, 6))
importance.plot(kind="barh")
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance score")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=180)
plt.close()

print("Model training and evaluation completed.")
print(results.round(2).to_string(index=False))
print(f"Outputs saved in: {OUTPUT_DIR}")
