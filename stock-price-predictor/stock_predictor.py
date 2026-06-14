"""
Stock Price Predictor
----------------------
Predicts future stock closing prices using historical price data and
technical indicators (moving averages, daily returns, volatility, etc.)
with Linear Regression and Random Forest models.

Works with:
  1. A real CSV file (e.g. exported from Yahoo Finance) with at least
     columns: Date, Close  (Open, High, Low, Volume optional but recommended)
  2. Auto-generated synthetic data (default) -- useful for demos/offline use.

Usage:
    python stock_predictor.py                 # uses synthetic data
    python stock_predictor.py data.csv         # uses your own CSV
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------------------------------
# 1. DATA LOADING
# --------------------------------------------------------------------------
def generate_synthetic_data(n_days=1000, start_price=150.0, seed=42):
    """Generate realistic-looking synthetic daily stock price data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_days)
    if len(dates) != n_days:
        dates = pd.bdate_range(start=dates[0], periods=n_days)

    # Random walk with slight upward drift + seasonal wave + noise
    drift = 0.0004
    volatility = 0.018
    daily_returns = rng.normal(drift, volatility, n_days)
    seasonal = 0.0008 * np.sin(np.linspace(0, 20 * np.pi, n_days))
    daily_returns += seasonal

    close = start_price * np.exp(np.cumsum(daily_returns))
    open_ = close * (1 + rng.normal(0, 0.003, n_days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n_days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n_days)))
    volume = rng.integers(1_000_000, 8_000_000, size=n_days)

    df = pd.DataFrame({
        "Date": dates,
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
    })
    return df


def load_data(csv_path=None):
    if csv_path:
        df = pd.read_csv(csv_path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        print(f"Loaded {len(df)} rows from {csv_path}")
    else:
        df = generate_synthetic_data()
        print(f"Generated {len(df)} rows of synthetic stock data")
    return df


# --------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# --------------------------------------------------------------------------
def create_features(df):
    data = df.copy()

    # Lag features (previous days' closes)
    for lag in [1, 2, 3, 5]:
        data[f"Close_lag_{lag}"] = data["Close"].shift(lag)

    # Moving averages
    data["MA_5"] = data["Close"].rolling(5).mean()
    data["MA_10"] = data["Close"].rolling(10).mean()
    data["MA_20"] = data["Close"].rolling(20).mean()

    # Volatility (rolling std dev of returns)
    data["Return"] = data["Close"].pct_change()
    data["Volatility_5"] = data["Return"].rolling(5).std()

    # Price range
    data["High_Low_pct"] = (data["High"] - data["Low"]) / data["Close"]

    # Volume change
    data["Volume_change"] = data["Volume"].pct_change()

    # Target: next day's closing price
    data["Target"] = data["Close"].shift(-1)

    data = data.dropna().reset_index(drop=True)
    return data


# --------------------------------------------------------------------------
# 3. MODEL TRAINING & EVALUATION
# --------------------------------------------------------------------------
FEATURE_COLS = [
    "Close", "Close_lag_1", "Close_lag_2", "Close_lag_3", "Close_lag_5",
    "MA_5", "MA_10", "MA_20", "Return", "Volatility_5",
    "High_Low_pct", "Volume_change",
]


def train_models(data):
    X = data[FEATURE_COLS]
    y = data["Target"]

    # Keep chronological order for time series (no shuffling)
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results[name] = {
            "model": model,
            "predictions": preds,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
        }

        print(f"\n{name}")
        print(f"  MAE : {mae:.3f}")
        print(f"  RMSE: {rmse:.3f}")
        print(f"  R^2 : {r2:.3f}")

    return results, X_test, y_test, scaler, data.iloc[split:]


# --------------------------------------------------------------------------
# 4. PREDICT NEXT DAY
# --------------------------------------------------------------------------
def predict_next_day(model, scaler, data):
    last_row = data[FEATURE_COLS].iloc[[-1]]
    scaled = scaler.transform(last_row)
    prediction = model.predict(scaled)[0]
    return prediction


# --------------------------------------------------------------------------
# 5. VISUALIZATION
# --------------------------------------------------------------------------
def plot_results(results, y_test, test_dates, output_path="prediction_results.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(test_dates, y_test.values, label="Actual Price", linewidth=2)

    for name, res in results.items():
        plt.plot(test_dates, res["predictions"], label=f"{name} Prediction", linestyle="--")

    plt.title("Stock Price Prediction: Actual vs Predicted")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    print(f"\nSaved chart to {output_path}")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None

    df = load_data(csv_path)
    data = create_features(df)

    print(f"\nFeatures used: {FEATURE_COLS}")
    results, X_test, y_test, scaler, test_data = train_models(data)

    best_name = max(results, key=lambda n: results[n]["r2"])
    print(f"\nBest model: {best_name} (R^2 = {results[best_name]['r2']:.3f})")

    next_price = predict_next_day(results[best_name]["model"], scaler, data)
    print(f"Predicted next closing price: {next_price:.2f}")

    plot_results(results, y_test, test_data["Date"])


if __name__ == "__main__":
    main()
