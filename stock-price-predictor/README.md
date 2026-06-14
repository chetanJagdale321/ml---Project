# Stock Price Predictor

Predicts the next day's stock closing price using historical price data and
technical indicators (moving averages, lagged prices, volatility, volume change).

## How it works
- Generates technical-analysis features from historical OHLCV (Open, High, Low, Close, Volume) data
- Trains two models: **Linear Regression** and **Random Forest Regressor**
- Evaluates with MAE, RMSE, and R²
- Plots actual vs. predicted prices
- Predicts the next trading day's closing price

## Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run with sample (synthetic) data
```bash
python stock_predictor.py
```

### 3. Run with your own data
Provide a CSV with columns: `Date, Open, High, Low, Close, Volume`
(e.g., exported from Yahoo Finance)

```bash
python stock_predictor.py your_data.csv
```

## Output
- Console: model metrics (MAE, RMSE, R²) and the predicted next closing price
- `prediction_results.png`: chart comparing actual vs. predicted prices

## Notes
- The synthetic dataset is for demo purposes; replace with real historical data for meaningful predictions.
- Random Forest can capture non-linear patterns better than Linear Regression on noisy financial data.
