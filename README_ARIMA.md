# Simple ARIMA Stock Price Predictor

A clean, simple ARIMA implementation for stock price forecasting with an interactive Streamlit dashboard.

## 🎯 Features

- **Simple & Clean**: One representative ticker per sector (12 total)
- **Automated Training**: Optimal ARIMA parameter selection using AIC
- **Interactive Dashboard**: Easy-to-use Streamlit interface
- **Real Predictions**: Generate 1-30 day forecasts with confidence intervals

## 📊 Trained Models

| Sector | Ticker | ARIMA Order | RMSE | MAE |
|--------|--------|-------------|------|-----|
| Index | S&P500 | (1,2,2) | $488.29 | $104.85 |
| Basic Materials | METC | (0,1,0) | $1.57 | $1.20 |
| Communication Services | APP | (0,2,1) | $31.67 | $15.78 |
| Consumer Cyclical | RRR | (0,1,1) | $1.12 | $0.73 |
| Consumer Defensive | CELH | (0,1,0) | $1.84 | $1.24 |
| Energy | CHRD | (0,1,0) | $2.27 | $1.76 |
| Financial Services | COOP | (0,2,1) | $13.69 | $6.91 |
| Healthcare | ABVX | (0,1,0) | $1.76 | $1.45 |
| Industrials | ESEA | (0,1,0) | $1.54 | $1.13 |
| Real Estate | REAX | (1,1,2) | $0.10 | $0.08 |
| Technology | DFDV | (3,0,2) | $1.01 | $0.80 |
| Utilities | ENLT | (0,1,0) | $0.62 | $0.51 |

## 🚀 Quick Start

### 1. Train Models
```bash
python3 simple_arima_trainer.py
```

### 2. Launch Dashboard
```bash
streamlit run streamlit_arima_dashboard.py
```

### 3. Use the Dashboard
1. Select a ticker from the dropdown
2. Choose prediction horizon (1-30 days)
3. Click "Generate Prediction"
4. View results with confidence intervals

## 📁 Files

- `simple_arima_trainer.py` - Training script for ARIMA models
- `streamlit_arima_dashboard.py` - Interactive dashboard
- `models/` - Trained model files (.pkl)
- `models/arima_models_summary.csv` - Model performance summary

## 🎯 Model Performance

- **Average RMSE**: Varies by ticker price level
- **Best Performing**: REAX (Real Estate) with RMSE $0.10
- **All Models**: Successfully trained with optimal parameters

## ⚠️ Disclaimer

These predictions are for educational purposes only. Stock prices are highly volatile and unpredictable. Do not use these predictions for actual trading decisions.

## 🔧 Requirements

- pandas
- numpy
- matplotlib
- statsmodels
- scikit-learn
- streamlit
- plotly