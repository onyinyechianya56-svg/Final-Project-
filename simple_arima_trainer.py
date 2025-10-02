#!/usr/bin/env python3
"""
Simple ARIMA Model Training Script
Trains ARIMA models for one representative ticker from each sector.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pickle
import os
from datetime import datetime, timedelta

# Selected representative tickers (one per group)
SELECTED_TICKERS = {
    'Index': 'S&P500',
    'basic-materials': 'METC', 
    'communication-services': 'APP',
    'consumer-cyclical': 'RRR',
    'consumer-defensive': 'CELH',
    'energy': 'CHRD',
    'financial-services': 'COOP',
    'healthcare': 'ABVX',
    'industrials': 'ESEA',
    'real-estate': 'REAX',
    'technology': 'DFDV',
    'utilities': 'ENLT'
}

def load_data():
    """Load and prepare stock data"""
    print("📊 Loading stock data...")
    df = pd.read_csv('data/processed_stock_data.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    
    print(f"✅ Loaded {len(df)} records for {df['stock'].nunique()} stocks")
    return df

def check_stationarity(series, name):
    """Check if series is stationary using ADF test"""
    result = adfuller(series.dropna())
    p_value = result[1]
    is_stationary = p_value < 0.05
    
    print(f"   ADF Test for {name}: p-value = {p_value:.4f} {'✅ Stationary' if is_stationary else '❌ Non-stationary'}")
    return is_stationary

def find_best_arima_order(series, max_p=3, max_d=2, max_q=3):
    """Find best ARIMA order using AIC"""
    best_aic = float('inf')
    best_order = None
    
    for p in range(max_p + 1):
        for d in range(max_d + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(series, order=(p, d, q))
                    fitted = model.fit()
                    aic = fitted.aic
                    
                    if aic < best_aic:
                        best_aic = aic
                        best_order = (p, d, q)
                except:
                    continue
    
    return best_order, best_aic

def train_arima_model(ticker, data, group):
    """Train ARIMA model for a single ticker"""
    print(f"\n🚀 Training ARIMA for {ticker} ({group})")
    
    # Get ticker data
    ticker_data = data[data['stock'] == ticker]['Close'].copy()
    
    if len(ticker_data) < 20:
        print(f"   ❌ Insufficient data for {ticker}")
        return None
    
    print(f"   📈 Data points: {len(ticker_data)}")
    print(f"   📅 Date range: {ticker_data.index.min()} to {ticker_data.index.max()}")
    
    # Check stationarity
    is_stationary = check_stationarity(ticker_data, ticker)
    
    # Find best ARIMA parameters
    print(f"   🔍 Finding optimal ARIMA parameters...")
    best_order, best_aic = find_best_arima_order(ticker_data)
    
    if best_order is None:
        print(f"   ❌ Could not find suitable ARIMA parameters for {ticker}")
        return None
    
    print(f"   ✅ Best ARIMA order: {best_order} (AIC: {best_aic:.2f})")
    
    # Train final model
    model = ARIMA(ticker_data, order=best_order)
    fitted_model = model.fit()
    
    # Calculate in-sample metrics
    predictions = fitted_model.fittedvalues
    rmse = np.sqrt(mean_squared_error(ticker_data[1:], predictions[1:]))  # Skip first NaN
    mae = mean_absolute_error(ticker_data[1:], predictions[1:])
    
    print(f"   📊 In-sample RMSE: ${rmse:.2f}")
    print(f"   📊 In-sample MAE: ${mae:.2f}")
    
    # Model info
    model_info = {
        'ticker': ticker,
        'group': group,
        'order': best_order,
        'aic': best_aic,
        'rmse': rmse,
        'mae': mae,
        'model': fitted_model,
        'data_points': len(ticker_data),
        'last_price': ticker_data.iloc[-1],
        'last_date': ticker_data.index[-1],
        'is_stationary': is_stationary
    }
    
    return model_info

def save_models(models):
    """Save trained models"""
    os.makedirs('models', exist_ok=True)
    
    # Save individual models
    for ticker, model_info in models.items():
        if model_info:
            filename = f"models/arima_{ticker.replace('&', 'and')}.pkl"
            with open(filename, 'wb') as f:
                pickle.dump(model_info, f)
            print(f"💾 Saved model for {ticker}")
    
    # Save summary
    summary = []
    for ticker, model_info in models.items():
        if model_info:
            summary.append({
                'ticker': model_info['ticker'],
                'group': model_info['group'],
                'arima_order': str(model_info['order']),
                'aic': model_info['aic'],
                'rmse': model_info['rmse'],
                'mae': model_info['mae'],
                'data_points': model_info['data_points'],
                'last_price': model_info['last_price'],
                'is_stationary': model_info['is_stationary']
            })
    
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv('models/arima_models_summary.csv', index=False)
    print(f"📋 Saved models summary to models/arima_models_summary.csv")

def main():
    """Main training pipeline"""
    print("🎯 Simple ARIMA Training Pipeline")
    print("=" * 50)
    
    # Load data
    data = load_data()
    
    # Train models for selected tickers
    trained_models = {}
    
    for group, ticker in SELECTED_TICKERS.items():
        model_info = train_arima_model(ticker, data, group)
        trained_models[ticker] = model_info
    
    # Save models
    print(f"\n💾 Saving trained models...")
    save_models(trained_models)
    
    # Print summary
    print(f"\n📊 TRAINING SUMMARY")
    print("=" * 50)
    successful = sum(1 for m in trained_models.values() if m is not None)
    print(f"✅ Successfully trained: {successful}/{len(SELECTED_TICKERS)} models")
    
    print(f"\n{'Ticker':<8} {'Group':<20} {'ARIMA':<10} {'RMSE':<8} {'MAE':<8}")
    print("-" * 60)
    
    for ticker, model_info in trained_models.items():
        if model_info:
            print(f"{ticker:<8} {model_info['group']:<20} {str(model_info['order']):<10} "
                  f"${model_info['rmse']:<7.2f} ${model_info['mae']:<7.2f}")
    
    print(f"\n🎉 Training complete! Models saved in 'models/' directory")

if __name__ == "__main__":
    main()