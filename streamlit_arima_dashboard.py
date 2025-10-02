#!/usr/bin/env python3
"""
Simple ARIMA Stock Price Prediction Dashboard
Interactive Streamlit app for testing trained ARIMA models.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="ARIMA Stock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-box {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 2px solid #1f77b4;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_stock_data():
    """Load stock data"""
    try:
        df = pd.read_csv('data/processed_stock_data.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

@st.cache_data
def load_models_summary():
    """Load models summary"""
    try:
        summary = pd.read_csv('models/arima_models_summary.csv')
        return summary
    except Exception as e:
        st.error(f"Error loading models summary: {e}")
        return None

def load_model(ticker):
    """Load trained ARIMA model for a ticker"""
    try:
        # Handle S&P500 special case
        filename = f"models/arima_{ticker.replace('&', 'and')}.pkl"
        with open(filename, 'rb') as f:
            model_info = pickle.load(f)
        return model_info
    except Exception as e:
        st.error(f"Error loading model for {ticker}: {e}")
        return None

def predict_future_prices(model_info, days_ahead):
    """Generate future price predictions"""
    try:
        model = model_info['model']
        
        # Generate forecast
        forecast = model.forecast(steps=days_ahead)
        
        # Get confidence intervals (simple approach)
        # For simplicity, we'll use a basic confidence interval based on residual std
        residuals = model.resid
        std_error = np.std(residuals)
        
        # Create confidence intervals (95%)
        confidence_factor = 1.96  # 95% confidence
        lower_ci = forecast - confidence_factor * std_error
        upper_ci = forecast + confidence_factor * std_error
        
        # Create future dates
        last_date = model_info['last_date']
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1), 
            periods=days_ahead, 
            freq='D'
        )
        
        return {
            'dates': future_dates,
            'forecast': forecast,
            'lower_ci': lower_ci,
            'upper_ci': upper_ci
        }
    except Exception as e:
        st.error(f"Error generating predictions: {e}")
        return None

def create_prediction_chart(stock_data, ticker, predictions, days_ahead):
    """Create interactive prediction chart"""
    # Get recent historical data (last 30 days)
    recent_data = stock_data[stock_data['stock'] == ticker]['Close'].tail(30)
    
    # Create figure
    fig = go.Figure()
    
    # Add historical data
    fig.add_trace(go.Scatter(
        x=recent_data.index,
        y=recent_data.values,
        mode='lines',
        name='Historical Prices',
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Add predictions
    fig.add_trace(go.Scatter(
        x=predictions['dates'],
        y=predictions['forecast'],
        mode='lines+markers',
        name=f'{days_ahead}-Day Forecast',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        marker=dict(size=6)
    ))
    
    # Add confidence intervals
    fig.add_trace(go.Scatter(
        x=predictions['dates'],
        y=predictions['upper_ci'],
        mode='lines',
        line=dict(width=0),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(
        x=predictions['dates'],
        y=predictions['lower_ci'],
        mode='lines',
        fill='tonexty',
        fillcolor='rgba(255, 127, 14, 0.2)',
        line=dict(width=0),
        name='95% Confidence Interval',
        hoverinfo='skip'
    ))
    
    # Update layout
    fig.update_layout(
        title=f'{ticker} Stock Price Prediction',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        showlegend=True
    )
    
    return fig

def main():
    """Main dashboard function"""
    
    # Header
    st.markdown('<h1 class="main-header">📈 ARIMA Stock Price Predictor</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load data
    stock_data = load_stock_data()
    models_summary = load_models_summary()
    
    if stock_data is None or models_summary is None:
        st.error("Failed to load required data. Please ensure data files exist.")
        return
    
    # Sidebar
    st.sidebar.header("🎯 Prediction Settings")
    
    # Ticker selection
    available_tickers = models_summary['ticker'].tolist()
    selected_ticker = st.sidebar.selectbox(
        "Select Stock Ticker:",
        available_tickers,
        help="Choose a stock ticker to predict"
    )
    
    # Days ahead selection
    days_ahead = st.sidebar.slider(
        "Days to Predict:",
        min_value=1,
        max_value=30,
        value=7,
        help="Number of days to forecast into the future"
    )
    
    # Prediction button
    predict_button = st.sidebar.button("🔮 Generate Prediction", type="primary")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(f"📊 {selected_ticker} Analysis")
        
        # Show model info
        model_row = models_summary[models_summary['ticker'] == selected_ticker].iloc[0]
        
        st.markdown(f"""
        <div class="metric-card">
            <h4>Model Information</h4>
            <ul>
                <li><strong>Sector:</strong> {model_row['group']}</li>
                <li><strong>ARIMA Order:</strong> {model_row['arima_order']}</li>
                <li><strong>Model AIC:</strong> {model_row['aic']:.2f}</li>
                <li><strong>Training RMSE:</strong> ${model_row['rmse']:.2f}</li>
                <li><strong>Training MAE:</strong> ${model_row['mae']:.2f}</li>
                <li><strong>Current Price:</strong> ${model_row['last_price']:.2f}</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Generate prediction if button clicked
        if predict_button:
            with st.spinner(f"Generating {days_ahead}-day prediction for {selected_ticker}..."):
                # Load model
                model_info = load_model(selected_ticker)
                
                if model_info:
                    # Generate predictions
                    predictions = predict_future_prices(model_info, days_ahead)
                    
                    if predictions:
                        # Create and display chart
                        fig = create_prediction_chart(stock_data, selected_ticker, predictions, days_ahead)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Prediction summary
                        current_price = model_row['last_price']
                        predicted_price = predictions['forecast'][-1]
                        price_change = predicted_price - current_price
                        price_change_pct = (price_change / current_price) * 100
                        
                        st.markdown(f"""
                        <div class="prediction-box">
                            <h3>🎯 {days_ahead}-Day Prediction Summary</h3>
                            <div style="display: flex; justify-content: space-around; margin-top: 1rem;">
                                <div style="text-align: center;">
                                    <h4>Current Price</h4>
                                    <h2 style="color: #1f77b4;">${current_price:.2f}</h2>
                                </div>
                                <div style="text-align: center;">
                                    <h4>Predicted Price</h4>
                                    <h2 style="color: {'#28a745' if price_change >= 0 else '#dc3545'};">${predicted_price:.2f}</h2>
                                </div>
                                <div style="text-align: center;">
                                    <h4>Expected Change</h4>
                                    <h2 style="color: {'#28a745' if price_change >= 0 else '#dc3545'};">
                                        {'+' if price_change >= 0 else ''}{price_change_pct:.1f}%
                                    </h2>
                                    <p style="margin: 0; color: #666;">(${price_change:+.2f})</p>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Prediction table
                        st.subheader("📋 Detailed Predictions")
                        pred_df = pd.DataFrame({
                            'Date': predictions['dates'],
                            'Predicted Price': predictions['forecast'],
                            'Lower CI (95%)': predictions['lower_ci'],
                            'Upper CI (95%)': predictions['upper_ci']
                        })
                        pred_df['Date'] = pred_df['Date'].dt.strftime('%Y-%m-%d')
                        pred_df = pred_df.round(2)
                        st.dataframe(pred_df, use_container_width=True)
    
    with col2:
        st.subheader("📈 Available Models")
        
        # Models summary table
        display_summary = models_summary[['ticker', 'group', 'arima_order', 'rmse', 'mae']].copy()
        display_summary['rmse'] = display_summary['rmse'].round(2)
        display_summary['mae'] = display_summary['mae'].round(2)
        display_summary.columns = ['Ticker', 'Sector', 'ARIMA', 'RMSE', 'MAE']
        
        st.dataframe(display_summary, use_container_width=True, height=400)
        
        # Performance metrics
        st.subheader("🎯 Model Performance")
        avg_rmse = models_summary['rmse'].mean()
        avg_mae = models_summary['mae'].mean()
        best_model = models_summary.loc[models_summary['rmse'].idxmin(), 'ticker']
        
        st.metric("Average RMSE", f"${avg_rmse:.2f}")
        st.metric("Average MAE", f"${avg_mae:.2f}")
        st.metric("Best Model", best_model)
        
        # Instructions
        st.subheader("ℹ️ How to Use")
        st.markdown("""
        1. **Select a ticker** from the dropdown
        2. **Choose prediction horizon** (1-30 days)
        3. **Click 'Generate Prediction'** to see results
        4. **View the chart** with confidence intervals
        5. **Check prediction summary** for key insights
        """)
        
        # Disclaimer
        st.warning("""
        ⚠️ **Disclaimer**: These predictions are for educational purposes only. 
        Stock prices are highly volatile and unpredictable. 
        Do not use these predictions for actual trading decisions.
        """)

if __name__ == "__main__":
    main()