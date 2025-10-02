#!/usr/bin/env python3
"""
Complete ARIMA Modeling Pipeline for Stock Price Forecasting
Author: Adam Lawal
Date: September 25, 2025

This script provides a comprehensive ARIMA modeling pipeline for stock price data,
including stationarity testing, model selection, forecasting, and evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import joblib
import logging
import argparse
from datetime import datetime, timedelta
from pathlib import Path

# Statistical and modeling libraries
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Try to import pmdarima, fall back to manual grid search if not available
try:
    import pmdarima as pm
    PMDARIMA_AVAILABLE = True
except ImportError:
    PMDARIMA_AVAILABLE = False
    print("Warning: pmdarima not available. Using manual ARIMA selection.")

# Set random seed and configure warnings
np.random.seed(42)
warnings.filterwarnings('ignore')

# Configure plotting
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

class ARIMAModelingPipeline:
    """Complete ARIMA modeling pipeline for stock price forecasting"""
    
    def __init__(self, input_path, output_dir, forecast_horizon=14, train_frac=0.8):
        self.input_path = input_path
        self.output_dir = Path(output_dir)
        self.forecast_horizon = forecast_horizon
        self.train_frac = train_frac
        self.results = []
        
        # Setup logging
        self.setup_logging()
        
        # Create output directories
        self.create_directories()
        
    def setup_logging(self):
        """Setup logging configuration"""
        log_path = self.output_dir / 'logs' / 'arima_run.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logging.basicConfig(
            filename=log_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            filemode='w'
        )
        
        # Also log to console
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        logging.getLogger('').addHandler(console)
        
        logging.info("ARIMA Modeling Pipeline Started")
        
    def create_directories(self):
        """Create necessary output directories"""
        directories = [
            'arima_results', 'arima_forecasts', 'arima_figures', 
            'arima_models', 'logs'
        ]
        
        for dir_name in directories:
            (self.output_dir / dir_name).mkdir(parents=True, exist_ok=True)
            
    def load_data(self):
        """Load and preprocess the stock data"""
        logging.info(f"Loading data from {self.input_path}")
        
        try:
            # Try primary path first
            if os.path.exists(self.input_path):
                df = pd.read_csv(self.input_path)
            else:
                # Fallback to alternative path
                alt_path = '/workspace/data/processed/master_df_phase1.csv'
                logging.info(f"Primary path not found, trying {alt_path}")
                df = pd.read_csv(alt_path)
                
        except Exception as e:
            logging.error(f"Error loading data: {e}")
            raise
            
        # Normalize column names
        df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
        
        # Ensure required columns exist
        required_cols = ['date', 'stock', 'close']
        for col in required_cols:
            if col not in df.columns:
                # Try alternative column names
                alt_names = {
                    'close': ['adj_close', 'adjusted_close', 'close_price'],
                    'stock': ['ticker', 'symbol'],
                    'date': ['timestamp', 'datetime']
                }
                
                found = False
                for alt_col in alt_names.get(col, []):
                    if alt_col in df.columns:
                        df = df.rename(columns={alt_col: col})
                        found = True
                        break
                        
                if not found:
                    raise ValueError(f"Required column '{col}' not found in data")
        
        # Convert date and sort
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['stock', 'date']).reset_index(drop=True)
        
        # Save dataset overview
        overview = {
            'num_tickers': df['stock'].nunique(),
            'date_range_min': df['date'].min(),
            'date_range_max': df['date'].max(),
            'avg_days_per_ticker': df.groupby('stock').size().mean(),
            'total_observations': len(df)
        }
        
        overview_df = pd.DataFrame([overview])
        overview_df.to_csv(self.output_dir / 'arima_dataset_overview.csv', index=False)
        
        logging.info(f"Data loaded: {overview['num_tickers']} tickers, "
                    f"{overview['total_observations']} observations")
        
        return df
        
    def select_tickers(self, df, tickers_arg='top_n:5'):
        """Select tickers to model based on user specification"""
        
        all_tickers = df['stock'].unique()
        
        # Always try to include S&P500/Index if available
        index_tickers = []
        if 'group' in df.columns:
            index_candidates = df[df['group'].str.contains('Index|index', case=False, na=False)]['stock'].unique()
            index_tickers.extend(index_candidates)
            
        # Also check for common S&P500 ticker names
        sp500_candidates = [t for t in all_tickers if t in ['^GSPC', 'GSPC', 'SPY', 'S&P500']]
        index_tickers.extend(sp500_candidates)
        index_tickers = list(set(index_tickers))  # Remove duplicates
        
        if tickers_arg == 'all':
            selected_tickers = list(all_tickers)
        elif tickers_arg.startswith('top_n:'):
            n = int(tickers_arg.split(':')[1])
            
            # Calculate average volume per ticker
            if 'volume' in df.columns:
                avg_volume = df.groupby('stock')['volume'].mean().sort_values(ascending=False)
                top_tickers = avg_volume.head(n).index.tolist()
            else:
                # If no volume data, just take first n tickers
                top_tickers = list(all_tickers)[:n]
                
            # Combine with index tickers
            selected_tickers = list(set(top_tickers + index_tickers))
        else:
            # Comma-separated list
            selected_tickers = [t.strip() for t in tickers_arg.split(',')]
            # Add index tickers if not already included
            selected_tickers = list(set(selected_tickers + index_tickers))
            
        # Filter to only tickers that exist in data
        selected_tickers = [t for t in selected_tickers if t in all_tickers]
        
        logging.info(f"Selected {len(selected_tickers)} tickers: {selected_tickers}")
        return selected_tickers
        
    def extract_series(self, df, ticker):
        """Extract and prepare time series for a single ticker"""
        ticker_data = df[df['stock'] == ticker].copy()
        
        if len(ticker_data) < 30:
            logging.warning(f"{ticker}: Insufficient data ({len(ticker_data)} observations)")
            return None, "insufficient_data"
            
        # Create time series with business day frequency
        series = ticker_data.set_index('date')['close'].dropna()
        
        # Resample to business days and handle small gaps
        series = series.asfreq('B')
        
        # Forward fill small gaps (1 day max)
        gaps_filled = series.isnull().sum()
        if gaps_filled > 0:
            series = series.fillna(method='ffill', limit=1)
            remaining_gaps = series.isnull().sum()
            if remaining_gaps > 0:
                series = series.dropna()
                
            logging.info(f"{ticker}: Filled {gaps_filled - remaining_gaps} small gaps")
            
        if len(series) < 30:
            logging.warning(f"{ticker}: Insufficient data after processing ({len(series)} observations)")
            return None, "insufficient_data"
            
        return series, "success"
        
    def plot_raw_series(self, series, ticker):
        """Plot raw time series"""
        plt.figure(figsize=(12, 6))
        plt.plot(series.index, series.values, linewidth=1.5)
        plt.title(f'{ticker} - Raw Price Series')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = self.output_dir / 'arima_figures' / f'{ticker}_raw.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    def test_stationarity(self, series, ticker):
        """Perform stationarity tests (ADF and KPSS)"""
        results = {'ticker': ticker}
        
        try:
            # ADF test
            adf_result = adfuller(series.dropna())
            results.update({
                'adf_statistic': adf_result[0],
                'adf_pvalue': adf_result[1],
                'adf_critical_5pct': adf_result[4]['5%'],
                'adf_conclusion': 'Stationary' if adf_result[1] < 0.05 else 'Non-stationary'
            })
            
            # KPSS test
            kpss_result = kpss(series.dropna())
            results.update({
                'kpss_statistic': kpss_result[0],
                'kpss_pvalue': kpss_result[1],
                'kpss_critical_5pct': kpss_result[3]['5%'],
                'kpss_conclusion': 'Non-stationary' if kpss_result[1] < 0.05 else 'Stationary'
            })
            
            # Determine differencing need
            adf_stationary = adf_result[1] < 0.05
            kpss_stationary = kpss_result[1] >= 0.05
            
            if adf_stationary and kpss_stationary:
                results['recommended_d'] = 0
                results['stationarity_conclusion'] = 'Stationary'
            else:
                results['recommended_d'] = 1
                results['stationarity_conclusion'] = 'Needs differencing'
                
        except Exception as e:
            logging.error(f"{ticker}: Stationarity test error: {e}")
            results.update({
                'adf_statistic': np.nan, 'adf_pvalue': np.nan,
                'kpss_statistic': np.nan, 'kpss_pvalue': np.nan,
                'recommended_d': 1, 'stationarity_conclusion': 'Error - assume differencing needed'
            })
            
        return results
        
    def apply_differencing(self, series, d=1):
        """Apply differencing to achieve stationarity"""
        if d == 0:
            return series
        elif d == 1:
            return series.diff().dropna()
        else:
            # Second order differencing (rare)
            return series.diff().diff().dropna()
            
    def train_test_split_series(self, series):
        """Split series chronologically into train and test sets"""
        n = len(series)
        split_idx = int(n * self.train_frac)
        
        train = series.iloc[:split_idx]
        test = series.iloc[split_idx:]
        
        return train, test
        
    def auto_arima_fit(self, train, max_p=5, max_q=5, seasonal=False, d=None):
        """Fit ARIMA model using auto_arima if available, otherwise grid search"""
        
        if PMDARIMA_AVAILABLE:
            try:
                model = pm.auto_arima(
                    train, 
                    start_p=0, start_q=0,
                    max_p=max_p, max_q=max_q, 
                    d=d,
                    seasonal=seasonal, 
                    stepwise=True,
                    error_action='ignore', 
                    trace=False, 
                    suppress_warnings=True,
                    random_state=42
                )
                return model, model.order
            except Exception as e:
                logging.warning(f"Auto ARIMA failed: {e}. Falling back to grid search.")
                
        # Manual grid search fallback
        return self.grid_search_arima(train, max_p, max_q, d or 1)
        
    def grid_search_arima(self, train, max_p=3, max_q=3, d=1):
        """Manual grid search for ARIMA parameters"""
        best_aic = np.inf
        best_order = None
        best_model = None
        
        # Limit search space for performance
        p_range = range(0, min(max_p + 1, 4))
        q_range = range(0, min(max_q + 1, 4))
        
        for p in p_range:
            for q in q_range:
                try:
                    model = ARIMA(train, order=(p, d, q))
                    fitted_model = model.fit()
                    
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_order = (p, d, q)
                        best_model = fitted_model
                        
                except Exception as e:
                    continue
                    
        if best_model is None:
            # Fallback to simple ARIMA(1,1,1)
            logging.warning("Grid search failed, using ARIMA(1,1,1)")
            model = ARIMA(train, order=(1, d, 1))
            best_model = model.fit()
            best_order = (1, d, 1)
            
        return best_model, best_order
        
    def forecast_and_evaluate(self, model, train, test, order, ticker):
        """Generate forecasts and evaluate performance"""
        try:
            # In-sample forecast for test period
            n_test = len(test)
            forecast_result = model.forecast(steps=n_test)
            
            if hasattr(forecast_result, 'predicted_mean'):
                test_forecast = forecast_result.predicted_mean
                test_conf_int = forecast_result.conf_int()
            else:
                test_forecast = forecast_result
                # Create dummy confidence intervals
                test_conf_int = pd.DataFrame({
                    'lower': test_forecast - 1.96 * np.std(model.resid),
                    'upper': test_forecast + 1.96 * np.std(model.resid)
                })
                
            # Out-of-sample forecast
            future_forecast = model.forecast(steps=self.forecast_horizon)
            if hasattr(future_forecast, 'predicted_mean'):
                future_pred = future_forecast.predicted_mean
                future_conf_int = future_forecast.conf_int()
            else:
                future_pred = future_forecast
                future_conf_int = pd.DataFrame({
                    'lower': future_pred - 1.96 * np.std(model.resid),
                    'upper': future_pred + 1.96 * np.std(model.resid)
                })
                
            # Create future dates
            last_date = test.index[-1]
            future_dates = pd.bdate_range(start=last_date + timedelta(days=1), 
                                        periods=self.forecast_horizon)
            
            # Save forecasts
            forecast_df = pd.DataFrame({
                'date': future_dates,
                'pred_mean': future_pred.values if hasattr(future_pred, 'values') else future_pred,
                'ci_lower': future_conf_int.iloc[:, 0].values,
                'ci_upper': future_conf_int.iloc[:, 1].values
            })
            
            forecast_path = self.output_dir / 'arima_forecasts' / f'{ticker}_forecast.csv'
            forecast_df.to_csv(forecast_path, index=False)
            
            # Evaluate on test set
            metrics = self.evaluate_forecast(test.values, test_forecast.values)
            
            # Coverage calculation
            if hasattr(test_conf_int, 'iloc'):
                coverage = np.mean((test.values >= test_conf_int.iloc[:, 0].values) & 
                                 (test.values <= test_conf_int.iloc[:, 1].values)) * 100
            else:
                coverage = np.nan
                
            metrics['coverage_95ci'] = coverage
            
            return test_forecast, test_conf_int, future_pred, future_conf_int, metrics
            
        except Exception as e:
            logging.error(f"{ticker}: Forecast error: {e}")
            return None, None, None, None, {'rmse': np.nan, 'mae': np.nan, 'mape': np.nan, 'smape': np.nan, 'coverage_95ci': np.nan}
            
    def evaluate_forecast(self, y_true, y_pred):
        """Calculate forecast evaluation metrics"""
        try:
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            
            # Handle division by zero in percentage errors
            non_zero_mask = y_true != 0
            if non_zero_mask.sum() > 0:
                mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
            else:
                mape = np.nan
                
            # sMAPE
            denominator = (np.abs(y_true) + np.abs(y_pred) + 1e-9)
            smape = np.mean(2 * np.abs(y_true - y_pred) / denominator) * 100
            
            return {'rmse': rmse, 'mae': mae, 'mape': mape, 'smape': smape}
        except Exception as e:
            logging.error(f"Evaluation error: {e}")
            return {'rmse': np.nan, 'mae': np.nan, 'mape': np.nan, 'smape': np.nan}
            
    def plot_forecast(self, train, test, test_forecast, test_conf_int, 
                     future_pred, future_conf_int, ticker, order, metrics):
        """Create comprehensive forecast plot"""
        plt.figure(figsize=(15, 8))
        
        # Plot training data
        plt.plot(train.index, train.values, label='Training Data', color='blue', alpha=0.7)
        
        # Plot test data
        plt.plot(test.index, test.values, label='Actual (Test)', color='black', linewidth=2)
        
        # Plot test forecasts
        if test_forecast is not None:
            plt.plot(test.index, test_forecast, label='Forecast (Test)', color='red', linewidth=2)
            
            # Test confidence interval
            if test_conf_int is not None and hasattr(test_conf_int, 'iloc'):
                plt.fill_between(test.index, 
                               test_conf_int.iloc[:, 0], 
                               test_conf_int.iloc[:, 1],
                               alpha=0.2, color='red', label='95% CI (Test)')
        
        # Plot future forecasts
        if future_pred is not None:
            last_date = test.index[-1]
            future_dates = pd.bdate_range(start=last_date + timedelta(days=1), 
                                        periods=len(future_pred))
            
            plt.plot(future_dates, future_pred, label='Future Forecast', 
                    color='orange', linewidth=2, linestyle='--')
            
            # Future confidence interval
            if future_conf_int is not None:
                plt.fill_between(future_dates,
                               future_conf_int.iloc[:, 0] if hasattr(future_conf_int, 'iloc') else future_conf_int[:, 0],
                               future_conf_int.iloc[:, 1] if hasattr(future_conf_int, 'iloc') else future_conf_int[:, 1],
                               alpha=0.2, color='orange', label='95% CI (Future)')
        
        plt.title(f'{ticker} - ARIMA{order} Forecast\n'
                 f'RMSE: {metrics.get("rmse", np.nan):.4f}, '
                 f'MAE: {metrics.get("mae", np.nan):.4f}, '
                 f'MAPE: {metrics.get("mape", np.nan):.2f}%')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = self.output_dir / 'arima_figures' / f'{ticker}_forecast.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_residual_diagnostics(self, model, ticker):
        """Create residual diagnostic plots"""
        try:
            residuals = model.resid
            
            # ACF of residuals
            plt.figure(figsize=(12, 6))
            plot_acf(residuals, lags=20, ax=plt.gca(), title=f'{ticker} - Residual ACF')
            plt.tight_layout()
            
            acf_path = self.output_dir / 'arima_figures' / f'{ticker}_resid_acf.png'
            plt.savefig(acf_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            # Q-Q plot
            plt.figure(figsize=(8, 6))
            stats.probplot(residuals, dist="norm", plot=plt)
            plt.title(f'{ticker} - Residual Q-Q Plot')
            plt.tight_layout()
            
            qq_path = self.output_dir / 'arima_figures' / f'{ticker}_resid_qq.png'
            plt.savefig(qq_path, dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logging.error(f"{ticker}: Residual plot error: {e}")
            
    def ljung_box_test(self, model):
        """Perform Ljung-Box test on residuals"""
        try:
            lb_result = acorr_ljungbox(model.resid, lags=10, return_df=True)
            return lb_result['lb_pvalue'].iloc[-1]
        except Exception as e:
            logging.error(f"Ljung-Box test error: {e}")
            return np.nan
            
    def process_ticker(self, df, ticker, use_auto_arima=True, max_p=5, max_q=5, seasonal=False):
        """Process a single ticker through the complete pipeline"""
        logging.info(f"Processing {ticker}...")
        
        result = {
            'ticker': ticker,
            'group': df[df['stock'] == ticker]['group'].iloc[0] if 'group' in df.columns else 'Unknown',
            'insufficient_data_flag': False,
            'model_failed': False
        }
        
        try:
            # Extract series
            series, status = self.extract_series(df, ticker)
            if status == "insufficient_data":
                result['insufficient_data_flag'] = True
                return result
                
            result['n_obs'] = len(series)
            
            # Plot raw series
            self.plot_raw_series(series, ticker)
            
            # Stationarity tests
            stationarity_results = self.test_stationarity(series, ticker)
            result.update(stationarity_results)
            
            # Apply differencing if needed
            d = stationarity_results['recommended_d']
            if d > 0:
                model_series = self.apply_differencing(series, d)
                logging.info(f"{ticker}: Applied differencing (d={d})")
            else:
                model_series = series
                
            # Train/test split
            train, test = self.train_test_split_series(model_series)
            
            result.update({
                'train_start': train.index[0],
                'train_end': train.index[-1],
                'test_start': test.index[0],
                'test_end': test.index[-1]
            })
            
            # Fit ARIMA model
            if use_auto_arima:
                model, order = self.auto_arima_fit(train, max_p, max_q, seasonal, d)
            else:
                model, order = self.grid_search_arima(train, max_p, max_q, d)
                
            result.update({
                'model_type': 'ARIMA',
                'p': order[0],
                'd': order[1], 
                'q': order[2],
                'aic': model.aic,
                'bic': model.bic
            })
            
            # Save model
            model_path = self.output_dir / 'arima_models' / f'{ticker}.joblib'
            joblib.dump(model, model_path)
            result['model_filepath'] = str(model_path)
            
            # Forecast and evaluate
            test_forecast, test_conf_int, future_pred, future_conf_int, metrics = \
                self.forecast_and_evaluate(model, train, test, order, ticker)
                
            result.update(metrics)
            result['forecast_csv'] = str(self.output_dir / 'arima_forecasts' / f'{ticker}_forecast.csv')
            
            # Ljung-Box test
            result['ljung_box_pvalue'] = self.ljung_box_test(model)
            
            # Create plots
            self.plot_forecast(train, test, test_forecast, test_conf_int,
                             future_pred, future_conf_int, ticker, order, metrics)
            
            self.plot_residual_diagnostics(model, ticker)
            
            logging.info(f"{ticker}: Complete. RMSE: {metrics.get('rmse', 'N/A'):.4f}")
            
        except Exception as e:
            logging.error(f"{ticker}: Processing failed: {e}")
            result['model_failed'] = True
            result['error_message'] = str(e)
            
        return result
        
    def save_results(self):
        """Save consolidated results to CSV"""
        results_df = pd.DataFrame(self.results)
        results_path = self.output_dir / 'arima_results.csv'
        results_df.to_csv(results_path, index=False)
        
        # Create summary
        summary = self.create_summary(results_df)
        summary_path = self.output_dir / 'arima_summary.txt'
        
        with open(summary_path, 'w') as f:
            f.write(summary)
            
        print(summary)
        logging.info("Results saved successfully")
        
    def create_summary(self, results_df):
        """Create summary report"""
        processed = len(results_df)
        failed = results_df['model_failed'].sum()
        insufficient = results_df['insufficient_data_flag'].sum()
        successful = processed - failed - insufficient
        
        summary = f"""
ARIMA Modeling Pipeline Summary
===============================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Processing Results:
- Total tickers processed: {processed}
- Successful models: {successful}
- Failed models: {failed}
- Insufficient data: {insufficient}

Performance Metrics (Successful Models Only):
"""
        
        if successful > 0:
            valid_results = results_df[~results_df['model_failed'] & ~results_df['insufficient_data_flag']]
            
            if len(valid_results) > 0:
                avg_rmse = valid_results['rmse'].mean()
                avg_mae = valid_results['mae'].mean()
                avg_mape = valid_results['mape'].mean()
                
                summary += f"""
- Average RMSE: {avg_rmse:.4f}
- Average MAE: {avg_mae:.4f}
- Average MAPE: {avg_mape:.2f}%

Top 3 Worst Performers (by RMSE):
"""
                worst_rmse = valid_results.nlargest(3, 'rmse')[['ticker', 'rmse', 'mae', 'mape']]
                for _, row in worst_rmse.iterrows():
                    summary += f"- {row['ticker']}: RMSE={row['rmse']:.4f}, MAE={row['mae']:.4f}, MAPE={row['mape']:.2f}%\n"
                    
        return summary
        
    def generate_markdown_snippets(self):
        """Generate notebook-ready markdown snippets"""
        
        markdown_content = """# ARIMA Modeling - Notebook Text Snippets

## 1. Introduction & Objective

This analysis implements a comprehensive ARIMA (AutoRegressive Integrated Moving Average) modeling pipeline for short-term stock price forecasting. Our objective is to develop robust time series models that can predict future price movements while accounting for non-stationarity and temporal dependencies commonly observed in financial data.

## 2. Input Data & Preprocessing

The preprocessing pipeline includes the following steps:

• **Data Loading**: Load cleaned stock price dataset with date, ticker, and price information
• **Series Extraction**: Convert to business-day frequency time series for each ticker
• **Gap Handling**: Forward-fill small gaps (≤1 day) while preserving larger structural breaks
• **Stationarity Testing**: Apply ADF and KPSS tests to determine differencing requirements
• **Train/Test Split**: Chronological split (80% train, 20% test) to respect temporal structure

## 3. Stationarity Testing & Transformation

Financial time series typically exhibit non-stationary behavior due to trending price movements. We employ dual testing:

**Augmented Dickey-Fuller (ADF) Test**: Tests null hypothesis of unit root (non-stationarity)
**KPSS Test**: Tests null hypothesis of stationarity

*[Code outputs will show test statistics and p-values for each ticker]*

Most stock prices require first-differencing (d=1) to achieve stationarity, transforming the modeling problem from price levels to price changes (returns).

## 4. Model Selection Strategy

Our model selection employs automatic parameter optimization:

**Auto-ARIMA Approach**: Uses information criteria (AIC/BIC) to select optimal (p,d,q) parameters
**Fallback Grid Search**: Manual parameter search when auto-selection fails
**Parameter Constraints**: Limit search space (p,q ≤ 5) for computational efficiency

The selected models balance goodness-of-fit with parsimony to avoid overfitting on limited training data.

## 5. Forecast Evaluation Framework

Model performance is assessed using multiple complementary metrics:

**RMSE (Root Mean Square Error)**: Penalizes large forecast errors heavily
**MAE (Mean Absolute Error)**: Robust to outliers, interpretable in price units  
**MAPE (Mean Absolute Percentage Error)**: Scale-independent, useful for cross-ticker comparison
**Coverage**: Percentage of actual values falling within 95% confidence intervals

These metrics provide comprehensive assessment of both point forecast accuracy and uncertainty quantification.

## 6. Per-Ticker Results Template

### [TICKER_NAME] - ARIMA([p],[d],[q])

**Model Specification**: ARIMA([p],[d],[q]) selected via [selection_method]
**Training Period**: [train_start] to [train_end] ([n_train] observations)
**Test Performance**: RMSE=[rmse], MAE=[mae], MAPE=[mape]%
**Stationarity**: [stationarity_conclusion] (d=[d] differencing applied)
**Residual Diagnostics**: Ljung-Box p-value = [ljung_box_pvalue] ([autocorr_conclusion])

*[Insert forecast plot showing train/test/forecast with confidence intervals]*

## 7. Conclusion & Next Steps

The ARIMA modeling pipeline successfully processed [n_successful] tickers with an average RMSE of [avg_rmse] and MAPE of [avg_mape]%. Key findings include:

**Stationarity Requirements**: [pct_differenced]% of tickers required differencing, confirming random walk behavior in stock prices.

**Model Complexity**: Optimal models averaged ARIMA([avg_p],[avg_d],[avg_q]), indicating moderate autoregressive and moving average components.

**Performance Variation**: Forecast accuracy varies significantly across tickers, suggesting sector-specific or volatility-dependent modeling may improve results.

**Recommended Enhancements**: Consider GARCH models for volatility forecasting, regime-switching models for structural breaks, and ensemble methods combining multiple forecasting approaches.

The foundation established here enables extension to more sophisticated forecasting frameworks while maintaining interpretable baseline performance benchmarks.
"""
        
        snippets_path = self.output_dir / 'arima_notebook_text_snippets.md'
        with open(snippets_path, 'w') as f:
            f.write(markdown_content)
            
        logging.info("Markdown snippets generated")
        
    def run_pipeline(self, tickers_arg='top_n:5', use_auto_arima=True, max_p=5, max_q=5, seasonal=False):
        """Run the complete ARIMA modeling pipeline"""
        
        # Load data
        df = self.load_data()
        
        # Select tickers
        selected_tickers = self.select_tickers(df, tickers_arg)
        
        # Process each ticker
        for ticker in selected_tickers:
            result = self.process_ticker(df, ticker, use_auto_arima, max_p, max_q, seasonal)
            self.results.append(result)
            
        # Save results
        self.save_results()
        
        # Generate markdown snippets
        self.generate_markdown_snippets()
        
        logging.info("Pipeline completed successfully")


def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='ARIMA Modeling Pipeline for Stock Price Forecasting')
    
    parser.add_argument('--input_path', default='/mnt/data/processed_stock_data.csv',
                       help='Path to input CSV file')
    parser.add_argument('--output_dir', default='reports/',
                       help='Output directory for results')
    parser.add_argument('--tickers', default='top_n:5',
                       help='Tickers to process: "all", "top_n:N", or comma-separated list')
    parser.add_argument('--forecast_horizon', type=int, default=14,
                       help='Number of days to forecast ahead')
    parser.add_argument('--train_frac', type=float, default=0.80,
                       help='Fraction of data to use for training')
    parser.add_argument('--use_auto_arima', type=bool, default=True,
                       help='Use auto ARIMA for parameter selection')
    parser.add_argument('--max_p', type=int, default=5,
                       help='Maximum AR order to consider')
    parser.add_argument('--max_q', type=int, default=5,
                       help='Maximum MA order to consider')
    parser.add_argument('--seasonal', type=bool, default=False,
                       help='Include seasonal components')
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = ARIMAModelingPipeline(
        input_path=args.input_path,
        output_dir=args.output_dir,
        forecast_horizon=args.forecast_horizon,
        train_frac=args.train_frac
    )
    
    # Run pipeline
    pipeline.run_pipeline(
        tickers_arg=args.tickers,
        use_auto_arima=args.use_auto_arima,
        max_p=args.max_p,
        max_q=args.max_q,
        seasonal=args.seasonal
    )


if __name__ == "__main__":
    main()