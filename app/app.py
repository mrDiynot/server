# from flask import Flask, render_template, request, jsonify, send_file
# import pandas as pd
# import numpy as np
# from prophet import Prophet
# import joblib
# import os
# import io
# import base64
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime, timedelta
# import warnings
# warnings.filterwarnings('ignore')

# app = Flask(__name__)
# app.config['UPLOAD_FOLDER'] = 'uploads'
# app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# # Create necessary directories
# os.makedirs('uploads', exist_ok=True)
# os.makedirs('app/artifacts', exist_ok=True)
# os.makedirs('static/plots', exist_ok=True)

# def preprocess_data_with_scaler(df):
#     """Preprocess the uploaded CSV data using pre-trained scaler"""
#     try:
#         print(f"Raw CSV columns: {list(df.columns)}")
#         df = df.iloc[1:].reset_index(drop=True)
#         df.columns = ['timestamp', 'cpu_usage', 'ram_usage', 'disk_usage']
#         print(f"Renamed columns: {list(df.columns)}")
        
#         df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
#         for col in ['cpu_usage', 'ram_usage', 'disk_usage']:
#             df[col] = pd.to_numeric(df[col], errors='coerce')
        
#         df = df.dropna().sort_values('timestamp').reset_index(drop=True)
#         print(f"Processed data shape: {df.shape}, columns: {list(df.columns)}")
        

        
#         scaler_path = 'app/artifacts/scaler.pkl'
#         if os.path.exists(scaler_path):
#             try:
#                 scaler = joblib.load(scaler_path)
#                 df['cpu_usage'] = df['cpu_usage'] / 100.0
#                 df['ram_usage'] = df['ram_usage'] / df['ram_usage'].max()
#                 df['disk_usage'] = df['disk_usage'] / 100.0 if df['disk_usage'].max() > 1 else df['disk_usage']
#                 print("Using pre-trained scaler (with column mapping)")
#             except Exception as e:
#                 print(f"Error using pre-trained scaler: {e}")
#                 print("Using simple normalization instead")
#         else:
#             print("Pre-trained scaler not found, using simple normalization")
#             df['cpu_usage'] = df['cpu_usage'] / 100.0 if df['cpu_usage'].max() > 1 else df['cpu_usage']
#             df['ram_usage'] = df['ram_usage'] / df['ram_usage'].max()
#             df['disk_usage'] = df['disk_usage'] / 100.0 if df['disk_usage'].max() > 1 else df['disk_usage']
        
#         return df
#     except Exception as e:
#         print(f"Error in preprocess_data_with_scaler: {str(e)}")
#         raise

# def determine_forecast_period(data_length_days):
#     """Determine forecast period based on data length"""
#     if data_length_days <= 7:
#         return 1, "1 day"
#     elif data_length_days <= 30:
#         return 7, "1 week"
#     elif data_length_days <= 90:
#         return 14, "2 weeks"
#     elif data_length_days <= 365:
#         return 30, "1 month"
#     else:
#         return 90, "3 months"

# def load_pretrained_models():
#     """Load pre-trained Prophet models"""
#     print("Current working directory:", os.getcwd())
#     models = {}
#     model_mapping = {
#         'cpu': 'app/artifacts/prophet_cpu_usage_percent.pkl',
#         'ram': 'app/artifacts/prophet_ram_usage_gb.pkl',
#         'disk': 'app/artifacts/prophet_disk_usage_ratio.pkl'
#     }
    
#     for metric, model_path in model_mapping.items():
#         try:
#             if os.path.exists(model_path):
#                 models[metric] = joblib.load(model_path)
#                 print(f"Loaded pre-trained {metric} model from {model_path}")
#             else:
#                 print(f"Pre-trained model not found: {model_path}")
#                 models[metric] = None
#         except Exception as e:
#             print(f"Error loading {metric} model: {e}")
#             models[metric] = None
    
#     return models

# def train_and_save_models(df):
#     """Train Prophet models for each metric and save them"""
#     metrics = ['cpu_usage', 'ram_usage', 'disk_usage']
#     model_mapping = {
#         'cpu': 'app/artifacts/prophet_cpu_usage_percent.pkl',
#         'ram': 'app/artifacts/prophet_ram_usage_gb.pkl',
#         'disk': 'app/artifacts/prophet_disk_usage_ratio.pkl'
#     }
    
#     for metric, model_path in model_mapping.items():
#         print(f"Training model for {metric}")
#         prophet_df = df[['timestamp', metric]].copy()
#         prophet_df.columns = ['ds', 'y']
        
#         model = Prophet(
#             daily_seasonality=True,
#             weekly_seasonality=True,
#             yearly_seasonality=False,
#             changepoint_prior_scale=0.05
#         )
#         model.fit(prophet_df)
        
#         os.makedirs(os.path.dirname(model_path), exist_ok=True)
#         joblib.dump(model, model_path)
#         print(f"Saved model to {model_path}")
    
#     return load_pretrained_models()

# def create_prophet_model_fallback(df, metric_col):
#     """Create and train Prophet model as fallback"""
#     try:
#         prophet_df = df[['timestamp', metric_col]].copy()
#         prophet_df.columns = ['ds', 'y']
#         print(f"Creating fallback model for {metric_col}, data shape: {prophet_df.shape}")
        
#         model = Prophet(
#             daily_seasonality=True,
#             weekly_seasonality=True,
#             yearly_seasonality=False,
#             changepoint_prior_scale=0.05
#         )
#         model.fit(prophet_df)
#         return model
#     except Exception as e:
#         print(f"Error in create_prophet_model_fallback for {metric_col}: {str(e)}")
#         raise

# def generate_forecast(model, periods, freq='H'):
#     """Generate forecast using trained model"""
#     try:
#         future = model.make_future_dataframe(periods=periods, freq=freq)
#         forecast = model.predict(future)
#         print(f"Forecast generated, shape: {forecast.shape}")
#         return forecast
#     except Exception as e:
#         print(f"Error in generate_forecast: {str(e)}")
#         raise

# def create_forecast_plot(df, forecast, metric_name):
#     """Create forecast visualization"""
#     try:
#         # Verify DataFrame columns and data
#         col_name = f'{metric_name}_usage'
#         if col_name not in df.columns:
#             raise ValueError(f"Column {col_name} not found in DataFrame")
#         if df[col_name].isna().all():
#             raise ValueError(f"All values in {col_name} are NaN")
#         if 'ds' not in forecast.columns or 'yhat' not in forecast.columns:
#             raise ValueError(f"Forecast DataFrame missing required columns: {list(forecast.columns)}")
        
#         plt.figure(figsize=(12, 6))
#         plt.plot(df['timestamp'], df[col_name], 
#                  label=f'Historical {metric_name.upper()}', color='blue', alpha=0.7)
        
#         forecast_data = forecast[forecast['ds'] > df['timestamp'].max()]
#         if forecast_data.empty:
#             raise ValueError(f"No future forecast data for {metric_name}")
        
#         plt.plot(forecast_data['ds'], forecast_data['yhat'], 
#                  label=f'Forecast {metric_name.upper()}', color='red', linewidth=2)
#         plt.fill_between(forecast_data['ds'], 
#                          forecast_data['yhat_lower'], 
#                          forecast_data['yhat_upper'], 
#                          color='red', alpha=0.2)
        
#         plt.title(f'{metric_name.upper()} Usage Forecast')
#         plt.xlabel('Time')
#         plt.ylabel(f'{metric_name.upper()} Usage')
#         plt.legend()
#         plt.xticks(rotation=45)
#         plt.tight_layout()
        
#         plot_path = f'static/plots/{metric_name}_forecast.png'
#         os.makedirs(os.path.dirname(plot_path), exist_ok=True)
#         plt.savefig(plot_path, dpi=300, bbox_inches='tight')
#         plt.close()
#         print(f"Plot saved to {plot_path}")
#         return plot_path
#     except Exception as e:
#         print(f"Error in create_forecast_plot for {metric_name}: {str(e)}")
#         raise

# # Load or train pre-trained models at startup
# model_paths = [
#     'app/artifacts/prophet_cpu_usage_percent.pkl',
#     'app/artifacts/prophet_ram_usage_gb.pkl',
#     'app/artifacts/prophet_disk_usage_ratio.pkl'
# ]
# training_data_path = '/Users/samiullah/Desktop/Server Project/data/test_data.csv'  # Update this path
# if not all(os.path.exists(path) for path in model_paths):
#     print("Pre-trained models not found. Training new models...")
#     if os.path.exists(training_data_path):
#         training_data = pd.read_csv(training_data_path)
#         training_data = preprocess_data_with_scaler(training_data)
#         PRETRAINED_MODELS = train_and_save_models(training_data)
#     else:
#         print(f"Training data not found at {training_data_path}. Using fallback models.")
#         PRETRAINED_MODELS = {'cpu': None, 'ram': None, 'disk': None}
# else:
#     print("Loading pre-trained models...")
#     PRETRAINED_MODELS = load_pretrained_models()
# print(f"Loaded models: {list(PRETRAINED_MODELS.keys())}")

# @app.route('/')
# def index():
#     return render_template('index.html')

# @app.route('/upload', methods=['POST'])
# def upload_file():
#     try:
#         if 'file' not in request.files:
#             print("Error: No file uploaded")
#             return jsonify({'error': 'No file uploaded'}), 400
        
#         file = request.files['file']
#         if file.filename == '':
#             print("Error: No file selected")
#             return jsonify({'error': 'No file selected'}), 400
        
#         if not file.filename.endswith('.csv'):
#             print("Error: Please upload a CSV file")
#             return jsonify({'error': 'Please upload a CSV file'}), 400
        
#         df = pd.read_csv(file)
#         print(f"Uploaded CSV with {len(df)} rows, columns: {list(df.columns)}")
#         df = preprocess_data_with_scaler(df)
        
#         if len(df) < 10:
#             print("Error: Dataset too small")
#             return jsonify({'error': 'Dataset too small. Please upload data with at least 10 records.'}), 400
        
#         data_length_days = (df['timestamp'].max() - df['timestamp'].min()).days
#         forecast_options = []
#         if data_length_days <= 7:
#             forecast_options = [("1", "1 Day")]
#         elif data_length_days <= 30:
#             forecast_options = [("1", "1 Day"), ("7", "1 Week")]
#         elif data_length_days <= 90:
#             forecast_options = [("1", "1 Day"), ("7", "1 Week"), ("14", "2 Weeks")]
#         elif data_length_days <= 365:
#             forecast_options = [("3", "3 Days"), ("7", "1 Week"), ("21", "3 Weeks"), ("30", "1 Month")]
#         else:
#             forecast_options = [("3", "3 Days"), ("7", "1 Week"), ("21", "3 Weeks"), ("30", "1 Month"), ("90", "3 Months")]
        
#         temp_file_path = os.path.join('uploads', 'temp_data.csv')
#         df.to_csv(temp_file_path, index=False)
#         print(f"Saved processed data to {temp_file_path}")
        
#         return jsonify({
#             'success': True,
#             'data_info': {
#                 'total_records': len(df),
#                 'date_range': f"{df['timestamp'].min().strftime('%Y-%m-%d')} to {df['timestamp'].max().strftime('%Y-%m-%d')}",
#                 'data_length_days': data_length_days
#             },
#             'forecast_options': forecast_options
#         })
        
#     except Exception as e:
#         print(f"Error in upload endpoint: {str(e)}")
#         return jsonify({'error': f'Error processing file: {str(e)}'}), 500

# @app.route('/forecast', methods=['POST'])
# def generate_forecasts():
#     try:
#         forecast_days = int(request.json.get('forecast_days', 7))
#         print(f"Generating forecast for {forecast_days} days")

#         # Load temporary data
#         temp_file_path = os.path.join('Uploads', 'temp_data.csv')
#         if not os.path.exists(temp_file_path):
#             print("Error: Temporary data file not found")
#             return jsonify({'error': 'No data found. Please upload a file first.'}), 400

#         df = pd.read_csv(temp_file_path)
#         df['timestamp'] = pd.to_datetime(df['timestamp'])
#         print(f"Loaded data with {len(df)} rows, columns: {list(df.columns)}")

#         if len(df) < 10:
#             print("Error: Dataset too small")
#             return jsonify({'error': 'Dataset too small for forecasting.'}), 400

#         results = {}
#         plots = {}
#         metrics = ['cpu', 'ram', 'disk']

#         for metric in metrics:
#             col_name = f'{metric}_usage'
#             print(f"Processing metric: {metric}")

#             # Check if column exists and has valid data
#             if col_name not in df.columns:
#                 print(f"Error: Column {col_name} not found in data")
#                 return jsonify({'error': f'Column {col_name} not found in data'}), 400

#             if df[col_name].isna().all():
#                 print(f"Error: All values in {col_name} are NaN")
#                 return jsonify({'error': f'All values in {col_name} are NaN'}), 400

#             # Use pre-trained model or create new one
#             if PRETRAINED_MODELS.get(metric) is not None:
#                 print(f"Using pre-trained {metric} model")
#                 model = PRETRAINED_MODELS[metric]
#                 prophet_df = df[['timestamp', col_name]].copy()
#                 prophet_df.columns = ['ds', 'y']
#                 try:
#                     model = Prophet(
#                         daily_seasonality=True,
#                         weekly_seasonality=True,
#                         yearly_seasonality=False,
#                         changepoint_prior_scale=0.05
#                     )
#                     model.fit(prophet_df)
#                     print(f"Retrained {metric} model with new data")
#                 except Exception as e:
#                     print(f"Error retraining {metric} model: {str(e)}")
#                     model = create_prophet_model_fallback(df, col_name)
#                     print(f"Created new {metric} model as fallback")
#             else:
#                 print(f"Creating new {metric} model (pre-trained not available)")
#                 model = create_prophet_model_fallback(df, col_name)

#             # Generate forecast
#             try:
#                 forecast = generate_forecast(model, periods=forecast_days * 24, freq='H')
#                 print(f"Generated forecast for {metric}")
#             except Exception as e:
#                 print(f"Error generating forecast for {metric}: {str(e)}")
#                 return jsonify({'error': f'Error generating forecast for {metric}: {str(e)}'}), 500

#             # Get future predictions
#             future_forecast = forecast[forecast['ds'] > df['timestamp'].max()].copy()
#             if future_forecast.empty:
#                 print(f"Error: No future forecast data for {metric}")
#                 return jsonify({'error': f'No future forecast data for {metric}'}), 500

#             # Prepare forecast data
#             forecast_data = []
#             for _, row in future_forecast.iterrows():
#                 forecast_data.append({
#                     'timestamp': row['ds'].strftime('%Y-%m-%d %H:%M:%S'),
#                     'predicted_value': round(row['yhat'], 2),
#                     'lower_bound': round(row['yhat_lower'], 2),
#                     'upper_bound': round(row['yhat_upper'], 2)
#                 })
#             results[metric] = forecast_data

#             # Create plot
#             try:
#                 plot_path = create_forecast_plot(df, forecast, metric)
#                 plots[metric] = plot_path
#                 print(f"Created plot for {metric} at {plot_path}")
#             except Exception as e:
#                 print(f"Error creating plot for {metric}: {str(e)}")
#                 return jsonify({'error': f'Error creating plot for {metric}: {str(e)}'}), 500

#         # Save forecast results to CSV
#         forecast_csv_path = 'static/forecast_results.csv'
#         try:
#             all_forecasts = []
#             for metric in metrics:
#                 for item in results[metric]:
#                     all_forecasts.append({
#                         'timestamp': item['timestamp'],
#                         'metric': metric.upper(),
#                         'predicted_value': item['predicted_value'],
#                         'lower_bound': item['lower_bound'],
#                         'upper_bound': item['upper_bound']
#                     })
#             forecast_df = pd.DataFrame(all_forecasts)
#             os.makedirs(os.path.dirname(forecast_csv_path), exist_ok=True)
#             forecast_df.to_csv(forecast_csv_path, index=False)
#             print(f"Saved forecast results to {forecast_csv_path}")
#         except Exception as e:
#             print(f"Error saving forecast results: {str(e)}")
#             return jsonify({'error': f'Error saving forecast results: {str(e)}'}), 500

#         return jsonify({
#             'success': True,
#             'forecasts': results,
#             'plots': plots,
#             'download_url': '/download_results'
#         })

#     except Exception as e:
#         print(f"Unexpected error in forecast endpoint: {str(e)}")
#         return jsonify({'error': f'Unexpected error: {str(e)}'}), 500

  
# @app.route('/download_results')
# def download_results():
#     try:
#         forecast_csv_path = 'static/forecast_results.csv'
#         if not os.path.exists(forecast_csv_path):
#             print("Error: Forecast results file not found")
#             return jsonify({'error': 'Forecast results file not found'}), 400
#         return send_file(forecast_csv_path, 
#                         as_attachment=True, 
#                         download_name=f'forecast_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
#     except Exception as e:
#         print(f"Error downloading results: {str(e)}")
#         return jsonify({'error': f'Error downloading results: {str(e)}'}), 500

# if __name__ == '__main__':
#     app.run(debug=True, host='0.0.0.0', port=5000)







from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
from prophet import Prophet
import joblib
import os
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create necessary directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('app/artifacts', exist_ok=True)
os.makedirs('static/plots', exist_ok=True)

def preprocess_data_with_scaler(df):
    """Preprocess the uploaded CSV data and store scaling parameters"""
    try:
        print(f"Raw CSV columns: {list(df.columns)}")
        df = df.iloc[1:].reset_index(drop=True)
        df.columns = ['timestamp', 'cpu_usage', 'ram_usage', 'disk_usage']
        print(f"Renamed columns: {list(df.columns)}")
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        for col in ['cpu_usage', 'ram_usage', 'disk_usage']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df = df.dropna().sort_values('timestamp').reset_index(drop=True)
        print(f"Processed data shape: {df.shape}, columns: {list(df.columns)}")
        
        # Store scaling parameters
        scaling_params = {
            'cpu_usage': {'max': 100.0},  # CPU usage in percentage
            'ram_usage': {'max': df['ram_usage'].max()},  # RAM usage in GB
            'disk_usage': {'max': 100.0 if df['disk_usage'].max() > 1 else 1.0}  # Disk usage in percentage
        }
        
        scaler_path = 'app/artifacts/scaler.pkl'
        if os.path.exists(scaler_path):
            try:
                scaler = joblib.load(scaler_path)
                df['cpu_usage'] = df['cpu_usage'] / 100.0
                df['ram_usage'] = df['ram_usage'] / df['ram_usage'].max()
                df['disk_usage'] = df['disk_usage'] / scaling_params['disk_usage']['max']
                print("Using pre-trained scaler (with column Daniele Gualandi mapping)")
            except Exception as e:
                print(f"Error using pre-trained scaler: {e}")
                print("Using simple normalization instead")
        else:
            print("Pre-trained scaler not found, using simple normalization")
            df['cpu_usage'] = df['cpu_usage'] / 100.0
            df['ram_usage'] = df['ram_usage'] / df['ram_usage'].max()
            df['disk_usage'] = df['disk_usage'] / scaling_params['disk_usage']['max']
        
        # Save scaling parameters
        joblib.dump(scaling_params, scaler_path)
        print(f"Saved scaling parameters to {scaler_path}")
        
        return df, scaling_params
    except Exception as e:
        print(f"Error in preprocess_data_with_scaler: {str(e)}")
        raise

def determine_forecast_period(data_length_days):
    """Determine forecast period based on data length"""
    if data_length_days <= 7:
        return 1, "1 day"
    elif data_length_days <= 30:
        return 7, "1 week"
    elif data_length_days <= 90:
        return 14, "2 weeks"
    elif data_length_days <= 365:
        return 30, "1 month"
    else:
        return 90, "3 months"

def load_pretrained_models():
    """Load pre-trained Prophet models"""
    print("Current working directory:", os.getcwd())
    models = {}
    model_mapping = {
        'cpu': 'app/artifacts/prophet_cpu_usage_percent.pkl',
        'ram': 'app/artifacts/prophet_ram_usage_gb.pkl',
        'disk': 'app/artifacts/prophet_disk_usage_ratio.pkl'
    }
    
    for metric, model_path in model_mapping.items():
        try:
            if os.path.exists(model_path):
                models[metric] = joblib.load(model_path)
                print(f"Loaded pre-trained {metric} model from {model_path}")
            else:
                print(f"Pre-trained model not found: {model_path}")
                models[metric] = None
        except Exception as e:
            print(f"Error loading {metric} model: {e}")
            models[metric] = None
    
    return models

def train_and_save_models(df):
    """Train Prophet models for each metric and save them"""
    metrics = ['cpu_usage', 'ram_usage', 'disk_usage']
    model_mapping = {
        'cpu': 'app/artifacts/prophet_cpu_usage_percent.pkl',
        'ram': 'app/artifacts/prophet_ram_usage_gb.pkl',
        'disk': 'app/artifacts/prophet_disk_usage_ratio.pkl'
    }
    
    for metric, model_path in model_mapping.items():
        print(f"Training model for {metric}")
        prophet_df = df[['timestamp', metric]].copy()
        prophet_df.columns = ['ds', 'y']
        
        model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=False,
            changepoint_prior_scale=0.05
        )
        model.fit(prophet_df)
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)
        print(f"Saved model to {model_path}")
    
    return load_pretrained_models()

def create_prophet_model_fallback(df, metric_col):
    """Create and train Prophet model as fallback"""
    try:
        prophet_df = df[['timestamp', metric_col]].copy()
        prophet_df.columns = ['ds', 'y']
        print(f"Creating fallback model for {metric_col}, data shape: {prophet_df.shape}")
        
        model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=False,
            changepoint_prior_scale=0.05
        )
        model.fit(prophet_df)
        return model
    except Exception as e:
        print(f"Error in create_prophet_model_fallback for {metric_col}: {str(e)}")
        raise

def generate_forecast(model, periods, freq='H', metric=None, scaling_params=None):
    """Generate forecast using trained model and inverse scale predictions"""
    try:
        future = model.make_future_dataframe(periods=periods, freq=freq)
        forecast = model.predict(future)
        print(f"Forecast generated, shape: {forecast.shape}")
        
        # Inverse scale the predictions
        if scaling_params and metric:
            if metric == 'cpu_usage':
                forecast['yhat'] *= scaling_params['cpu_usage']['max']
                forecast['yhat_lower'] *= scaling_params['cpu_usage']['max']
                forecast['yhat_upper'] *= scaling_params['cpu_usage']['max']
            elif metric == 'ram_usage':
                forecast['yhat'] *= scaling_params['ram_usage']['max']
                forecast['yhat_lower'] *= scaling_params['ram_usage']['max']
                forecast['yhat_upper'] *= scaling_params['ram_usage']['max']
            elif metric == 'disk_usage':
                forecast['yhat'] *= scaling_params['disk_usage']['max']
                forecast['yhat_lower'] *= scaling_params['disk_usage']['max']
                forecast['yhat_upper'] *= scaling_params['disk_usage']['max']
        
        return forecast
    except Exception as e:
        print(f"Error in generate_forecast: {str(e)}")
        raise

def create_forecast_plot(df, forecast, metric_name, scaling_params):
    """Create forecast visualization with original scale"""
    try:
        col_name = f'{metric_name}_usage'
        if col_name not in df.columns:
            raise ValueError(f"Column {col_name} not found in DataFrame")
        if df[col_name].isna().all():
            raise ValueError(f"All values in {col_name} are NaN")
        if 'ds' not in forecast.columns or 'yhat' not in forecast.columns:
            raise ValueError(f"Forecast DataFrame missing required columns: {list(forecast.columns)}")
        
        plt.figure(figsize=(12, 6))
        # Plot historical data in original scale
        if metric_name == 'cpu_usage':
            plt.plot(df['timestamp'], df[col_name] * scaling_params['cpu_usage']['max'], 
                     label=f'Historical {metric_name.upper()} (%)', color='blue', alpha=0.7)
        elif metric_name == 'ram_usage':
            plt.plot(df['timestamp'], df[col_name] * scaling_params['ram_usage']['max'], 
                     label=f'Historical {metric_name.upper()} (GB)', color='blue', alpha=0.7)
        elif metric_name == 'disk_usage':
            plt.plot(df['timestamp'], df[col_name] * scaling_params['disk_usage']['max'], 
                     label=f'Historical {metric_name.upper()} (%)', color='blue', alpha=0.7)
        
        forecast_data = forecast[forecast['ds'] > df['timestamp'].max()]
        if forecast_data.empty:
            raise ValueError(f"No future forecast data for {metric_name}")
        
        plt.plot(forecast_data['ds'], forecast_data['yhat'], 
                 label=f'Forecast {metric_name.upper()}', color='red', linewidth=2)
        plt.fill_between(forecast_data['ds'], 
                         forecast_data['yhat_lower'], 
                         forecast_data['yhat_upper'], 
                         color='red', alpha=0.2)
        
        plt.title(f'{metric_name.upper()} Usage Forecast')
        plt.xlabel('Time')
        plt.ylabel(f'{metric_name.upper()} Usage' + (' (%)' if metric_name in ['cpu', 'disk'] else ' (GB)'))
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plot_path = f'static/plots/{metric_name}_forecast.png'
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Plot saved to {plot_path}")
        return plot_path
    except Exception as e:
        print(f"Error in create_forecast_plot for {metric_name}: {str(e)}")
        raise

# Load or train pre-trained models at startup
model_paths = [
    'app/artifacts/prophet_cpu_usage_percent.pkl',
    'app/artifacts/prophet_ram_usage_gb.pkl',
    'app/artifacts/prophet_disk_usage_ratio.pkl'
]
training_data_path = '/Users/samiullah/Desktop/Server Project/data/test_data.csv'
if not all(os.path.exists(path) for path in model_paths):
    print("Pre-trained models not found. Training new models...")
    if os.path.exists(training_data_path):
        training_data = pd.read_csv(training_data_path)
        training_data, _ = preprocess_data_with_scaler(training_data)
        PRETRAINED_MODELS = train_and_save_models(training_data)
    else:
        print(f"Training data not found at {training_data_path}. Using fallback models.")
        PRETRAINED_MODELS = {'cpu': None, 'ram': None, 'disk': None}
else:
    print("Loading pre-trained models...")
    PRETRAINED_MODELS = load_pretrained_models()
print(f"Loaded models: {list(PRETRAINED_MODELS.keys())}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            print("Error: No file uploaded")
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            print("Error: No file selected")
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            print("Error: Please upload a CSV file")
            return jsonify({'error': 'Please upload a CSV file'}), 400
        
        df = pd.read_csv(file)
        print(f"Uploaded CSV with {len(df)} rows, columns: {list(df.columns)}")
        df, scaling_params = preprocess_data_with_scaler(df)
        
        if len(df) < 10:
            print("Error: Dataset too small")
            return jsonify({'error': 'Dataset too small. Please upload data with at least 10 records.'}), 400
        
        data_length_days = (df['timestamp'].max() - df['timestamp'].min()).days
        forecast_options = []
        if data_length_days <= 7:
            forecast_options = [("1", "1 Day")]
        elif data_length_days <= 30:
            forecast_options = [("1", "1 Day"), ("7", "1 Week")]
        elif data_length_days <= 90:
            forecast_options = [("1", "1 Day"), ("7", "1 Week"), ("14", "2 Weeks")]
        elif data_length_days <= 365:
            forecast_options = [("3", "3 Days"), ("7", "1 Week"), ("21", "3 Weeks"), ("30", "1 Month")]
        else:
            forecast_options = [("3", "3 Days"), ("7", "1 Week"), ("21", "3 Weeks"), ("30", "1 Month"), ("90", "3 Months")]
        
        temp_file_path = os.path.join('uploads', 'temp_data.csv')
        df.to_csv(temp_file_path, index=False)
        # Save scaling parameters to a file
        joblib.dump(scaling_params, os.path.join('uploads', 'scaling_params.pkl'))
        print(f"Saved processed data to {temp_file_path}")
        
        return jsonify({
            'success': True,
            'data_info': {
                'total_records': len(df),
                'date_range': f"{df['timestamp'].min().strftime('%Y-%m-%d')} to {df['timestamp'].max().strftime('%Y-%m-%d')}",
                'data_length_days': data_length_days
            },
            'forecast_options': forecast_options
        })
        
    except Exception as e:
        print(f"Error in upload endpoint: {str(e)}")
        return jsonify({'error': f'Error processing file: {str(e)}'}), 500

@app.route('/forecast', methods=['POST'])
def generate_forecasts():
    try:
        forecast_days = int(request.json.get('forecast_days', 7))
        print(f"Generating forecast for {forecast_days} days")

        # Load temporary data and scaling parameters
        temp_file_path = os.path.join('Uploads', 'temp_data.csv')
        scaling_params_path = os.path.join('Uploads', 'scaling_params.pkl')
        if not os.path.exists(temp_file_path):
            print("Error: Temporary data file not found")
            return jsonify({'error': 'No data found. Please upload a file first.'}), 400
        if not os.path.exists(scaling_params_path):
            print("Error: Scaling parameters file not found")
            return jsonify({'error': 'Scaling parameters not found.'}), 400

        df = pd.read_csv(temp_file_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        scaling_params = joblib.load(scaling_params_path)
        print(f"Loaded data with {len(df)} rows, columns: {list(df.columns)}")

        if len(df) < 10:
            print("Error: Dataset too small")
            return jsonify({'error': 'Dataset too small for forecasting.'}), 400

        results = {}
        plots = {}
        metrics = ['cpu', 'ram', 'disk']

        for metric in metrics:
            col_name = f'{metric}_usage'
            print(f"Processing metric: {metric}")

            if col_name not in df.columns:
                print(f"Error: Column {col_name} not found in data")
                return jsonify({'error': f'Column {col_name} not found in data'}), 400

            if df[col_name].isna().all():
                print(f"Error: All values in {col_name} are NaN")
                return jsonify({'error': f'All values in {col_name} are NaN'}), 400

            # Use pre-trained model or create new one
            if PRETRAINED_MODELS.get(metric) is not None:
                print(f"Using pre-trained {metric} model")
                model = PRETRAINED_MODELS[metric]
                prophet_df = df[['timestamp', col_name]].copy()
                prophet_df.columns = ['ds', 'y']
                try:
                    model = Prophet(
                        daily_seasonality=True,
                        weekly_seasonality=True,
                        yearly_seasonality=False,
                        changepoint_prior_scale=0.05
                    )
                    model.fit(prophet_df)
                    print(f"Retrained {metric} model with new data")
                except Exception as e:
                    print(f"Error retraining {metric} model: {str(e)}")
                    model = create_prophet_model_fallback(df, col_name)
                    print(f"Created new {metric} model as fallback")
            else:
                print(f"Creating new {metric} model (pre-trained not available)")
                model = create_prophet_model_fallback(df, col_name)

            # Generate forecast with inverse scaling
            try:
                forecast = generate_forecast(model, periods=forecast_days * 24, freq='H', 
                                          metric=col_name, scaling_params=scaling_params)
                print(f"Generated forecast for {metric}")
            except Exception as e:
                print(f"Error generating forecast for {metric}: {str(e)}")
                return jsonify({'error': f'Error generating forecast for {metric}: {str(e)}'}), 500

            # Get future predictions
            future_forecast = forecast[forecast['ds'] > df['timestamp'].max()].copy()
            if future_forecast.empty:
                print(f"Error: No future forecast data for {metric}")
                return jsonify({'error': f'No future forecast data for {metric}'}), 500

            # Prepare forecast data
            forecast_data = []
            for _, row in future_forecast.iterrows():
                forecast_data.append({
                    'timestamp': row['ds'].strftime('%Y-%m-%d %H:%M:%S'),
                    'predicted_value': round(row['yhat'], 2),
                    'lower_bound': round(row['yhat_lower'], 2),
                    'upper_bound': round(row['yhat_upper'], 2)
                })
            results[metric] = forecast_data

            # Create plot
            try:
                plot_path = create_forecast_plot(df, forecast, metric, scaling_params)
                plots[metric] = plot_path
                print(f"Created plot for {metric} at {plot_path}")
            except Exception as e:
                print(f"Error creating plot for {metric}: {str(e)}")
                return jsonify({'error': f'Error creating plot for {metric}: {str(e)}'}), 500

        # Save forecast results to CSV
        forecast_csv_path = 'static/forecast_results.csv'
        try:
            all_forecasts = []
            for metric in metrics:
                for item in results[metric]:
                    all_forecasts.append({
                        'timestamp': item['timestamp'],
                        'metric': metric.upper(),
                        'predicted_value': item['predicted_value'],
                        'lower_bound': item['lower_bound'],
                        'upper_bound': item['upper_bound']
                    })
            forecast_df = pd.DataFrame(all_forecasts)
            os.makedirs(os.path.dirname(forecast_csv_path), exist_ok=True)
            forecast_df.to_csv(forecast_csv_path, index=False)
            print(f"Saved forecast results to {forecast_csv_path}")
        except Exception as e:
            print(f"Error saving forecast results: {str(e)}")
            return jsonify({'error': f'Error saving forecast results: {str(e)}'}), 500

        return jsonify({
            'success': True,
            'forecasts': results,
            'plots': plots,
            'download_url': '/download_results'
        })

    except Exception as e:
        print(f"Unexpected error in forecast endpoint: {str(e)}")
        return jsonify({'error': f'Unexpected error: {str(e)}'}), 500

@app.route('/download_results')
def download_results():
    try:
        forecast_csv_path = 'static/forecast_results.csv'
        if not os.path.exists(forecast_csv_path):
            print("Error: Forecast results file not found")
            return jsonify({'error': 'Forecast results file not found'}), 400
        return send_file(forecast_csv_path, 
                        as_attachment=True, 
                        download_name=f'forecast_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
    except Exception as e:
        print(f"Error downloading results: {str(e)}")
        return jsonify({'error': f'Error downloading results: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)