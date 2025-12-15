import requests
import pandas as pd
import numpy as np
import joblib
from datetime import timedelta
from sklearn.preprocessing import MinMaxScaler
import openmeteo_requests
import requests_cache
from retry_requests import retry
from datetime import datetime, timedelta


# Tải scaler và mô hình đã huấn luyện từ file
scaler = joblib.load("models/scaler.pkl")

linear_models = {
    "temperature": joblib.load("models/linear_model_temperature.pkl"),
    "humidity": joblib.load("models/linear_model_humidity.pkl"),
    "pressure": joblib.load("models/linear_model_pressure.pkl"),
    "wind": joblib.load("models/linear_model_wind.pkl"),
    "dewPoint": joblib.load("models/linear_model_dewPoint.pkl"),
}

rf_model = joblib.load("models/rf_rain_classifier.pkl")
rf_features = joblib.load("models/rf_features.pkl")
rf_threshold = joblib.load("models/rf_threshold.pkl")

numeric_cols = ['temperature', 'dewPoint', 'humidity', 'pressure', 'wind']


# Lấy dữ liệu từ Meteo

def preprocess_meteo_data(latitude, longtitude):

    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    today = datetime.today()
    end_date = (today - timedelta(days=1)).strftime("%Y-%m-%d")
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,  
        "longitude": longtitude,  
        "hourly": ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m", "rain"],
        "start_date": "2025-09-12",
        "end_date": end_date,
    }
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()
    hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()
    hourly_dew_point_2m = hourly.Variables(1).ValuesAsNumpy()
    hourly_relative_humidity_2m = hourly.Variables(2).ValuesAsNumpy()
    hourly_surface_pressure = hourly.Variables(3).ValuesAsNumpy()
    hourly_wind_speed_10m = hourly.Variables(4).ValuesAsNumpy()
    hourly_rain = hourly.Variables(5).ValuesAsNumpy()
    hourly_data = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        )
    }
    hourly_data["temperature_2m"] = hourly_temperature_2m
    hourly_data["dew_point_2m"] = hourly_dew_point_2m
    hourly_data["relative_humidity_2m"] = hourly_relative_humidity_2m
    hourly_data["surface_pressure"] = hourly_surface_pressure
    hourly_data["wind_speed_10m"] = hourly_wind_speed_10m
    hourly_data["rain"] = hourly_rain
    hourly_dataframe = pd.DataFrame(data=hourly_data)
    hourly_dataframe = hourly_dataframe.rename(columns={
        'temperature_2m': 'temperature',
        'dew_point_2m': 'dewPoint',
        'relative_humidity_2m': 'humidity',
        'surface_pressure': 'pressure',
        'wind_speed_10m': 'wind',
        'rain': 'rainfall'
    })
    hourly_dataframe["pressure"] = hourly_dataframe["pressure"] / 10  # Quy đổi từ hPa sang kPa
    hourly_dataframe["wind"] = hourly_dataframe["wind"] / 3.6
    print(hourly_dataframe)
    data_clean = hourly_dataframe.dropna()
    data = data_clean.copy()
    data.drop(columns=["date", "rainfall"], inplace=True)
    data_scaled = scaler.fit_transform(data[numeric_cols])
    data_scaled = pd.DataFrame(data_scaled, columns=numeric_cols)

    print(data_scaled)
    last_time = data["temperature"].iloc[-1]  

    return hourly_dataframe, data_scaled, last_time


# Dự đoán cho 1 giờ

def predict_one_step(sequence_10):
    seq_flat = sequence_10.reshape(1, -1)
    pred = {}

    # Dự đoán các biến khí tượng
    for feat, model in linear_models.items():
        scaled = model.predict(seq_flat)[0]
        real = inverse_value(scaled, feat)
        pred[feat] = real

    # Dự đoán mưa
    rain_input = pd.DataFrame([pred])[rf_features]
    prob = rf_model.predict_proba(rain_input)[0][1]
    rain = int(prob >= rf_threshold)

    pred["rainfall"] = rain
    pred["rain_prob"] = prob

    return pred


# Dự đoán cho 3 ngày

def forecast_3_days(df_scaled, last_timestamp):
    seq = df_scaled[numeric_cols].tail(10).values  

    results = []
    current_time = last_timestamp + timedelta(hours=1)

    for _ in range(72):
        pred = predict_one_step(seq)
        pred["datetime"] = current_time
        results.append(pred)

        scaled_input = []
        for feat in numeric_cols:
            idx = numeric_cols.index(feat)
            scaled_val = (pred[feat] - scaler.data_min_[idx]) / (scaler.data_max_[idx] - scaler.data_min_[idx])
            scaled_input.append(scaled_val)

        scaled_input = np.array(scaled_input)
        seq = np.vstack([seq[1:], scaled_input])

        current_time += timedelta(hours=1)

    return pd.DataFrame(results)


def inverse_value(val, feature):
    idx = numeric_cols.index(feature)
    return val * (scaler.data_max_[idx] - scaler.data_min_[idx]) + scaler.data_min_[idx]
