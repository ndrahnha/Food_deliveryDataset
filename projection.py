import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

#Aggregate daily time series
df['Order_Date_dt'] = pd.to_datetime(df['Order_Date'], format='%d-%m-%Y', errors='coerce')

daily_ts = (
    df.dropna(subset=['Order_Date_dt', 'Time_taken(min)'])
      .groupby('Order_Date_dt')
      .agg(
          avg_time_taken=('Time_taken(min)', 'mean'),
          order_count=('ID', 'count'),
          festival_rate=('Festival', lambda s: (s == 'Yes').mean()),
          high_traffic_rate=('Road_traffic_density', lambda s: s.isin(['High', 'Jam']).mean())
      )
      .sort_index()
      .reset_index()
)

TARGET = 'avg_time_taken'
HORIZON = 7  

y = daily_ts[TARGET].values
y_train, y_val = y[:-HORIZON], y[-HORIZON:]
val_dates = daily_ts['Order_Date_dt'].iloc[-HORIZON:]
recent = daily_ts.tail(10)

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

#Chart 1: time-series plot
fig, ax = plt.subplots(figsize=FIG_SIZE)
ax.plot(daily_ts['Order_Date_dt'], daily_ts[TARGET],
        marker='o', linewidth=1.5, color='#1f77b4', label='Daily Avg Delivery Time')
ax.plot(daily_ts['Order_Date_dt'], daily_ts[TARGET].rolling(4).mean(),
        linestyle='--', linewidth=2, color='#d62728', label='4-Day Moving Average (Trend)')
ax.set_title('Historical Daily Average Delivery Time')
ax.set_xlabel('Order Date')
ax.set_ylabel('Average Time Taken (min)')
style_axis(ax)
ax.legend(**LEGEND_KW)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print("")

#Validation error table
#Method 1: Holt-Winters 
hw_val_pred = ExponentialSmoothing(
    y_train, trend='add', damped_trend=True, seasonal='add', seasonal_periods=2
).fit(optimized=True).forecast(HORIZON)

#Method 2: SARIMA
sarima_val_pred = SARIMAX(
    y_train, order=(0, 1, 1), seasonal_order=(0, 1, 1, 2),
    enforce_stationarity=False, enforce_invertibility=False
).fit(disp=False).forecast(HORIZON)

val_error_table = pd.DataFrame([
    {
        'Method': 'Holt-Winters (ETS, m=2)',
        'MAE (min)': round(mean_absolute_error(y_val, hw_val_pred), 3),
        'RMSE (min)': round(root_mean_squared_error(y_val, hw_val_pred), 3),
        'MAPE (%)': round(mape(y_val, hw_val_pred), 2)
    },
    {
        'Method': 'SARIMA(0,1,1)(0,1,1,2)',
        'MAE (min)': round(mean_absolute_error(y_val, sarima_val_pred), 3),
        'RMSE (min)': round(root_mean_squared_error(y_val, sarima_val_pred), 3),
        'MAPE (%)': round(mape(y_val, sarima_val_pred), 2)
    }
]).sort_values('RMSE (min)')

print("Validation Error Table (Last 7 Observed Days)")
print(val_error_table.to_string(index=False))
print("")

#Chart 2: Holt-winters validation
fig, ax = plt.subplots(figsize=FIG_SIZE)
ax.plot(val_dates, y_val, marker='o', linewidth=2, color='black', label='Actual')
ax.plot(val_dates, hw_val_pred, marker='s', linestyle='--', linewidth=1.8,
        color='#1f77b4', label='Holt-Winters Validation')
ax.set_title('Holt-Winters Validation on Most Recent 7 Observed Days')
ax.set_xlabel('Date')
ax.set_ylabel('Average Time Taken (min)')
style_axis(ax)
ax.legend(**LEGEND_KW)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print("")

#Chart 3: SARIMA validation
fig, ax = plt.subplots(figsize=FIG_SIZE)
ax.plot(val_dates, y_val, marker='o', linewidth=2, color='black', label='Actual')
ax.plot(val_dates, sarima_val_pred, marker='^', linestyle='--', linewidth=1.8,
        color='#2ca02c', label='SARIMA Validation')
ax.set_title('SARIMA Validation on Most Recent 7 Observed Days')
ax.set_xlabel('Date')
ax.set_ylabel('Average Time Taken (min)')
style_axis(ax)
ax.legend(**LEGEND_KW)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print("")

#Refit on full data and project next 7 days with 95% range
future_dates = pd.date_range(
    start=daily_ts['Order_Date_dt'].max() + pd.Timedelta(days=1),
    periods=HORIZON, freq='D'
)

#Refit Method 1: Holt-Winters 
hw_full = ExponentialSmoothing(
    y, trend='add', damped_trend=True, seasonal='add', seasonal_periods=2
).fit(optimized=True)
hw_fc = hw_full.forecast(HORIZON)

np.random.seed(42)
hw_sims = hw_full.simulate(nsimulations=HORIZON, repetitions=1000, error='add')
hw_lower = np.percentile(hw_sims, 2.5, axis=1)
hw_upper = np.percentile(hw_sims, 97.5, axis=1)

#Refit Method 2: SARIMA 
sarima_full = SARIMAX(
    y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 2),
    enforce_stationarity=False, enforce_invertibility=False
).fit(disp=False)
sarima_res = sarima_full.get_forecast(steps=HORIZON)
sarima_fc = sarima_res.predicted_mean
sarima_ci = sarima_res.conf_int(alpha=0.05)

#Chart 4: Holt-winters 7 day projection with 95% range
fig, ax = plt.subplots(figsize=FIG_SIZE)
ax.plot(recent['Order_Date_dt'], recent[TARGET], marker='o', color='black',
        linewidth=1.8, label='Recent Actuals (Last 10 Days)')
ax.plot(future_dates, hw_fc, marker='o', linewidth=2, color='#1f77b4',
        label='Holt-Winters 7-Day Forecast')
ax.fill_between(future_dates, hw_lower, hw_upper, color='#1f77b4', alpha=0.20,
                label='95% Prediction Range')
ax.axvline(daily_ts['Order_Date_dt'].max(), color='gray', linestyle='--', alpha=0.7)
ax.set_title('Holt-Winters 7-Day Projection with 95% Prediction Range')
ax.set_xlabel('Date')
ax.set_ylabel('Average Time Taken (min)')
style_axis(ax)
ax.legend(**LEGEND_KW)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print("")

#Chart 5: SARIMA 7 day projection with 95% range
fig, ax = plt.subplots(figsize=FIG_SIZE)
ax.plot(recent['Order_Date_dt'], recent[TARGET], marker='o', color='black',
        linewidth=1.8, label='Recent Actuals (Last 10 Days)')
ax.plot(future_dates, sarima_fc, marker='^', linewidth=2, color='#2ca02c',
        label='SARIMA 7-Day Forecast')
ax.fill_between(future_dates, sarima_ci[:, 0], sarima_ci[:, 1], color='#2ca02c',
                alpha=0.20, label='95% Prediction Range')
ax.axvline(daily_ts['Order_Date_dt'].max(), color='gray', linestyle='--', alpha=0.7)
ax.set_title('SARIMA 7-Day Projection with 95% Prediction Range')
ax.set_xlabel('Date')
ax.set_ylabel('Average Time Taken (min)')
style_axis(ax)
ax.legend(**LEGEND_KW)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print("")

#What-if scenario: festive week surge
fest_yes_mean = df.loc[df['Festival'] == 'Yes', 'Time_taken(min)'].mean()
fest_no_mean = df.loc[df['Festival'] == 'No', 'Time_taken(min)'].mean()
baseline_fest_rate = (df['Festival'] == 'Yes').mean()
scenario_fest_rate = 0.25

fest_uplift_min = (scenario_fest_rate - baseline_fest_rate) * (fest_yes_mean - fest_no_mean)
hw_whatif_fest = hw_fc + fest_uplift_min

#Chart 6: what-if scenario comparison
fig, ax = plt.subplots(figsize=FIG_SIZE)
ax.plot(future_dates, hw_fc, marker='o', linewidth=2, color='#1f77b4',
        label='Baseline Forecast (Holt-Winters)')
ax.fill_between(future_dates, hw_lower, hw_upper, color='#1f77b4', alpha=0.15,
                label='Baseline 95% Range')
ax.plot(future_dates, hw_whatif_fest, marker='D', linewidth=2, color='#d62728',
        label=f'What-If: 25% Festive Week (+{fest_uplift_min:.2f} min/day)')
ax.set_title('What-If Scenario')
ax.set_xlabel('Projected Date')
ax.set_ylabel('Average Time Taken (min)')
style_axis(ax)
ax.legend(**LEGEND_KW)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print("")

projection_df = pd.DataFrame({
    'Date': future_dates,
    'HW_Forecast_min': np.round(hw_fc, 2),
    'HW_Lower_95': np.round(hw_lower, 2),
    'HW_Upper_95': np.round(hw_upper, 2),
    'SARIMA_Forecast_min': np.round(sarima_fc, 2),
    'SARIMA_Lower_95': np.round(sarima_ci[:, 0], 2),
    'SARIMA_Upper_95': np.round(sarima_ci[:, 1], 2),
    'WhatIf_Festive25_min': np.round(hw_whatif_fest, 2)
})
print("\n7-Day Projection & What-If Scenario Table")
print(projection_df.to_string(index=False))
