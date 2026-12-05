# Ex.No: 6               HOLT WINTERS METHOD
### Date: 12/11/2026



### AIM: 
To implement the Holt-Winters Exponential Smoothing method using the Tesla Vehicle Sales Performance dataset, analyze monthly sales trends, evaluate model performance using RMSE, and predict future vehicle sales.

### DATASET:

Tesla Vehicle Sales Performance (tesla_vehicle_sales_performance.csv).

### ALGORITHM:
1. You import the necessary libraries
2. You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as
datetime, and perform some initial data exploration
3. You group the data by date and resample it to a monthly frequency (beginning of the month
4. You plot the time series data
5. You import the necessary 'statsmodels' libraries for time series analysis
6. You decompose the time series data into its additive components and plot them:
7. You calculate the root mean squared error (RMSE) to evaluate the model's performance
8. You calculate the mean and standard deviation of the entire sales dataset, then fit a Holt-
Winters model to the entire dataset and make future predictions
9. You plot the original sales data and the predictions
### PROGRAM:

```
# STEP 1: Import necessary libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error


# STEP 2: Upload the dataset

uploaded = files.upload()

filename = next(iter(uploaded))

data = pd.read_csv(filename)

print("FIRST FIVE ROWS:")
print(data.head())


# STEP 3: Convert order_date into datetime format

data['order_date'] = pd.to_datetime(
    data['order_date'],
    format='mixed',
    dayfirst=False,
    errors='coerce'
)

data['units_sold'] = pd.to_numeric(
    data['units_sold'],
    errors='coerce'
)

data = data.dropna(
    subset=['order_date', 'units_sold']
)

data = data.sort_values('order_date')


# STEP 4: Set date as index

data.set_index('order_date', inplace=True)


# STEP 5: Resample data into monthly frequency

data_monthly = data['units_sold'].resample('MS').sum()

data_monthly = data_monthly.dropna()

print("\nMONTHLY SALES DATA:")
print(data_monthly.head())


# STEP 6: Plot monthly sales data

data_monthly.plot(figsize=(12, 5))

plt.title('Tesla Monthly Vehicle Sales')
plt.xlabel('Month')
plt.ylabel('Units Sold')
plt.grid()
plt.show()


# STEP 7: Scale the data for visualization

scaler = MinMaxScaler()

scaled_data = pd.Series(
    scaler.fit_transform(
        data_monthly.values.reshape(-1, 1)
    ).flatten(),
    index=data_monthly.index
)

scaled_data.plot(figsize=(12, 5))

plt.title('Scaled Tesla Vehicle Sales Data')
plt.xlabel('Month')
plt.ylabel('Scaled Sales')
plt.grid()
plt.show()


# STEP 8: Seasonal decomposition

decomposition = seasonal_decompose(
    data_monthly,
    model='additive',
    period=12
)

decomposition.plot()

plt.suptitle(
    'Tesla Vehicle Sales Decomposition',
    fontsize=14
)

plt.tight_layout()
plt.show()


# STEP 9: Split data into training and testing data

train_size = int(len(data_monthly) * 0.8)

train_data = data_monthly.iloc[:train_size]
test_data = data_monthly.iloc[train_size:]


# STEP 10: Fit Holt-Winters model

model_add = ExponentialSmoothing(
    train_data,
    trend='add',
    seasonal='add',
    seasonal_periods=12
).fit()


# STEP 11: Predict test data

test_predictions = model_add.forecast(
    steps=len(test_data)
)


# Plot TEST PREDICTION

plt.figure(figsize=(12, 5))

plt.plot(train_data, label='Training Data')
plt.plot(test_data, label='Actual Test Data')
plt.plot(
    test_predictions,
    label='Test Predictions',
    linestyle='--'
)

plt.title('TEST PREDICTION - Holt Winters Method')
plt.xlabel('Month')
plt.ylabel('Units Sold')

plt.legend()
plt.grid()
plt.show()


# STEP 12: Calculate model performance metrics

rmse = np.sqrt(
    mean_squared_error(
        test_data,
        test_predictions
    )
)

print("\nMODEL PERFORMANCE METRICS:")

print("RMSE:", rmse)

print("Mean:", data_monthly.mean())

print("Standard Deviation:", data_monthly.std())


# STEP 13: Fit final model using complete dataset

final_model = ExponentialSmoothing(
    data_monthly,
    trend='add',
    seasonal='add',
    seasonal_periods=12
).fit()


# STEP 14: Predict future 12 months

final_predictions = final_model.forecast(steps=12)


# STEP 15: Plot FINAL PREDICTION

plt.figure(figsize=(12, 5))

plt.plot(
    data_monthly,
    label='Original Monthly Sales'
)

plt.plot(
    final_predictions,
    label='Final Predictions',
    linestyle='--'
)

plt.title('FINAL PREDICTION - Tesla Vehicle Sales')
plt.xlabel('Month')
plt.ylabel('Units Sold')

plt.legend()
plt.grid()
plt.show()


# Display final predictions

print("\nFINAL PREDICTION:")
print(final_predictions)


# STEP 16: Final result

print("\nHOLT-WINTERS METHOD COMPLETED SUCCESSFULLY!")


```
### OUTPUT:

Tesla Monthly Vehicle Sale:

<img width="665" height="319" alt="image" src="https://github.com/user-attachments/assets/7c4649d6-074c-4faa-851a-06644a5d1676" />

Scaled Tesla Vehicle Sales Data:

<img width="658" height="315" alt="image" src="https://github.com/user-attachments/assets/947bf4cb-1c67-4a90-81c4-39adf0089ac1" />

Tesla Vehicle Sales Decomposition:

<img width="504" height="388" alt="image" src="https://github.com/user-attachments/assets/9eb9ba9f-21c0-447a-948c-93cf90af225c" />

TEST_PREDICTION


<img width="656" height="366" alt="image" src="https://github.com/user-attachments/assets/dab91bab-72b6-4f5c-8bdc-40f60e47bf44" />

FINAL_PREDICTION


<img width="664" height="545" alt="image" src="https://github.com/user-attachments/assets/9cc99b87-f2d0-48b9-8d02-8b152a197be9" />


### RESULT:
Thus the program run successfully based on the Holt Winters Method model.
