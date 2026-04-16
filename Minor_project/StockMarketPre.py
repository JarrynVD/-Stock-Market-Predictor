import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ds = pd.read_csv(r"C:\Users\jarry\Downloads\archive\FINAL_USO.csv")

#print(ds.head())
#print(ds.info())

ds["Date"] = pd.to_datetime(ds["Date"])
ds = ds.sort_values("Date")
ds = ds.reset_index(drop=True)

ds['Target'] = (ds['USO_Close'].shift(-1) > ds['USO_Close'] * 1.005).astype(int)

ds["Return"] = ds["USO_Close"].pct_change()
ds["MA_10"] = ds["USO_Close"].rolling(10).mean()
ds["MA_50"] = ds["USO_Close"].rolling(50).mean()
ds["Volume_Change"] = ds["USO_Volume"].pct_change()
ds['Lag_1'] = ds['USO_Close'].shift(1)
ds['Lag_2'] = ds['USO_Close'].shift(2)
ds['Lag_3'] = ds['USO_Close'].shift(3)
ds['Trends'] = ds['MA_10'] - ds['MA_50'
                               ]
ds['Momentum'] = ds['USO_Close'] - ds['USO_Close'].shift(3)

ds['SP_Return'] = ds['SP_close'].pct_change()
ds['DJ_Return'] = ds["DJ_close"].pct_change()

delta = ds['USO_Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta <0, 0)).rolling(14).mean()

rs = gain / loss
ds['RSI'] = 100 - (100 / (1 + rs)) 

ds = ds.dropna()

features = ['USO_Open', 'USO_High', 'USO_Low', 'USO_Volume', 'Return', 'MA_10', 'MA_50', 'Volume_Change', 'SP_close', 'DJ_close', 'SP_Return', 'DJ_Return',
            'Lag_1', 'Lag_2', 'Lag_3', 'Momentum', 'RSI', 'Trends']

x = ds[features]
y = ds['Target']

train_size = int(len(ds) * 0.8)

x_train = x[:train_size]
x_test = x[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=10,
    class_weight= 'balanced',
    random_state=42
)

model.fit(x_train, y_train)

prob = model.predict_proba(x_test)[:, 1]
predictions = (prob > 0.39).astype(int)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)
print(classification_report(y_test, predictions))
print(confusion_matrix(y_test, predictions))

plt.figure(figsize=(12,6))
plt.plot(y_test.values[:100], label='Actual')
plt.plot(predictions[:100], label="Predicted")
plt.legend()
plt.title("Stock Movement Prediction (Sample)")
plt.show()

importance = pd.Series(model.feature_importances_, index=features)
print(importance)

print(y.value_counts())