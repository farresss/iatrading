import pandas as pd
from sklearn.linear_model import LogisticRegression
import numpy as np

columns = ["datetime", "open", "high", "low", "close", "tick", "spread"]

data_m1 = pd.read_csv(
    "data/xauusd_m1.csv",
    encoding="utf-16",
    sep=",",
    header=None, 
    names=columns
)

data_m1["datetime"] = pd.to_datetime(data_m1["datetime"], format = "%Y.%m.%d %H:%M", errors = "coerce")

for c in columns:

  if c != "datetime":
    data_m1[c] = pd.to_numeric(data_m1[c], errors = "coerce" )

data_m1 = data_m1.dropna(subset = columns)
data_m1 = data_m1.sort_values("datetime").set_index("datetime")

data_m5 = data_m1.resample("5min").agg({
  "open" : "first",
  "high" : "max",
  "low" : "min",
  "close" : "last",
  "tick" : "sum",
  "spread" : "mean"
}).dropna()

data_m15 = data_m1.resample("15min").agg({
  "open" : "first",
  "high" : "max",
  "low" : "min",
  "close" : "last",
  "tick" : "sum",
  "spread" : "mean"
}).dropna()


data_m5["candle_1_m5"]  = (data_m5["close"] - data_m5["open"]) / data_m5["close"]

data_m5["candle_3_m5"] = (data_m5["close"] - data_m5["close"].shift(3)) / data_m5["close"]

data_m5["candle_10_m5"] = (data_m5["close"] - data_m5["close"].shift(10)) / data_m5["close"]

data_m5["movement"] = (data_m5["close"] - data_m5["close"].shift(1)) / data_m5["close"]

data_m5["volatility"] = data_m5["movement"].rolling(20).std()

max_high = data_m5["high"].rolling(window = 7, center = True).max()

min_low = data_m5["low"].rolling(window = 7, center = True).min()

pivot_high = max_high == data_m5["high"]

pivot_low = min_low == data_m5["low"]

swing_high = data_m5["high"].where(pivot_high == True, np.nan)

swing_low = data_m5["low"].where(pivot_low == True, np.nan)

data_m5["label_buy"] = (data_m5["close"] < data_m5["close"].shift(-12)).astype(int)
  
data_m5["label_sell"] = (data_m5["close"] > data_m5["close"].shift(-12)).astype(int)

data_m5 = data_m5.dropna()

X_buy = data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility"]]

Y_buy = data_m5["label_buy"]

X_train_buy = X_buy.iloc[:int(len(X_buy) * 0.7)]

X_test_buy = X_buy.iloc[int(len(X_buy) * 0.7):]

Y_train_buy = Y_buy.iloc[:int(len(X_buy) * 0.7)]

Y_test_buy = Y_buy.iloc[int(len(X_buy) * 0.7):]

model = LogisticRegression(max_iter=200)

model.fit(X_train_buy, Y_train_buy)

proba_buy_test = model.predict_proba(X_test_buy)[:, 1]

signal_buy = proba_buy_test >= 0.65



#print(data_m5.head())

#print(data_m5.columns)

#print(data_m5.shape)

#print(Y_buy.head())

#print(Y_buy.shape)

#print(data_m5["high"][10:])
#print(max_high[10:])
#print(pivot_high[10:])

print(swing_high)


#print(data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility", "label_buy"]].head())

#print(data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility", "label_buy"]].tail())

#print(proba_buy_test[:10])  
#print(proba_buy_test.min(), proba_buy_test.max())
#print(proba_buy_test.mean())

#print("moyenne y_train ", Y_train_buy.mean())
#print("moyenne y_test ", Y_test_buy.mean())

#print(model.intercept_)
#print(model.coef_)

#print(X_test_buy.describe())
