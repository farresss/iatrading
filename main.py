import pandas as pd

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


data_m5["label_buy"] = (data_m5["close"] < data_m5["close"].shift(-12)).astype(int)
  
data_m5["label_sell"] = (data_m5["close"] > data_m5["close"].shift(-12)).astype(int)

data_m5 = data_m5.dropna()

X_buy = data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility"]]

Y_buy = data_m5["label_buy"]




#print(data_m5.head())

#print(data_m5.columns)

#print(data_m5.shape)

print(Y_buy.head())

print(Y_buy.shape)

#print(data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility", "label_buy"]].head())

#print(data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility", "label_buy"]].tail())


