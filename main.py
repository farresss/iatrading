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

data_m5 = data_m1.resample("5min").agg(
  "first" : "open",
  "max" : "open",
  "min" : "low",
  "last" : "close",
  "sum" : "tick",
  "mean" : "spread"
).dropna()

print(data_m1.dtypes)

print(data_m1.index.min(), data_m1.index.max())

print(data_m1.head())

#print(data_m1.columns)

#print(data_m1.shape)


