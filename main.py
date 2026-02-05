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

#Feature de bases
data_m5["candle_1_m5"]  = (data_m5["close"] - data_m5["open"]) / data_m5["close"]

data_m5["candle_3_m5"] = (data_m5["close"] - data_m5["close"].shift(3)) / data_m5["close"]

data_m5["candle_10_m5"] = (data_m5["close"] - data_m5["close"].shift(10)) / data_m5["close"]

data_m5["movement"] = (data_m5["close"] - data_m5["close"].shift(1)) / data_m5["close"].shift(1)

data_m5["volatility"] = data_m5["movement"].rolling(30).std()

#Features hh/hl non utilisés peut etre plus tard
max_high = data_m5["high"].rolling(window = 7, center = True).max()

min_low = data_m5["low"].rolling(window = 7, center = True).min()

pivot_high = max_high == data_m5["high"]

pivot_low = min_low == data_m5["low"]

swing_high = data_m5["high"].where(pivot_high == True, np.nan)

swing_low = data_m5["low"].where(pivot_low == True, np.nan)

last_swing_high = data_m5["high"].where(data_m5["high"] < max_high, np.nan) 

last_swing_low =  data_m5["low"].where(data_m5["low"] > min_low, np.nan)

#Features Engulfing
prev_candle = data_m5["close"].shift(1) < data_m5["open"].shift(1)

current_candle = data_m5["close"] > data_m5["open"]

body_low = np.minimum(data_m5["open"], data_m5["close"])

body_high = np.maximum(data_m5["open"], data_m5["close"])

prev_body_low = np.minimum(data_m5["open"].shift(1), data_m5["close"].shift(1))

prev_body_high = np.maximum(data_m5["open"].shift(1), data_m5["close"].shift(1))

deb_eg = np.maximum(body_low, prev_body_low)

fin_eg = np.minimum(body_high, prev_body_high)

intersection = (fin_eg - deb_eg).clip(lower = 0)

prev_body = prev_body_high - prev_body_low

e = 1e-8

valid_prev_body = prev_body.where(prev_body > e, np.nan)

eg_recover = (intersection / valid_prev_body).fillna(0).clip(0, 1)

engulfing_buy = (prev_candle & current_candle & (eg_recover >= 0.75)).astype(int)

data_m5["eg_recover"] = eg_recover

data_m5["engulfing_buy"] = engulfing_buy

data_m5["trend_15"] = data_m5["close"] / data_m5["close"].shift(15) - 1

data_m5["trend_strength_15"] = data_m5["trend_15"] / (data_m5["volatility"] + e)

data_m5["trend_up_15"] = (data_m5["trend_strength_15"] > 1.5).astype(int)

eg_high = data_m5["high"]

eg_low =  data_m5["low"]

data_m5["eg_zone_low"]  = eg_low.where(data_m5["engulfing_buy"] == 1).ffill()

data_m5["eg_zone_high"] = eg_high.where(data_m5["engulfing_buy"] == 1).ffill()

data_m5["retest"] = ((data_m5["low"] <= data_m5["eg_zone_high"]) & (data_m5["high"] >= data_m5["eg_zone_low"])).astype(int)

dist_retest = (data_m5["low"] - data_m5["eg_zone_high"]).clip(lower=0)

data_m5["dist_retest_zone"] = dist_retest / data_m5["close"]

last_eg = data_m5.index.to_series().where(data_m5["engulfing_buy"] == 1).ffill()

data_m5["bars_since_eg"] = ((data_m5.index.to_series() - last_eg) / pd.Timedelta(minutes=5)).fillna(0)

eg_width = (data_m5["eg_zone_low"] - data_m5["eg_zone_low"]).replace(0, np.nan)

retest_depth = (data_m5["eg_zone_high"] - data_m5["low"]) / eg_width

data_m5["retest_depth"] = retest_depth.fillna(0).clip(0, 1)

data_m5["bars_since_eg_clip"] = data_m5["bars_since_eg"].clip(0, 20)


#Label

#data_m5["label_buy"] = (data_m5["close"] < data_m5["close"].shift(-12)).astype(int)

#data_m5["label_sell"] = (data_m5["close"] > data_m5["close"].shift(-12)).astype(int)

sl_hit = data_m5["retest_depth"] > data_m5["eg_zone_low"]



data_m5 = data_m5.dropna()

#X_buy = data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility", "eg_recover", "engulfing_buy"]]
X_buy = data_m5[["eg_recover", "trend_strength_15","volatility", "retest","retest_depth","bars_since_eg_clip","candle_3_m5"]]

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

#print(data_m5["high"])
#print(max_high[10:])
#print(pivot_high)

#print(len(swing_high))
#print(len(pivot_high))
#print(data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility", "label_buy"]].head())

#print(data_m5[["candle_1_m5", "candle_3_m5", "candle_10_m5", "volatility", "label_buy"]].tail())

#print(proba_buy_test[:10])  
#print(proba_buy_test.min(), proba_buy_test.max())
#print(proba_buy_test.mean())

print(data_m5["eg_recover"].min(), data_m5["eg_recover"].max())
print(data_m5["engulfing_buy"].mean())

print(data_m5[["trend_15", "trend_strength_15"]].describe())
print("trend_up_15 rate:", data_m5["trend_up_15"].mean())
#print("moyenne y_train ", Y_train_buy.mean())
#print("moyenne y_test ", Y_test_buy.mean())

#print(model.intercept_)
#print(model.coef_)

#print(X_test_buy.describe())

for seuil in [0.8, 1.0, 1.2, 1.5, 2.0]:
    rate = (data_m5["trend_strength_15"] > seuil).mean()
    print(seuil, round(rate, 3))

h = 12
fwd_ret = data_m5["close"].shift(-h) / data_m5["close"] - 1

print("ret mean trend=1:", fwd_ret[data_m5["trend_up_15"]==1].mean())
print("ret mean trend=0:", fwd_ret[data_m5["trend_up_15"]==0].mean())
print("hit rate trend=1:", (fwd_ret[data_m5["trend_up_15"]==1] > 0).mean())
print("hit rate trend=0:", (fwd_ret[data_m5["trend_up_15"]==0] > 0).mean())

print("retest rate:", data_m5["retest"].mean())
print(data_m5[["dist_retest_zone", "bars_since_eg"]].describe())