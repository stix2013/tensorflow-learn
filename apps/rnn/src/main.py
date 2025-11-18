import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ta  # technical-analysis library
import tensorflow as tf
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

TICKER = "AAPL"
START = "2016-01-01"
END = "2024-12-31"

raw = yf.download(TICKER, start=START, end=END, progress=False, auto_adjust=False)
raw.columns = raw.columns.droplevel(1)  # remove 'AAPL'
raw.columns.name = None
raw.to_csv("data.csv", index=True)

# print(raw.shape)

# print(raw['Adj Close'].head())
# print(raw['Close'].head())

raw.info()

df = raw.copy()
df["ret"] = np.log(df["Close"] / df["Close"].shift(1))
df["vol"] = df["Volume"] / df["Volume"].rolling(20).mean()

sma5 = ta.trend.SMAIndicator(df["Close"], window=5)
sma10 = ta.trend.SMAIndicator(df["Close"], window=10)
rsi = ta.momentum.RSIIndicator(df["Close"], window=5)

df["sma5"] = sma5.sma_indicator()
df["sma10"] = sma10.sma_indicator()
df["rsi"] = rsi.rsi()

# drop NaN rows
df.dropna(inplace=True)

# A) regression → next close
TARGET = "Close"
feature_cols = ["ret", "vol", "sma5", "sma10", "rsi"]

# B) classification → next direction (uncomment if wanted)
# df["target"] = (df["ret"].shift(-1) > 0).astype(int)
# TARGET = "target"
# feature_cols = ["ret", "vol", "sma5", "sma10", "rsi"]
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[feature_cols])
scaled_df = pd.DataFrame(scaled, columns=feature_cols, index=df.index)

look_back = 60  # use last 60 trading days


def create_dataset(df_scaled, target_col, look_back=60):
    X, y = [], []
    target = df[target_col].values  # unscaled target (prices) still ok
    for i in range(look_back, len(df)):
        X.append(df_scaled[i - look_back : i])
        y.append(target[i])
    return np.array(X), np.array(y)


X, y = create_dataset(scaled_df.values, TARGET, look_back)
print(X.shape, y.shape)  # → (samples, 60, 5) , (samples,)

split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

tf.keras.backend.clear_session()

model = tf.keras.Sequential(
    [
        tf.keras.layers.GRU(
            64, return_sequences=True, input_shape=(look_back, len(feature_cols))
        ),
        tf.keras.layers.GRU(32),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),  # linear for regression
    ]
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"]
)
model.summary()

early = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64,
    callbacks=[early],
    verbose=1,
)

plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('MSE loss')
plt.legend(); plt.show()

# inverse-transform targets to dollar scale
pred_val = model.predict(X_val).flatten()
plt.figure(figsize=(14,4))
plt.plot(y_val, label='True')
plt.plot(pred_val, label='Pred')
plt.title(f"{TICKER} – last {len(y_val)} trading days")
plt.legend(); plt.show()

model.save("gru_stock_close.h5")
joblib.dump(scaler, "feature_scaler.save")
