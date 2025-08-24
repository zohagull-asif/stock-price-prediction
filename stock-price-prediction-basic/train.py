import os
import json
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# --- Config ---
ticker = "AAPL"
period = "6mo"
outputs_dir = "outputs"
os.makedirs(outputs_dir, exist_ok=True)

print(f"📥 Fetching data for {ticker}...")
df = yf.download(ticker, period=period)

# Prepare dataset
df["Target"] = df["Close"].shift(-1)
df = df.dropna()
X = df[["Open", "High", "Low", "Close", "Volume"]]
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# --- Training ---
print("🤖 Training model...")
model = LinearRegression()

training_losses = []  # to simulate epoch-wise training (since sklearn trains in one step)
# We'll simulate 10 "epochs" by training on growing subsets
for i in range(1, 11):
    subset_size = int(len(X_train) * (i / 10))
    model.fit(X_train[:subset_size], y_train[:subset_size])
    preds = model.predict(X_train[:subset_size])
    loss = mean_squared_error(y_train[:subset_size], preds)
    training_losses.append(loss)

# Final training
model.fit(X_train, y_train)
preds = model.predict(X_test)

# --- Metrics ---
mse = mean_squared_error(y_test, preds)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

metrics = {"MSE": mse, "MAE": mae, "R2": r2}

# --- Save outputs ---
with open(os.path.join(outputs_dir, "metrics.json"), "w") as f:
    json.dump(metrics, f)

with open(os.path.join(outputs_dir, "training_loss.json"), "w") as f:
    json.dump(training_losses, f)

print("✅ Outputs saved in 'outputs'")
# Save predictions for visualization
preds_data = {"y_test": y_test.tolist(), "y_pred": preds.tolist()}
with open(os.path.join(outputs_dir, "predictions.json"), "w") as f:
    json.dump(preds_data, f)
