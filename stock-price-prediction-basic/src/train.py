import os
import json
import yfinance as yf
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score

# --- Fetch data ---
print("📥 Fetching data for AAPL...")
df = yf.download("AAPL", period="1y")

# --- Preprocess ---
scaler = MinMaxScaler()
data = scaler.fit_transform(df[["Close"]].values)

X, y = [], []
window_size = 10
for i in range(len(data) - window_size):
    X.append(data[i:i+window_size])
    y.append(data[i+window_size])
X, y = np.array(X), np.array(y)

X_train, y_train = torch.tensor(X[:-50], dtype=torch.float32), torch.tensor(y[:-50], dtype=torch.float32)
X_test, y_test = torch.tensor(X[-50:], dtype=torch.float32), torch.tensor(y[-50:], dtype=torch.float32)

# --- Model ---
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = LSTMModel()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- Training ---
print("🤖 Training model...")
epochs = 5
losses = []

for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

# --- Evaluation ---
with torch.no_grad():
    preds = model(X_test).numpy()
    true_vals = y_test.numpy()

mse = mean_squared_error(true_vals, preds)
rmse = np.sqrt(mse)
r2 = r2_score(true_vals, preds)

metrics = {
    "MSE": mse,
    "RMSE": rmse,
    "R2_Score": r2
}

# --- Save outputs ---
outputs_dir = "outputs"
os.makedirs(outputs_dir, exist_ok=True)

with open(os.path.join(outputs_dir, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

with open(os.path.join(outputs_dir, "training_loss.json"), "w") as f:
    json.dump(losses, f, indent=4)

print("✅ Outputs saved in 'outputs'")
