import os
import json
import matplotlib.pyplot as plt
import numpy as np

outputs_dir = "outputs"
metrics_path = os.path.join(outputs_dir, "metrics.json")
loss_path = os.path.join(outputs_dir, "training_loss.json")
preds_path = os.path.join(outputs_dir, "predictions.json")

# --- Metrics ---
if not os.path.exists(metrics_path):
    print("❌ metrics.json not found in outputs folder.")
else:
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    print("📊 Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

# --- Training Loss Curve ---
if not os.path.exists(loss_path):
    print("⚠️ No training_loss.json found. Add loss saving in train.py to see loss curve.")
else:
    with open(loss_path, "r") as f:
        training_loss = json.load(f)

    plt.figure(figsize=(6,4))
    plt.plot(training_loss, marker='o', label="Training Loss")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.show()

# --- Predicted vs Actual ---
if not os.path.exists(preds_path):
    print("⚠️ No predictions.json found. Update train.py to save predictions.")
else:
    with open(preds_path, "r") as f:
        preds_data = json.load(f)

    y_test = np.array(preds_data["y_test"])
    y_pred = np.array(preds_data["y_pred"])

    # Line Chart
    plt.figure(figsize=(8,5))
    plt.plot(y_test, label="Actual", color="blue")
    plt.plot(y_pred, label="Predicted", color="red", linestyle="--")
    plt.title("Predicted vs Actual Stock Prices (Line Chart)")
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

    # Scatter Plot
    plt.figure(figsize=(6,6))
    plt.scatter(y_test, y_pred, alpha=0.6, color="purple", edgecolors="k")
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], "r--", lw=2)  # diagonal
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Predicted vs Actual (Scatter Plot)")
    plt.show()
