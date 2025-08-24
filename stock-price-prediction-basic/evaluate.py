import os
import json
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate(model_path, predictions_path, metrics_path):
    # --- Load model ---
    if not os.path.exists(model_path):
        print("❌ Model file not found.")
        return
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded.")

    # --- Load predictions ---
    if not os.path.exists(predictions_path):
        print("❌ Predictions file not found.")
        return
    df_pred = pd.read_csv(predictions_path)
    print("📄 Predictions preview:")
    print(df_pred.head())

    # Ensure column names are correct
    if "y_test" in df_pred.columns and "y_pred" in df_pred.columns:
        y_test = df_pred["y_test"].values
        y_pred = df_pred["y_pred"].values
    elif "Actual" in df_pred.columns and "Predicted" in df_pred.columns:
        y_test = df_pred["Actual"].values
        y_pred = df_pred["Predicted"].values
    else:
        print("⚠️ Predictions file does not contain recognizable columns.")
        return

    # --- Calculate metrics ---
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    metrics = {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\n📊 Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    # --- Plot Predictions vs Actual ---
    plt.figure(figsize=(8, 5))
    plt.plot(y_test[:100], label="Actual", marker="o")
    plt.plot(y_pred[:100], label="Predicted", marker="x")
    plt.title("Predicted vs Actual Stock Prices (first 100 samples)")
    plt.legend()
    plt.show()

    # --- Plot Error Distribution ---
    errors = y_test - y_pred
    plt.figure(figsize=(6, 4))
    plt.hist(errors, bins=30, color="orange", alpha=0.7)
    plt.title("Error Distribution")
    plt.xlabel("Error")
    plt.ylabel("Frequency")
    plt.show()


if __name__ == "__main__":
    outputs_dir = os.path.join("outputs", "AAPL")
    model_path = os.path.join(outputs_dir, "model.pkl")
    predictions_path = os.path.join(outputs_dir, "predictions.csv")
    metrics_path = os.path.join(outputs_dir, "metrics.json")

    evaluate(model_path, predictions_path, metrics_path)
