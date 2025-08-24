import pandas as pd
import numpy as np

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # Daily returns
    out['ret_1d'] = out['Close'].pct_change(1)
    # Multi-day returns
    out['ret_5d'] = out['Close'].pct_change(5)
    out['ret_10d'] = out['Close'].pct_change(10)
    out['ret_20d'] = out['Close'].pct_change(20)
    # Simple Moving Average gaps (SMAk / Close - 1)
    for k in (5, 10, 20):
        out[f'sma_{k}'] = out['Close'].rolling(k).mean()
        out[f'sma_gap_{k}'] = out[f'sma_{k}'] / out['Close'] - 1.0
    # Volatility (std of daily returns)
    out['vol_5d'] = out['ret_1d'].rolling(5).std()
    # Volume change
    out['vol_chg_5d'] = out['Volume'].pct_change(5)
    # Target: next-day Close
    out['target_next_close'] = out['Close'].shift(-1)
    # Drop rows with NaNs from rolling/pct_change
    out = out.dropna().copy()
    return out

def feature_target_split(df: pd.DataFrame):
    feature_cols = [
        'ret_1d','ret_5d','ret_10d','ret_20d',
        'sma_gap_5','sma_gap_10','sma_gap_20',
        'vol_5d','vol_chg_5d'
    ]
    X = df[feature_cols].values
    y = df['target_next_close'].values
    return X, y, feature_cols

# 👇 main entrypoint for pipeline
def main():
    print("➡️ Running feature engineering...")

    # Load the raw CSV created by fetch_data.py
    df = pd.read_csv("data/raw/stock_data.csv")

    # ✅ Fix: ensure numeric columns are floats
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Generate features
    df_features = add_features(df)

    # Save processed data
    df_features.to_csv("data/processed/features.csv", index=False)
    print("✅ Features created and saved to data/processed/features.csv")
