import yfinance as yf
import pandas as pd

def get_price_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download OHLCV daily data for the ticker between start and end (YYYY-MM-DD)."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}. Check the ticker or date range.")
    # Ensure a clean index and columns
    df = df[['Open','High','Low','Close','Volume']].copy()
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    return df


def main():
    print("📥 Fetching stock price data...")
    # Example: Apple stock from 2020–2023
    df = get_price_data("AAPL", "2020-01-01", "2023-12-31")
    print(df.head())  # show first rows for debugging
    # Save the raw data so features.py can load it later
    df.to_csv("data/raw_prices.csv")
    print("✅ Data saved to data/raw_prices.csv")


if __name__ == "__main__":
    main()
