# Stock Price Prediction (Basic)

A clean, beginner-friendly project to predict **next-day closing price** of a stock using classic ML models (Linear Regression and Random Forest). It fetches historical data with `yfinance`, engineers a few technical features, trains a model with a **time-based split**, and compares against a **naive baseline** ("tomorrow's price = today's price").

> ⚠️ Educational demo only, **not financial advice**.

---

## Quickstart (Local)

1) **Create a virtual environment** (recommended) and install deps:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

2) **Train & evaluate** (example: Apple, 2015–2025, Random Forest):

```bash
python src/train.py --ticker AAPL --start 2015-01-01 --end 2025-08-01 --model rf
```

3) **Results** are saved in `outputs/`:
- `pred_vs_actual.png` — line chart of predictions vs actuals on the test set
- `scatter_pred_vs_actual.png` — scatter of true vs predicted
- `metrics.json` — MAE, RMSE, R2, baseline comparison
- `feature_importance.csv` (for RF) or `coefficients.csv` (for Linear)

4) Try a **different ticker** (e.g., `MSFT`, `GOOGL`, `TSLA`), or switch model: `--model linear`.

---

## How it Works (Short)

1. **Fetch**: Download OHLCV time series with `yfinance`.2. **Features**: Build simple technical features from close & volume:   - 1d/5d/10d/20d returns, 5/10/20 SMA gaps, 5d volatility, volume change.3. **Target**: Next-day closing price (`Close.shift(-1)`).4. **Split**: Time-based train/test (default last 20% as test).5. **Train**: Fit **Linear Regression** or **Random Forest**.6. **Evaluate**: Compare to **Naive baseline** (predict today’s close), report MAE/RMSE/R².7. **Visualize**: Save clean Matplotlib charts.

---

## Nice LinkedIn Post Template

**Title**: I built a simple ML model to predict next-day stock prices 📈
**What I did**: - Pulled 10 years of data with `yfinance` - Engineered basic features (returns, SMA gaps, volatility) - Time-based split + baseline comparison - Trained Linear Regression & Random Forest

**Results**: - MAE: X.XX (baseline: Y.YY) - RMSE: X.XX, R²: Z.ZZ - Top features: [...]
- Plots in comments 👇

**Repo**: (GitHub link)

#MachineLearning #TimeSeries #Python #Portfolio #ScholarshipJourney

---

## Project Structure

```
stock-price-prediction-basic/
  ├─ requirements.txt
  ├─ README.md
  └─ src/
     ├─ train.py
     ├─ features.py
     └─ fetch_data.py
```

---

## Tips

- Don't overfit: keep features simple; use a proper time split.  
- Always compare to a naive baseline.  
- Try multiple tickers and market regimes (bull/bear).  
- Document your findings in the README before posting on LinkedIn.
