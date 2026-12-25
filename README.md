# Stock Price Prediction with an LSTM

A two-layer LSTM that predicts Apple's next-day opening and closing price from the previous 50 trading days, then rolls forward to produce a 10-day forecast.

## How it works

- **Data:** 10,816 daily AAPL prices from Yahoo Finance, December 1980 to November 2023.
- **Input:** 50-day windows of open and close prices, scaled to 0-1.
- **Model:** two LSTM layers of 50 units with dropout, and a dense layer with two outputs (Keras).
- **Split:** in time order, with the first 75% for training and the last 25% (from 2013) for testing.
- **Forecast:** each prediction is fed back in as input to get the next of 10 days.

## Result

| Method | Average error on the test period |
|---|---|
| LSTM | about $9.60 |
| Baseline: repeat the previous day's price | about $0.97 |

The LSTM follows the overall trend but does not beat the simple baseline. Most of the test period has prices far above anything in the training data, which this setup handles badly.

## What I would change

- Predict daily returns instead of price levels.
- Fit the scaler on the training data only. The notebook fits it on the full history, which leaks the later price range into training.
- Test with a rolling window, and always report the baseline next to the model.

## Run it

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow jupyter
jupyter notebook stock_price_lstm.ipynb
```

A learning project from 2023, not investment advice.
