# Re-evaluation (November 2026)

Re-ran the dissertation's forecasting test with stricter checks. Run: `python reevaluate.py Data/volatility_forecasting.csv`

## Data issues found
- 38% of rows are duplicates of the same coin and hour. Removed.
- The `sentiment_score` column matches `previous_volatility` in 80% of rows (correlation 1.0), so the original "sentiment" feature was really lagged volatility. Replaced with the Bullish/Neutral/Bearish label and news volume.
- Stablecoins (USDT, USDC), stock tickers and scraping fragments removed. 16 coins with 5,000+ hourly rows kept.

## Method
- Target: realised volatility over the next 24 hours, with no overlap between the target window and the features.
- One forecast per coin per day, so test points do not overlap.
- Train on the first 70% of the period, test on the last 30% (13 Jul - 2 Sep 2025, 631 forecasts).

## Results (test set)
| Model | MAE (log vol) | QLIKE |
|---|---|---|
| Naive (yesterday = tomorrow) | 0.352 | 0.474 |
| HAR (linear) | 0.289 | 0.298 |
| HAR + sentiment | 0.290 | 0.297 |
| XGBoost | 0.313 | 0.352 |
| XGBoost + sentiment | 0.304 | 0.332 |

- HAR cuts forecast error 18% against the naive baseline (90% bootstrap interval 15% to 21%).
- Adding news sentiment makes no measurable difference to HAR (interval includes zero).
- XGBoost does worse than the simple HAR model on this amount of data.
