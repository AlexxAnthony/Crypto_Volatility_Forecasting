# Sentiment-Augmented Crypto Volatility Forecasting

This project applies sentiment analysis to predict short-term volatility in the cryptocurrency market using advanced machine learning techniques. Real-time news data is collected using the GNews API and analysed with VADER sentiment scoring. Combined with historical price data from CoinGecko, the model predicts 24-hour realized volatility for Bitcoin.

## 📂 Project Structure

- `Crypto_API_DataCollection.ipynb`: Collects historical and live Bitcoin data using CoinGecko API.
- `News_Sentiment.ipynb`: Fetches news headlines using GNews API and assigns sentiment scores.
- `Data_Cleaning_and_Visualization.ipynb`: Handles data preprocessing, feature engineering, and visual exploration.
- `Merging_Data.ipynb`: Merges crypto data and sentiment for model training.
- `XGBoost_Model.ipynb`: Trains and evaluates an XGBoost model with SHAP explainability.
- `Random_Forest.ipynb`: Baseline Random Forest model for performance comparison.

## 🧠 Key Features

- Time-series-aware train/test splits to avoid lookahead bias.
- SHAP-based explainability to interpret model predictions.
- High performance: R² = 0.914, MAE = 0.000229, RMSE = 0.001623.
- Shows how negative sentiment increases predicted volatility due to loss aversion.

## 📈 Dashboard

Interactive Streamlit dashboards include:
- Executive Summary
- Sentiment Analysis Panel
- Technical Model Explanation
- Live Crypto Tracker

## 📁 Dataset

- Combined dataset: `FINAL_crypto_with_sentiment_labels.csv`
- SQLite DB: `data.db` (stores intermediate and final versions)

## 🛠️ Tech Stack

- Python, Jupyter Notebooks
- XGBoost, SHAP, VADER, Pandas, Numpy
- Streamlit for dashboard
- Git & GitHub for version control

## 📜 Author

Alex Anthony  
MSc Data Science, University of Greenwich  
[LinkedIn](www.linkedin.com/in/alexanthony3) | [GitHub](https://github.com/AlexxAnthony)