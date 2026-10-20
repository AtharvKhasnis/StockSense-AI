# StockSense AI

An explainable stock analysis and recommendation system using AI and Expert Systems.
Educational use only: not investment advice, and it does not predict prices.

It fetches end-of-day prices, computes six indicators (RSI, MACD, SMA, EMA, Bollinger Bands, ADX),
combines them through a weighted rule base into a BUY / SELL / HOLD verdict with a confidence score,
and writes a plain-English explanation of exactly why.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

Tick "Offline demo mode" in the sidebar to use clearly-labelled sample data when there is no internet.

## Test
    python -m pytest -q tests

## Files
| File | Job |
|---|---|
| config.py | Every threshold, weight and parameter in one place |
| indicators.py | The six indicators (pure pandas, no network) |
| expert_system.py | Rule base, weighted score, verdict, confidence, audit trail |
| explainer.py | Template-based plain-English explanation |
| data_service.py | Yahoo Finance fetch, SQLite cache, fallbacks |
| validator.py | Walk-forward historical replay vs buy-and-hold |
| app.py | Streamlit interface (Dashboard, Charts, Validation, Learn) |
