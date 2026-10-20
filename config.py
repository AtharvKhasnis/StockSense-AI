"""All tunable numbers live here. Change values here, not in the logic.

TBD-001 (rule weights) and TBD-002 (verdict threshold) from the SRS are the
two values the validation page is meant to help tune.
"""

# ---------- indicator parameters (SRS REQ-IND-001..006) ----------
RSI_PERIOD = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
SMA_PERIODS = (20, 50, 200)
EMA_PERIODS = (12, 26, 50)
BB_PERIOD, BB_STD = 20, 2
ADX_PERIOD = 14

# ---------- expert system (SRS REQ-EXP-*) ----------
WEIGHTS = {"RSI": 0.25, "MACD": 0.25, "Moving-average trend": 0.25, "Bollinger %B": 0.25}
BUY_THRESHOLD = 0.35      # TBD-002: provisional
SELL_THRESHOLD = -0.35    # TBD-002: provisional
ADX_TRENDING, ADX_RANGEBOUND = 25, 20
ADX_BOOST, ADX_DAMP = 1.15, 0.80
MIN_INDICATORS = 3        # below this: refuse to issue a verdict

# ---------- data (SRS REQ-DATA-*) ----------
FETCH_PERIOD = "2y"       # always fetch >= 200 trading days
MIN_HISTORY_DAYS = 50
CACHE_FRESH_MINUTES = 15
FETCH_TIMEOUT_SECONDS = 10
DB_PATH = "data/cache.db"

PERIODS = {"1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252, "2 years": 10_000}

DISCLAIMER = (
    "Educational use only. StockSense AI is a learning tool, not investment advice, "
    "and it does not predict prices. The confidence score measures how strongly the "
    "indicators agree with each other \u2014 it is not the probability of making a profit."
)
