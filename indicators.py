"""Technical indicator engine. Pure pandas, no network, fully testable offline.

Every indicator is causal: the value on day t uses only data up to day t.
That is why the validation page can compute everything once and still be free
of look-ahead (future-data) leakage.
"""
import numpy as np
import pandas as pd

import config as C


def _wilder(series: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (an EMA with alpha = 1/n)."""
    return series.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = C.RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain, avg_loss = _wilder(gain, n), _wilder(loss, n)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(avg_loss == 0) & (avg_gain > 0)] = 100.0   # only gains -> RSI 100
    return out


def macd(close: pd.Series):
    fast = close.ewm(span=C.MACD_FAST, adjust=False).mean()
    slow = close.ewm(span=C.MACD_SLOW, adjust=False).mean()
    line = fast - slow
    signal = line.ewm(span=C.MACD_SIGNAL, adjust=False).mean()
    return line, signal, line - signal


def bollinger(close: pd.Series):
    mid = close.rolling(C.BB_PERIOD).mean()
    sd = close.rolling(C.BB_PERIOD).std(ddof=0)
    upper, lower = mid + C.BB_STD * sd, mid - C.BB_STD * sd
    pct_b = (close - lower) / (upper - lower)
    return mid, upper, lower, pct_b


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = C.ADX_PERIOD):
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=close.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=close.index)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = _wilder(tr, n)
    plus_di = 100 * _wilder(plus_dm, n) / atr
    minus_di = 100 * _wilder(minus_dm, n) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return _wilder(dx.dropna(), n).reindex(close.index), plus_di, minus_di


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with every indicator column added."""
    out = df.copy()
    c = out["Close"]
    out["RSI"] = rsi(c)
    out["MACD"], out["MACD_signal"], out["MACD_hist"] = macd(c)
    for n in C.SMA_PERIODS:
        out[f"SMA{n}"] = c.rolling(n).mean()
    for n in C.EMA_PERIODS:
        out[f"EMA{n}"] = c.ewm(span=n, adjust=False).mean()
    out["BB_mid"], out["BB_upper"], out["BB_lower"], out["PCT_B"] = bollinger(c)
    out["ADX"], out["PLUS_DI"], out["MINUS_DI"] = adx(out["High"], out["Low"], c)
    return out


def values_at(ind: pd.DataFrame, i: int) -> dict:
    """Snapshot of what the expert system needs, at row position i."""
    r, p = ind.iloc[i], ind.iloc[i - 1] if i > 0 else None
    def f(x):
        return None if pd.isna(x) else float(x)
    return {
        "close": f(r["Close"]), "rsi": f(r["RSI"]),
        "macd": f(r["MACD"]), "macd_signal": f(r["MACD_signal"]), "hist": f(r["MACD_hist"]),
        "hist_prev": f(p["MACD_hist"]) if p is not None else None,
        "sma50": f(r["SMA50"]), "sma200": f(r["SMA200"]),
        "pct_b": f(r["PCT_B"]), "adx": f(r["ADX"]),
    }
