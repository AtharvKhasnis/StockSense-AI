"""Market data layer: yfinance -> SQLite cache -> fallbacks.

Order of attempts for a symbol:
  1. cache younger than CACHE_FRESH_MINUTES      -> use it, no network call
  2. live fetch from Yahoo Finance (10 s timeout) -> store in cache
  3. older cached copy                            -> use it and say how old it is
  4. otherwise                                    -> raise DataError (plain-English message)

Sample data is NEVER used silently. It only appears when the caller asks for it
(demo mode) and is always labelled as such.
"""
import os
import re
import sqlite3
import zlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import config as C

COLS = ["Open", "High", "Low", "Close", "Volume"]
SYMBOL_RE = re.compile(r"^[A-Z0-9.\-]{1,15}$")


class DataError(Exception):
    """Message is safe to show to the user (no stack traces, paths or versions)."""


def resolve_symbol(raw: str, exchange: str) -> str:
    sym = (raw or "").strip().upper()
    if not SYMBOL_RE.match(sym):
        raise DataError("That symbol looks invalid. Use letters and numbers only, for example RELIANCE or TCS.")
    if "." not in sym:
        if exchange.startswith("NSE"):
            sym += ".NS"
        elif exchange.startswith("BSE"):
            sym += ".BO"
    return sym


def _db():
    os.makedirs(os.path.dirname(C.DB_PATH) or ".", exist_ok=True)
    con = sqlite3.connect(C.DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS price_cache(
        symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL,
        PRIMARY KEY(symbol, date))""")
    con.execute("CREATE TABLE IF NOT EXISTS fetch_log(symbol TEXT PRIMARY KEY, retrieved_at TEXT)")
    return con


def _read_cache(sym):
    con = _db()
    try:
        meta = con.execute("SELECT retrieved_at FROM fetch_log WHERE symbol=?", (sym,)).fetchone()
        if not meta:
            return None, None
        rows = pd.read_sql_query(
            "SELECT date, open AS Open, high AS High, low AS Low, close AS Close, volume AS Volume "
            "FROM price_cache WHERE symbol=? ORDER BY date", con, params=(sym,))
    finally:
        con.close()
    if rows.empty:
        return None, None
    rows["date"] = pd.to_datetime(rows["date"])
    return rows.set_index("date")[COLS], datetime.fromisoformat(meta[0])


def _write_cache(sym, df):
    con = _db()
    try:
        con.execute("DELETE FROM price_cache WHERE symbol=?", (sym,))
        con.executemany(
            "INSERT INTO price_cache VALUES (?,?,?,?,?,?,?)",
            [(sym, d.strftime("%Y-%m-%d"), float(r.Open), float(r.High), float(r.Low), float(r.Close), float(r.Volume))
             for d, r in df.iterrows()])
        con.execute("INSERT OR REPLACE INTO fetch_log VALUES (?,?)", (sym, datetime.now().isoformat()))
        con.commit()
    finally:
        con.close()


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[[c for c in COLS if c in df.columns]].copy()
    if len(df.columns) < 5:
        raise DataError("The data source returned incomplete price data.")
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.to_datetime(df.index).normalize()
    df = df.dropna(how="all")
    df[["Open", "High", "Low", "Close"]] = df[["Open", "High", "Low", "Close"]].ffill(limit=2)
    df = df.dropna(subset=["Close", "High", "Low"])          # gaps longer than 2 days are dropped
    return df[~df.index.duplicated(keep="last")].sort_index()


def _fetch_live(sym):
    import yfinance as yf
    df = yf.Ticker(sym).history(period=C.FETCH_PERIOD, interval="1d", auto_adjust=True,
                                timeout=C.FETCH_TIMEOUT_SECONDS)
    if df is None or df.empty:
        raise DataError(f"No data came back for {sym}. Either the symbol or exchange is wrong, or Yahoo Finance could not be reached. "
                        f"Check the symbol, or tick 'Offline demo mode' in the sidebar to try the app with sample data.")
    return _clean(df)


def sample_prices(sym: str, days: int = 520) -> pd.DataFrame:
    """Synthetic random-walk prices for offline demos. NOT real market data."""
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    ret = rng.normal(0.0004, 0.014, days)
    regime = np.sin(np.linspace(0, 5 * np.pi, days)) * 0.0012     # gives trends and reversals
    close = 100 * np.exp(np.cumsum(ret + regime))
    open_ = close * (1 + rng.normal(0, 0.003, days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, days)))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Volume": rng.integers(1e5, 5e6, days).astype(float)}, index=idx)


def get_prices(sym: str, demo: bool = False):
    """Return (dataframe, info) where info = {source, retrieved_at, note}."""
    if demo:
        return sample_prices(sym), {"source": "sample", "retrieved_at": datetime.now(),
                                    "note": "SAMPLE DATA \u2014 synthetic prices for offline demonstration, not real market data."}

    cached, when = _read_cache(sym)
    if cached is not None and datetime.now() - when < timedelta(minutes=C.CACHE_FRESH_MINUTES):
        return cached, {"source": "cache", "retrieved_at": when, "note": "Served from the local cache (under 15 minutes old)."}

    try:
        df = _fetch_live(sym)
        if len(df) < C.MIN_HISTORY_DAYS:
            raise DataError(f"Only {len(df)} trading days of history exist for {sym}; at least "
                            f"{C.MIN_HISTORY_DAYS} are needed for reliable indicators.")
        _write_cache(sym, df)
        return df, {"source": "live", "retrieved_at": datetime.now(), "note": "Fetched live from Yahoo Finance."}
    except DataError as e:
        if cached is None:
            raise
        err = str(e)
    except Exception:
        err = "The data source did not respond."

    if cached is not None:
        return cached, {"source": "stale-cache", "retrieved_at": when,
                        "note": f"{err} Showing saved data from {when:%d %b %Y, %H:%M}."}
    raise DataError(f"{err} No saved copy of {sym} exists, so it cannot be analysed offline. "
                    f"Tick 'Offline demo mode' in the sidebar to try the app with sample data.")
