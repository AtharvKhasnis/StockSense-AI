import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
import config as C, indicators as ind
import data_service as ds
from expert_system import evaluate
from explainer import explain, BANNED
import validator as val


def _vals(**kw):
    base = dict(close=100, rsi=50, macd=0, macd_signal=0, hist=0, hist_prev=0,
                sma50=100, sma200=100, pct_b=0.5, adx=22)
    base.update(kw)
    return base


def test_rsi_all_gains_is_100():
    s = pd.Series(np.arange(1, 60, dtype=float))
    assert ind.rsi(s).iloc[-1] == 100


def test_rsi_bounds():
    df = ds.sample_prices("T")
    r = ind.rsi(df["Close"]).dropna()
    assert (r >= 0).all() and (r <= 100).all()


def test_indicators_are_causal():
    df = ds.sample_prices("CAUSAL")
    full = ind.compute_all(df)
    part = ind.compute_all(df.iloc[:300])
    for col in ("RSI", "MACD", "SMA50", "PCT_B", "ADX"):
        assert abs(full[col].iloc[299] - part[col].iloc[-1]) < 1e-9, col


def test_strong_buy_and_sell():
    buy = evaluate(_vals(rsi=20, macd=1, macd_signal=0, hist=1, hist_prev=0.5, close=120, sma50=110, sma200=100, pct_b=-0.1))
    assert buy.verdict == "BUY"
    sell = evaluate(_vals(rsi=85, macd=-1, macd_signal=0, hist=-1, hist_prev=-0.5, close=80, sma50=90, sma200=100, pct_b=1.2))
    assert sell.verdict == "SELL"


def test_conflict_gives_hold():
    rec = evaluate(_vals(rsi=20, close=80, sma50=90, sma200=100, macd=-1, macd_signal=0, hist=-1, hist_prev=-0.5, pct_b=0.5))
    assert rec.verdict == "HOLD"


def test_threshold_boundaries():
    rec = evaluate(_vals(rsi=20))          # RSI alone: +0.25 -> HOLD
    assert rec.verdict == "HOLD"


def test_adx_is_modifier_not_vote():
    a = evaluate(_vals(rsi=20, pct_b=-0.2, adx=15))
    b = evaluate(_vals(rsi=20, pct_b=-0.2, adx=30))
    assert a.score == b.score
    assert b.confidence > a.confidence
    assert a.adx_modifier == C.ADX_DAMP and b.adx_modifier == C.ADX_BOOST


def test_insufficient_evidence_refuses():
    rec = evaluate(_vals(rsi=None, macd=None, sma200=None))
    assert rec.verdict is None


def test_weights_renormalise():
    rec = evaluate(_vals(sma200=None))     # trend rule unavailable
    assert abs(sum(a["weight"] for a in rec.audit) - 0.75) < 1e-9
    assert abs(sum(a["contribution"] for a in rec.audit)) <= 1.0


def test_explanation_deterministic_and_clean():
    rec = evaluate(_vals(rsi=20, close=120, sma50=110, sma200=100, macd=1, hist=1, hist_prev=.5, pct_b=-0.1))
    t1, t2 = explain("TEST", rec), explain("TEST", rec)
    assert t1 == t2
    assert not any(b in t1.lower() for b in BANNED)


def test_symbol_resolution_and_validation():
    assert ds.resolve_symbol("reliance", "NSE (.NS)") == "RELIANCE.NS"
    assert ds.resolve_symbol("tcs", "BSE (.BO)") == "TCS.BO"
    assert ds.resolve_symbol("AAPL", "As typed (US / other)") == "AAPL"
    for bad in ("", "DROP TABLE;", "A" * 40, "<script>"):
        try:
            ds.resolve_symbol(bad, "NSE (.NS)")
            assert False, bad
        except ds.DataError:
            pass


def test_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DB_PATH", str(tmp_path / "c.db"))
    df = ds.sample_prices("CACHE")
    ds._write_cache("CACHE", df)
    back, when = ds._read_cache("CACHE")
    assert len(back) == len(df) and abs(back["Close"].iloc[-1] - df["Close"].iloc[-1]) < 1e-9


def test_validation_runs_without_leakage():
    df = ds.sample_prices("VAL")
    sig, summary, bh = val.replay(df, 200)
    assert len(sig) > 100 and summary is not None
    assert set(summary["Signal"]) == {"BUY", "HOLD", "SELL", "ALL DAYS"}
