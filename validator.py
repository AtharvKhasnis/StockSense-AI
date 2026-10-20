"""Historical validation (SRS 4.6): replay the rule base over past data.

No look-ahead: every indicator is causal (day t uses only data up to day t), and
the rule base reads only the values at day t. Forward returns are used ONLY to
score the signal afterwards, never to produce it.

Baselines reported next to the signals:
  - buy-and-hold return over the same window
  - the average forward return over ALL days (what you'd get with no signal at all)
"""
import numpy as np
import pandas as pd

import indicators as ind
from expert_system import evaluate

HORIZONS = (5, 10, 20)


def replay(df: pd.DataFrame, window: int):
    full = ind.compute_all(df)
    start = max(1, len(full) - window)
    rows = []
    for i in range(start, len(full)):
        rec = evaluate(ind.values_at(full, i))
        if rec.verdict is None:
            continue
        rows.append({"date": full.index[i], "verdict": rec.verdict, "score": rec.score,
                     "confidence": rec.confidence, "close": full["Close"].iloc[i]})
    sig = pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()
    if sig.empty:
        return sig, None, None

    close = full["Close"]
    for h in HORIZONS:
        sig[f"fwd{h}"] = (close.shift(-h) / close - 1).reindex(sig.index) * 100

    summary = []
    for v in ("BUY", "HOLD", "SELL", "ALL DAYS"):
        sub = sig if v == "ALL DAYS" else sig[sig["verdict"] == v]
        row = {"Signal": v, "Count": len(sub)}
        for h in HORIZONS:
            x = sub[f"fwd{h}"].dropna()
            row[f"Mean {h}d %"] = round(x.mean(), 2) if len(x) else np.nan
            row[f"Median {h}d %"] = round(x.median(), 2) if len(x) else np.nan
        summary.append(row)

    window_close = close.reindex(sig.index)
    bh = (window_close.iloc[-1] / window_close.iloc[0] - 1) * 100
    return sig, pd.DataFrame(summary), float(bh)
