"""Expert system: each indicator casts a signed vote in [-1, +1]; votes are
weighted, summed and normalised to a score in [-1, +1]; the score is
thresholded into BUY / SELL / HOLD.

Why weighted voting and not "RSI < 30 AND MACD bullish"? Those two conditions
almost never hold on the same day, so a strict AND rule returns HOLD for nearly
every stock. Voting gives an informative spread of verdicts AND keeps every
contributing rule individually inspectable (the audit trail).

ADX is NOT a vote. It measures trend *strength*, not direction, so it only
scales the confidence.
"""
from dataclasses import dataclass, field

import config as C


# ---- one rule function per indicator: values -> (state, vote) or None ----
def rule_rsi(v):
    x = v["rsi"]
    if x is None:
        return None
    if x < 30: return "oversold", +1.0
    if x < 45: return "weak", +0.5
    if x <= 55: return "neutral", 0.0
    if x <= 70: return "strong", -0.5
    return "overbought", -1.0


def rule_macd(v):
    if v["macd"] is None or v["macd_signal"] is None or v["hist"] is None or v["hist_prev"] is None:
        return None
    above = v["macd"] > v["macd_signal"]
    rising = v["hist"] > v["hist_prev"]
    if above and rising: return "bullish, strengthening", +1.0
    if above: return "bullish, weakening", +0.4
    if rising: return "bearish, weakening", -0.4
    return "bearish, strengthening", -1.0


def rule_trend(v):
    p, s50, s200 = v["close"], v["sma50"], v["sma200"]
    if p is None or s50 is None or s200 is None:
        return None
    if p > s50 and p > s200 and s50 > s200: return "strong uptrend", +1.0
    if p > s50: return "weak uptrend", +0.5
    if p < s50 and p < s200 and s50 < s200: return "strong downtrend", -1.0
    return "weak downtrend", -0.5


def rule_bollinger(v):
    x = v["pct_b"]
    if x is None:
        return None
    if x < 0: return "below lower band", +1.0
    if x < 0.2: return "near lower band", +0.5
    if x <= 0.8: return "mid-range", 0.0
    if x <= 1.0: return "near upper band", -0.5
    return "above upper band", -1.0


# the rule base: (name, value-key, rule function, display formatter)
RULES = [
    ("RSI", "rsi", rule_rsi, "{:.1f}"),
    ("MACD", "hist", rule_macd, "histogram {:+.3f}"),
    ("Moving-average trend", "close", rule_trend, "price {:.2f}"),
    ("Bollinger %B", "pct_b", rule_bollinger, "{:.2f}"),
]


@dataclass
class Recommendation:
    verdict: str | None          # BUY / SELL / HOLD / None (insufficient evidence)
    score: float | None
    confidence: int | None
    adx: float | None
    adx_modifier: float
    adx_note: str
    audit: list = field(default_factory=list)      # one dict per rule that fired
    unavailable: list = field(default_factory=list)
    note: str = ""


def evaluate(v: dict) -> Recommendation:
    audit, missing = [], []
    for name, key, fn, fmt in RULES:
        res = fn(v)
        if res is None:
            missing.append(name)
            continue
        state, vote = res
        audit.append({"indicator": name, "value": v[key], "value_text": fmt.format(v[key]),
                      "state": state, "vote": vote, "weight": C.WEIGHTS[name]})

    if len(audit) < C.MIN_INDICATORS:
        return Recommendation(None, None, None, v.get("adx"), 1.0, "", audit, missing,
                              "Insufficient evidence: fewer than %d indicators could be computed." % C.MIN_INDICATORS)

    total_w = sum(a["weight"] for a in audit)          # renormalise if any indicator is missing
    for a in audit:
        a["contribution"] = a["vote"] * a["weight"] / total_w
    score = sum(a["contribution"] for a in audit)

    verdict = "BUY" if score > C.BUY_THRESHOLD else "SELL" if score < C.SELL_THRESHOLD else "HOLD"

    adx_v, mod, note = v.get("adx"), 1.0, "ADX unavailable \u2014 confidence not adjusted."
    if adx_v is not None:
        if adx_v > C.ADX_TRENDING:
            mod, note = C.ADX_BOOST, f"ADX {adx_v:.1f} shows a trending market, so confidence is raised (x{C.ADX_BOOST})."
        elif adx_v < C.ADX_RANGEBOUND:
            mod, note = C.ADX_DAMP, f"ADX {adx_v:.1f} shows a range-bound market, so confidence is lowered (x{C.ADX_DAMP})."
        else:
            note = f"ADX {adx_v:.1f} is in the transitional zone, so confidence is not adjusted."
    confidence = int(min(100, round(abs(score) * 100 * mod)))
    return Recommendation(verdict, score, confidence, adx_v, mod, note, audit, missing)
