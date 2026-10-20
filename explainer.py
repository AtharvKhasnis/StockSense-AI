"""Plain-English explanation built from the audit trail using templates.

Deterministic: the same audit trail always produces the same text.
Never predicts a price (see BANNED).
"""
from expert_system import Recommendation

BANNED = ("will rise", "will fall", "guaranteed", "sure shot", "target price")

GLOSS = {
    "RSI": "a momentum gauge from 0 to 100",
    "MACD": "a measure of whether momentum is speeding up or slowing down",
    "Moving-average trend": "price compared with its 50-day and 200-day averages",
    "Bollinger %B": "where today's price sits inside its recent normal range",
}

DIRECTION = {1: "toward Buy", -1: "toward Sell", 0: "neither way"}


def _dir(vote):
    return DIRECTION[0 if vote == 0 else (1 if vote > 0 else -1)]


def explain(symbol: str, rec: Recommendation) -> str:
    if rec.verdict is None:
        return (f"No verdict for {symbol}: {rec.note} The system declines to guess when it "
                f"does not have enough evidence.")

    parts = [
        f"{symbol}: the indicators add up to {rec.verdict} with confidence {rec.confidence}/100. "
        f"Confidence shows how strongly the indicators agree with each other, not the chance of profit. "
        f"The combined score is {rec.score:+.2f} (+1 means every indicator leans Buy, \u22121 means every one leans Sell)."
    ]
    for a in sorted(rec.audit, key=lambda a: abs(a["contribution"]), reverse=True):
        parts.append(
            f"{a['indicator']} ({GLOSS[a['indicator']]}) reads {a['value_text']}, "
            f"which is \"{a['state']}\", pointing {_dir(a['vote'])} ({a['contribution']:+.2f})."
        )

    pos = sum(a["contribution"] for a in rec.audit if a["contribution"] > 0)
    neg = -sum(a["contribution"] for a in rec.audit if a["contribution"] < 0)
    if min(pos, neg) >= 0.10:
        up = [a["indicator"] for a in rec.audit if a["contribution"] > 0]
        dn = [a["indicator"] for a in rec.audit if a["contribution"] < 0]
        parts.append(f"The indicators disagree: {', '.join(up)} lean Buy while {', '.join(dn)} lean Sell, "
                     f"which is why the verdict is cautious.")
    if rec.unavailable:
        parts.append(f"Not enough history to compute: {', '.join(rec.unavailable)}.")
    parts.append(rec.adx_note)

    text = " ".join(parts)
    assert not any(b in text.lower() for b in BANNED), "explanation contains a banned phrase"
    return text
