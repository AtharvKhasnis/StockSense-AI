import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config as C
import data_service as ds
import indicators as ind
import validator as val
from expert_system import evaluate
from explainer import explain

st.set_page_config(page_title="StockSense AI", page_icon="\U0001F4C8", layout="wide")

LEARN = {
    "RSI (Relative Strength Index)": {
        "What it measures": "How strongly the price has been rising versus falling recently, on a scale of 0 to 100.",
        "How it is computed": "14-day average gain divided by 14-day average loss, smoothed with Wilder's method.",
        "How to read it": "Below 30 is called oversold, above 70 is called overbought. 45 to 55 is neutral.",
        "When it misleads": "In a strong trend RSI can stay overbought or oversold for weeks, so it gives early or false signals.",
    },
    "MACD": {
        "What it measures": "Whether momentum is speeding up or slowing down.",
        "How it is computed": "12-day EMA minus 26-day EMA, compared with a 9-day average of itself (the signal line).",
        "How to read it": "MACD above its signal line is bullish, below is bearish. A growing histogram means strengthening momentum.",
        "When it misleads": "It lags the price, and in sideways markets it flips back and forth producing false signals.",
    },
    "SMA / EMA (moving averages)": {
        "What it measures": "The average price over a window, which smooths out day-to-day noise to show the trend.",
        "How it is computed": "SMA is a plain average (20, 50, 200 days). EMA weights recent days more (12, 26, 50 days).",
        "How to read it": "Price above the 50- and 200-day averages, with the 50 above the 200, is a strong uptrend.",
        "When it misleads": "Averages react late, so a trend change is only confirmed after much of the move has happened.",
    },
    "Bollinger Bands": {
        "What it measures": "How far the price is from its recent normal range.",
        "How it is computed": "20-day average with bands 2 standard deviations above and below. %B is the position inside the bands.",
        "How to read it": "%B below 0 means the price is under the lower band; above 1 means over the upper band.",
        "When it misleads": "In strong trends the price can ride along a band for a long time without reversing.",
    },
    "ADX (Average Directional Index)": {
        "What it measures": "How strong a trend is, on a 0 to 100 scale. It says nothing about direction.",
        "How it is computed": "14-day smoothed average of the difference between upward and downward price movement.",
        "How to read it": "Above 25 is a trending market, below 20 is range-bound.",
        "When it misleads": "It rises after a move has already happened, and it cannot tell you whether the trend is up or down.",
    },
}


# ---------------------------------------------------------------- data
@st.cache_data(ttl=900, show_spinner=False)
def load(sym: str, demo: bool):
    df, info = ds.get_prices(sym, demo)
    return df, info


def analyse(sym, demo):
    df, info = load(sym, demo)
    full = ind.compute_all(df)
    rec = evaluate(ind.values_at(full, len(full) - 1))
    return df, full, rec, info


# ---------------------------------------------------------------- sidebar
st.sidebar.title("\U0001F4C8 StockSense AI")
page = st.sidebar.radio("View", ["Dashboard", "Charts", "Validation", "Learn"])
st.sidebar.markdown("---")
exchange = st.sidebar.selectbox("Exchange", ["NSE (.NS)", "BSE (.BO)", "As typed (US / other)"])
raw = st.sidebar.text_input("Ticker symbol", value="RELIANCE", max_chars=15)
period = st.sidebar.selectbox("Display period", list(C.PERIODS), index=3)
demo = st.sidebar.checkbox("Offline demo mode (sample data)", value=False,
                           help="Uses synthetic prices so the app can be shown without internet. Clearly labelled.")
st.sidebar.caption("Data: Yahoo Finance via yfinance, cached locally.")

st.title("StockSense AI")
st.caption("An explainable stock analysis and recommendation system using AI and Expert Systems")
st.info(C.DISCLAIMER)          # shown on every view, cannot be dismissed

if page == "Learn":
    for name, body in LEARN.items():
        with st.expander(name, expanded=False):
            for k, v in body.items():
                st.markdown(f"**{k}.** {v}")
            st.markdown("**Reminder:** every indicator produces false signals. None of them is a prediction.")
    st.stop()

try:
    sym = ds.resolve_symbol(raw, exchange)
    with st.spinner("Analysing..."):
        df, full, rec, info = analyse(sym, demo)
except ds.DataError as e:
    st.error(str(e))
    st.stop()
except Exception:
    st.error("Something went wrong while analysing that stock. Please try another symbol.")
    st.stop()

if info["source"] == "sample":
    st.warning(info["note"])
else:
    st.caption(f"{info['note']}  Data retrieved {info['retrieved_at']:%d %b %Y, %H:%M}.")

n = C.PERIODS[period]
view = full.iloc[-n:]

# ---------------------------------------------------------------- dashboard
if page == "Dashboard":
    last, prev = full["Close"].iloc[-1], full["Close"].iloc[-2]
    c1, c2, c3 = st.columns(3)
    c1.metric(sym, f"{last:,.2f}", f"{last - prev:+.2f} ({(last / prev - 1) * 100:+.2f}%)")
    c2.metric("Data points", f"{len(df)} trading days")
    c3.metric("Latest date", f"{full.index[-1]:%d %b %Y}")

    colour = {"BUY": "#1b7f3b", "SELL": "#b3261e", "HOLD": "#9a6700", None: "#555555"}[rec.verdict]
    label = {"BUY": "BUY \u25B2", "SELL": "SELL \u25BC", "HOLD": "HOLD \u25A0", None: "NO VERDICT"}[rec.verdict]
    st.markdown(
        f"<div style='padding:18px 22px;border-radius:10px;border:2px solid {colour};background:{colour}14'>"
        f"<span style='font-size:2.2rem;font-weight:700;color:{colour}'>{label}</span>"
        f"<span style='font-size:1.2rem;margin-left:24px'>Confidence: <b>{rec.confidence if rec.confidence is not None else '\u2014'}/100</b></span><br>"
        f"<span style='color:#555'>Confidence = how strongly the indicators agree. It is not a probability of profit.</span></div>",
        unsafe_allow_html=True)

    st.subheader("Why this verdict")
    st.write(explain(sym, rec))

    st.subheader("Signal breakdown")
    if rec.audit:
        tbl = pd.DataFrame([{"Indicator": a["indicator"], "Value": a["value_text"], "State": a["state"],
                             "Vote": a["vote"], "Weight": a["weight"], "Contribution": round(a["contribution"], 3)}
                            for a in rec.audit])
        st.dataframe(tbl, hide_index=True, width="stretch")
        st.caption(f"Aggregate score {rec.score:+.3f}  |  BUY above {C.BUY_THRESHOLD:+.2f}, SELL below {C.SELL_THRESHOLD:+.2f}  |  {rec.adx_note}")
    st.caption("This analysis is valid for the latest trading day only.")

# ---------------------------------------------------------------- charts
elif page == "Charts":
    overlays = st.multiselect("Overlays", ["SMA20", "SMA50", "SMA200", "EMA12", "EMA26", "EMA50", "Bollinger Bands"],
                              default=["SMA50", "SMA200"])
    style = st.radio("Price style", ["Candlestick", "Line"], horizontal=True)

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.46, 0.18, 0.2, 0.16],
                        subplot_titles=("Price", "RSI", "MACD", "ADX"))
    if style == "Candlestick":
        fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"], low=view["Low"],
                                     close=view["Close"], name="Price"), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=view.index, y=view["Close"], name="Close"), row=1, col=1)
    for o in overlays:
        if o == "Bollinger Bands":
            for col, nm in (("BB_upper", "BB upper"), ("BB_lower", "BB lower")):
                fig.add_trace(go.Scatter(x=view.index, y=view[col], name=nm, line=dict(width=1, dash="dot")), row=1, col=1)
        else:
            fig.add_trace(go.Scatter(x=view.index, y=view[o], name=o, line=dict(width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["RSI"], name="RSI", line=dict(color="#6a1b9a")), row=2, col=1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line_dash="dash", line_color="grey", row=2, col=1)
    fig.add_trace(go.Bar(x=view.index, y=view["MACD_hist"], name="Histogram", marker_color="#90a4ae"), row=3, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["MACD"], name="MACD", line=dict(color="#1565c0")), row=3, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["MACD_signal"], name="Signal", line=dict(color="#ef6c00")), row=3, col=1)
    fig.add_hline(y=0, line_color="grey", row=3, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["ADX"], name="ADX", line=dict(color="#2e7d32")), row=4, col=1)
    fig.add_hline(y=C.ADX_TRENDING, line_dash="dash", line_color="grey", row=4, col=1)
    fig.update_layout(height=900, xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.04),
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- validation
elif page == "Validation":
    st.write("Replays the rule base day by day over past data, using only information available on each day, "
             "then looks at what the price did afterwards. Results are always shown next to a buy-and-hold baseline.")
    window = st.slider("Days to replay", 60, max(61, len(full) - 30), min(250, max(61, len(full) - 30)), step=10)
    if st.button("Run validation", type="primary"):
        with st.spinner("Replaying..."):
            sig, summary, bh = val.replay(df, window)
        if summary is None:
            st.warning("Not enough data to validate over that window.")
        else:
            counts = sig["verdict"].value_counts()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("BUY signals", int(counts.get("BUY", 0)))
            m2.metric("HOLD signals", int(counts.get("HOLD", 0)))
            m3.metric("SELL signals", int(counts.get("SELL", 0)))
            m4.metric("Buy-and-hold return", f"{bh:+.1f}%")
            st.subheader("Average price change after each signal")
            st.dataframe(summary, hide_index=True, width="stretch")
            st.caption("'ALL DAYS' is the baseline: the average change after any day, with no signal. A signal is only "
                       "interesting if it does better than that row. Signals in the last 20 days have no 20-day outcome yet.")
            st.warning("Past behaviour does not indicate future results. Transaction costs, taxes and slippage are not modelled. "
                       "This is a backtest, not a current recommendation.")
