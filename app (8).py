from __future__ import annotations

import os
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from workflow import calculate_indicators, run_workflow, tickdb_status

st.set_page_config(page_title="MacroPilot AI | Multi-Agent Trading Desk",
                   page_icon="📈", layout="wide")

# Load Streamlit secrets into environment for the workflow module.
for secret_name in ["GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
                    "TICKDB_API_KEY", "TICKDB_BASE_URL", "GROQ_MODEL",
                    "GEMINI_MODEL", "OPENROUTER_MODEL"]:
    try:
        value = st.secrets.get(secret_name, "")
        if value and not os.getenv(secret_name):
            os.environ[secret_name] = str(value)
    except Exception:
        pass

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px;}
.hero {padding: 1.3rem 1.5rem; border: 1px solid rgba(120,130,150,.25);
       border-radius: 16px; background: linear-gradient(120deg, rgba(30,70,110,.18), rgba(20,130,110,.08));}
.small-muted {color: #8b95a5; font-size: .88rem;}
[data-testid="stMetric"] {border: 1px solid rgba(120,130,150,.2); padding: 12px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>📈 MacroPilot AI</h1><h3>Multi-Agent Institutional Trading Intelligence</h3><p class="small-muted">Independent specialist analysis · Supervisor review · Evidence-led trade planning · Research-only by default</p></div>', unsafe_allow_html=True)
st.warning("Research and decision support only. This application does not guarantee accuracy and does not place trades. Verify every price, spread, contract specification and level with your broker.")

with st.sidebar:
    st.header("Trading desk")
    symbol_options = {
        "Gold (XAUUSD)": "GC=F",
        "EURUSD": "EURUSD=X",
        "GBPUSD": "GBPUSD=X",
        "USDJPY": "JPY=X",
        "Silver": "SI=F",
        "Crude Oil": "CL=F",
        "S&P 500": "^GSPC",
        "NASDAQ 100": "^NDX",
    }
    instrument = st.selectbox("Instrument", list(symbol_options.keys()))
    ticker = symbol_options[instrument]
    timeframe = st.selectbox("Chart timeframe", ["5m", "15m", "30m", "1h", "4h", "1d"], index=1)
    period_map = {"5m": "5d", "15m": "30d", "30m": "60d", "1h": "730d", "4h": "730d", "1d": "5y"}
    period = period_map[timeframe]
    st.caption("Yahoo Finance is a convenient public data source, not a guaranteed institutional feed. Intraday history and symbol availability vary.")
    st.divider()
    st.subheader("AI configuration")
    supervisor_provider = st.selectbox("Supervisor provider", ["groq", "gemini", "openrouter"])
    default_models = {
        "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "openrouter": os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b"),
    }
    supervisor_model = st.text_input("Supervisor model ID", default_models[supervisor_provider])
    min_rr = st.selectbox("Minimum reward/risk", [3.0], format_func=lambda x: "1:3 (mandatory)")
    st.divider()
    st.subheader("Optional chart upload")
    uploaded = st.file_uploader("Upload OHLCV CSV", type=["csv"])
    st.caption("CSV needs Open, High, Low, Close columns; Volume is optional. Timestamp column is optional.")

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Specialist agents", "7")
col_b.metric("Supervisor", "1")
col_c.metric("Minimum R:R", "1:3")
col_d.metric("Execution", "Disabled")

@st.cache_data(ttl=60)
def load_yahoo(symbol: str, interval: str, period_value: str):
    import yfinance as yf
    data = yf.download(symbol, period=period_value, interval=interval,
                       auto_adjust=False, progress=False, threads=False)
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.index = pd.to_datetime(data.index)
    return data

@st.cache_data(ttl=60)
def load_macro():
    import yfinance as yf
    out = {}
    for label, sym in [("DXY proxy", "DX-Y.NYB"), ("US 10Y yield proxy", "^TNX")]:
        try:
            d = yf.download(sym, period="5d", interval="1d", progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            out[label] = float(d["Close"].dropna().iloc[-1]) if not d.empty else None
        except Exception:
            out[label] = None
    return out

data = pd.DataFrame()
data_source = ""
if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
        if "Timestamp" in data.columns:
            data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce")
            data = data.set_index("Timestamp")
        elif "Date" in data.columns:
            data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
            data = data.set_index("Date")
        data.columns = [str(c).title() for c in data.columns]
        data_source = "User-uploaded OHLCV CSV"
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
else:
    try:
        data = load_yahoo(ticker, timeframe, period)
        data_source = f"Yahoo Finance ({ticker})"
    except Exception as e:
        st.error(f"Market data fetch failed: {e}")

if not data.empty:
    for col in ["Open", "High", "Low", "Close"]:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    if "Volume" in data:
        data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce")
    data = data.dropna(subset=["Open", "High", "Low", "Close"]).tail(1500)

indicators = calculate_indicators(data)
macro_data = load_macro() if uploaded is None else {"note": "Macro proxy not fetched for uploaded chart."}

left, right = st.columns([1.7, 1])
with left:
    st.subheader(f"{instrument} · {timeframe}")
    if not data.empty and {"Open", "High", "Low", "Close"}.issubset(data.columns):
        fig = go.Figure(data=[go.Candlestick(
            x=data.index, open=data["Open"], high=data["High"],
            low=data["Low"], close=data["Close"], name=instrument)])
        if indicators.get("valid"):
            # display moving averages calculated consistently with snapshot
            close = data["Close"]
            fig.add_trace(go.Scatter(x=data.index, y=close.ewm(span=20, adjust=False).mean(),
                                     name="EMA 20", line={"width": 1}))
            fig.add_trace(go.Scatter(x=data.index, y=close.ewm(span=50, adjust=False).mean(),
                                     name="EMA 50", line={"width": 1}))
        fig.update_layout(height=520, xaxis_rangeslider_visible=False,
                          margin=dict(l=10, r=10, t=25, b=10),
                          template="plotly_dark", legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No usable OHLCV data. Upload a CSV or check data-source availability.")

with right:
    st.subheader("Market snapshot")
    st.caption(f"Source: {data_source or 'Unavailable'}")
    if indicators.get("valid"):
        st.metric("Latest price", f"{indicators['price']:.5f}")
        st.metric("EMA trend", indicators["trend_ema20_50"])
        st.metric("RSI (14)", f"{indicators['rsi14']:.2f}" if indicators["rsi14"] is not None else "N/A")
        st.metric("ATR (14)", f"{indicators['atr14']:.5f}" if indicators["atr14"] is not None else "N/A")
        st.write("**Structure proxy:**", indicators["structure_proxy"])
    else:
        st.warning(indicators.get("reason", "Indicator calculation unavailable."))

st.divider()
st.subheader("Data availability & integrity")
d1, d2, d3 = st.columns(3)
d1.metric("Candles loaded", len(data))
d2.metric("Volume field", "Present" if indicators.get("volume_available") else "Unavailable")
d3.metric("TickDB adapter", tickdb_status()["status"])
with st.expander("Data limitations"):
    st.write(indicators.get("limitations", ["Insufficient market data."]))
    st.write(indicators.get("volume_note", "Volume status unknown."))
    st.write("**Macro proxies:**", macro_data)
    st.write("Spot FX and spot gold are OTC markets. Yahoo/CFD/broker candle volume is not consolidated global interbank volume.")
    st.write("COT, COMEX open interest, options GEX, footprint and DOM are not automatically available from the candle feed.")

st.divider()
st.subheader("Run the multi-agent workflow")
st.write("Each specialist receives a bounded task. The Supervisor receives their reports and can select WAIT when evidence is missing or conflicting.")
key_status = {
    "Groq": bool(os.getenv("GROQ_API_KEY")),
    "Gemini": bool(os.getenv("GEMINI_API_KEY")),
    "OpenRouter": bool(os.getenv("OPENROUTER_API_KEY")),
}
st.write("**Configured providers:**", " · ".join([f"{k}: {'Ready' if v else 'Missing key'}" for k,v in key_status.items()]))

if st.button("🚀 Run all specialist agents + Supervisor", type="primary",
             disabled=not indicators.get("valid")):
    snapshot = {
        "instrument": instrument,
        "ticker": ticker,
        "timeframe": timeframe,
        "data_source": data_source,
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "indicators": indicators,
        "macro_proxies": macro_data,
        "market_data_limitations": [
            "No consolidated OTC spot FX/XAUUSD order book.",
            "No bid/ask footprint or trade-level delta in ordinary OHLCV feed.",
            "No COT/COMEX/GEX values unless separately supplied and verified.",
            "News headlines and economic calendar are not connected in this starter version.",
        ],
    }
    with st.spinner("Specialist agents are analyzing independently. Supervisor will review their reports..."):
        provider_config = {
            "groq": {"model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")},
            "gemini": {"model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash")},
            "openrouter": {"model": os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b")},
        }
        result = run_workflow(snapshot, provider_config, supervisor_provider,
                              supervisor_model, min_rr)
        st.session_state["last_result"] = result
        st.session_state["last_snapshot"] = snapshot

if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    decision = result.get("decision", {})
    direction = str(decision.get("direction", "WAIT")).upper()
    st.divider()
    st.subheader("Supervisor decision")
    if direction == "BUY":
        st.success("SUPERVISOR VIEW: BUY scenario — research only")
    elif direction == "SELL":
        st.error("SUPERVISOR VIEW: SELL scenario — research only")
    else:
        st.warning("SUPERVISOR VIEW: WAIT — no trade approved")
    st.write(decision.get("thesis", "No thesis returned."))
    a, b, c = st.columns(3)
    a.metric("Evidence confidence", decision.get("confidence_label", "LOW"))
    b.metric("Successful agents", f"{result.get('agent_success_count', 0)}/{result.get('agent_total_count', 0)}")
    c.metric("Execution status", decision.get("execution_status", "RESEARCH_ONLY"))
    levels = result.get("trade_levels", {})
    if levels.get("valid"):
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Reference entry", levels["reference_entry"])
        x2.metric("Stop-loss", levels["stop_loss"])
        x3.metric("Take-profit", levels["take_profit_1"])
        x4.metric("Reward / Risk", levels["reward_risk"])
        st.caption(levels.get("note", ""))
    else:
        st.info(levels.get("reason", "No valid trade levels."))
    for title, key in [
        ("Supporting evidence", "supporting_evidence"),
        ("Conflicting evidence", "conflicting_evidence"),
        ("Unavailable data", "unavailable_data"),
    ]:
        with st.expander(title, expanded=(key == "conflicting_evidence")):
            items = decision.get(key, [])
            if isinstance(items, list) and items:
                for item in items:
                    st.write("•", item)
            else:
                st.write("Not reported.")
    st.write("**Entry condition:**", decision.get("entry_condition", "Not provided."))
    st.write("**Invalidation condition:**", decision.get("invalidation_condition", "Not provided."))
    st.write("**Confidence rationale:**", decision.get("confidence_reason", "Not provided."))

    st.divider()
    st.subheader("Individual agent reports")
    for agent in result.get("agents", []):
        with st.expander(f"{agent['agent']} · {agent['status']} · {agent['provider']}"):
            if agent.get("error"):
                st.error(agent["error"])
            st.caption(f"Model: {agent['model']} · Runtime: {agent['elapsed_seconds']}s")
            st.write(agent.get("output") or "No report returned.")

    export = {
        "snapshot": st.session_state.get("last_snapshot"),
        "result": result,
    }
    st.download_button("Download complete analysis (JSON)",
                       data=json.dumps(export, indent=2, default=str),
                       file_name="macropilot_analysis.json",
                       mime="application/json")

with st.expander("TickDB integration status"):
    st.json(tickdb_status())
    st.info("TickDB has a key slot, but no endpoint or schema is assumed. Provide its official API documentation to enable a safe, working integration.")
