"""
MacroPilot AI — multi-agent trading workflow.
Each specialist receives a bounded task and the same timestamped market snapshot.
LLM outputs are research opinions, not execution instructions.
"""
from __future__ import annotations

import os
import json
import math
import time
import concurrent.futures
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests


PROVIDERS = {
    "groq": {
        "key_env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    },
    "openrouter": {
        "key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "default_model": os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b"),
    },
}


def _safe_float(value, default=None):
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def calculate_indicators(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate transparent indicators from OHLCV. Requires standard OHLCV columns."""
    required = {"Open", "High", "Low", "Close"}
    if df is None or len(df) < 30 or not required.issubset(df.columns):
        return {"valid": False, "reason": "At least 30 OHLC candles are required."}

    x = df.copy().dropna(subset=["Open", "High", "Low", "Close"])
    close = x["Close"].astype(float)
    high = x["High"].astype(float)
    low = x["Low"].astype(float)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    tr = pd.concat(
        [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean() if len(close) >= 200 else None

    last = x.iloc[-1]
    recent = x.tail(50)
    swing_high = _safe_float(recent["High"].max())
    swing_low = _safe_float(recent["Low"].min())
    last_close = _safe_float(last["Close"])
    last_atr = _safe_float(atr.iloc[-1])
    last_rsi = _safe_float(rsi.iloc[-1])
    volume_available = "Volume" in x.columns and x["Volume"].fillna(0).sum() > 0

    if last_close and last_atr:
        fib_range = swing_high - swing_low
        fib = {
            "0.5": swing_high - fib_range * 0.5,
            "0.618": swing_high - fib_range * 0.618,
            "0.705": swing_high - fib_range * 0.705,
            "0.786": swing_high - fib_range * 0.786,
        }
    else:
        fib = {}

    if last_close > _safe_float(ema20, last_close) and _safe_float(ema20) > _safe_float(ema50):
        trend = "BULLISH"
    elif last_close < _safe_float(ema20, last_close) and _safe_float(ema20) < _safe_float(ema50):
        trend = "BEARISH"
    else:
        trend = "MIXED"

    # Approximate swing structure from recent rolling extrema, not a full SMC parser.
    prev_high = _safe_float(recent["High"].iloc[:-5].max())
    prev_low = _safe_float(recent["Low"].iloc[:-5].min())
    structure = "RANGE / UNCONFIRMED"
    if swing_high > prev_high and last_close > prev_high:
        structure = "POTENTIAL BULLISH BREAKOUT"
    elif swing_low < prev_low and last_close < prev_low:
        structure = "POTENTIAL BEARISH BREAKDOWN"

    return {
        "valid": True,
        "bars": int(len(x)),
        "last_timestamp": str(x.index[-1]),
        "price": last_close,
        "trend_ema20_50": trend,
        "ema20": _safe_float(ema20.iloc[-1]),
        "ema50": _safe_float(ema50.iloc[-1]),
        "ema200": _safe_float(ema200.iloc[-1]) if ema200 is not None else None,
        "rsi14": last_rsi,
        "atr14": last_atr,
        "recent_50_bar_high": swing_high,
        "recent_50_bar_low": swing_low,
        "structure_proxy": structure,
        "fibonacci_retracements": fib,
        "volume_available": bool(volume_available),
        "volume_note": (
            "Volume exists in supplied feed; confirm whether it is exchange volume or tick volume."
            if volume_available else "No usable volume field; volume/footprint conclusions unavailable."
        ),
        "limitations": [
            "EMA/RSI/ATR are descriptive indicators, not predictive guarantees.",
            "Swing structure is a simple proxy, not a full discretionary BOS/CHoCH algorithm.",
            "OHLCV alone cannot establish bid/ask delta, CVD, absorption, or institutional order flow.",
        ],
    }


@dataclass
class AgentResult:
    agent: str
    provider: str
    model: str
    status: str
    output: str
    elapsed_seconds: float
    error: Optional[str] = None


def _call_openai_compatible(provider: str, model: str, system: str, user: str,
                            temperature: float = 0.15, timeout: int = 45) -> str:
    cfg = PROVIDERS[provider]
    key = os.getenv(cfg["key_env"], "").strip()
    if not key:
        raise RuntimeError(f"{cfg['key_env']} is not configured.")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if provider == "openrouter":
        headers["HTTP-Referer"] = os.getenv("APP_URL", "http://localhost:8501")
        headers["X-Title"] = "MacroPilot Multi-Agent Trading Intelligence"
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    response = requests.post(cfg["base_url"], headers=headers, json=payload, timeout=timeout)
    if response.status_code >= 400:
        raise RuntimeError(f"{provider} API {response.status_code}: {response.text[:600]}")
    data = response.json()
    return data["choices"][0]["message"]["content"]


def call_gemini(model: str, system: str, user: str, timeout: int = 45) -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = f"SYSTEM INSTRUCTIONS:\n{system}\n\nUSER TASK:\n{user}"
    response = requests.post(
        url, params={"key": key},
        json={"contents": [{"parts": [{"text": prompt}]}],
              "generationConfig": {"temperature": 0.15}},
        timeout=timeout,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Gemini API {response.status_code}: {response.text[:600]}")
    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_provider(provider: str, model: str, system: str, user: str) -> str:
    if provider == "gemini":
        return call_gemini(model, system, user)
    return _call_openai_compatible(provider, model, system, user)


AGENT_SPECS = {
    "Technical Structure Agent": (
        "Analyze only technical structure: trend, swing highs/lows, BOS/CHoCH evidence, "
        "support/resistance, Fibonacci confluence, EMA/RSI/ATR. Distinguish computed facts "
        "from hypotheses. Do not invent chart levels."
    ),
    "Liquidity & SMC Agent": (
        "Analyze liquidity concepts: equal highs/lows, likely liquidity pools, sweeps, "
        "displacement, order blocks, breaker blocks, supply/demand. If OHLCV evidence is "
        "insufficient, say NOT VERIFIABLE. Do not fabricate institutional orders."
    ),
    "Order Flow Agent": (
        "Assess footprint, bid/ask delta, CVD, absorption, imbalance, DOM and heatmap. "
        "Explicitly identify which data fields are actually supplied. If no bid/ask or "
        "trade-level feed is present, return UNAVAILABLE and do not infer real order flow "
        "from candle direction or tick volume."
    ),
    "Institutional Positioning Agent": (
        "Assess COT, COMEX futures volume/open interest, options gamma/GEX and positioning. "
        "Separate weekly/delayed data from intraday data. If not supplied, mark UNAVAILABLE. "
        "Never invent dealer positioning, bank orders, gamma flip or COT values."
    ),
    "Macro & News Agent": (
        "Assess USD, Treasury yields, real yields, Fed expectations, CPI/PCE/NFP and "
        "geopolitical headlines only from supplied sourced data. State event timestamps "
        "and source limitations. If no news feed is supplied, mark UNAVAILABLE."
    ),
    "Quant Validation Agent": (
        "Independently assess data sufficiency, indicator consistency, volatility regime, "
        "signal conflicts, and whether a directional thesis is testable. Do not invent "
        "historical win rates or probabilities."
    ),
    "Risk Manager Agent": (
        "Check whether a proposed trade can satisfy minimum 1:3 reward-to-risk after "
        "spread, commission and slippage assumptions. Require a logical invalidation level. "
        "If the stop is arbitrary or risk cannot be calculated, recommend WAIT."
    ),
}


def _agent_task(name: str, task: str, snapshot: Dict[str, Any], provider: str,
                model: str) -> AgentResult:
    start = time.time()
    try:
        system = (
            "You are a specialist in a bounded multi-agent trading research system. "
            "You must only perform your assigned role. Be skeptical, concise and evidence-led. "
            "Never claim certainty, never fabricate live data, and never issue an execution order. "
            "Return: FINDINGS, EVIDENCE, LIMITATIONS, BULLISH CASE, BEARISH CASE, VERDICT."
            f"\nYOUR BOUNDARY: {task}"
        )
        user = "Analyze this market snapshot:\n" + json.dumps(snapshot, default=str)[:24000]
        output = call_provider(provider, model, system, user)
        return AgentResult(name, provider, model, "success", output, round(time.time()-start, 2))
    except Exception as exc:
        return AgentResult(name, provider, model, "error", "", round(time.time()-start, 2), str(exc))


def _assign_provider(index: int, provider_config: Dict[str, Dict[str, str]]) -> tuple[str, str]:
    # Round-robin across configured providers; only configured keys are selected.
    available = []
    for p, cfg in PROVIDERS.items():
        if os.getenv(cfg["key_env"], "").strip():
            available.append((p, provider_config.get(p, {}).get("model", cfg["default_model"])))
    if os.getenv("GEMINI_API_KEY", "").strip():
        available.append(("gemini", provider_config.get("gemini", {}).get("model",
                         os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))))
    if not available:
        return ("", "")
    return available[index % len(available)]


def run_specialist_agents(snapshot: Dict[str, Any],
                          provider_config: Optional[Dict[str, Dict[str, str]]] = None,
                          max_workers: int = 7) -> List[AgentResult]:
    provider_config = provider_config or {}
    jobs = []
    for i, (name, task) in enumerate(AGENT_SPECS.items()):
        provider, model = _assign_provider(i, provider_config)
        if not provider:
            jobs.append(AgentResult(name, "none", "none", "skipped", "",
                                    0.0, "No configured LLM API key available."))
        else:
            jobs.append((name, task, provider, model))

    results: List[AgentResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_agent_task, name, task, snapshot, provider, model)
            for name, task, provider, model in jobs if isinstance(name, str)
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    skipped = [x for x in jobs if isinstance(x, AgentResult)]
    results.extend(skipped)
    order = {name: i for i, name in enumerate(AGENT_SPECS)}
    return sorted(results, key=lambda r: order.get(r.agent, 99))


def calculate_trade_levels(side: str, price: float, atr: float,
                           stop_atr_multiple: float = 1.0,
                           min_rr: float = 3.0) -> Dict[str, Any]:
    """Mechanical ATR-based planning levels. Not an execution signal."""
    if side not in {"BUY", "SELL"} or not price or not atr or atr <= 0:
        return {"valid": False, "reason": "Valid direction, price and ATR are required."}
    risk = atr * stop_atr_multiple
    if side == "BUY":
        sl = price - risk
        tp1 = price + risk * min_rr
    else:
        sl = price + risk
        tp1 = price - risk * min_rr
    return {
        "valid": True, "side": side, "reference_entry": round(price, 5),
        "stop_loss": round(sl, 5), "take_profit_1": round(tp1, 5),
        "risk_distance": round(risk, 5), "reward_distance": round(risk * min_rr, 5),
        "reward_risk": f"1:{min_rr:.1f}",
        "note": "Reference levels only. Replace reference entry with an executable entry after spread/slippage and structural validation.",
    }


def supervisor_decision(snapshot: Dict[str, Any], agent_results: List[AgentResult],
                        provider: str, model: str,
                        min_rr: float = 3.0) -> Dict[str, Any]:
    """Supervisor synthesizes specialist reports and validates final RR mechanically."""
    reports = [
        {"agent": r.agent, "status": r.status, "provider": r.provider,
         "output": r.output[:6500], "error": r.error}
        for r in agent_results
    ]
    system = (
        "You are the SUPERVISOR AGENT and sole decision coordinator. You receive bounded "
        "specialist reports. Evaluate disagreements; do not blindly average opinions. "
        "Return a JSON object only with keys: direction (BUY/SELL/WAIT), thesis, supporting_evidence "
        "(array), conflicting_evidence (array), unavailable_data (array), entry_condition, "
        "invalidation_condition, confidence_label (LOW/MEDIUM/HIGH), confidence_reason, "
        "execution_status (RESEARCH_ONLY/WAIT_FOR_CONFIRMATION). "
        "Choose WAIT if essential evidence is missing, agent disagreement is material, or "
        "data quality is poor. Do not invent data or promise accuracy. Do not provide a numeric "
        "win probability. A trade is only eligible if an independently calculated 1:3 plan "
        "can be constructed. You cannot override the risk manager's constraints."
    )
    user = (
        f"Minimum required R:R = 1:{min_rr}\nMARKET SNAPSHOT:\n"
        + json.dumps(snapshot, default=str)[:16000]
        + "\nSPECIALIST REPORTS:\n" + json.dumps(reports, default=str)[:24000]
    )
    try:
        raw = call_provider(provider, model, system, user)
        # tolerate fenced JSON
        cleaned = raw.strip().replace("```json", "").replace("```", "").strip()
        start, end = cleaned.find("{"), cleaned.rfind("}")
        decision = json.loads(cleaned[start:end+1])
    except Exception as exc:
        decision = {
            "direction": "WAIT",
            "thesis": "Supervisor output unavailable or invalid; no trade decision is authorized.",
            "supporting_evidence": [],
            "conflicting_evidence": [],
            "unavailable_data": ["Supervisor LLM response unavailable/invalid."],
            "entry_condition": "Wait for a valid supervisor review.",
            "invalidation_condition": "No trade is active.",
            "confidence_label": "LOW",
            "confidence_reason": str(exc),
            "execution_status": "RESEARCH_ONLY",
        }

    direction = str(decision.get("direction", "WAIT")).upper()
    if direction not in {"BUY", "SELL", "WAIT"}:
        direction = "WAIT"
    indicators = snapshot.get("indicators", {})
    price = _safe_float(indicators.get("price"))
    atr = _safe_float(indicators.get("atr14"))
    levels = calculate_trade_levels(direction, price, atr, min_rr=min_rr) if direction != "WAIT" else {
        "valid": False, "reason": "Supervisor selected WAIT."
    }

    # Hard gate: only retain BUY/SELL if the mechanical risk plan is valid and there is
    # at least one successful specialist report.
    successful = sum(r.status == "success" for r in agent_results)
    if direction != "WAIT" and (not levels.get("valid") or successful < 2):
        direction = "WAIT"
        decision["direction"] = "WAIT"
        decision["execution_status"] = "RESEARCH_ONLY"
        decision["thesis"] = str(decision.get("thesis", "")) + (
            " Trade blocked by system risk/data-quality gate."
        )
        levels = {"valid": False, "reason": "Insufficient successful agent coverage or invalid risk inputs."}

    return {
        "decision": decision,
        "trade_levels": levels,
        "agent_success_count": successful,
        "agent_total_count": len(agent_results),
        "supervisor_provider": provider,
        "supervisor_model": model,
    }


def run_workflow(snapshot: Dict[str, Any],
                 provider_config: Optional[Dict[str, Dict[str, str]]] = None,
                 supervisor_provider: str = "groq",
                 supervisor_model: Optional[str] = None,
                 min_rr: float = 3.0) -> Dict[str, Any]:
    """Run specialists in parallel, then pass their reports to the supervisor."""
    provider_config = provider_config or {}
    agents = run_specialist_agents(snapshot, provider_config)
    if supervisor_model is None:
        supervisor_model = PROVIDERS.get(supervisor_provider, {}).get(
            "default_model", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    if supervisor_provider == "gemini":
        # Supervisor call helper supports Gemini too.
        class _GeminiAdapter:
            pass
        try:
            system = (
                "You are the central trading supervisor. Return JSON only. Choose BUY, SELL "
                "or WAIT. Never invent evidence. Require strong independent agreement, "
                "transparent limitations, and minimum 1:3 R:R. No numeric win probability."
            )
            reports = [{"agent": a.agent, "status": a.status, "output": a.output,
                        "error": a.error} for a in agents]
            raw = call_gemini(supervisor_model, system,
                              json.dumps({"snapshot": snapshot, "agents": reports}, default=str)[:30000])
            cleaned = raw.strip().replace("```json", "").replace("```", "").strip()
            a, b = cleaned.find("{"), cleaned.rfind("}")
            decision = json.loads(cleaned[a:b+1])
            # Reuse the normal mechanical risk gate by temporarily calling a local-compatible
            # supervisor path is not necessary; build same result schema here.
            direction = str(decision.get("direction", "WAIT")).upper()
            if direction not in {"BUY", "SELL", "WAIT"}:
                direction = "WAIT"
            ind = snapshot.get("indicators", {})
            levels = calculate_trade_levels(direction, _safe_float(ind.get("price")),
                                            _safe_float(ind.get("atr14")), min_rr=min_rr) if direction != "WAIT" else {"valid": False}
            success = sum(x.status == "success" for x in agents)
            if direction != "WAIT" and (not levels.get("valid") or success < 2):
                direction = "WAIT"
                decision["direction"] = "WAIT"
                decision["execution_status"] = "RESEARCH_ONLY"
                levels = {"valid": False, "reason": "Insufficient successful agent coverage or invalid risk inputs."}
            return {"decision": decision, "trade_levels": levels,
                    "agent_success_count": success, "agent_total_count": len(agents),
                    "supervisor_provider": "gemini", "supervisor_model": supervisor_model,
                    "agents": [asdict(a) for a in agents]}
        except Exception as exc:
            return {"decision": {"direction": "WAIT", "thesis": "Gemini supervisor failed.",
                                 "unavailable_data": [str(exc)], "confidence_label": "LOW"},
                    "trade_levels": {"valid": False}, "agent_success_count": sum(a.status=="success" for a in agents),
                    "agent_total_count": len(agents), "supervisor_provider": "gemini",
                    "supervisor_model": supervisor_model, "agents": [asdict(a) for a in agents]}

    final = supervisor_decision(snapshot, agents, supervisor_provider, supervisor_model, min_rr)
    final["agents"] = [asdict(a) for a in agents]
    return final


def tickdb_status() -> Dict[str, str]:
    """TickDB is deliberately not called until its official endpoint/schema is configured."""
    key = os.getenv("TICKDB_API_KEY", "").strip()
    base = os.getenv("TICKDB_BASE_URL", "").strip()
    if not key:
        return {"status": "not_configured", "detail": "TICKDB_API_KEY is missing."}
    if not base:
        return {
            "status": "key_present_endpoint_missing",
            "detail": "Key is configured, but TICKDB_BASE_URL and official API endpoint/schema are required. No undocumented endpoint is guessed.",
        }
    return {
        "status": "endpoint_configured",
        "detail": "Endpoint is configured. Implement the provider's documented authentication and response schema before enabling live requests.",
    }
