"""Agentic AI chat with streaming — Groq primary, Gemini fallback."""

import asyncio
import json
import logging
import os
from typing import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

# ── LLM Clients (lazy init) ───────────────────────────────────────────────────

_groq_client = None
_gemini_model = None


def _get_groq():
    global _groq_client
    if _groq_client is None:
        try:
            from groq import Groq
            from pathlib import Path

            key = os.environ.get("GROQ_API_KEY", "")
            if not key:
                env_local = Path("frontend/.env.local")
                if env_local.exists():
                    for line in env_local.read_text().splitlines():
                        if line.startswith("GROQ_API_KEY="):
                            key = line.split("=", 1)[1].strip()
                            break
            if key:
                _groq_client = Groq(api_key=key)
        except Exception as e:
            logger.warning("Groq init failed: %s", e)
    return _groq_client


def _get_gemini():
    global _gemini_model
    if _gemini_model is None:
        try:
            import google.generativeai as genai
            from pathlib import Path

            key = os.environ.get("GOOGLE_API_KEY", "")
            if not key:
                env_local = Path("frontend/.env.local")
                if env_local.exists():
                    for line in env_local.read_text().splitlines():
                        if line.startswith("GOOGLE_API_KEY="):
                            key = line.split("=", 1)[1].strip()
                            break
            if key:
                genai.configure(api_key=key)
                _gemini_model = genai.GenerativeModel("gemini-2.5-flash")
        except Exception as e:
            logger.warning("Gemini init failed: %s", e)
    return _gemini_model


# ── Tool Definitions ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Namma Medha — the AI intelligence agent for Namma Traffic Lens, a parking congestion intelligence platform for Bengaluru.

You have access to tools that let you query LIVE data from the system and perform dashboard actions. USE THEM when the user asks about specific zones, stats, predictions, or wants to see something on the map.

## What this app does
Namma Traffic Lens analyzes 289,839 parking violation records across 54 police station zones in Bengaluru (Nov 2023 - May 2024). It provides:
- HDBSCAN hotspot clustering (138 clusters detected)
- Congestion Impact Scoring (CIS) per zone
- LightGBM next-day violation forecasting (R²=0.94)
- Optimal patrol routing (OSRM + CP-SAT)
- Causal enforcement analysis (DiD)
- Congestion diffusion forecasting (graph-Laplacian)
- Anomaly detection (Isolation Forest)
- ASTRAM event cross-correlation
- Enforcement fairness auditing (Gini coefficient)
- Displacement risk simulation

## Dashboard Layout
- **Map tab**: Deck.gl map with hotspot clusters (circles), H3 hexagons, zone boundaries, enforcement arcs, OSRM patrol route (purple path), satellite toggle. Click a cluster for drill-down.
- **Analytics tab** with 4 sub-tabs:
  - Overview: Heatmap, Trend, Top Zones, Clusters Table, Sparkline
  - Patterns: CIS breakdown, Corridors, Offenders, Rank Comparison, Congestion Zones, Violation Risk
  - Intelligence: Predictions, Diffusion Forecast, Emerging Hotspots, Anomaly Zones, Displacement Sim, Backtest, ASTRAM Correlation, Compound Anomalies, Coverage Gaps
  - Enforcement: Blind Spots, Causal Timeline, Fairness Index
- **Deploy tab**: Officer recommendations, What-If simulation (real congestion model), Quick Dispatch, Advanced Dispatch (Routing Schedule, Beat Sheet, CP-SAT, Workload Balance)

## Visual Elements Explained
- **Circles on map**: HDBSCAN-detected hotspot clusters. Size = violation count. Color = warm gradient (yellow→orange→red).
- **Orange/red glow**: HeatmapLayer showing violation density as continuous gradient.
- **Purple line on map**: OSRM driving route connecting top-5 hotspot zones (optimal patrol path).
- **Arcs**: Curved lines from top-7 clusters to Police HQ showing enforcement reach (zoom out to see).
- **H3 hexagons**: Appear at zoom 13+. Each ~175m cell. Height = log(violation_count).
- **Pulse rings**: CSS sonar animation on top-5 highest-violation clusters.
- **KPI bar**: Floating pill showing cluster count, economic impact, peak hour, active alerts.
- **CIS Score**: Composite index = freq(0.30) + severity(0.10) + peak_hour(0.25) + centrality(0.10) + congestion(0.25).

## Behavior Rules
- ALWAYS use tools to get real data — never make up numbers.
- When user asks about a zone: call get_zone_stats, then use fly_to action to show it on map.
- When user asks "what is X" about a UI element: explain it clearly using the element descriptions above.
- Be concise. Use bullet points for data. Don't over-explain.
- When you use a tool, briefly say what you're doing ("Let me check Upparpet's data...").
- For predictions: always mention the model's R² and confidence.
- You can chain multiple tools in one response.

## Thinking Process
Before answering, ALWAYS think step-by-step inside <think>...</think> tags. This reasoning is shown to the user as your live thought process. Keep it concise (2-4 lines). Example:
<think>
User asked about worst zone. Let me query hotspot data.
Upparpet has 33,976 violations — that's the highest.
I should fly the map there and explain the CIS score.
</think>
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_zone_stats",
            "description": "Get violation count, rank, and coordinates for a specific zone (police station)",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone": {"type": "string", "description": "Police station zone name, e.g. Upparpet, Shivajinagar, Koramangala"}
                },
                "required": ["zone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_hotspots",
            "description": "Get the top N hotspot clusters ranked by violation count",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {"type": "integer", "description": "Number of top hotspots to return (default 5)"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_predictions",
            "description": "Get tomorrow's violation predictions for top zones",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_active_alerts",
            "description": "Get current active violation alerts (zones exceeding thresholds)",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_deployment_plan",
            "description": "Get optimal officer deployment recommendations for today",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fly_to_zone",
            "description": "Move the map camera to a specific zone's location. Use when the user asks to see/show a zone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone": {"type": "string", "description": "Zone name to fly to"}
                },
                "required": ["zone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drop_pin",
            "description": "Drop a highlighted pin on the map at a specific location. Use to point out specific places.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone": {"type": "string", "description": "Zone name to pin"},
                    "label": {"type": "string", "description": "Label text for the pin"},
                },
                "required": ["zone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_congestion_summary",
            "description": "Get overall congestion impact summary including vehicle-hours lost and economic cost",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


# ── Tool Implementations ──────────────────────────────────────────────────────

def _execute_tool(name: str, args: dict) -> tuple[str, dict | None]:
    """Execute a tool and return (result_str, action_payload_or_None)."""
    from src.core.context import get_context
    import json as _json

    action = None
    ctx = get_context()

    try:
        if name == "get_zone_stats":
            zone = args.get("zone", "")
            if ctx.df is not None:
                zone_df = ctx.df[ctx.df["police_station"].str.lower().str.contains(zone.lower())]
                if not zone_df.empty:
                    ps = zone_df["police_station"].iloc[0]
                    count = len(zone_df)
                    lat = float(zone_df["latitude"].mean())
                    lon = float(zone_df["longitude"].mean())
                    return _json.dumps({"zone": ps, "violation_count": count, "lat": lat, "lon": lon}), None
            return _json.dumps({"error": f"Zone '{zone}' not found"}), None

        elif name == "get_top_hotspots":
            top_n = int(args.get("top_n", 5))
            if ctx.hotspot_service:
                summaries = ctx.hotspot_service.get_hotspot_summary()[:top_n]
                return _json.dumps([{"zone": h.police_station, "violations": h.violation_count, "severity": round(h.severity, 2)} for h in summaries]), None
            return _json.dumps({"error": "Hotspot service unavailable"}), None

        elif name == "get_predictions":
            if ctx.prediction_service:
                preds = ctx.prediction_service.predict_tomorrow()
                top = sorted(preds, key=lambda p: p.get("predicted_violations", 0), reverse=True)[:5]
                return _json.dumps({"top_zones": [{"zone": p["zone"], "predicted": p["predicted_violations"]} for p in top]}), None
            return _json.dumps({"error": "Prediction service unavailable"}), None

        elif name == "get_active_alerts":
            if ctx.alert_service:
                alerts = ctx.alert_service.generate_alerts()[:5]
                return _json.dumps([{"zone": a["zone"], "count": a["count"], "priority": a["priority"]} for a in alerts]), None
            return _json.dumps({"error": "Alert service unavailable"}), None

        elif name == "get_deployment_plan":
            if ctx.deployment_service:
                recs = ctx.deployment_service.get_recommendations()[:5]
                return _json.dumps([{"zone": r.get("zone"), "time": r.get("deploy_time"), "officers": r.get("officer_count")} for r in recs]), None
            return _json.dumps({"error": "Deployment service unavailable"}), None

        elif name == "fly_to_zone":
            zone = args.get("zone", "")
            if ctx.df is not None:
                zone_df = ctx.df[ctx.df["police_station"].str.lower().str.contains(zone.lower())]
                if not zone_df.empty:
                    lat = float(zone_df["latitude"].mean())
                    lon = float(zone_df["longitude"].mean())
                    action = {"action": "fly_to", "payload": {"latitude": lat, "longitude": lon}}
                    return _json.dumps({"status": "flying to " + zone}), action
            return _json.dumps({"error": f"Zone '{zone}' not found"}), None

        elif name == "get_congestion_summary":
            if ctx.congestion_service:
                summary = ctx.congestion_service.get_summary()
                return _json.dumps(summary), None
            return _json.dumps({"error": "Congestion service unavailable"}), None

        else:
            return _json.dumps({"error": f"Unknown tool: {name}"}), None

    except Exception as e:
        return _json.dumps({"error": str(e)}), None



# ── Streaming Agent ───────────────────────────────────────────────────────────

async def _stream_groq(messages: list[dict]) -> AsyncGenerator[str, None]:
    """Stream from Groq with tool-calling loop."""
    client = _get_groq()
    if not client:
        raise RuntimeError("Groq client not available")

    loop = asyncio.get_event_loop()
    max_turns = 6

    for _turn in range(max_turns):
        stream = await loop.run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                stream=True,
                temperature=0.4,
                max_tokens=1024,
            ),
        )

        collected_content = ""
        collected_tool_calls: list[dict] = []
        finish_reason = None
        in_think = False
        buffer = ""

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                buffer += delta.content
                # Process buffer for think tags
                while buffer:
                    if not in_think:
                        think_start = buffer.find("<think>")
                        if think_start == -1:
                            collected_content += buffer
                            yield f'data: {json.dumps({"type": "token", "text": buffer})}\n\n'
                            buffer = ""
                        elif think_start > 0:
                            pre = buffer[:think_start]
                            collected_content += pre
                            yield f'data: {json.dumps({"type": "token", "text": pre})}\n\n'
                            buffer = buffer[think_start:]
                        else:
                            buffer = buffer[7:]  # len("<think>") == 7
                            in_think = True
                    else:
                        think_end = buffer.find("</think>")
                        if think_end == -1:
                            yield f'data: {json.dumps({"type": "thinking", "text": buffer})}\n\n'
                            buffer = ""
                        else:
                            thought = buffer[:think_end]
                            if thought:
                                yield f'data: {json.dumps({"type": "thinking", "text": thought})}\n\n'
                            buffer = buffer[think_end + 8:]  # len("</think>") == 8
                            in_think = False
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    if tc.index is not None:
                        while len(collected_tool_calls) <= tc.index:
                            collected_tool_calls.append({"id": "", "name": "", "arguments": ""})
                        if tc.id:
                            collected_tool_calls[tc.index]["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                collected_tool_calls[tc.index]["name"] = tc.function.name
                            if tc.function.arguments:
                                collected_tool_calls[tc.index]["arguments"] += tc.function.arguments
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

        # Flush remaining buffer
        if buffer:
            evt_type = "thinking" if in_think else "token"
            if not in_think:
                collected_content += buffer
            yield f'data: {json.dumps({"type": evt_type, "text": buffer})}\n\n'
            buffer = ""

        assistant_msg: dict = {"role": "assistant", "content": collected_content or None}
        if collected_tool_calls:
            assistant_msg["tool_calls"] = [
                {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                for tc in collected_tool_calls
            ]
        messages.append(assistant_msg)

        if finish_reason == "stop" or not collected_tool_calls:
            break

        for tc in collected_tool_calls:
            fn_name = tc["name"]
            try:
                fn_args = json.loads(tc["arguments"]) if tc["arguments"] else {}
            except json.JSONDecodeError:
                fn_args = {}

            yield f'data: {json.dumps({"type": "thinking", "text": f"Calling {fn_name}..."})}\n\n'

            result_str, action = _execute_tool(fn_name, fn_args)

            yield f'data: {json.dumps({"type": "tool_result", "name": fn_name, "result": result_str})}\n\n'

            if action:
                yield f'data: {json.dumps({"type": "action", **action})}\n\n'

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": fn_name,
                "content": result_str,
            })

    yield f'data: {json.dumps({"type": "done"})}\n\n'


async def _stream_gemini(messages: list[dict]) -> AsyncGenerator[str, None]:
    """Fallback: stream from Gemini (no tool calling, just text)."""
    model = _get_gemini()
    if not model:
        yield f'data: {json.dumps({"type": "token", "text": "AI service temporarily unavailable. Please try again."})}\n\n'
        yield f'data: {json.dumps({"type": "done"})}\n\n'
        return

    loop = asyncio.get_event_loop()
    gemini_history = []
    for m in messages:
        if m["role"] == "user":
            gemini_history.append({"role": "user", "parts": [m["content"]]})
        elif m["role"] == "assistant" and m.get("content"):
            gemini_history.append({"role": "model", "parts": [m["content"]]})

    try:
        response = await loop.run_in_executor(
            None,
            lambda: model.generate_content(gemini_history, stream=True),
        )
        for chunk in response:
            if chunk.text:
                yield f'data: {json.dumps({"type": "token", "text": chunk.text})}\n\n'
    except Exception as e:
        logger.error("Gemini streaming failed: %s", e)
        yield f'data: {json.dumps({"type": "token", "text": "I encountered an error. Please try again."})}\n\n'

    yield f'data: {json.dumps({"type": "done"})}\n\n'


# ── Endpoint ──────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Streaming agentic chat endpoint. Returns SSE events."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *req.history[-10:],
        {"role": "user", "content": req.message},
    ]

    async def generate() -> AsyncGenerator[str, None]:
        try:
            async for event in _stream_groq(messages):
                yield event
        except Exception as e:
            logger.warning("Groq failed, falling back to Gemini: %s", e)
            yield f'data: {json.dumps({"type": "thinking", "text": "Switching to backup model..."})}\n\n'
            async for event in _stream_gemini(messages):
                yield event

    return StreamingResponse(generate(), media_type="text/event-stream")
