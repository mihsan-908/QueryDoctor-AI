"""QueryDoctor AI Gemini agent with function calling and Sentry tracing."""

import json
import time
from typing import Any

from google import genai
from google.genai import types
import sentry_sdk

from app.config import get_agent_mode, get_gemini_api_key
from app.tools import (
    inspect_schema,
    reset_run_telemetry,
    run_explain_analyze,
    verify_index_impact,
)
from app.tracing import agent_invoke_span, set_session_conversation, set_span_attribute

MODEL_NAME = "gemini-3.5-flash"
FALLBACK_MODELS = (
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)


def _is_transient_network_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "RemoteProtocolError" in type(exc).__name__
        or "disconnected" in msg
    )


def _is_model_fallback_error(exc: Exception) -> bool:
    """Return True if exc is a 404 NOT_FOUND, 429 RESOURCE_EXHAUSTED, 503 UNAVAILABLE, timeout, or ServerError."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (404, 429, 503, 504):
        return True
    name = type(exc).__name__
    if "ServerError" in name or "Timeout" in name:
        return True
    msg = str(exc).upper()
    return (
        "404" in msg
        or "NOT_FOUND" in msg
        or "503" in msg
        or "UNAVAILABLE" in msg
        or "429" in msg
        or "RESOURCE_EXHAUSTED" in msg
        or "TIMEOUT" in msg
        or "TIMED OUT" in msg
    )


def _generate_with_fallback(
    client: genai.Client,
    history: list[types.Content],
    config: types.GenerateContentConfig,
    invoke_span: Any,
) -> tuple[Any, str]:
    """Call generate_content with a 20s timeout, fast 1s retry, and immediate model fallback."""
    last_exc: Exception | None = None

    for model_name in FALLBACK_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=history,
                    config=config,
                )
                set_span_attribute(invoke_span, "gen_ai.response.model", model_name)
                return response, model_name
            except Exception as exc:
                last_exc = exc
                if _is_transient_network_error(exc) and attempt == 0:
                    time.sleep(1.0)
                    continue
                if _is_model_fallback_error(exc):
                    # Immediately switch to the next fallback model on 503, 429, or timeout
                    break
                raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Gemini models succeeded.")

SYSTEM_INSTRUCTION = """You are QueryDoctor AI, an expert PostgreSQL query performance engineer.
Your job is to diagnose slow SQL queries, inspect database schemas, run EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON), identify sequential scans or suboptimal joins/sorts, propose optimal composite or covering CREATE INDEX statements, and verify the speedup using verify_index_impact.

Workflow:
1. Call inspect_schema first to understand the relevant tables, columns, and existing indexes.
2. Call run_explain_analyze on the user's SQL query (or a representative query) to measure the baseline execution plan.
3. Diagnose the bottleneck (e.g., Seq Scan, Hash Join cost, Sort/Filter overhead).
4. Propose a concrete CREATE INDEX statement and call verify_index_impact(index_sql, benchmark_sql) to measure the actual post-index execution time inside a rolled-back transaction.
5. Summarize the root cause, the before/after execution times (in ms), and provide the exact recommended CREATE INDEX SQL.

Be concise, technical, and precise. Always cite actual numbers from EXPLAIN ANALYZE."""

_TOOL_MAP = {
    "inspect_schema": inspect_schema,
    "run_explain_analyze": run_explain_analyze,
    "verify_index_impact": verify_index_impact,
}

# In-memory multi-turn conversation history keyed by session_id
_session_histories: dict[str, list[types.Content]] = {}


def reset_session(session_id: str) -> None:
    """Clear conversation history for a session."""
    _session_histories.pop(session_id, None)


def _execute_function_call(call: types.FunctionCall) -> types.Part:
    """Dispatch a Gemini function call to the matching local Python tool."""
    name = call.name or ""
    args = dict(call.args) if call.args else {}
    fn = _TOOL_MAP.get(name)
    if fn is None:
        result_str = json.dumps({"error": f"Unknown tool '{name}'"})
    else:
        try:
            result_str = fn(**args)
        except Exception as exc:
            result_str = json.dumps({"error": str(exc)})

    try:
        parsed = json.loads(result_str)
        response_payload = parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        response_payload = {"result": result_str}

    return types.Part.from_function_response(name=name, response=response_payload)


def run_query_doctor(session_id: str, user_message: str) -> dict[str, Any]:
    """Run one turn of QueryDoctor AI for a session inside Sentry agent tracing."""
    api_key = get_gemini_api_key()
    mode = get_agent_mode()

    if not api_key:
        return {
            "session_id": session_id,
            "agent_mode": mode,
            "reply": (
                "GEMINI_API_KEY is not set in `.env`. Please add your Gemini API key to `.env` "
                "and restart or retry to run live QueryDoctor AI diagnostics."
            ),
            "baseline_explain": None,
            "verified_explain": None,
            "recommended_index_sql": None,
            "tool_calls": [],
        }

    clean_session_id = set_session_conversation(session_id)
    telemetry = reset_run_telemetry()

    history = _session_histories.setdefault(clean_session_id, [])
    history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=20000),
    )
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[inspect_schema, run_explain_analyze, verify_index_impact],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )

    reply_text = ""
    with agent_invoke_span("QueryDoctor", conversation_id=clean_session_id) as invoke_span:
        try:
            for _ in range(10):
                response, _used_model = _generate_with_fallback(
                    client=client,
                    history=history,
                    config=config,
                    invoke_span=invoke_span,
                )

                candidate = response.candidates[0] if response.candidates else None
                if candidate and candidate.content:
                    history.append(candidate.content)

                function_calls = response.function_calls or []
                if not function_calls:
                    reply_text = response.text or ""
                    break

                tool_parts = [_execute_function_call(fc) for fc in function_calls]
                history.append(types.Content(role="user", parts=tool_parts))
            else:
                reply_text = "Reached maximum tool-calling iterations without a final response."
        except Exception as exc:
            sentry_sdk.capture_exception(exc)
            reply_text = f"Gemini API request failed after retries ({type(exc).__name__}: {exc}). Please retry."

    return {
        "session_id": session_id,
        "agent_mode": mode,
        "reply": reply_text,
        "baseline_explain": telemetry.get("baseline_explain"),
        "verified_explain": telemetry.get("verified_explain"),
        "recommended_index_sql": telemetry.get("recommended_index_sql"),
        "tool_calls": telemetry.get("tool_calls", []),
    }
