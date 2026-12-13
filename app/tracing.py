"""Sentry Agent Tracing setup and span helpers for QueryDoctor AI."""

from contextlib import contextmanager
import re
from typing import Any, Iterator
import uuid

import sentry_sdk
from sentry_sdk.consts import DEFAULT_OPTIONS
from sentry_sdk.integrations.google_genai import GoogleGenAIIntegration

from app.config import get_sentry_dsn

_initialized = False


def init_tracing() -> bool:
    """Initialize Sentry SDK with GoogleGenAIIntegration if SENTRY_DSN is set."""
    global _initialized
    if _initialized:
        return bool(get_sentry_dsn())

    dsn = get_sentry_dsn()
    init_kwargs: dict[str, Any] = {
        "dsn": dsn or None,
        "traces_sample_rate": 1.0,
        "integrations": [GoogleGenAIIntegration()],
    }

    if "send_default_pii" in DEFAULT_OPTIONS:
        init_kwargs["send_default_pii"] = True

    sentry_sdk.init(**init_kwargs)
    _initialized = True
    return bool(dsn)


def set_span_attribute(span: Any, key: str, value: Any) -> None:
    """Set a span attribute/data field across Sentry SDK 2.x and 3.x."""
    if span is None:
        return
    if hasattr(span, "set_data"):
        span.set_data(key, value)
    elif hasattr(span, "set_attribute"):
        span.set_attribute(key, value)


def _set_span_attr(span: Any, key: str, value: Any) -> None:
    set_span_attribute(span, key, value)


def set_session_conversation(session_id: str) -> str:
    """Sanitize session_id and bind it to Sentry's active scopes before spans start."""
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "-", session_id).strip("-") or str(uuid.uuid4())

    if hasattr(sentry_sdk, "ai") and hasattr(sentry_sdk.ai, "set_conversation_id"):
        sentry_sdk.ai.set_conversation_id(clean_id)
    else:
        try:
            sentry_sdk.get_current_scope().set_conversation_id(clean_id)
        except AttributeError:
            pass

    isolation_scope = sentry_sdk.get_isolation_scope()
    try:
        isolation_scope.set_conversation_id(clean_id)
    except AttributeError:
        pass
    isolation_scope.set_tag("gen_ai.conversation.id", clean_id)

    return clean_id


def mark_tool_error(span: Any, err: BaseException) -> None:
    """Mark an execute_tool span as errored and capture the exception in Sentry."""
    if span is not None:
        if hasattr(span, "set_status"):
            span.set_status("internal_error")
        elif hasattr(span, "status"):
            span.status = "error"
        _set_span_attr(span, "gen_ai.tool.error", str(err))

    sentry_sdk.capture_exception(err)


@contextmanager
def agent_invoke_span(
    agent_name: str = "QueryDoctor",
    conversation_id: str | None = None,
) -> Iterator[Any]:
    """Wrap an agent invocation in a Sentry gen_ai.invoke_agent root span."""
    attrs: dict[str, Any] = {
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": agent_name,
    }
    if conversation_id:
        attrs["gen_ai.conversation.id"] = conversation_id

    with sentry_sdk.start_span(
        name=f"invoke_agent {agent_name}",
        attributes=attrs,
    ) as span:
        if conversation_id:
            _set_span_attr(span, "gen_ai.conversation.id", conversation_id)
        yield span


@contextmanager
def tool_execute_span(tool_name: str) -> Iterator[Any]:
    """Wrap a tool execution in a Sentry gen_ai.execute_tool span."""
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool_name,
        },
    ) as span:
        yield span
