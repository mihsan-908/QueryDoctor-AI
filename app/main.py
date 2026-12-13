"""FastAPI application entry point for QueryDoctor AI."""

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import psycopg
from pydantic import BaseModel, Field

from app.agent import reset_session, run_query_doctor
from app.config import (
    get_agent_mode,
    get_database_url,
    get_gemini_api_key,
    get_sentry_dsn,
    set_agent_mode,
)
from app.tracing import init_tracing, set_session_conversation

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

init_tracing()

app = FastAPI(title="QueryDoctor AI", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ModeUpdateRequest(BaseModel):
    mode: Literal["v1", "v2"]


class ModeResponse(BaseModel):
    agent_mode: Literal["v1", "v2"]


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    session_id: str
    agent_mode: Literal["v1", "v2"]
    reply: str
    baseline_explain: dict[str, Any] | None = None
    verified_explain: dict[str, Any] | None = None
    recommended_index_sql: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)


class ResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class HealthResponse(BaseModel):
    status: str
    agent_mode: Literal["v1", "v2"]
    has_gemini_key: bool
    has_sentry_dsn: bool
    db_connected: bool


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the QueryDoctor AI developer UI."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Check service, database, and configuration readiness."""
    db_ok = False
    db_url = get_database_url()
    if db_url:
        try:
            with psycopg.connect(db_url, connect_timeout=4) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    db_ok = True
        except Exception:
            db_ok = False

    return HealthResponse(
        status="ok",
        agent_mode=get_agent_mode(),
        has_gemini_key=bool(get_gemini_api_key()),
        has_sentry_dsn=bool(get_sentry_dsn()),
        db_connected=db_ok,
    )


@app.get("/api/mode", response_model=ModeResponse)
def get_mode() -> ModeResponse:
    """Return the active agent mode ('v1' or 'v2')."""
    return ModeResponse(agent_mode=get_agent_mode())


@app.post("/api/mode", response_model=ModeResponse)
def update_mode(payload: ModeUpdateRequest) -> ModeResponse:
    """Switch the active agent mode live between 'v1' and 'v2'."""
    updated = set_agent_mode(payload.mode)
    return ModeResponse(agent_mode=updated)


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Run a multi-turn QueryDoctor AI diagnostic turn."""
    clean_session_id = set_session_conversation(payload.session_id)
    result = run_query_doctor(session_id=clean_session_id, user_message=payload.message)
    return ChatResponse(**result)


@app.post("/api/reset")
def reset(payload: ResetRequest) -> dict[str, str]:
    """Reset conversation history for a session."""
    reset_session(payload.session_id)
    return {"status": "reset", "session_id": payload.session_id}
