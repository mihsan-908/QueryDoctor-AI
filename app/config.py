"""Runtime configuration and live agent mode state for QueryDoctor AI."""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)

AgentMode = Literal["v1", "v2"]

_raw_mode = os.getenv("AGENT_MODE", "v1").strip().lower()
_current_mode: AgentMode = "v2" if _raw_mode == "v2" else "v1"


def get_database_url() -> str:
    """Return the PostgreSQL connection string from environment."""
    return os.getenv("DATABASE_URL", "")


def get_gemini_api_key() -> str:
    """Return the Gemini API key from environment."""
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_sentry_dsn() -> str:
    """Return the Sentry DSN from environment."""
    return os.getenv("SENTRY_DSN", "").strip()


def get_agent_mode() -> AgentMode:
    """Return the active agent mode ('v1' or 'v2')."""
    return _current_mode


def set_agent_mode(mode: AgentMode) -> AgentMode:
    """Update the active agent mode at runtime."""
    global _current_mode
    _current_mode = mode
    return _current_mode
