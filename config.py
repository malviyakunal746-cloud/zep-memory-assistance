"""Central configuration. Everything can be overridden with environment variables."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    ollama_host: str = "http://127.0.0.1:11434"
    default_model: str = "qwen3:4b"
    min_fact_rating: float = 0.7
    history_turns: int = 6  # recent chat turns sent to the model besides Zep memory
    zep_api_key: str = ""  # if set, the app uses it for everyone and hides the key field
    auth_db: str = "data/users.db"  # SQLite file holding accounts (password hashes)
    max_tool_steps: int = 4


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def load_settings() -> Settings:
    return Settings(
        ollama_host=os.getenv("OLLAMA_HOST", Settings.ollama_host),
        default_model=os.getenv("OLLAMA_MODEL", Settings.default_model),
        min_fact_rating=_float("MIN_FACT_RATING", Settings.min_fact_rating),
        history_turns=_int("HISTORY_TURNS", Settings.history_turns),
        zep_api_key=os.getenv("ZEP_API_KEY", ""),
        auth_db=os.getenv("AUTH_DB", Settings.auth_db),
        max_tool_steps=_int("MAX_TOOL_STEPS", Settings.max_tool_steps),
    )


SETTINGS = load_settings()
