"""
Centralized configuration for the AI Agent Hub.

All settings are loaded from environment variables with sensible defaults
so the system runs out-of-the-box on a local RTX 3050 machine.
"""

from pathlib import Path
from pydantic_settings import BaseSettings


# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent   # project root
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


class Settings(BaseSettings):
    """Application-wide settings, overridable via .env or env vars."""

    # ── General ──────────────────────────────────────────────────────────
    APP_NAME: str = "AI Agent Hub"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True

    # ── Database ─────────────────────────────────────────────────────────
    DATABASE_URL: str = f"sqlite+aiosqlite:///{DATA_DIR / 'agent_hub.db'}"

    # ── Ollama / LLM ─────────────────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "phi3:mini"          # light enough for 4 GB VRAM

    # ── Scheduler ────────────────────────────────────────────────────────
    SCHEDULER_ENABLED: bool = True

    # ── Telegram ─────────────────────────────────────────────────────────
    TELEGRAM_BOT_TOKEN: str = ""           # leave blank to disable the bot

    # ── Server ───────────────────────────────────────────────────────────
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
