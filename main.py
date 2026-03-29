"""
main.py — Entry point for the AI Agent Hub.

Initialises:
  • FastAPI application
  • SQLite database (async, via SQLAlchemy + aiosqlite)
  • APScheduler (async, in-process)
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from ai_agent_hub.core.config import settings
from ai_agent_hub.core.database import init_db, shutdown_db
from ai_agent_hub.core.scheduler import start_scheduler, shutdown_scheduler
from ai_agent_hub.api.routes.health import router as health_router
from ai_agent_hub.api.routes.agent import router as agent_router
from ai_agent_hub.api.routes.web import router as web_router
from ai_agent_hub.connectors.telegram_bot import get_telegram_bot
import ai_agent_hub.tools  # noqa: F401 — triggers @tool registration at startup

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan (startup + shutdown) ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles one-time startup and shutdown tasks."""

    # ── Startup ──────────────────────────────────────────────────────────
    logger.info("🚀 Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)

    # 1. Database — create tables if they don't exist yet
    await init_db()
    logger.info("✅ SQLite database initialised.")

    # 2. Scheduler — spin up the APScheduler in the background
    start_scheduler()
    logger.info("✅ APScheduler is running.")

    # 3. Telegram bot — start polling in the background (if token set)
    tg_bot = get_telegram_bot()
    if tg_bot:
        await tg_bot.start()
    else:
        logger.info("ℹ️  Telegram bot disabled (no TELEGRAM_BOT_TOKEN).")

    yield  # ← application serves requests here

    # ── Shutdown ─────────────────────────────────────────────────────────
    logger.info("🛑 Shutting down %s …", settings.APP_NAME)

    if tg_bot:
        await tg_bot.stop()

    shutdown_scheduler()
    await shutdown_db()
    logger.info("👋 Goodbye.")


# ── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "A unified backend that connects local AI models (via Ollama) "
        "to messaging apps, web tools, and automation workflows."
    ),
    lifespan=lifespan,
)

# ── CORS (allow local front-end / dashboard later) ───────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files (CSS / JS / images) ─────────────────────────────────────────
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

# ── Route registration ───────────────────────────────────────────────────────
app.include_router(health_router)
app.include_router(agent_router)
app.include_router(web_router)          # serves the dashboard at /


# ── Run directly with `python main.py` ──────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
