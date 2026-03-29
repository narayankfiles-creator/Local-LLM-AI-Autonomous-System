"""
In-process APScheduler instance for the AI Agent Hub.

Runs an AsyncIOScheduler so scheduled jobs can use the same async event
loop as FastAPI — no extra threads, no extra processes.
"""

import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.jobstores.memory import MemoryJobStore

from ai_agent_hub.core.config import settings

logger = logging.getLogger(__name__)

# ── Scheduler singleton ─────────────────────────────────────────────────────
scheduler = AsyncIOScheduler(
    jobstores={"default": MemoryJobStore()},
    job_defaults={
        "coalesce": True,           # merge missed runs into one
        "max_instances": 1,         # don't overlap the same job
        "misfire_grace_time": 60,   # seconds of leeway
    },
    timezone="UTC",
)


def start_scheduler() -> None:
    """Start the scheduler if it's enabled and not already running."""
    if not settings.SCHEDULER_ENABLED:
        logger.info("Scheduler disabled via settings — skipping start.")
        return

    if scheduler.running:
        logger.warning("Scheduler is already running.")
        return

    scheduler.start()
    logger.info("APScheduler started (async in-process).")


def shutdown_scheduler() -> None:
    """Gracefully shut down the scheduler."""
    if scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("APScheduler shut down.")
