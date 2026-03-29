"""
Health-check route — confirms the server is alive and reports scheduler status.
"""

from fastapi import APIRouter
from ai_agent_hub.core.config import settings
from ai_agent_hub.core.scheduler import scheduler

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Service health check")
async def health_check():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "scheduler_running": scheduler.running,
    }
