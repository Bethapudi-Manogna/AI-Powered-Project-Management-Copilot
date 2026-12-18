"""Health-check endpoint for verifying backend and external service readiness."""

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.database import db_manager

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    """Return service status, version, and dependency readiness checks."""
    mongodb_status = await db_manager.ping(settings)
    return {
        "status": "ok",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": {
            "api": "up",
            "mongodb": mongodb_status,
            "gemini": {
                "configured": settings.is_gemini_configured(),
            },
        },
    }
