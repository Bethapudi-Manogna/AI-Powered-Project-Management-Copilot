"""MongoDB Atlas async client lifecycle, index setup, and database dependency."""

import logging
from typing import Any

import certifi
from fastapi import Depends, HTTPException, status
from pymongo import ASCENDING, DESCENDING, AsyncMongoClient

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages an optional AsyncMongoClient connection to MongoDB Atlas."""

    def __init__(self) -> None:
        self.client: AsyncMongoClient | None = None
        self.db_name: str = "pm_copilot"

    async def connect(self, settings: Settings) -> None:
        """Initialize the MongoDB client and ensure required indexes exist."""
        self.db_name = settings.MONGODB_DB_NAME
        if not settings.is_mongodb_configured():
            logger.info("MONGODB_URI is not configured; skipping Atlas client startup.")
            self.client = None
            return

        client_kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": 5000}
        if settings.MONGODB_URI.strip().startswith("mongodb+srv://"):
            client_kwargs["tlsCAFile"] = certifi.where()

        self.client = AsyncMongoClient(
            settings.MONGODB_URI,
            **client_kwargs,
        )
        logger.info("MongoDB Atlas async client initialized for database '%s'.", self.db_name)
        await self.ensure_indexes()

    def get_database(self) -> Any:
        """Return the active database handle or raise HTTP 503 if unavailable."""
        if self.client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database connection is not configured or unavailable.",
            )
        return self.client[self.db_name]

    async def ensure_indexes(self) -> None:
        """Create indexes idempotently for users, revoked_tokens, projects, and tasks."""
        if self.client is None:
            return
        try:
            db = self.client[self.db_name]
            await db["users"].create_index([("email", ASCENDING)], unique=True)
            await db["revoked_tokens"].create_index([("jti", ASCENDING)], unique=True)
            await db["revoked_tokens"].create_index(
                [("expires_at", ASCENDING)],
                expireAfterSeconds=0,
            )
            await db["projects"].create_index(
                [("owner_id", ASCENDING), ("updated_at", DESCENDING)]
            )
            await db["tasks"].create_index(
                [("owner_id", ASCENDING), ("project_id", ASCENDING)]
            )
            await db["tasks"].create_index(
                [("owner_id", ASCENDING), ("deadline", ASCENDING)]
            )
            await db["documents"].create_index(
                [("owner_id", ASCENDING), ("project_id", ASCENDING)]
            )
            await db["document_chunks"].create_index(
                [("owner_id", ASCENDING), ("project_id", ASCENDING), ("document_id", ASCENDING)]
            )
            await db["chat_messages"].create_index(
                [("owner_id", ASCENDING), ("created_at", DESCENDING)]
            )
            logger.info("MongoDB indexes verified for '%s'.", self.db_name)
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("Failed to ensure MongoDB indexes: %s", exc.__class__.__name__)

    async def disconnect(self) -> None:
        """Close the MongoDB client if it was initialized."""
        if self.client is not None:
            await self.client.close()
            self.client = None
            logger.info("MongoDB Atlas async client closed.")

    async def ping(self, settings: Settings) -> dict[str, Any]:
        """Return safe MongoDB Atlas configuration and connectivity status."""
        if not settings.is_mongodb_configured():
            return {
                "configured": False,
                "connected": False,
                "detail": "MONGODB_URI is not configured yet.",
            }

        if self.client is None:
            return {
                "configured": True,
                "connected": False,
                "detail": "MongoDB client is not initialized.",
            }

        try:
            await self.client.admin.command("ping")
            return {
                "configured": True,
                "connected": True,
                "detail": "Connected to MongoDB Atlas.",
            }
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("MongoDB Atlas ping failed: %s", exc.__class__.__name__)
            return {
                "configured": True,
                "connected": False,
                "detail": f"Connection check failed ({exc.__class__.__name__}).",
            }


db_manager = DatabaseManager()


def get_db(settings: Settings = Depends(get_settings)) -> Any:
    """FastAPI dependency returning the active pm_copilot database instance."""
    _ = settings
    return db_manager.get_database()
