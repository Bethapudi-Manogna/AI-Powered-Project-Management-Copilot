"""FastAPI application factory and lifecycle hooks."""

from contextlib import asynccontextmanager
import logging
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pymongo.errors import PyMongoError

from app.analytics.router import router as dashboard_router
from app.api.health import router as health_router
from app.auth.router import router as auth_router
from app.chat.router import router as chat_router
from app.core.config import get_settings
from app.core.database import db_manager
from app.core.logging import configure_logging
from app.core.rate_limit import SlidingWindowRateLimiter
from app.documents.router import router as documents_router
from app.ml.router import router as ml_router
from app.projects.router import router as projects_router
from app.rag.router import router as rag_router
from app.tasks.router import router as tasks_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize logging and database connections on startup and clean up on exit."""
    settings = get_settings()
    configure_logging()
    if settings.is_jwt_secret_default():
        if settings.ENVIRONMENT.lower() == "production":
            raise RuntimeError("Default JWT_SECRET_KEY is not allowed in production environment.")
        if settings.ENVIRONMENT.lower() != "test":
            logging.getLogger(__name__).warning(
                "Using default JWT_SECRET_KEY; configure a strong secret in .env."
            )
    await db_manager.connect(settings)
    yield
    await db_manager.disconnect()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    cors_kwargs: dict[str, object] = {
        "allow_origins": settings.CORS_ORIGINS,
        "allow_credentials": True,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }
    if settings.CORS_ORIGIN_REGEX.strip():
        cors_kwargs["allow_origin_regex"] = settings.CORS_ORIGIN_REGEX.strip()

    app.add_middleware(CORSMiddleware, **cors_kwargs)
    app.add_middleware(
        SlidingWindowRateLimiter,
        general_limit_per_min=settings.RATE_LIMIT_REQUESTS_PER_MINUTE,
        auth_limit_per_min=settings.RATE_LIMIT_AUTH_PER_MINUTE,
        enabled=settings.ENVIRONMENT.lower() != "test",
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.exception_handler(PyMongoError)
    async def pymongo_exception_handler(request: Request, exc: PyMongoError) -> JSONResponse:
        """Translate transient or unreachable MongoDB failures into clean HTTP 503 JSON."""
        logging.getLogger(__name__).warning(
            "MongoDB operation failed on %s: %s", request.url.path, exc.__class__.__name__
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": (
                    "Database service is temporarily unavailable "
                    f"({exc.__class__.__name__}). Verify MongoDB Atlas connectivity and IP allowlist."
                )
            },
        )

    app.include_router(health_router, prefix=settings.API_V1_PREFIX)
    app.include_router(health_router)
    app.include_router(auth_router, prefix=settings.API_V1_PREFIX)
    app.include_router(projects_router, prefix=settings.API_V1_PREFIX)
    app.include_router(tasks_router, prefix=settings.API_V1_PREFIX)
    app.include_router(dashboard_router, prefix=settings.API_V1_PREFIX)
    app.include_router(ml_router, prefix=settings.API_V1_PREFIX)
    app.include_router(documents_router, prefix=settings.API_V1_PREFIX)
    app.include_router(rag_router, prefix=settings.API_V1_PREFIX)
    app.include_router(chat_router, prefix=settings.API_V1_PREFIX)
    return app


app = create_app()
