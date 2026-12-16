"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed application settings for all backend services."""

    model_config = SettingsConfigDict(
        env_file=(str(ROOT_DIR / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "AI-Powered Project Management Copilot"
    APP_VERSION: str = "0.7.0"
    ENVIRONMENT: str = "development"
    API_V1_PREFIX: str = "/api/v1"

    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    JWT_SECRET_KEY: str = "replace-with-a-64-char-random-secret"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    MONGODB_URI: str = ""
    MONGODB_DB_NAME: str = "pm_copilot"

    GEMINI_API_KEY: str = ""

    def is_mongodb_configured(self) -> bool:
        """Return True if MONGODB_URI is set and does not contain template placeholders."""
        uri = self.MONGODB_URI.strip()
        if not uri:
            return False
        placeholders = ("<username>", "<password>", "<cluster>")
        return not any(token in uri for token in placeholders)

    def is_gemini_configured(self) -> bool:
        """Return True if GEMINI_API_KEY is set to a non-placeholder value."""
        key = self.GEMINI_API_KEY.strip()
        return bool(key) and "your_" not in key.lower() and "replace" not in key.lower()

    def is_jwt_secret_default(self) -> bool:
        """Return True if JWT_SECRET_KEY is still using the insecure fallback value."""
        return self.JWT_SECRET_KEY.strip() == "replace-with-a-64-char-random-secret"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
