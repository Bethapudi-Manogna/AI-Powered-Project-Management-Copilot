"""Pydantic schemas for authentication and user profiles."""

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field, field_validator


class UserRegisterRequest(BaseModel):
    """Payload for creating a new user account."""

    full_name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

    @field_validator("full_name")
    @classmethod
    def strip_full_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Full name must be at least 2 non-whitespace characters.")
        return cleaned


class UserLoginRequest(BaseModel):
    """Payload for authenticating an existing user."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserPublic(BaseModel):
    """Public user representation (never includes password hash)."""

    id: str
    full_name: str
    email: EmailStr
    role: str = "researcher"
    created_at: datetime


class AuthTokenResponse(BaseModel):
    """JWT authentication response returned by register and login endpoints."""

    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserPublic
