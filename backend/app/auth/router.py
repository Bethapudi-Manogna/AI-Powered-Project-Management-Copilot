"""Authentication API routes: register, login, logout, and current user."""

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pymongo.errors import DuplicateKeyError

from app.auth.dependencies import get_current_auth, get_current_user
from app.auth.schemas import (
    AuthTokenResponse,
    UserLoginRequest,
    UserPublic,
    UserRegisterRequest,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


def _to_public_user(user_doc: dict[str, Any]) -> UserPublic:
    return UserPublic(
        id=str(user_doc["_id"]),
        full_name=user_doc["full_name"],
        email=user_doc["email"],
        role=user_doc.get("role", "researcher"),
        created_at=user_doc["created_at"],
    )


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_user(
    payload: UserRegisterRequest,
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
) -> AuthTokenResponse:
    """Register a new user account and issue an initial JWT access token."""
    normalized_email = payload.email.lower().strip()
    existing = await db["users"].find_one({"email": normalized_email})
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    now = datetime.now(timezone.utc)
    user_doc: dict[str, Any] = {
        "full_name": payload.full_name,
        "email": normalized_email,
        "password_hash": hash_password(payload.password),
        "role": "researcher",
        "created_at": now,
    }
    try:
        result = await db["users"].insert_one(user_doc)
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    user_doc["_id"] = result.inserted_id
    token, _, _ = create_access_token(
        user_id=str(result.inserted_id),
        email=normalized_email,
        settings=settings,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_to_public_user(user_doc),
    )


@router.post("/login", response_model=AuthTokenResponse)
async def login_user(
    payload: UserLoginRequest,
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticate credentials and issue a JWT access token."""
    normalized_email = payload.email.lower().strip()
    user_doc = await db["users"].find_one({"email": normalized_email})
    if user_doc is None or not verify_password(payload.password, user_doc["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token, _, _ = create_access_token(
        user_id=str(user_doc["_id"]),
        email=normalized_email,
        settings=settings,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_to_public_user(user_doc),
    )


@router.post("/logout", status_code=status.HTTP_200_OK)
async def logout_user(
    auth_pair: tuple[dict[str, Any], dict[str, Any]] = Depends(get_current_auth),
    db: Any = Depends(get_db),
) -> dict[str, str]:
    """Revoke the active JWT token so it cannot be used for subsequent requests."""
    _, token_payload = auth_pair
    expires_at = datetime.fromtimestamp(token_payload["exp"], tz=timezone.utc)
    await db["revoked_tokens"].update_one(
        {"jti": token_payload["jti"]},
        {"$set": {"jti": token_payload["jti"], "expires_at": expires_at}},
        upsert=True,
    )
    return {"message": "Logged out successfully."}


@router.get("/me", response_model=UserPublic)
async def read_current_user(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> UserPublic:
    """Return the authenticated user's profile."""
    return UserPublic(**current_user)
